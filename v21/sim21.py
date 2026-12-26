"""
Receding-horizon simulator for the revision-6 (V21) experiments.

With the default configuration this follows simulate.py (V20) line by line, including the
order of random-number draws, so it reproduces every V20 result exactly (checked by
regress_v20.py). All new options draw from their own seeded generators.

cfg keys (defaults in DEFAULT):
  CHECKPOINTS          re-optimisation steps ([0, 40] two-stage; ROLL = every 2 h)
  REACTIVE_BD          B2 + bounded departure trust (B2+BD)
  DISCONNECT, NOISY_ONLINE, MISMATCH, ETA_HAT, EPS_MAX, EPS_DIR   (as in V20 sim_ext.py)
  tau_cap              departure trust bound (steps)
  ablation             dict: reconstruction, robust_departure, risk_margin, ev_margin, bess_derate
  -- response policies --
  resp                 REB-S score map: "identity" (eq. 11), "binary" (r >= thr -> 1), "deadband"
                       (max(0,(r-thr)/(1-thr))), "power" (r**resp_p), "isotonic" (calibrated map)
  thr                  decision threshold used by binary/deadband maps and detection metrics
  gamma, buffer, kappa eq. (11) parameters
  reactive_mode        "binary" (V20 B2) or "graded" (margin scaled by min(1, CUSUM statistic/h))
  reactive_latch       binary mode only: keep the alarm response on after the first alarm of an asset (V23 control)
  reactive_margin, reactive_derate
  fixed_margin, fixed_derate   method "fixed": BD + detector-free fixed margin/derating
  cusum_kh             override (k, h)
  detector             "model" (torch model passed in) or "hybrid" (max of model score and the
                       CUSUM level statistic normalised to [0, 1]); used by REB-S only
  -- attacks --
  attack               dict passed to attacks21.make_attack (shape, sign, reset, ...)
  adaptive             None | "whitebox": detector-aware attacker that stays below the CUSUM alarm (attacks21.Adaptive)
                       | "margin": damage-maximising attacker without this constraint (attacks21.MarginAware)
  -- plant realism --
  PLANT                per-asset true efficiency/capacity, command-tracking error, timestamp-compensated telemetry with up to 1.5 min of unknown jitter;
                       detectors and CUSUM then use nominal-model residuals from commanded power
  plant_scale          multiplies the width of all plant uncertainties (0.5, 1, 2 in group Y)
  track_sd, latency    tracking-error s.d. (fraction of command); telemetry latency (fraction of a step, uniform)
  -- departures --
  legit_ext            (fraction, max_steps): legitimate, honestly reported extensions
  early_dep            (fraction, max_steps): unannounced early departures
  coord_nominal        max late shift (steps) applied by the attacker to the nominal channel of
                       attacked EVs (coordinated attack on telemetry and booking channel)
  prior                "history": the fleet's own history-based estimate (measured sessions, V23), or
                       (eps_max_steps) third, history-based departure estimate used for cross-check
  -- economics --
  terminal             True: BESS SoC at the end of each solve window >= initial SoC
  cdeg, cev, deg_model, seg_cost
  fleet_fn, bess_fn, extra, feeder_max, station_max, base_scale   (network / scale studies)
"""
import json
import numpy as np
import network as NW
from network import (make_ev_fleet, make_bess_fleet, time_of_use_price, v2g_price,
                     base_load_profile, ETA_CH, ETA_DIS, FEEDER_MAX_KW, STATION_MAX_KW,
                     DT_HOURS, GAMMA_RISK, BUFFER_SOC)
import scheduler21
from attacks import make_attack_scenario
import attacks21
from cusum import CusumDetector
from detector import WINDOW, risk_scores

N_STEPS = 96
ROLL = list(range(0, 96, 4))
with open("calibration.json") as _f:
    _CAL = json.load(_f)
NOISE_STD = 0.004
PROCESS_NOISE_STD = 0.0025

DEFAULT = dict(CHECKPOINTS=[0, 40], REACTIVE_BD=False, DISCONNECT=False, NOISY_ONLINE=False, MISMATCH=False,
               ETA_HAT=0.93, EPS_MAX=0, EPS_DIR="both", tau_cap=0, ablation=None,
               resp="identity", resp_p=1.0, iso=None, thr=_CAL["transformer_threshold"],
               gamma=GAMMA_RISK, buffer=BUFFER_SOC, kappa=0.6,
               reactive_mode="binary", reactive_latch=False, reactive_margin=0.05, reactive_derate=0.3,
               fixed_margin=0.05, fixed_derate=0.3, cusum_kh=None, detector="model",
               attack=None, adaptive=None, PLANT=False, plant_scale=1.0, track_sd=0.03, latency=0.05,
               legit_ext=None, early_dep=None, coord_nominal=0, prior=None,
               terminal=False, cdeg=None, cev=0.0, deg_model="linear", seg_cost=None,
               fleet_fn=None, bess_fn=None, extra=None, feeder_max=FEEDER_MAX_KW,
               station_max=STATION_MAX_KW, base_scale=None, base_fn=None, price_fn=None, elastic=True, base_margin=0.0)


def _feature_window(reported, residual, pch, pdis, end, p_max, window=WINDOW):
    start = end - window
    feat = np.zeros((window, 5), dtype=np.float32)
    for k, t in enumerate(range(start, end)):
        tt = max(t, 0)
        if tt < len(reported) and reported[tt] is not None:
            feat[k, 0] = reported[tt]
            feat[k, 1] = residual[tt] * 10.0
            feat[k, 2] = (residual[tt] ** 2) * 100.0
            feat[k, 3] = pch[tt] / p_max if p_max > 0 else 0
            feat[k, 4] = pdis[tt] / p_max if p_max > 0 else 0
        elif k > 0:
            feat[k] = feat[k - 1]
    return feat


def _pred_level(anchor, t0, c, PCH, PDIS, k, cap_hat, lo, hi, eta):
    s = anchor
    for t in range(t0, c):
        s = s + (eta * PCH.get((k, t), 0.0) - PDIS.get((k, t), 0.0) / eta) * DT_HOURS / cap_hat
        s = min(max(s, lo), hi)
    return s


def _map_score(r, C):
    m = C["resp"]
    if m == "identity":
        return r
    if m == "binary":
        return 1.0 if r >= C["thr"] else 0.0
    if m == "deadband":
        return max(0.0, (r - C["thr"]) / max(1e-6, 1 - C["thr"]))
    if m == "power":
        return r ** C["resp_p"]
    if m == "isotonic":
        xs, ys = C["iso"]
        return float(np.interp(r, xs, ys))
    raise ValueError(m)


def run_day(method, n_ev, n_bess, attack_cfg, seed, torch_model=None, cfg=None):
    C = dict(DEFAULT)
    if cfg:
        C.update(cfg)
    ab = dict(reconstruction=True, robust_departure=True, risk_margin=True, ev_margin=True, bess_derate=True)
    if C["ablation"]:
        ab.update(C["ablation"])
    tau_cap = C["tau_cap"]
    CK = list(C["CHECKPOINTS"])
    ck, ch = (C["cusum_kh"] or (_CAL["cusum_k"], _CAL["cusum_h"]))
    rng = np.random.default_rng(seed)
    evs = (C["fleet_fn"] or make_ev_fleet)(n_ev, rng)
    _erng = np.random.default_rng(seed + 10007)
    EPS_MAX, EPS_DIR = C["EPS_MAX"], C["EPS_DIR"]

    def _eps():
        if EPS_DIR == "late":
            return int(_erng.integers(1, EPS_MAX + 1))
        if EPS_DIR == "early":
            return -int(_erng.integers(1, EPS_MAX + 1))
        return int(_erng.integers(-EPS_MAX, EPS_MAX + 1))
    NOM = {e["id"]: int(np.clip(e.get("nominal", e["departure"]) + (_eps() if EPS_MAX > 0 else 0), e["arrival"] + 1, N_STEPS)) for e in evs}
    _nrng = np.random.default_rng(seed + 20011)
    _mrng = np.random.default_rng(seed + 30011)
    CAPF_EV = {e["id"]: 1.0 + _mrng.uniform(-0.05, 0.05) for e in evs}
    bess = (C["bess_fn"] or make_bess_fleet)(n_bess, rng)
    CAPF_B = {b["id"]: 1.0 + _mrng.uniform(-0.05, 0.05) for b in bess}
    if C["cdeg"] is not None:
        for b in bess:
            b["degr_coeff"] = C["cdeg"]
    price = C["price_fn"]() if C["price_fn"] else np.tile(time_of_use_price(), 2)
    v2g = 0.85 * price if C["price_fn"] else np.tile(v2g_price(), 2)
    base = C["base_fn"](rng) if C["base_fn"] else base_load_profile(rng=rng)
    if C["base_scale"] is not None:
        base = base * C["base_scale"]

    # ---- legitimate extensions / unannounced early departures (own RNG) ----
    _lrng = np.random.default_rng(seed + 50021)
    LEGIT = {}
    EARLY = {}
    if C["legit_ext"]:
        frac, mx = C["legit_ext"]
        for e in evs:
            if _lrng.random() < frac:
                ext = int(_lrng.integers(1, mx + 1))
                LEGIT[e["id"]] = ext
    if C["early_dep"]:
        frac, mx = C["early_dep"]
        for e in evs:
            if e["id"] not in LEGIT and _lrng.random() < frac:
                EARLY[e["id"]] = int(_lrng.integers(1, mx + 1))
    BOOKED = {e["id"]: e["departure"] for e in evs}
    for e in evs:
        i = e["id"]
        if i in LEGIT:
            e["departure"] = int(min(N_STEPS, e["departure"] + LEGIT[i]))
        if i in EARLY:
            e["departure"] = int(max(e["arrival"] + 1, e["departure"] - EARLY[i]))
    # NOM was drawn from the booked departure above, so it stays the booking-channel estimate.
    TRUE_DEP = {e["id"]: e["departure"] for e in evs}

    # ---- attack ----
    A = attack_cfg
    if method == "nominal" or A.get("delta_max", 0) == 0 and not (C["attack"] and C["attack"].get("target") == "dep"):
        atk = make_attack_scenario(evs, bess, N_STEPS, 0, 0, 0, 0, 0, rng)
    elif C["attack"] is None:
        atk = make_attack_scenario(evs, bess, N_STEPS, A["delta_max"], A["ddelta_max"], A["coverage"],
                                   A["duration"], A.get("tau_max", 4), rng)
    else:
        atk = attacks21.make_attack(evs, bess, N_STEPS, A, C["attack"], rng, np.random.default_rng(seed + 60029))
    ADV = None
    if C["adaptive"] and method != "nominal":
        ADV = (attacks21.MarginAware if C["adaptive"] == "margin" else attacks21.Adaptive)(C["adaptive"], atk, A, method, C, torch_model, evs, bess, ck, ch)

    # coordinated attack on the nominal (booking) channel
    _crng = np.random.default_rng(seed + 70001)
    if C["coord_nominal"] and method != "nominal":
        for e in evs:
            i = e["id"]
            if atk["ev_attacked_gt"][i].any() or atk["tau"][i] != 0:
                NOM[i] = int(np.clip(NOM[i] + int(_crng.integers(1, C["coord_nominal"] + 1)), e["arrival"] + 1, N_STEPS))
    PRIOR = None
    if C["prior"] == "history":
        PRIOR = {e["id"]: int(np.clip(e["hist"], e["arrival"] + 1, N_STEPS)) for e in evs}
    elif C["prior"] is not None:
        _prng2 = np.random.default_rng(seed + 80003)
        PRIOR = {e["id"]: int(np.clip(TRUE_DEP[e["id"]] + int(_prng2.integers(-C["prior"], C["prior"] + 1)),
                                      e["arrival"] + 1, N_STEPS)) for e in evs}

    # ---- plant realism ----
    _prng = np.random.default_rng(seed + 40013)
    PL = {}
    ps = C["plant_scale"]                # 1: efficiencies 0.92-0.97, capacity +/-5%, tracking 3%, jitter 1.5 min
    e_lo, e_hi, c_w = (0.92, 0.97, 0.05) if ps == 1.0 else (0.945 - 0.025 * ps, 0.945 + 0.025 * ps, 0.05 * ps)
    C["track_sd"], C["latency"] = C["track_sd"] * ps, C["latency"] * ps
    if C["PLANT"]:
        for e in evs:
            PL[("ev", e["id"])] = (_prng.uniform(e_lo, e_hi), _prng.uniform(e_lo, e_hi), e["cap_kwh"] * (1 + _prng.uniform(-c_w, c_w)))
        for b in bess:
            PL[("b", b["id"])] = (_prng.uniform(e_lo, e_hi), _prng.uniform(e_lo, e_hi), b["cap_kwh"] * (1 + _prng.uniform(-c_w, c_w)))
    _trng = np.random.default_rng(seed + 90007)

    class _Phi(dict):
        _g = np.random.default_rng(seed + 91009)
        def __missing__(self, k):
            self[k] = float(self._g.uniform(0, C["latency"])); return self[k]
    PHI = _Phi()

    def plant_step(kind, k, cur, ch_, dis_, cap, lo, hi, pmax):
        if not C["PLANT"]:
            nxt = cur + (ETA_CH * ch_ - dis_ / ETA_DIS) * DT_HOURS / cap
            return float(np.clip(nxt, lo, hi)), ch_, dis_
        ec, ed, capt = PL[(kind, k)]
        a_ch = float(np.clip(ch_ * (1 + _trng.normal(0, C["track_sd"])), 0, pmax)) if ch_ > 0 else 0.0
        a_dis = float(np.clip(dis_ * (1 + _trng.normal(0, C["track_sd"])), 0, pmax)) if dis_ > 0 else 0.0
        nxt = cur + (ec * a_ch - a_dis / ed) * DT_HOURS / capt
        return float(np.clip(nxt, lo, hi)), a_ch, a_dis

    def obs(hist, t, default):
        """telemetry value of the true-SoC history at step t. Under PLANT, each reading is stale by a latency of
        phi(t) in [0, latency] of a 30-min step (communication delay of up to a few minutes): the reported value is
        SoC(t) - phi * [SoC(t) - SoC(t-1)], with phi drawn once per (asset, step) from its own generator."""
        v = hist.get(t, default)
        if not C["PLANT"] or v is None or (t - 1) not in hist:
            return v
        return v - PHI[(id(hist), t)] * (v - hist[t - 1])

    true_soc_ev = {e["id"]: {} for e in evs}
    true_soc_bess = {b["id"]: {} for b in bess}
    phys_soc_ev = {e["id"]: {} for e in evs}
    phys_soc_bess = {b["id"]: {} for b in bess}
    for e in evs:
        true_soc_ev[e["id"]][e["arrival"]] = e["soc_arrival"]
        phys_soc_ev[e["id"]][e["arrival"]] = e["soc_arrival"]
    for b in bess:
        true_soc_bess[b["id"]][0] = b["soc_init"]
        phys_soc_bess[b["id"]][0] = b["soc_init"]

    committed = dict(Pch_ev={}, Pdis_ev={}, Pch_b={}, Pdis_b={})
    applied = dict(Pch_ev={}, Pdis_ev={}, Pch_b={}, Pdis_b={})
    solve_log = []
    cusum = {e["id"]: CusumDetector(ck, ch) for e in evs}
    cusum.update({("b", b["id"]): CusumDetector(ck, ch) for b in bess})
    cus_stat = {}
    latched = set()
    detect_records = []
    risk_log = []
    eta_res = C["ETA_HAT"] if C["MISMATCH"] else ETA_CH
    model_resid = C["MISMATCH"] or C["PLANT"]

    def resid_hist_model(hist_rep, pch_hist, pdis_hist, cap_hat, lo, hi, c):
        r = [0.0] * c
        for t in range(1, c):
            if hist_rep[t] is not None and hist_rep[t - 1] is not None:
                inc = (eta_res * pch_hist[t - 1] - pdis_hist[t - 1] / eta_res) * DT_HOURS / cap_hat
                pred = min(max(hist_rep[t - 1] + inc, lo), hi) if C["PLANT"] else hist_rep[t - 1] + inc
                r[t] = (hist_rep[t] - hist_rep[t - 1]) - (pred - hist_rep[t - 1])
        return r

    for ci, c in enumerate(CK):
        nb = CK[ci + 1] if ci + 1 < len(CK) else N_STEPS
        if ADV is not None:
            ADV.advance(c, true_soc_ev, true_soc_bess, committed, phys_soc_ev, cusum)
        dep_req, eff_departure, bess_derate = {}, {}, {}
        risk_ev, risk_bess = {}, {}
        for e in evs:
            i = e["id"]
            tau = int(atk["tau"][i]) if i < len(atk["tau"]) else 0
            reported_departure = int(np.clip(e["departure"] + tau, e["arrival"] + 1, N_STEPS))
            if method in ("rebs", "fixed") or (method == "reactive" and C["REACTIVE_BD"]):
                if ab["robust_departure"]:
                    eff_departure[i] = min(reported_departure, NOM[i] + tau_cap)
                    if PRIOR is not None:
                        eff_departure[i] = min(eff_departure[i], PRIOR[i] + tau_cap)
                    eff_departure[i] = max(eff_departure[i], e["arrival"] + 1)
                else:
                    eff_departure[i] = reported_departure
            else:
                eff_departure[i] = reported_departure
            base_req = e["soc_dep_min_true"] + C["base_margin"]   # optional model-error reserve (Section VII-H)
            if method == "fixed":
                dep_req[i] = base_req + C["fixed_margin"]
                continue
            if c <= e["arrival"] or c not in true_soc_ev[i]:
                dep_req[i] = base_req
                continue
            t_soc = obs(true_soc_ev[i], c, e["soc_arrival"])
            reported_now = t_soc + atk["ev_bias"][i, c] + rng.normal(0, NOISE_STD)
            gt_attacked = bool(atk["ev_attacked_gt"][i, c])
            if method == "reactive" or (method == "rebs" and C["detector"] == "hybrid"):
                if model_resid:
                    capf = CAPF_EV[i] if C["MISMATCH"] else 1.0
                    resid = reported_now - _pred_level(e["soc_arrival"], e["arrival"], c, committed["Pch_ev"],
                                                       committed["Pdis_ev"], i, e["cap_kwh"] * capf,
                                                       e["soc_min"], e["soc_max"], eta_res)
                else:
                    resid = reported_now - t_soc
                alarm, stat = cusum[i].update(i, resid)
                cus_stat[("ev", i)] = min(1.0, stat)
                if method == "reactive":
                    detect_records.append(("ev", i, c, float(alarm), gt_attacked))
                    if C["reactive_mode"] == "graded":
                        dep_req[i] = base_req + C["reactive_margin"] * min(1.0, stat)
                    else:
                        if alarm:
                            latched.add(i)
                        on = alarm or (C["reactive_latch"] and i in latched)
                        dep_req[i] = base_req + (C["reactive_margin"] if on else 0.0)
                    continue
            if method == "rebs" and torch_model is not None and c - WINDOW >= e["arrival"] - WINDOW:
                reported_hist = [obs(true_soc_ev[i], t, None) if t in true_soc_ev[i] else None for t in range(0, c)]
                for t in range(0, c):
                    if reported_hist[t] is not None:
                        reported_hist[t] = reported_hist[t] + atk["ev_bias"][i, t] + (_nrng.normal(0, NOISE_STD) if C["NOISY_ONLINE"] else 0.0)
                pch_hist = [committed["Pch_ev"].get((i, t), 0.0) for t in range(c)]
                pdis_hist = [committed["Pdis_ev"].get((i, t), 0.0) for t in range(c)]
                if model_resid:
                    capf = CAPF_EV[i] if C["MISMATCH"] else 1.0
                    resid_hist = resid_hist_model(reported_hist, pch_hist, pdis_hist, e["cap_kwh"] * capf,
                                                  e["soc_min"], e["soc_max"], c)
                else:
                    resid_hist = [0.0] * c
                    for t in range(1, c):
                        if reported_hist[t] is not None and reported_hist[t - 1] is not None:
                            exp_d = true_soc_ev[i].get(t, 0.0) - true_soc_ev[i].get(t - 1, true_soc_ev[i].get(t, 0.0))
                            resid_hist[t] = (reported_hist[t] - reported_hist[t - 1]) - exp_d
                feat = _feature_window(reported_hist, resid_hist, pch_hist, pdis_hist, c, e["p_max_kw"])
                risk = float(risk_scores(torch_model, feat[None, :, :])[0])
                if C["detector"] == "hybrid":
                    risk = max(risk, cus_stat.get(("ev", i), 0.0))
                risk_ev[i] = risk
                detect_records.append(("ev", i, c, risk, gt_attacked))
                risk_log.append(("ev", i, c, risk, gt_attacked))
                mr = _map_score(risk, C)
                use = ab["risk_margin"] and ab["ev_margin"]
                dep_req[i] = base_req + (C["gamma"] * mr * C["buffer"] if use else 0.0)
            else:
                dep_req[i] = base_req

        for bunit in bess:
            b = bunit["id"]
            if method == "fixed":
                bess_derate[b] = C["fixed_derate"]
                continue
            if c not in true_soc_bess[b]:
                bess_derate[b] = 0.0
                continue
            t_soc = obs(true_soc_bess[b], c, bunit["soc_init"])
            reported_now = t_soc + atk["bess_bias"][b, c] + rng.normal(0, NOISE_STD)
            gt_attacked = bool(atk["bess_attacked_gt"][b, c])
            key = ("b", b)
            if method == "reactive" or (method == "rebs" and C["detector"] == "hybrid"):
                if model_resid:
                    capf = CAPF_B[b] if C["MISMATCH"] else 1.0
                    resid = reported_now - _pred_level(bunit["soc_init"], 0, c, committed["Pch_b"], committed["Pdis_b"], b,
                                                       bunit["cap_kwh"] * capf, bunit["soc_min"], bunit["soc_max"], eta_res)
                else:
                    resid = reported_now - t_soc
                alarm, stat = cusum[key].update(key, resid)
                cus_stat[("b", b)] = min(1.0, stat)
                if method == "reactive":
                    detect_records.append(("bess", b, c, float(alarm), gt_attacked))
                    if C["reactive_mode"] == "graded":
                        bess_derate[b] = C["reactive_derate"] * min(1.0, stat)
                    else:
                        if alarm:
                            latched.add(key)
                        on = alarm or (C["reactive_latch"] and key in latched)
                        bess_derate[b] = C["reactive_derate"] if on else 0.0
                    continue
            if method == "rebs" and torch_model is not None:
                reported_hist = [obs(true_soc_bess[b], t, None) if t in true_soc_bess[b] else None for t in range(0, c)]
                for t in range(0, c):
                    if reported_hist[t] is not None:
                        reported_hist[t] = reported_hist[t] + atk["bess_bias"][b, t] + (_nrng.normal(0, NOISE_STD) if C["NOISY_ONLINE"] else 0.0)
                pch_hist = [committed["Pch_b"].get((b, t), 0.0) for t in range(c)]
                pdis_hist = [committed["Pdis_b"].get((b, t), 0.0) for t in range(c)]
                if model_resid:
                    capf = CAPF_B[b] if C["MISMATCH"] else 1.0
                    resid_hist = resid_hist_model(reported_hist, pch_hist, pdis_hist, bunit["cap_kwh"] * capf,
                                                  bunit["soc_min"], bunit["soc_max"], c)
                else:
                    resid_hist = [0.0] * c
                    for t in range(1, c):
                        if reported_hist[t] is not None and reported_hist[t - 1] is not None:
                            exp_d = true_soc_bess[b].get(t, 0.0) - true_soc_bess[b].get(t - 1, true_soc_bess[b].get(t, 0.0))
                            resid_hist[t] = (reported_hist[t] - reported_hist[t - 1]) - exp_d
                feat = _feature_window(reported_hist, resid_hist, pch_hist, pdis_hist, c, bunit["p_max_kw"])
                risk = float(risk_scores(torch_model, feat[None, :, :])[0])
                if C["detector"] == "hybrid":
                    risk = max(risk, cus_stat.get(("b", b), 0.0))
                risk_bess[b] = risk
                detect_records.append(("bess", b, c, risk, gt_attacked))
                risk_log.append(("bess", b, c, risk, gt_attacked))
                mr = _map_score(risk, C)
                use = ab["risk_margin"] and ab["bess_derate"]
                bess_derate[b] = min(C["kappa"], C["gamma"] * mr * C["kappa"]) if use else 0.0
            else:
                bess_derate[b] = 0.0

        init_soc_ev, init_soc_bess = {}, {}
        for e in evs:
            i = e["id"]
            lo = max(c, e["arrival"])
            if lo >= N_STEPS or lo >= eff_departure[i]:
                continue
            if lo == e["arrival"]:
                base_val = e["soc_arrival"]
            else:
                base_val = obs(true_soc_ev[i], lo, e["soc_arrival"])
            reported_val = float(np.clip(base_val + atk["ev_bias"][i, lo], e["soc_min"], e["soc_max"]))
            if method == "rebs" and ab["reconstruction"] and lo in phys_soc_ev[i]:
                alpha = 1.0 - risk_ev.get(i, 0.0)
                phys_val = float(np.clip(phys_soc_ev[i][lo], e["soc_min"], e["soc_max"]))
                init_soc_ev[i] = alpha * reported_val + (1 - alpha) * phys_val
            else:
                init_soc_ev[i] = reported_val
        for bunit in bess:
            b = bunit["id"]
            base_val = obs(true_soc_bess[b], c, bunit["soc_init"])
            reported_val = float(np.clip(base_val + atk["bess_bias"][b, c], bunit["soc_min"], bunit["soc_max"]))
            if method == "rebs" and ab["reconstruction"] and c in phys_soc_bess[b]:
                alpha = 1.0 - risk_bess.get(b, 0.0)
                phys_val = float(np.clip(phys_soc_bess[b][c], bunit["soc_min"], bunit["soc_max"]))
                init_soc_bess[b] = alpha * reported_val + (1 - alpha) * phys_val
            else:
                init_soc_bess[b] = reported_val

        evs_window = [dict(e, departure=eff_departure[e["id"]]) for e in evs if e["id"] in init_soc_ev]
        if not evs_window and not init_soc_bess:
            continue
        term = {b["id"]: b["soc_init"] for b in bess} if C["terminal"] else None
        seg = C["seg_cost"]
        out = scheduler21.solve_window(evs_window, bess, price, v2g, base, c, N_STEPS,
                                       init_soc_ev, init_soc_bess, dep_req,
                                       C["feeder_max"], C["station_max"], DT_HOURS,
                                       bess_derate=bess_derate, terminal_soc=term,
                                       deg_model=C["deg_model"], seg_cost=seg, ev_wear=C["cev"],
                                       extra=C["extra"], elastic_on_fail=C["elastic"])
        solve_log.append(dict(c=c, status=out["status"], status_first=out["status_first"],
                              fallback=out["fallback"], solve_time=out["solve_time"],
                              planned_short=sum(out["planned_short"].values())))

        for e in evs_window:
            i = e["id"]
            lo, hi = out["windows"][i]
            t_end_commit = min(nb, hi, TRUE_DEP[i]) if C["DISCONNECT"] else min(nb, hi)
            cur = true_soc_ev[i].get(c if c > e["arrival"] else e["arrival"], e["soc_arrival"])
            cur_phys = phys_soc_ev[i].get(c if c > e["arrival"] else e["arrival"], e["soc_arrival"])
            for t in range(lo, t_end_commit):
                ch_ = out["Pch_ev"].get((i, t), 0.0)
                dis = out["Pdis_ev"].get((i, t), 0.0)
                committed["Pch_ev"][(i, t)] = ch_
                committed["Pdis_ev"][(i, t)] = dis
                cur, a_ch, a_dis = plant_step("ev", i, cur, ch_, dis, e["cap_kwh"], e["soc_min"], e["soc_max"], e["p_max_kw"])
                applied["Pch_ev"][(i, t)] = a_ch
                applied["Pdis_ev"][(i, t)] = a_dis
                true_soc_ev[i][t + 1] = cur
                cur_phys = cur_phys + (ETA_CH * ch_ - dis / ETA_DIS) * DT_HOURS / e["cap_kwh"] + rng.normal(0, PROCESS_NOISE_STD)
                cur_phys = float(np.clip(cur_phys, e["soc_min"], e["soc_max"]))
                phys_soc_ev[i][t + 1] = cur_phys
        for bunit in bess:
            b = bunit["id"]
            cur = true_soc_bess[b].get(c, bunit["soc_init"])
            cur_phys = phys_soc_bess[b].get(c, bunit["soc_init"])
            for t in range(c, nb):
                ch_ = out["Pch_b"].get((b, t), 0.0)
                dis = out["Pdis_b"].get((b, t), 0.0)
                committed["Pch_b"][(b, t)] = ch_
                committed["Pdis_b"][(b, t)] = dis
                cur, a_ch, a_dis = plant_step("b", b, cur, ch_, dis, bunit["cap_kwh"], bunit["soc_min"], bunit["soc_max"], bunit["p_max_kw"])
                applied["Pch_b"][(b, t)] = a_ch
                applied["Pdis_b"][(b, t)] = a_dis
                true_soc_bess[b][t + 1] = cur
                cur_phys = cur_phys + (ETA_CH * ch_ - dis / ETA_DIS) * DT_HOURS / bunit["cap_kwh"] + rng.normal(0, PROCESS_NOISE_STD)
                cur_phys = float(np.clip(cur_phys, bunit["soc_min"], bunit["soc_max"]))
                phys_soc_bess[b][t + 1] = cur_phys

    return dict(evs=evs, bess=bess, price=price, v2g=v2g, base=base,
                true_soc_ev=true_soc_ev, true_soc_bess=true_soc_bess,
                committed=applied if C["PLANT"] else committed, commanded=committed,
                solve_times=[s["solve_time"] for s in solve_log], solve_log=solve_log,
                detect_records=detect_records, risk_log=risk_log, attack=atk, NOM=NOM, TRUE_DEP=TRUE_DEP,
                BOOKED=BOOKED, LEGIT=LEGIT, EARLY=EARLY)
