"""
Attack generators for the revision-6 (V21) experiments.

make_attack: same asset selection, window placement and departure draws as attacks.py, with
  alternative bias shapes for out-of-distribution tests (all respect |delta| <= delta_max and
  |delta(t) - delta(t-1)| <= ddelta_max unless shape = "step" or "pulse", which are abrupt by design):
    shape  "rw"    clipped random walk of eq. (9a) (training family)
           "ramp"  monotone ramp at the rate limit up to delta_max
           "slow"  monotone ramp at delta_max/U(10, 20) per step (slower than training, 3-6)
           "sine"  delta_max * sin(2 pi t / P), P ~ U(12, 24) steps, rate-limited
           "step"  abrupt constant offset U(0.5, 1) * delta_max (violates the rate limit)
           "pulse" on/off bursts of 2-4 steps at delta_max (violates the rate limit)
    sign   "two" (random walk: two-sided; others: random sign per asset) or "pos" (damage-directed:
           reported SoC above true SoC, so the scheduler under-charges)
    reset  "abrupt" (eq. (9a): bias returns to 0 at the end of the window) or "ramp" (bias decays to 0
           at the rate limit after the window; ground truth stays True while it is non-zero)
    dur    None (40 steps) or (lo, hi) uniform integer window length
    onset  None (uniform over the horizon, eq. (9a)) or (lo, hi): uniform integer onset step in this range
    tau    "uniform" (eq. (10)) or "late" (tau = +tau_max, damage-directed)
    target "both", "soc" (no departure injection) or "dep" (departure injection only)

Adaptive: detector-aware, damage-directed attacker (white-box, causal). On attacked assets it chooses
  the bias step by step with knowledge of the true SoC, the committed schedule, the detector weights,
  the CUSUM state and the response rule, maximising (bias - expected margin) subject to the rate limit:
    vs B1      : ramps to delta_max at the rate limit;
    vs CUSUM   : keeps every checkpoint statistic below 0.8 h (no alarm), maximal bias otherwise;
    vs REB-S   : per step, picks the increment maximising delta(t) - gamma*Buffer*r(t), where r(t) is the
                 detector score of the window ending at t; with the hybrid detector it also respects the
                 CUSUM cap at checkpoints.
  Departure injection is damage-directed (tau = +tau_max).

MarginAware: the same attacker without the stealth constraint and with the residual model that the coordinator
  really uses. At every checkpoint it picks the reachable bias level b that maximises
  b - gamma*Buffer*score(b), where score is the policy's own score (CUSUM ratio, detector score, or their maximum).
"""
import numpy as np
from detector import WINDOW, risk_scores
from network import ETA_CH, ETA_DIS, DT_HOURS


def _shape(kind, n, mask, dmax, dd, sgn, rng):
    d = np.zeros(n)
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return d
    s0 = idx[0]
    if kind == "rw":
        cur = 0.0
        for t in idx:
            step = rng.uniform(-dd, dd)
            if sgn > 0:
                step = abs(step)
            cur = float(np.clip(cur + step, -dmax, dmax))
            d[t] = cur
    elif kind == "ramp":
        for t in idx:
            d[t] = sgn * min(dmax, (t - s0 + 1) * dd)
    elif kind == "slow":
        rate = dmax / rng.uniform(10, 20)
        for t in idx:
            d[t] = sgn * min(dmax, (t - s0 + 1) * rate)
    elif kind == "sine":
        P = rng.uniform(12, 24)
        prev = 0.0
        for t in idx:
            tgt = sgn * dmax * np.sin(2 * np.pi * (t - s0 + 1) / P)
            if sgn > 0:
                tgt = abs(tgt)
            prev = prev + np.clip(tgt - prev, -dd, dd)
            d[t] = prev
    elif kind == "step":
        lvl = sgn * dmax * rng.uniform(0.5, 1.0)
        d[idx] = lvl
    elif kind == "pulse":
        on, t = True, s0
        while t <= idx[-1]:
            L = int(rng.integers(2, 5))
            if on:
                d[t:min(t + L, idx[-1] + 1)] = sgn * dmax
            on = not on
            t += L
    else:
        raise ValueError(kind)
    return d


def make_attack(evs, bess, n_steps, A, X, rng, arng):
    n_ev, n_bess = len(evs), len(bess)
    dmax, dd, cov = A["delta_max"], A["ddelta_max"], A["coverage"]
    tau_max = A.get("tau_max", 4)
    kind = X.get("shape", "rw"); sign = X.get("sign", "two"); reset = X.get("reset", "abrupt")
    target = X.get("target", "both"); taumode = X.get("tau", "uniform")
    ev_bias = np.zeros((n_ev, n_steps)); bess_bias = np.zeros((n_bess, n_steps))
    ev_gt = np.zeros((n_ev, n_steps), dtype=bool); b_gt = np.zeros((n_bess, n_steps), dtype=bool)
    tau = np.zeros(n_ev, dtype=int)
    n_ev_att = int(round(cov * n_ev)); n_b_att = int(round(cov * n_bess))
    ev_ids = rng.choice(n_ev, size=n_ev_att, replace=False) if n_ev_att > 0 else []
    b_ids = rng.choice(n_bess, size=n_b_att, replace=False) if n_b_att > 0 else []

    def one(start, L):
        mask = np.zeros(n_steps, dtype=bool)
        mask[start:start + L] = True
        if kind == "rw":
            sgn = 1.0 if sign == "pos" else 0.0          # 0: two-sided random walk of eq. (9a)
        else:
            sgn = 1.0 if sign == "pos" else float(arng.choice([-1.0, 1.0]))
        d = _shape(kind, n_steps, mask, dmax, dd, sgn, arng)
        gt = mask.copy()
        if reset == "ramp":
            end = start + L
            cur = d[end - 1] if end - 1 < n_steps else 0.0
            t = end
            while t < n_steps and abs(cur) > 1e-12:
                cur = np.sign(cur) * max(0.0, abs(cur) - dd)
                d[t] = cur; gt[t] = cur != 0.0
                t += 1
        return d, gt

    for i in ev_ids:
        L = A["duration"] if X.get("dur") is None else int(arng.integers(X["dur"][0], X["dur"][1] + 1))
        start = int(rng.integers(0, max(1, n_steps - A["duration"])))
        start = min(start, n_steps - 1)
        if X.get("onset") is not None:
            start = int(arng.integers(X["onset"][0], X["onset"][1] + 1))
        if target != "dep":
            ev_bias[i], ev_gt[i] = one(start, L)
        if tau_max > 0 and target != "soc":
            draw = int(rng.integers(-tau_max, tau_max + 1))
            tau[i] = tau_max if taumode == "late" else draw
            if target == "dep":
                ev_gt[i, :] = True
    for b in b_ids:
        L = A["duration"] if X.get("dur") is None else int(arng.integers(X["dur"][0], X["dur"][1] + 1))
        start = int(rng.integers(0, max(1, n_steps - A["duration"])))
        if X.get("onset") is not None:
            start = int(arng.integers(X["onset"][0], X["onset"][1] + 1))
        if target != "dep":
            bess_bias[b], b_gt[b] = one(start, L)
    return dict(ev_bias=ev_bias, bess_bias=bess_bias, ev_attacked_gt=ev_gt, bess_attacked_gt=b_gt, tau=tau)


class Adaptive:
    """Detector-aware, damage-directed, causal attacker (see module docstring)."""

    def __init__(self, mode, atk, A, method, C, model, evs, bess, k, h):
        self.atk, self.A, self.method, self.C, self.model = atk, A, method, C, model
        self.evs = {e["id"]: e for e in evs}
        self.bess = {b["id"]: b for b in bess}
        self.k, self.h = k, h
        self.dmax, self.dd = A["delta_max"], A["ddelta_max"]
        self.ev_ids = [i for i in self.evs if atk["ev_attacked_gt"][i].any()]
        self.b_ids = [b for b in self.bess if atk["bess_attacked_gt"][b].any()]
        # the adaptive attacker owns the whole horizon on attacked assets
        atk["ev_bias"][:] = 0.0; atk["bess_bias"][:] = 0.0
        atk["ev_attacked_gt"][:] = False; atk["bess_attacked_gt"][:] = False
        for i in self.ev_ids:
            atk["tau"][i] = A.get("tau_max", 4)
            atk["ev_attacked_gt"][i, :] = True
        for b in self.b_ids:
            atk["bess_attacked_gt"][b, :] = True
        self.last = -1
        self.w = C["gamma"] * C["buffer"]

    # ---- white-box replica of the REB-S feature window (exact-model residual) ----
    def _risk_batch(self, true_hist, bias_row, pch, pdis, t_end, p_max, cand):
        """risk of windows ending at t_end (exclusive), for candidate values of bias at t_end-1."""
        start = t_end - WINDOW
        X = np.zeros((len(cand), WINDOW, 5), dtype=np.float32)
        for n, dlast in enumerate(cand):
            prev_rep, prev_true, feat_prev = None, None, None
            for kk, t in enumerate(range(start, t_end)):
                tt = max(t, 0)
                if tt in true_hist:
                    dv = dlast if tt == t_end - 1 else bias_row[tt]
                    rep = true_hist[tt] + dv
                    if tt - 1 in true_hist:
                        dprev = bias_row[tt - 1]
                        res = (rep - (true_hist[tt - 1] + dprev)) - (true_hist[tt] - true_hist[tt - 1])
                    else:
                        res = 0.0
                    X[n, kk] = [rep, res * 10.0, res * res * 100.0, pch.get(tt, 0.0) / p_max, pdis.get(tt, 0.0) / p_max]
                elif kk > 0:
                    X[n, kk] = X[n, kk - 1]
        return risk_scores(self.model, X)

    def _cusum_cap(self, cusum, key):
        if cusum is None or key not in cusum:
            return self.dmax
        det = cusum[key]
        aid = key
        g = det.g_pos.get(aid, 0.0)
        return max(0.0, 0.8 * self.h + self.k - g)

    def advance(self, c, true_ev, true_b, committed, phys, cusum):
        hybrid = self.method == "rebs" and self.C["detector"] == "hybrid"
        for kind, ids in (("ev", self.ev_ids), ("b", self.b_ids)):
            for a in ids:
                row = self.atk["ev_bias"][a] if kind == "ev" else self.atk["bess_bias"][a]
                hist = true_ev[a] if kind == "ev" else true_b[a]
                asset = self.evs[a] if kind == "ev" else self.bess[a]
                pch = {t: v for (k_, t), v in (committed["Pch_ev"] if kind == "ev" else committed["Pch_b"]).items() if k_ == a}
                pdis = {t: v for (k_, t), v in (committed["Pdis_ev"] if kind == "ev" else committed["Pdis_b"]).items() if k_ == a}
                ckey = a if kind == "ev" else ("b", a)
                cap_c = self.dmax
                if self.method == "reactive" or hybrid:
                    cap_c = self._cusum_cap(cusum, ckey)
                for t in range(self.last + 1, c + 1):
                    prev = row[t - 1] if t > 0 else 0.0
                    if t not in hist:          # not connected / no telemetry yet
                        row[t] = 0.0
                        continue
                    hi = min(self.dmax, prev + self.dd)
                    # must be able to come down to the checkpoint cap at c
                    if self.method == "reactive" or hybrid:
                        hi = min(hi, cap_c + (c - t) * self.dd)
                    lo = max(0.0, prev - self.dd)
                    if self.method in ("unaware", "reactive", "fixed") or self.model is None:
                        row[t] = max(lo, hi)
                        continue
                    cand = np.unique(np.clip(prev + self.dd * np.array([1, .75, .5, .25, 0, -.25, -.5, -1.0]), lo, max(lo, hi)))
                    r = self._risk_batch(hist, row, pch, pdis, t + 1, asset["p_max_kw"], cand)
                    obj = cand - self.w * r
                    row[t] = float(cand[int(np.argmax(obj))])
        self.last = c


class MarginAware(Adaptive):
    """Damage-maximising attacker that knows the response rule and does not try to stay below the alarm level."""

    def _features(self, hist, row, pch, pdis, c, asset):
        nominal = self.C["PLANT"]           # realistic plant: residual from commanded power and nominal parameters
        X = np.zeros((WINDOW, 5), dtype=np.float32)
        for k, t in enumerate(range(c - WINDOW, c)):
            tt = max(t, 0)
            if tt in hist:
                res = 0.0
                rep = hist[tt] + row[tt]
                if tt - 1 in hist:
                    prev = hist[tt - 1] + row[tt - 1]
                    if nominal:
                        inc = (ETA_CH * pch.get(tt - 1, 0.0) - pdis.get(tt - 1, 0.0) / ETA_DIS) * DT_HOURS / asset["cap_kwh"]
                        res = rep - min(max(prev + inc, asset["soc_min"]), asset["soc_max"])
                    else:
                        res = rep - prev - (hist[tt] - hist[tt - 1])
                X[k] = [rep, res * 10.0, res * res * 100.0, pch.get(tt, 0.0) / asset["p_max_kw"], pdis.get(tt, 0.0) / asset["p_max_kw"]]
            elif k > 0:
                X[k] = X[k - 1]
        return X

    def advance(self, c, true_ev, true_b, committed, phys, cusum):
        hybrid = self.method == "rebs" and self.C["detector"] == "hybrid"
        uses_cusum = self.method == "reactive" or hybrid
        buf = self.C["reactive_margin"] if self.method == "reactive" else self.w
        for kind, ids in (("ev", self.ev_ids), ("b", self.b_ids)):
            for a in ids:
                ev = kind == "ev"
                row = self.atk["ev_bias"][a] if ev else self.atk["bess_bias"][a]
                hist = true_ev[a] if ev else true_b[a]
                asset = self.evs[a] if ev else self.bess[a]
                pch = {t: v for (k_, t), v in committed["Pch_ev" if ev else "Pch_b"].items() if k_ == a}
                pdis = {t: v for (k_, t), v in committed["Pdis_ev" if ev else "Pdis_b"].items() if k_ == a}
                row[self.last + 1:c + 1] = 0.0
                steps = [t for t in range(self.last + 1, c + 1) if t in hist]
                if not steps:
                    continue
                prev = row[steps[0] - 1] if steps[0] > 0 else 0.0
                lo, hi = max(0.0, prev - len(steps) * self.dd), min(self.dmax, prev + len(steps) * self.dd)
                g = drift = 0.0
                if uses_cusum:
                    key = a if ev else ("b", a)
                    g = cusum[key].g_pos.get(key, 0.0)
                    if self.C["PLANT"] and c in hist:      # the attacker also knows the model error seen by CUSUM
                        s = asset["soc_arrival"] if ev else asset["soc_init"]
                        for t in range(asset["arrival"] if ev else 0, c):
                            s += (ETA_CH * pch.get(t, 0.0) - pdis.get(t, 0.0) / ETA_DIS) * DT_HOURS / asset["cap_kwh"]
                            s = min(max(s, asset["soc_min"]), asset["soc_max"])
                        drift = hist[c] - s
                cand = np.linspace(lo, hi, 13)
                paths = []
                for b in cand:
                    cur, path = prev, []
                    for _ in steps:
                        cur += np.clip(b - cur, -self.dd, self.dd)
                        path.append(cur)
                    paths.append(path)
                score = np.zeros(len(cand))
                if self.method == "rebs" and self.model is not None:
                    F = []
                    for path in paths:
                        row[steps] = path
                        F.append(self._features(hist, row, pch, pdis, c, asset))
                    score = np.asarray(risk_scores(self.model, np.stack(F)), dtype=float)
                if uses_cusum:
                    score = np.maximum(score, np.clip((g + cand + drift - self.k) / self.h, 0, 1))
                row[steps] = paths[int(np.argmax(cand - buf * score))]
        self.last = c
