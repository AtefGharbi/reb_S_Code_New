"""Shared task runner for V21 experiments: one (experiment, condition, method, seed, cfg) -> metrics row
plus per-EV departure outcomes. Methods: Nominal, B1, B2, B2+BD, REB-S, Fixed+BD."""
import os, json
import numpy as np
METHODS = {"Nominal": ("nominal", {}), "B1": ("unaware", {}), "B2": ("reactive", {}),
           "B2+BD": ("reactive", dict(REACTIVE_BD=True)), "REB-S": ("rebs", {}), "Fixed+BD": ("fixed", {})}
A_MOD = dict(delta_max=0.06, ddelta_max=0.015, coverage=0.4, duration=40, tau_max=4)
ROLL = list(range(0, 96, 4))
_W = {}


def init():
    import torch
    torch.set_num_threads(1)
    import sim21
    from detector import TransformerDetector, LSTMDetector
    from metrics import compute_metrics
    tr = TransformerDetector(); tr.load_state_dict(torch.load("trained_detector.pt")); tr.eval()
    ls = LSTMDetector(); ls.load_state_dict(torch.load("trained_lstm.pt")); ls.eval()
    models = dict(transformer=tr, lstm=ls)
    for f in os.listdir("."):
        if f.startswith("trained_") and f.endswith(".pt") and f not in ("trained_detector.pt", "trained_lstm.pt"):
            m = TransformerDetector(); m.load_state_dict(torch.load(f)); m.eval(); models[f[8:-3]] = m
    _W.update(sim=sim21, cm=compute_metrics, models=models)


def per_ev(res):
    rows = []
    for e in res["evs"]:
        i = e["id"]; s = None
        for t in range(e["departure"], -1, -1):
            if t in res["true_soc_ev"][i]:
                s = res["true_soc_ev"][i][t]; break
        s = e["soc_arrival"] if s is None else s
        rows.append(dict(ev=i, margin=s - e["soc_dep_min_true"], cap_kwh=e["cap_kwh"],
                         attacked=bool(res["attack"]["ev_attacked_gt"][i].any() or res["attack"]["tau"][i] != 0),
                         tau=int(res["attack"]["tau"][i])))
    return rows


def task(args):
    exp, cond, label, seed, cfg = args
    cfg = dict(cfg)
    n_ev = cfg.pop("n_ev", 10); n_b = cfg.pop("n_bess", 2)
    do_ac = cfg.pop("_ac", False)
    A = dict(A_MOD, **cfg.pop("A", {}))
    det = cfg.pop("det", "transformer")
    meth, extra = METHODS[label]
    sc = dict(cfg, **extra)
    if label == "Nominal":
        A = dict(A, delta_max=0)
    res = _W["sim"].run_day(meth, n_ev, n_b, A, seed, torch_model=_W["models"][det], cfg=sc)
    m = _W["cm"](res, label)
    keys = ["total_cost", "completion_rate_pct", "constraint_violations", "bess_efc", "degr_cost", "v2g_revenue",
            "ev_discharge_kwh", "peak_reduction_pct", "peak_kw"]
    thr = sc.get("thr", 0.635) if meth == "rebs" else 0.5
    rec = res["detect_records"]
    tp = sum(1 for r in rec if r[3] >= thr and r[4]); fn = sum(1 for r in rec if r[3] < thr and r[4])
    fp = sum(1 for r in rec if r[3] >= thr and not r[4]); tn = sum(1 for r in rec if r[3] < thr and not r[4])
    pe = per_ev(res)
    unmet = sum(max(0.0, -r["margin"]) * r["cap_kwh"] for r in pe)
    sl = res["solve_log"]
    bfin = {b["id"]: res["true_soc_bess"][b["id"]].get(96, np.nan) for b in res["bess"]}
    ev_wear = sc.get("cev", 0.0) * m["ev_discharge_kwh"]
    row = dict(experiment=exp, condition=cond, method=label, detector=det if meth == "rebs" else
               ("cusum" if meth == "reactive" else "none"), seed=seed, **{k: float(m[k]) for k in keys},
               tp=tp, fp=fp, fn=fn, tn=tn, unmet_kwh=unmet, max_short_soc=max(0.0, -min(r["margin"] for r in pe)),
               n_solves=len(sl), n_nonopt_first=sum(s["status_first"] != "Optimal" for s in sl),
               n_fallback=sum(s["fallback"] for s in sl), n_nonopt_final=sum(s["status"] != "Optimal" for s in sl),
               mean_solve=float(np.mean([s["solve_time"] for s in sl])) if sl else 0.0,
               max_solve=float(np.max([s["solve_time"] for s in sl])) if sl else 0.0,
               bess_final_soc_mean=float(np.mean(list(bfin.values()))),
               bess_final_kwh=float(sum(res["true_soc_bess"][b["id"]].get(96, b["soc_init"]) * b["cap_kwh"] for b in res["bess"])),
               bess_init_kwh=float(sum(b["soc_init"] * b["cap_kwh"] for b in res["bess"])),
               ev_wear_cost=ev_wear, cost_incl_ev_wear=float(m["total_cost"]) + ev_wear)
    for k, r in enumerate(pe):
        r.update(experiment=exp, condition=cond, method=label, seed=seed)
    row.update(rainflow_costs(res))
    if do_ac:
        import netw
        row.update(netw.check_ac(res))
    row["n_ev"] = n_ev
    return row, pe


# ---- depth-of-discharge-aware ex-post degradation (rainflow + Woehler power law) ----
RF_PRICE = 431.0      # SAR per kWh of pack capacity (USD 115/kWh [38])
RF_N100 = 4500        # cycles to end of life at 100% depth (mid of 3,000-6,000)
RF_KP = (1.1, 1.5, 2.0)


def _rf_cost(series, cap, kp):
    import rainflow
    if len(series) < 3:
        return 0.0
    tot = 0.0
    for rng_, cnt in rainflow.count_cycles(series):
        tot += cnt * (rng_ ** kp) / RF_N100
    return tot * RF_PRICE * cap


def rainflow_costs(res):
    out = {}
    for kp in RF_KP:
        cb = 0.0
        for b in res["bess"]:
            h = res["true_soc_bess"][b["id"]]
            cb += _rf_cost([h[t] for t in sorted(h)], b["cap_kwh"], kp)
        ce = 0.0
        for e in res["evs"]:
            h = res["true_soc_ev"][e["id"]]
            ts = [t for t in sorted(h) if t <= e["departure"]]
            ce += _rf_cost([h[t] for t in ts], e["cap_kwh"], kp)
        out[f"rf_bess_kp{kp}"] = cb
        out[f"rf_ev_kp{kp}"] = ce
    return out
