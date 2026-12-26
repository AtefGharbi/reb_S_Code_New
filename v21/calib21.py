"""Closed-loop calibration on VALIDATION seeds 21-40 only (frozen before the test-seed runs of group P).
(1) Benign-score threshold for the deadband map: 95th percentile of benign closed-loop REB-S scores (target
    false-alarm rate 5%) under the realistic plant (PLANT + noisy features), no attack, both scheduling modes pooled.
(2) Isotonic calibration of the score to an empirical attack probability, fitted on attacked validation runs
    (moderate joint attack), for the exact model and for the realistic plant, Transformer, LSTM and the
    noise-augmented Transformer.
(3) CUSUM h re-selected so that the benign alarm rate under the realistic plant is <= 5% (k unchanged).
Writes results/calib21.json."""
import json, numpy as np
from multiprocessing import Pool
from sklearn.isotonic import IsotonicRegression
import runner as R
VAL = list(range(21, 41))
MODES = {"two-stage": {}, "rolling": dict(CHECKPOINTS=R.ROLL)}
REAL = dict(PLANT=True, NOISY_ONLINE=True)


def rec(args):
    det, mode, attack, real, seed = args
    cfg = dict(MODES[mode]); cfg.update(REAL if real else {})
    A = dict(R.A_MOD) if attack else dict(R.A_MOD, delta_max=0)
    res = R._W["sim"].run_day("rebs", 10, 2, A, seed, torch_model=R._W["models"][det], cfg=cfg)
    return det, mode, attack, real, [(r[3], r[4]) for r in res["risk_log"]]


def cus(args):
    h, mode, seed = args
    cfg = dict(MODES[mode], REACTIVE_BD=True, cusum_kh=(0.001, h), **REAL)
    res = R._W["sim"].run_day("reactive", 10, 2, dict(R.A_MOD, delta_max=0), seed, torch_model=None, cfg=cfg)
    return h, [r[3] for r in res["detect_records"]]


if __name__ == "__main__":
    jobs = [(d, m, a, rl, s) for d in ["transformer", "lstm", "aug"] for m in MODES for a in [0, 1] for rl in [0, 1] for s in VAL]
    hs = [0.016, 0.024, 0.032, 0.048, 0.064, 0.096]
    with Pool(2, initializer=R.init) as p:
        out = p.map(rec, jobs, chunksize=4)
        cout = p.map(cus, [(h, m, s) for h in hs for m in MODES for s in VAL], chunksize=4)
    C = {}
    for d in ["transformer", "lstm", "aug"]:
        for rl in [0, 1]:
            tag = f"{d}|{'real' if rl else 'exact'}"
            ben = [x for (dd, m, a, r_, L) in out if dd == d and r_ == rl and a == 0 for (x, g) in L]
            att = [(x, g) for (dd, m, a, r_, L) in out if dd == d and r_ == rl and a == 1 for (x, g) in L]
            thr95 = float(np.quantile(ben, 0.95))
            xs = np.array([x for x, g in att] + ben); ys = np.array([float(g) for x, g in att] + [0.0] * len(ben))
            iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(xs, ys)
            grid = np.linspace(0, 1, 101)
            C[tag] = dict(benign_q95=thr95, benign_mean=float(np.mean(ben)), n_benign=len(ben), n_att_records=len(att),
                          iso_x=grid.tolist(), iso_y=iso.predict(grid).tolist())
            print(tag, round(thr95, 3), len(ben), len(att))
    rates = {h: float(np.mean([a for hh, L in cout if hh == h for a in L])) for h in hs}
    hsel = min([h for h in hs if rates[h] <= 0.05] or [max(hs)])
    C["cusum_real"] = dict(rates=rates, h=hsel)
    print("cusum", rates, hsel)
    json.dump(C, open("results/calib21.json", "w"), indent=1)
