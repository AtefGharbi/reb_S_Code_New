"""Check that sim21 with default options reproduces archived V20 per-seed results exactly."""
import os, pandas as pd, numpy as np
V20_RESULTS = os.environ.get("V20_RESULTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "v20_results"))
from multiprocessing import Pool
import runner as R
ROLL = R.ROLL
CASES = [  # (archive file, filter, method label, cfg)
 ("table2_raw.csv", dict(method="unaware"), "B1", {}),
 ("table2_raw.csv", dict(method="reactive"), "B2", {}),
 ("table2_raw.csv", dict(method="rebs"), "REB-S", {}),
 ("v20_all_raw.csv", dict(condition="rolling, eps 0", method="B1"), "B1", dict(CHECKPOINTS=ROLL)),
 ("v20_all_raw.csv", dict(condition="rolling, eps 0", method="B2+BD"), "B2+BD", dict(CHECKPOINTS=ROLL)),
 ("v20_all_raw.csv", dict(condition="rolling, eps 0", method="REB-S"), "REB-S", dict(CHECKPOINTS=ROLL)),
 ("v20_all_raw.csv", dict(condition="rolling, late eps 2", method="REB-S"), "REB-S", dict(CHECKPOINTS=ROLL, EPS_MAX=2, EPS_DIR="late")),
 ("v20_all_raw.csv", dict(condition="rolling, cdeg 0.1", method="B2+BD"), "B2+BD", dict(CHECKPOINTS=ROLL, cdeg=0.10)),
 ("v20_all_raw.csv", dict(condition="two-stage, cev 0.1", method="REB-S"), "REB-S", dict(cev=0.10)),
 ("v20_all_raw.csv", dict(condition="mismatch + noise", method="REB-S", detector="lstm"), "REB-S", dict(MISMATCH=True, NOISY_ONLINE=True, det="lstm")),
 ("v20_all_raw.csv", dict(condition="mismatch, rolling", method="B2+BD"), "B2+BD", dict(CHECKPOINTS=ROLL, MISMATCH=True)),
 ("v20_all_raw.csv", dict(condition="rolling, eq11 off", method="REB-S"), "REB-S", dict(CHECKPOINTS=ROLL, ablation=dict(risk_margin=False))),
]
def go(a):
    k, s = a; f, flt, lab, cfg = CASES[k]
    row, _ = R.task(("reg", str(k), lab, s, dict(cfg, elastic=False))); return k, s, row
if __name__ == "__main__":
    with Pool(int(os.environ.get("NPROC", 2)), initializer=R.init) as p:
        out = p.map(go, [(k, s) for k in range(len(CASES)) for s in range(1, 21)])
    bad = 0
    for k, (f, flt, lab, cfg) in enumerate(CASES):
        d = pd.read_csv(os.path.join(V20_RESULTS, f))
        for c, v in flt.items(): d = d[d[c] == v]
        d = d.set_index("seed")
        mx = 0
        for kk, s, row in out:
            if kk != k: continue
            mx = max(mx, abs(row["total_cost"] - d.loc[s, "total_cost"]), abs(row["completion_rate_pct"] - d.loc[s, "completion_rate_pct"]), abs(row["bess_efc"] - d.loc[s, "bess_efc"]))
        nn = sum(rw["n_nonopt_first"] for kk, s, rw in out if kk == k); print(k, f, flt, "max abs diff", mx, "nonoptimal solves", nn); bad += mx > 1e-6
    print("MISMATCHES", bad)
