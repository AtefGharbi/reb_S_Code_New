import sys, numpy as np, pandas as pd
import os
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
_src = open(os.path.join(_HERE, "stats_revision.py")).read().split("def by_seed")[0]  # V20 statistics helpers
exec(_src)
def load(g):
    d = pd.read_csv(f"results/v21_{g}_raw.csv"); e = pd.read_csv(f"results/v21_{g}_ev.csv"); return d, e
def sel(d, cond, method, exp=None, det=None):
    x = d[(d.condition == cond) & (d.method == method)]
    if exp: x = x[x.experiment == exp]
    if det: x = x[x.detector == det]
    return x.sort_values("seed").reset_index(drop=True)
def fmt(r, k=1): return f"{r['mean']:+.{k}f} [{r['lo']:+.{k}f}, {r['hi']:+.{k}f}]; p={r['p']:.3g}"
def tol(e, cond, method, t, exp=None):
    x = e[(e.condition == cond) & (e.method == method)]
    if exp: x = x[x.experiment == exp]
    return (100 * (x.margin + t + 1e-6 >= 0)).groupby(x.seed).mean().sort_index()
def summ(d, e, cond, method, exp=None, det=None):
    x = sel(d, cond, method, exp, det)
    t1 = tol(e, cond, method, 0.01, exp).mean() if len(e) else np.nan
    return dict(n=len(x), compl=x.completion_rate_pct.mean(), sd=x.completion_rate_pct.std(ddof=1), tol1=t1,
                unmet=x.unmet_kwh.mean(), maxs=x.max_short_soc.max(), cost=x.total_cost.mean(), efc=x.bess_efc.mean(),
                nonopt=x.n_nonopt_first.sum(), solves=x.n_solves.sum(), fa=(x.fp.sum() / max(1, x.fp.sum() + x.tn.sum())),
                rec=x.tp.sum() / max(1, x.tp.sum() + x.fn.sum()), bfin=x.bess_final_soc_mean.mean())
def line(name, s): return f"{name:45s} n={s['n']:2d} compl {s['compl']:5.1f}±{s['sd']:4.1f} tol1 {s['tol1']:5.1f} unmet {s['unmet']:6.2f} maxs {100*s['maxs']:5.1f}% cost {s['cost']:8.2f} EFC {s['efc']:.3f} FA {100*s['fa']:4.1f}% rec {s['rec']:.2f} nonopt {s['nonopt']}/{s['solves']} bfin {s['bfin']:.2f}"
