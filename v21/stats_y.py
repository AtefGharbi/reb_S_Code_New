"""Statistics of group Y, written to results/v21_Y_stats.txt."""
from stats21 import *
Y, YE = load("Y"); R, RE = load("R"); T4, T4E = load("T4"); W, WE = load("W"); M, ME = load("M")
out = []
def pr(*a): print(*a); out.append(" ".join(map(str, a)))
def c(d, x, m=None):
    y = d[d.condition == x]; y = y[y.method == m] if m else y; assert len(y) == 20, (x, len(y)); return y.sort_values("seed")
def P(a, b, k="completion_rate_pct"): return fmt(paired(a[k].values, b[k].values), 2)
def fa(z): return 100 * z.fp.sum() / max(1, z.fp.sum() + z.tn.sum())
def rc(z): return z.tp.sum() / max(1, z.tp.sum() + z.fn.sum())
for x in Y.condition.unique():
    z = c(Y, x); e = YE[YE.condition == x]
    pr(f"{x:58s} compl {z.completion_rate_pct.mean():5.1f} tol1 {100*(e.margin+.01+1e-6>=0).mean():5.1f} unmet {z.unmet_kwh.mean():6.2f} max {100*z.max_short_soc.max():4.1f} cost {z.total_cost.mean():8.2f} FA {fa(z):4.1f} rec {rc(z):.2f} fb {z.n_fallback.sum()}/{z.n_solves.sum()} maxsolve {z.max_solve.max():.1f}")
pr("== contrasts")
for mode in ["two-stage", "rolling"]:
    for s in ["0.5", "1.0", "2.0"]:
        q = lambda p, a="attack": c(Y, f"{mode}|scale {s}, {a}|{p}")
        for r in ["B2+BD + m0 0.03", "Fixed+BD 0.08"]: pr(mode, "scale", s, "REB-S-R + m0 0.03 -", r, P(q("REB-S-R + m0 0.03"), q(r)), "cost", P(q("REB-S-R + m0 0.03"), q(r), "total_cost"))
    for o in ["before arrival", "around arrival", "before departure"]:
        q = lambda p: c(Y, f"{mode}|onset {o}|{p}")
        pr(mode, "onset", o, "REB-S-R - B2+BD", P(q("REB-S-R"), q("B2+BD")), "cost", P(q("REB-S-R"), q("B2+BD"), "total_cost"), "| REB-S - B2+BD", P(q("REB-S (default)"), q("B2+BD")))
for h in ["1 h", "4 h", "8 h"]:
    for a in ["in-family", "ramp 0.10"]:
        q = lambda p: c(Y, f"every {h}|{a}|{p}")
        pr("every", h, a, "REB-S-R - B2+BD", P(q("REB-S-R"), q("B2+BD")), "cost", P(q("REB-S-R"), q("B2+BD"), "total_cost"))
A = pd.concat([pd.read_csv(f"results/v21_{g}_raw.csv") for g in ["R", "M", "M3", "M4", "T", "T4", "P", "T5", "T6", "D", "S", "C", "W", "X", "Y"]])
two = A[A.n_solves <= 2]
pr("all logged runs", len(A), "solves", A.n_solves.sum(), "fallback", A.n_fallback.sum(), "nonoptimal final", A.n_nonopt_final.sum(), "two-stage fallbacks", two.n_fallback.sum(), "of which network/measured", two[two.condition.str.contains("33-bus|Palo")].n_fallback.sum())
open("results/v21_Y_stats.txt", "w").write("\n".join(out) + "\n")
