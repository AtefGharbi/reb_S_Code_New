"""Statistics of the V23 control experiments (group W), written to results/v21_W_stats.txt."""
from stats21 import *
import sys
W, E = load("W"); M4 = pd.read_csv("results/v21_M4_raw.csv"); M4e = pd.read_csv("results/v21_M4_ev.csv")
S = pd.read_csv("results/v21_S_raw.csv"); T6 = pd.read_csv("results/v21_T6_raw.csv")
out = []
def pr(*a): print(*a); out.append(" ".join(map(str, a)))
def c(d, x, m=None): 
    y = d[d.condition == x]; return (y[y.method == m] if m else y).sort_values("seed")
def P(a, b, k="completion_rate_pct"): return fmt(paired(a[k].values, b[k].values), 2)
for (x, m), d in W.groupby(["condition", "method"], sort=False):
    q = E[(E.condition == x) & (E.method == m)]
    pr(f"{x:78s} {m:9s} compl {d.completion_rate_pct.mean():6.2f} sd {d.completion_rate_pct.std():4.1f} tol1 {(100*(q.margin+.01+1e-6>=0)).groupby(q.seed).mean().mean():6.2f} unmet {d.unmet_kwh.mean():6.2f} maxs {100*d.max_short_soc.max():4.1f} cost {d.total_cost.mean():8.2f} EFC {d.bess_efc.mean():.3f} rec {d.tp.sum()/max(1,d.tp.sum()+d.fn.sum()):.2f}")
for mode in ["two-stage", "rolling"]:
    g = lambda p, b: c(M4, f"{mode}|test|{p}|{b}"); L = lambda b: c(W, f"{mode}|test|CUSUM binary latched|{b}")
    for a, b in [("0.08", "0.08"), ("0.08", "0.12"), ("0.12", "0.12"), ("0.05", "0.05")]:
        pr(mode, "graded CUSUM", a, "- latched", b, "compl", P(g("CUSUM graded", a), L(b)), "cost", P(g("CUSUM graded", a), L(b), "total_cost"), "unmet", P(g("CUSUM graded", a), L(b), "unmet_kwh"))
    for b in ["0.08", "0.12"]:
        pr(mode, "latched", b, "- reset 0.08", P(L(b), g("CUSUM binary", "0.08")), "cost", P(L(b), g("CUSUM binary", "0.08"), "total_cost"))
        pr(mode, "fixed 0.08 - latched", b, P(g("Fixed (no detector)", "0.08"), L(b)), "cost", P(g("Fixed (no detector)", "0.08"), L(b), "total_cost"))
    F = {k: c(W, f"{mode}|{n}|Fixed+BD 0.08") for k, n in [("a", "realistic plant, attack"), ("n", "realistic plant, no attack"), ("c", "combined")]}
    for k, n in [("a", "realistic plant, attack"), ("n", "realistic plant, no attack"), ("c", "combined")]:
        for p in ["REB-S-R (augmented) + m0", "Graded CUSUM + m0"]:
            y = c(T6, f"{mode}, {n}|{p}|m0 0.03"); pr(mode, n, p, "- fixed 0.08", P(y, F[k]), "cost", P(y, F[k], "total_cost"))
    for an in ["realistic plant, ramp 0.06", "realistic plant, ramp 0.10", "realistic plant, adaptive 0.06"]:
        f = lambda p: c(W, f"{mode}|{an}|{p}")
        for p in ["REB-S-R (augmented) + m0 0.03", "Graded CUSUM + m0 0.03"]:
            for r in ["Fixed+BD 0.08", "B2+BD + m0 0.03"]: pr(mode, an, p, "-", r, P(f(p), f(r)), "cost", P(f(p), f(r), "total_cost"))
    for att, ref in [("attack", "oracle nominal"), ("no attack", None)]:
        for m in ["B2+BD", "REB-S"]:
            y = c(W, f"{mode}|Palo Alto, oracle nominal + history cross-check, {att}", m)
            if ref: pr(mode, "Palo cross-check - oracle", m, P(y, c(S, f"{mode}, Palo Alto, oracle nominal", m)), " - B1", P(y, c(S, f"{mode}, Palo Alto, oracle nominal", "B1")))
            else: pr(mode, "Palo cross-check - 100%", m, fmt(paired(y.completion_rate_pct.values, np.full(len(y), 100.0)), 2))
tot = [pd.read_csv(f"results/v21_{g}_raw.csv") for g in ["R", "M", "M3", "M4", "T", "T4", "P", "T5", "T6", "D", "S", "C", "W"]]
A = pd.concat(tot); two = A[A.n_solves <= 2]
pr("all logged runs", len(A), "solves", A.n_solves.sum(), "fallback", A.n_fallback.sum(), "nonoptimal final", A.n_nonopt_final.sum(), "two-stage fallbacks", two.n_fallback.sum(), "of which network/measured", two[two.experiment.isin(["S2", "S4", "W5"])].n_fallback.sum())
open("results/v21_W_stats.txt", "w").write("\n".join(out) + "\n")
