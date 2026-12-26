"""Statistics of group X (finer margin grid, equal-margin stress tests, margin-aware attacker, recommended
configuration at scale), written to results/v21_X_stats.txt."""
from stats21 import *
X, XE = load("X"); M4, M4E = load("M4"); WW, WE = load("W"); T, TE = load("T"); T4, T4E = load("T4")
S, SE = load("S"); DD, DE = load("D"); T6, T6E = load("T6"); M, ME = load("M"); R, RE = load("R")
out = []
def pr(*a): print(*a); out.append(" ".join(map(str, a)))
def c(d, x, m=None):
    y = d[d.condition == x]; y = y[y.method == m] if m else y
    assert len(y), x
    return y.sort_values("seed")
def P(a, b, k="completion_rate_pct"): return fmt(paired(a[k].values, b[k].values), 2)
def tol1(e, x, m=None):
    y = e[e.condition == x]; y = y[y.method == m] if m else y
    return (100 * (y.margin + 0.01 + 1e-6 >= 0)).groupby(y.seed).mean().mean()
def net(d): return d.total_cost - d.degr_cost + d["rf_bess_kp1.5"]
grid = pd.concat([M4, WW[WW.experiment == "W1"], X[X.experiment == "X1"]], ignore_index=True)
gridE = pd.concat([M4E, WE[WE.experiment == "W1"], XE[XE.experiment == "X1"]], ignore_index=True)
POL = ["Transformer graded", "Transformer binary", "CUSUM graded", "CUSUM binary", "CUSUM binary latched", "Fixed (no detector)"]
BEST = {}
pr("== X1: selection = highest validation completion, then lowest validation cost; margins 0.03-0.12 in steps of 0.01")
for mode in ["two-stage", "rolling"]:
    for pol in POL:
        v = []
        for b in [round(.03 + .01 * i, 2) for i in range(10)]:
            cv, ct = [next(z for z in (f"{mode}|{sp}|{pol}|{b}", f"{mode}|{sp}|{pol}|{b:.2f}") if (grid.condition == z).any()) for sp in ("val", "test")]
            a, t = c(grid, cv), c(grid, ct); assert len(a) == len(t) == 20, (cv, len(a), len(t))
            v.append((b, round(a.completion_rate_pct.mean(), 6), a.total_cost.mean(), t.completion_rate_pct.mean(), t.total_cost.mean(), tol1(gridE, ct), t.unmet_kwh.mean(), ct))
        s = sorted(v, key=lambda z: (-z[1], z[2]))[0]; BEST[mode, pol] = s
        pr(f"{mode:9s} {pol:22s} selected {s[0]:.2f} val {s[1]:.1f}/{s[2]:.2f} test compl {s[3]:.1f} cost {s[4]:.2f} tol1 {s[5]:.1f} unmet {s[6]:.2f} | test " + " ".join(f"{z[0]:.2f}:{z[3]:.1f}/{z[4]:.2f}" for z in v))
        f = [z for z in v if z[3] == 100]
        if f: pr("     cheapest 100% on test:", *[f"{z:.2f}" for z in (f[0][0], f[0][4])])
    for a, b in [("Transformer graded", "Transformer binary"), ("CUSUM graded", "CUSUM binary"), ("CUSUM graded", "CUSUM binary latched"), ("CUSUM binary latched", "CUSUM binary"),
                 ("Fixed (no detector)", "Transformer graded"), ("Fixed (no detector)", "CUSUM graded"), ("Fixed (no detector)", "CUSUM binary latched"), ("Transformer graded", "CUSUM graded")]:
        x, y = c(grid, BEST[mode, a][7]), c(grid, BEST[mode, b][7])
        pr(mode, a, BEST[mode, a][0], "-", b, BEST[mode, b][0], "compl", P(x, y), "| cost", P(x, y, "total_cost"), "| unmet", P(x, y, "unmet_kwh"))
    fix = c(grid, BEST[mode, "Fixed (no detector)"][7])
    for b in [0.08, 0.09, 0.1, 0.12]:
        for pol in ["CUSUM graded", "CUSUM binary latched"]:
            y = c(grid, f"{mode}|test|{pol}|{b}"); pr(mode, "Fixed selected -", pol, b, "compl", P(fix, y), "| cost", P(fix, y, "total_cost"))
pr("== X2: equal maximum margin 0.08 under the stress tests")
Tref = {"graded": lambda n: c(T4, f"{n}|Graded CUSUM"), "R": lambda n: c(T4, f"{n}|REB-S-R")}
for n in X[X.experiment == "X2"].condition.str.split("|").str[0].unique():
    b, l, f = [c(X, f"{n}|{p}") for p in ("CUSUM binary", "CUSUM binary latched", "Fixed+BD")]; g = Tref["graded"](n); r = Tref["R"](n)
    pr(f"{n:42s} " + " | ".join(f"{k} {z.completion_rate_pct.mean():.1f} ({z.unmet_kwh.mean():.2f}) {z.total_cost.mean():.2f} max {100*z.max_short_soc.max():.1f}" for k, z in [("bin", b), ("lat", l), ("graded", g), ("R", r), ("fix", f)]))
    pr("     graded-bin", P(g, b), P(g, b, "total_cost"), "| graded-lat", P(g, l), P(g, l, "total_cost"), "| fix-graded cost", P(f, g, "total_cost"), "| fix-R", P(f, r, "total_cost"))
pr("== X3: margin-aware attacker")
for x, z in X[X.experiment == "X3"].groupby("condition", sort=False):
    pr(f"{x:62s} compl {z.completion_rate_pct.mean():.1f} tol1 {tol1(XE, x):.1f} tol2 {(100*(XE[XE.condition==x].margin+.02+1e-6>=0)).mean():.1f} unmet {z.unmet_kwh.mean():.2f} max {100*z.max_short_soc.max():.2f} cost {z.total_cost.mean():.2f} rec {z.tp.sum()/max(1,z.tp.sum()+z.fn.sum()):.2f}")
for mode in ["two-stage", "rolling"]:
    for d in [0.06, 0.1]:
        q = lambda p: c(X, f"{mode}|realistic plant, {d}|{p}")
        for p in ["REB-S-R (augmented) + m0 0.03", "Graded CUSUM + m0 0.03"]: pr(mode, d, p, "- Fixed 0.08", P(q(p), q("Fixed+BD 0.08")), P(q(p), q("Fixed+BD 0.08"), "total_cost"))
pr("== X4: recommended configuration")
for n in X[X.experiment == "X4"].condition.str.rsplit("|", n=1).str[0].unique():
    ref = DD if "segment" in n or "flat" in n else S
    b2 = c(ref, n, "B2+BD") if ((ref.condition == n) & (ref.method == "B2+BD")).any() else None
    df = c(ref, n, "REB-S") if ((ref.condition == n) & (ref.method == "REB-S")).any() else None
    b1 = c(ref, n, "B1")
    for p in ["REB-S-R", "Graded CUSUM", "CUSUM binary"]:
        cc = f"{n}|{p}"
        if not (X.condition == cc).any(): continue
        z = c(X, cc); s = f"{cc:66s} n {len(z)} compl {z.completion_rate_pct.mean():.2f} tol1 {tol1(XE, cc):.1f} unmet {z.unmet_kwh.mean():.2f} max {100*z.max_short_soc.max():.1f} cost {z.total_cost.mean():.2f} net {net(z).mean():.1f} maxsolve {z.max_solve.max():.1f}"
        if b2 is not None: s += " | -B2+BD " + P(z, b2) + " cost " + P(z, b2, "total_cost") + " net " + fmt(paired(net(z).values, net(b2).values), 2)
        if df is not None: s += " | -REB-S " + P(z, df) + " cost " + P(z, df, "total_cost")
        s += " | -B1 " + P(z, b1); pr(s)
        if p == "CUSUM binary": pr("        R - binary 0.08", P(c(X, f"{n}|REB-S-R"), z), "cost", P(c(X, f"{n}|REB-S-R"), z, "total_cost"), "| graded - binary", P(c(X, f"{n}|Graded CUSUM"), z), P(c(X, f"{n}|Graded CUSUM"), z, "total_cost"))
for k in ["ac_v_viol_steps", "ac_line_viol_steps", "ac_max_line_loading", "ac_vmin"]:
    pr(k, X[k].min(), X[k].max())
A = pd.concat([pd.read_csv(f"results/v21_{g}_raw.csv") for g in ["R", "M", "M3", "M4", "T", "T4", "P", "T5", "T6", "D", "S", "C", "W", "X"]]); two = A[A.n_solves <= 2]
pr("all logged runs", len(A), "solves", A.n_solves.sum(), "fallback", A.n_fallback.sum(), "nonoptimal final", A.n_nonopt_final.sum(), "two-stage fallbacks", two.n_fallback.sum(), "of which network/measured", two[two.condition.str.contains("33-bus|Palo")].n_fallback.sum())
open("results/v21_X_stats.txt", "w").write("\n".join(out) + "\n")
