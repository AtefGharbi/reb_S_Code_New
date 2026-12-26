"""Fig. 6: cost-completion trade-off of EV-margin policies, margins 0.03-0.12 SoC in steps of 0.01 (test seeds 1-20)."""
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
W, X = pd.read_csv("results/v21_W_raw.csv"), pd.read_csv("results/v21_X_raw.csv")
d = pd.concat([pd.read_csv("results/v21_M4_raw.csv"), W[W.experiment == "W1"], X[X.experiment == "X1"]], ignore_index=True)
d[["mode", "split", "policy", "b"]] = d.condition.str.split("|", expand=True); d["b"] = d.b.astype(float)
R, M = pd.read_csv("results/v21_R_raw.csv"), pd.read_csv("results/v21_M_raw.csv")
STY = {"Transformer graded": ("#2a78d6", "o", "-"), "Transformer binary": ("#2a78d6", "o", "--"), "CUSUM graded": ("#eb6834", "s", "-"),
       "CUSUM binary": ("#eb6834", "s", "--"), "CUSUM binary latched": ("#7a3b9a", "v", ":"), "Fixed (no detector)": ("#1baf7a", "^", "-")}
plt.rcParams.update({"font.size": 7.5, "font.family": "serif"})
fig, axs = plt.subplots(2, 1, figsize=(3.45, 5.5))
for ax, mode in zip(axs, ["two-stage", "rolling"]):
    for pol, (col, mk, ls) in STY.items():
        v, t = [d[(d["mode"] == mode) & (d.split == s) & (d.policy == pol)].groupby("b").agg(c=("completion_rate_pct", "mean"), k=("total_cost", "mean")).reset_index() for s in ("val", "test")]
        assert len(v) == len(t) == 10
        v["c"] = v.c.round(6)
        best = v.sort_values(["c", "k"], ascending=[False, True]).b.iloc[0]
        ax.plot(t.k, t.c, ls=ls, marker=mk, ms=3, lw=1.1, color=col, mfc="white" if "binary" in pol else col, label=pol)
        s = t[t.b == best]
        ax.plot(s.k, s.c, marker=mk, ms=7.5, mfc="none", mec="black", mew=0.9, ls="none", zorder=5)
    ref = M if mode == "two-stage" else R
    for m, mk in [("B2+BD", "D"), ("REB-S", "*")]:
        x = ref[(ref.condition == mode) & (ref.method == m)]
        p = (x.total_cost.mean(), x.completion_rate_pct.mean())
        ax.plot(*p, marker=mk, ms=7 if mk == "*" else 4.5, color="#555555", ls="none", zorder=6)
        off = {("two-stage", "B2+BD"): (4, -10), ("two-stage", "REB-S"): (5, -3), ("rolling", "B2+BD"): (6, -8), ("rolling", "REB-S"): (-6, -11)}[mode, m]
        ax.annotate(m + " (default)", p, xytext=off, textcoords="offset points", fontsize=6.5, color="#333333")
    ax.set_title(f"({'a' if mode == 'two-stage' else 'b'}) {'Two-stage scheduling' if mode == 'two-stage' else 'Re-optimization every 2 h'}", fontsize=8)
    ax.set_xlabel("Net energy-and-degradation cost (SAR per scenario)"); ax.set_ylabel("Strict completion (%)")
    ax.grid(True, color="#e5e5e5", lw=0.5); ax.set_axisbelow(True)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=6.5, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig("figures/policy_frontier_v24.png", dpi=300); print("ok")
