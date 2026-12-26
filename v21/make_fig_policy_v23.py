"""Fig. 9: cost-completion trade-off of EV-margin policies (test seeds 1-20, BESS derating and blending off)."""
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = pd.read_csv("results/v21_M4_raw.csv"); w = pd.read_csv("results/v21_W_raw.csv"); d = pd.concat([d, w[w.experiment == "W1"]], ignore_index=True); d[["mode", "split", "policy", "b"]] = d.condition.str.split("|", expand=True)
R = pd.read_csv("results/v21_R_raw.csv"); M = pd.read_csv("results/v21_M_raw.csv")
COL = {"Transformer graded": "#2a78d6", "Transformer binary": "#2a78d6", "CUSUM graded": "#eb6834", "CUSUM binary": "#eb6834", "CUSUM binary latched": "#7a3b9a",
       "Fixed (no detector)": "#1baf7a"}
STY = {"Transformer graded": ("o", "-"), "Transformer binary": ("o", "--"), "CUSUM graded": ("s", "-"), "CUSUM binary": ("s", "--"), "CUSUM binary latched": ("v", ":"),
       "Fixed (no detector)": ("^", "-")}
plt.rcParams.update({"font.size": 7.5, "font.family": "serif"})
fig, axs = plt.subplots(2, 1, figsize=(3.45, 5.5))
for ax, mode in zip(axs, ["two-stage", "rolling"]):
    for pol in STY:
        v = d[(d["mode"] == mode) & (d.split == "val") & (d.policy == pol)].groupby("b").agg(c=("completion_rate_pct", "mean"), k=("total_cost", "mean")).reset_index()
        bstar = v.sort_values(["c", "k"], ascending=[False, True]).b.iloc[0]
        t = d[(d["mode"] == mode) & (d.split == "test") & (d.policy == pol)].groupby("b").agg(c=("completion_rate_pct", "mean"), k=("total_cost", "mean")).reset_index().sort_values("b")
        mk, ls = STY[pol]
        ax.plot(t.k, t.c, ls=ls, marker=mk, ms=4, lw=1.2, color=COL[pol], mfc="white" if "binary" in pol else COL[pol], label=pol)
        s = t[t.b == bstar]
        ax.plot(s.k, s.c, marker=mk, ms=8, mfc="none", mec="black", mew=0.9, ls="none")
    ref = (M if mode == "two-stage" else R); cond = "two-stage" if mode == "two-stage" else "rolling"
    for m, mk in [("B2+BD", "D"), ("REB-S", "*")]:
        x = ref[(ref.condition == cond) & (ref.method == m)]
        ax.plot(x.total_cost.mean(), x.completion_rate_pct.mean(), marker=mk, ms=7 if mk == "*" else 5, color="#555555", ls="none")
        ax.annotate(m + " (default)", (x.total_cost.mean(), x.completion_rate_pct.mean()), xytext=(5, -9) if m == "B2+BD" else (-8, -11), textcoords="offset points", fontsize=6.5, color="#333333")
    ax.set_title(f"({'a' if mode == 'two-stage' else 'b'}) {'Two-stage scheduling' if mode == 'two-stage' else 'Re-optimization every 2 h'}", fontsize=8)
    ax.set_xlabel("Net energy-and-degradation cost (SAR per scenario)"); ax.set_ylabel("Strict completion (%)")
    ax.grid(True, color="#e5e5e5", lw=0.5); ax.set_axisbelow(True)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=6.5, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig("figures/policy_frontier_v23.png", dpi=300); print("ok")
