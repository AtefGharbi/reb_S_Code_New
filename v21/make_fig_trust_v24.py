"""Fig. 4 (V24): completion vs. trust bound (10 seeds) and vs. nominal-departure error (20 seeds). Reads the V20 results (two-stage) and group R (rolling)."""
import os, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
Z = os.environ.get("V20_FULL", "../results/")
t = pd.read_csv(Z + "tau_cap_sweep_raw.csv").groupby("tau_cap_hours").completion_rate_pct.mean()
s = pd.read_csv(Z + "eps_symmetric_raw.csv"); q = pd.read_csv(Z + "eps_direction_raw.csv"); R = pd.read_csv("results/v21_R_raw.csv"); R = R[R.method == "REB-S"]
two = pd.concat([s, q]); two = two[two.method == "REB-S"].groupby(["direction", "eps_max"]).completion_rate_pct.mean()
base2 = two["symmetric", 0]; baser = R[(R.condition == "rolling") & (R.experiment == "R0")].completion_rate_pct.mean()
plt.rcParams.update({"font.size": 7.5, "font.family": "serif"})
fig, ax = plt.subplots(1, 2, figsize=(3.45, 2.35), sharey=True, gridspec_kw=dict(width_ratios=[1, 1.5]))
ax[0].plot(t.index, t.values, "o-", color="#1F3864", ms=4, lw=1.2); ax[0].set_xlabel(r"Trust bound $\tau_{cap}$ (h)"); ax[0].set_ylabel("REB-S completion (%)"); ax[0].set_title("(a) Trust bound", fontsize=8)
for d, k, c in [("early", "early", "#1baf7a"), ("symmetric", "both", "#2a78d6"), ("late", "late", "#eb6834")]:
    ax[1].plot([0, .5, 1, 2], [base2] + [two[d, e] for e in (1, 2, 4)], "o-", color=c, ms=3.5, lw=1.1)
    ax[1].plot([0, .5, 1, 2], [baser] + [R[R.condition == f"rolling, {k} eps {e}"].completion_rate_pct.mean() for e in (1, 2, 4)], "s--", color=c, ms=3.5, lw=1.1, mfc="white")
    ax[1].plot([], [], "-", color=c, label=d.capitalize())
ax[1].plot([], [], "o-", color="k", ms=3.5, lw=1, label="Two-stage"); ax[1].plot([], [], "s--", color="k", ms=3.5, lw=1, mfc="white", label="Every 2 h")
ax[1].set_xlabel("Nominal error, up to (h)"); ax[1].set_title("(b) Nominal-departure error", fontsize=8)
for a in ax: a.grid(True, color="#e5e5e5", lw=.5); a.set_axisbelow(True); a.set_ylim(80, 101); [a.spines[k].set_visible(False) for k in ("top", "right")]
fig.legend(*ax[1].get_legend_handles_labels(), fontsize=6.3, frameon=False, loc="lower center", ncol=5, columnspacing=.8, handlelength=1.8, handletextpad=.4)
fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig("figures/departure_trust_v24.png", dpi=300)
