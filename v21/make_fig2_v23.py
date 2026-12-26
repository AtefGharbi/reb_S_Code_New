"""Fig. 2: Table 3 metrics, including the mechanism-matched baseline B2+BD (group M0, seeds 1-20)."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = pd.read_csv("results/v21_M_raw.csv"); d = d[d.experiment == "M0"]
ms = ["Nominal", "B1", "B2", "B2+BD", "REB-S"]; col = ["#8DA0C4", "#B5482A", "#B08968", "#6B8E6B", "#1F3864"]
pan = [("completion_rate_pct", "Charging completion (%)"), ("total_cost", "Net energy-and-degradation cost (SAR)"), ("bess_efc", "BESS throughput (EFC)"), ("constraint_violations", "EVs missing target (of 10)")]
fig, ax = plt.subplots(1, 4, figsize=(13, 3.4)); x = np.arange(5)
for a, (c, t) in zip(ax, pan):
    g = d.groupby("method")[c]; m, s = g.mean(), g.std()
    a.bar(x, [m[k] for k in ms], yerr=[s[k] for k in ms], capsize=4, color=col, edgecolor="black", linewidth=0.6, error_kw=dict(elinewidth=1.1))
    a.set_xticks(x); a.set_xticklabels(ms, fontsize=9.5); a.set_title(t, fontsize=10.5); a.axhline(0, color="black", lw=0.6)
plt.tight_layout(); plt.savefig("figures/grouped_bar_v23.png", dpi=200)
