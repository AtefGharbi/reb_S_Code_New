"""Completion by usage type on the 33-bus feeder (network-constrained, 10 seeds; archived runs of groups S and X).
Writes results/v21_usage_types.csv."""
from stats21 import *
import netw
S, SE = load("S"); X, XE = load("X")
K = {(s, e["id"]): e["kind"] for s in range(1, 11) for e in netw.Fleet(True)(60, np.random.default_rng(s))}
rows = []
for mode in ["two-stage", "rolling"]:
    c = f"{mode}, 33-bus, network-constrained"
    D = {m: SE[(SE.condition == c) & (SE.method == m)] for m in ["B1", "B2+BD", "REB-S"]}
    D["REB-S-R"] = XE[XE.condition == c + "|REB-S-R"]; D["no attack, B1"] = SE[SE.condition == c + ", no attack"]
    R = {}
    for m, d in D.items():
        assert len(d) == 600
        d = d.assign(kind=[K[k] for k in zip(d.seed, d.ev)], ok=d.margin >= -1e-6, short=np.maximum(0, -d.margin))
        for k, x in d.groupby("kind"):
            r = x.groupby("seed").ok.mean() * 100; R[m, k] = r
            rows.append(dict(mode=mode, method=m, kind=k, n=len(x), completion=100 * x.ok.mean(), within1=100 * (x.margin + .01 + 1e-6 >= 0).mean(), max_short=100 * x.short.max(), unmet=(x.short * x.cap_kwh).sum() / 10))
    for k in ["residential", "workplace", "public"]:
        for a, b in [("REB-S-R", "B2+BD"), ("REB-S-R", "B1"), ("B2+BD", "B1")]: print(mode, k, a, "-", b, fmt(paired(R[a, k].values, R[b, k].values), 2))
d = pd.DataFrame(rows); d.to_csv("results/v21_usage_types.csv", index=False); print(d.round(2).to_string())
