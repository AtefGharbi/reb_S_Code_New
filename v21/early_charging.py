"""When is energy delivered if every reported extension is refused? 30% of EVs honestly extend their stay by 0.5-4 h; no
attack. Reference: B1, which here knows every true departure. Writes results/v21_early_charging.csv (one row per EV)."""
import numpy as np, pandas as pd, runner as R
from multiprocessing import Pool
from exp21 import TEST, MODES
from exp21_y import REC


def one(a):
    mode, pn, lab, s, cfg = a
    meth, extra = R.METHODS[lab]
    res = R._W["sim"].run_day(meth, 10, 2, dict(R.A_MOD, delta_max=0), s, torch_model=R._W["models"]["transformer"],
                              cfg=dict(cfg, legit_ext=(0.3, 8), **extra))
    rows = []
    for e in res["evs"]:
        i = e["id"]
        P = {t: v for (k, t), v in res["committed"]["Pch_ev"].items() if k == i and v > 1e-6}
        E = sum(P.values()) * 0.5
        c = sum((t + 0.5) * v for t, v in P.items()) * 0.5 / E * 0.5 if E > 0 else np.nan      # hours from midnight, day 1
        rows.append(dict(mode=mode, policy=pn, seed=s, ev=i, extension_h=res["LEGIT"].get(i, 0) * 0.5, departure_h=e["departure"] * 0.5,
                         mean_charging_h=c, last_charging_h=(max(P) + 1) * 0.5 if P else np.nan, energy_kwh=E,
                         dis_kwh=sum(v for (k, t), v in res["committed"]["Pdis_ev"].items() if k == i) * 0.5))
    return rows


if __name__ == "__main__":
    T = [(m, pn, lab, s, dict(mc, **cfg)) for m, mc in MODES.items() for s in TEST
         for pn, lab, cfg in [("knows true departure", "B1", {}), ("B2+BD, tau_cap 0", "B2+BD", {}), ("REB-S-R, tau_cap 0", "REB-S", REC), ("B2+BD, tau_cap 4 h", "B2+BD", dict(tau_cap=8))]]
    with Pool(2, initializer=R.init) as p:
        d = pd.DataFrame([r for x in p.map(one, T, chunksize=2) for r in x])
    d.to_csv("results/v21_early_charging.csv", index=False)
    x = d[d.extension_h > 0]
    print(len(x) / 8, "extended EVs"); print(x.groupby(["mode", "policy"])[["extension_h", "mean_charging_h", "last_charging_h", "energy_kwh", "dis_kwh"]].mean().round(2))
