"""Degradation experiments (R4.12, R5.6, R3.4): DoD-aware segment cycle-ageing model in the MILP (J = 4 SoC
segments, marginal cost per kWh discharged from the d-th depth band = P_cell * J * [Phi(k/J) - Phi((k-1)/J)],
Phi(d) = d^kp / N100, P_cell = 431 SAR/kWh, N100 = 4,500), evaluated ex post by rainflow counting with the same
Woehler curve (runner.rainflow_costs). Also scalability with several seeds (R4.14, R5.7)."""
from exp21 import TEST, MODES
import runner as R


def seg_costs(kp, J=4):
    phi = lambda d: d ** kp / R.RF_N100
    band = [R.RF_PRICE * J * (phi(k / J) - phi((k - 1) / J)) for k in range(1, J + 1)]   # shallow -> deep
    return list(reversed(band))                                                          # index 0 = deepest


def tasks():
    T = []
    for mode, mc in MODES.items():
        for kp in [1.5, 2.0]:
            for lab in ["B1", "B2+BD", "REB-S"]:
                T += [("D1", f"{mode}, segment kp {kp}", lab, s, dict(mc, deg_model="segment", seg_cost=seg_costs(kp))) for s in TEST]
        for lab in ["B1", "B2+BD", "REB-S"]:
            T += [("D1", f"{mode}, flat 0.10", lab, s, dict(mc, cdeg=0.10)) for s in TEST]
    # C: scalability, two-stage, 5 seeds per size, REB-S under the moderate attack
    for n in [10, 20, 40, 80, 100, 160, 200]:
        f = n / 10
        T += [("C1", f"{n} EV / {n // 5} BESS", "REB-S", s, dict(n_ev=n, n_bess=n // 5, feeder_max=500.0 * f, station_max=250.0 * f)) for s in range(1, 6)]
    for nb in [8, 32]:
        T += [("C1", f"80 EV / {nb} BESS", "REB-S", s, dict(n_ev=80, n_bess=nb, feeder_max=4000.0, station_max=2000.0)) for s in range(1, 6)]
    return T
