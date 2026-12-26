"""Scale, network and measured-data experiments (R2.3, R2.7, R3.5, R4.9, R4.10, R4.13, R4.14, R5.1, R5.7)."""
from exp21 import MODES
import netw, palo
S10 = list(range(1, 11))
NET = dict(fleet_fn=netw.Fleet(True), bess_fn=netw.BessFleet(), base_fn=netw.NetBase(),
           price_fn=None, feeder_max=1e5, station_max=1e5, _ac=True)


def tasks():
    T = []
    for mode, mc in MODES.items():
        # S1 larger homogeneous fleets, aggregate feeder scaled with fleet size
        for n, nb, f in [(50, 10, 5), (100, 20, 10)]:
            for lab in ["B1", "B2+BD", "REB-S"]:
                T += [("S1", f"{mode}, {n} EV / {nb} BESS", lab, s,
                       dict(mc, n_ev=n, n_bess=nb, feeder_max=500.0 * f, station_max=250.0 * f)) for s in S10]
        # S2 IEEE 33-bus with LinDistFlow voltage/line constraints, mixed fleet of 60 EVs and 6 BESS
        for lab in ["B1", "B2+BD", "REB-S"]:
            T += [("S2", f"{mode}, 33-bus, network-constrained", lab, s,
                   dict(mc, **NET, n_ev=60, n_bess=6, extra=netw.NetCons(True, True))) for s in S10]
            T += [("S2", f"{mode}, 33-bus, aggregate only", lab, s, dict(mc, **NET, n_ev=60, n_bess=6)) for s in S10]
        T += [("S2", f"{mode}, 33-bus, network-constrained, no attack", "B1", s,
               dict(mc, **NET, n_ev=60, n_bess=6, extra=netw.NetCons(True, True), A=dict(delta_max=0))) for s in S10]
        # S4 measured Palo Alto sessions (20 EVs per test day), history-based vs oracle nominal departure
        for lab in ["B1", "B2+BD", "REB-S"]:
            for nom in ["history", "oracle"]:
                T += [("S4", f"{mode}, Palo Alto, {nom} nominal", lab, s,
                       dict(mc, n_ev=20, fleet_fn=palo.PaloFleet(s * 7, nom))) for s in range(1, 21)]
            T += [("S4", f"{mode}, Palo Alto, history nominal, no attack", lab, s,
                   dict(mc, n_ev=20, fleet_fn=palo.PaloFleet(s * 7, "history"), A=dict(delta_max=0))) for s in range(1, 21)]
        for tc in [2, 4]:
            for lab in ["B2+BD", "REB-S"]:
                T += [("S4", f"{mode}, Palo Alto, history nominal, tau_cap {tc}", lab, s,
                       dict(mc, n_ev=20, fleet_fn=palo.PaloFleet(s * 7, "history"), tau_cap=tc)) for s in range(1, 21)]
    return T
