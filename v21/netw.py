"""Network-constrained and larger-fleet studies (R2.7, R3.5, R4.9, R4.13, R4.14, R5.1, R5.7).

IEEE 33-bus feeder (Baran & Wu; pandapower.networks.case33bw), 12.66 kV, 3.715 MW / 2.3 Mvar nominal load.
Base load at bus k: P_k(t) = lam * P_k^nom * m(t), Q_k(t) likewise, with m(t) the normalised base-load shape of
Supplementary Table S1 (peak 1 at 20 h) and lam = LAM. EV chargers and BESS operate at unity power factor.
LinDistFlow (lossless, V ~ 1) in branch-flow form, for every line l into bus j and step t:
    P_l(t) = p_j(t) + sum_{c in children(j)} P_c(t),   Q_l likewise,
    v_j(t) = v_parent(j)(t) - 2 [r_l P_l(t) + x_l Q_l(t)],   v_0 = 1,
with the constraints v_j(t) >= VMIN^2 and |P_l(t)| <= LOSS_MARGIN * LINE_CAP_l.
Line limits: 1.25 x the line's active-power flow at the base-load peak (no EVs), floor 0.2 MW, so that the
EV/BESS load can congest lines. After each run, check_ac() solves a full AC power flow (pandapower, Newton-
Raphson) for every step of the committed schedule and reports the lowest voltage and the highest line loading.
"""
import numpy as np
import network as NW

LAM = 0.55
VMIN = 0.95
LOSS_MARGIN = 0.98
_CACHE = {}


def _net():
    if "net" in _CACHE:
        return _CACHE["net"]
    import pandapower.networks as pn
    net = pn.case33bw()
    nb = len(net.bus)
    vb = net.bus.vn_kv.iloc[0]; zb = vb ** 2 / 1.0           # S_base = 1 MVA
    parent = {}; line_of = {}
    for li, r in net.line.iterrows():
        if not r.in_service:
            continue
        parent[int(r.to_bus)] = int(r.from_bus); line_of[int(r.to_bus)] = li
    def path(j):
        p = []
        while j in parent:
            p.append(line_of[j]); j = parent[j]
        return set(p)
    paths = {j: path(j) for j in range(nb)}
    r = {li: row.r_ohm_per_km * row.length_km / zb for li, row in net.line.iterrows()}
    x = {li: row.x_ohm_per_km * row.length_km / zb for li, row in net.line.iterrows()}
    Rm = np.zeros((nb, nb)); Xm = np.zeros((nb, nb))
    for j in range(nb):
        for k in range(nb):
            com = paths[j] & paths[k]
            Rm[j, k] = sum(r[l] for l in com); Xm[j, k] = sum(x[l] for l in com)
    lines = [li for li, row in net.line.iterrows() if row.in_service]
    sub = {li: [k for k in range(nb) if li in paths[k]] for li in lines}
    Pn = np.zeros(nb); Qn = np.zeros(nb)
    for _, ld in net.load.iterrows():
        Pn[int(ld.bus)] += ld.p_mw; Qn[int(ld.bus)] += ld.q_mvar
    shape = NW.base_load_profile(scale=1.0)
    shape = shape / shape.max()
    peak_t = int(np.argmax(shape))
    cap = {li: max(0.2, 1.25 * abs(sum(LAM * Pn[k] * shape[peak_t] for k in sub[li]))) for li in lines}
    children = {j: [k for k, pj in parent.items() if pj == j] for j in range(nb)}
    Qsub = {j: sum(Qn[k] for k in range(nb) if line_of[j] in paths[k]) for j in range(1, nb)}
    _CACHE["net"] = dict(net=net, nb=nb, Rm=Rm, Xm=Xm, lines=lines, sub=sub, Pn=Pn, Qn=Qn, shape=shape, cap=cap,
                         parent=parent, line_of=line_of, children=children, r=r, x=x, Qsub=Qsub,
                         topo=sorted(range(1, nb), key=lambda j: -len(paths[j])))
    return _CACHE["net"]


EV_BUSES = [14, 15, 16, 17, 29, 30, 31, 32, 21, 24]      # 0-indexed: ends of the main feeder and laterals
BESS_BUSES = [17, 32, 24, 21, 15, 30]


def hetero_fleet(n_ev, rng, buses=None):
    """Mixed fleet: 50% residential (evening to next morning), 30% workplace (morning to late afternoon, day 1
    or day 2), 20% public/commercial (1.5-4 h stays between 09:00 and 21:00, day 1 or day 2)."""
    evs = []
    dt = NW.DT_HOURS; S = NW.STEPS_PER_DAY
    for i in range(n_ev):
        u = rng.random()
        cap = float(rng.choice([50.0, 62.0, 75.0])); p = float(rng.choice([7.4, 11.0]))
        if u < 0.5:
            kind = "residential"
            a = int(np.clip(rng.normal(17.5, 1.5), 15, 22) / dt)
            d = int(np.clip(rng.normal(7.5, 1.0), 5, 9) / dt) + S
            km = np.clip(rng.normal(45, 15), 10, 120)
        elif u < 0.8:
            kind = "workplace"
            day = int(rng.integers(0, 2))
            a = int(np.clip(rng.normal(8.5, 1.0), 6.5, 11) / dt) + day * S
            d = int(np.clip(rng.normal(17.5, 1.0), 15, 20) / dt) + day * S
            km = np.clip(rng.normal(40, 15), 10, 100)
        else:
            kind = "public"
            day = int(rng.integers(0, 2))
            a = int(rng.uniform(9, 21) / dt) + day * S
            d = min(2 * S, a + int(rng.uniform(1.5, 4.0) / dt))
            km = np.clip(rng.normal(25, 10), 5, 60)
        E = km * 0.18
        Emax = 0.85 * p * (d - a) * dt * NW.ETA_CH        # keep the requirement physically reachable
        E = min(E, Emax)
        soc_a = float(np.clip(1.0 - E / cap - rng.uniform(0, 0.2), 0.15, 0.6))
        req = float(np.clip(soc_a + 0.9 * E / cap, 0.2, 0.95))
        evs.append(dict(id=i, arrival=a, departure=d, cap_kwh=cap, soc_arrival=soc_a, soc_dep_min_true=req,
                        p_max_kw=p, soc_min=0.10, soc_max=1.0, kind=kind,
                        bus=(buses or EV_BUSES)[i % len(buses or EV_BUSES)]))
    return evs


class Fleet:
    def __init__(self, hetero=True):
        self.hetero = hetero

    def __call__(self, n, rng):
        if self.hetero:
            return hetero_fleet(n, rng)
        evs = NW.make_ev_fleet(n, rng)
        for k, e in enumerate(evs):
            e["bus"] = EV_BUSES[k % len(EV_BUSES)]
        return evs


class BessFleet:
    def __call__(self, n, rng):
        b = NW.make_bess_fleet(n, rng)
        for k, x in enumerate(b):
            x["bus"] = BESS_BUSES[k % len(BESS_BUSES)]
        return b


class NetBase:
    """Total feeder base load (kW) used in the objective's grid term."""
    def __call__(self, rng):
        N = _net()
        tot = N["Pn"].sum() * 1000.0 * LAM
        return np.tile(N["shape"][:48], 2) * tot      # deterministic, consistent with the network constraints


class NetCons:
    """LinDistFlow constraints in recursive branch-flow form (callable passed as cfg['extra']):
        P_l(t) = p_to(l)(t) + sum_{child lines c} P_c(t),   Q_l likewise (fixed base-load reactive power),
        v_to(l)(t) = v_from(l)(t) - 2 (r_l P_l(t) + x_l Q_l(t)),   v_0 = 1,
        v_j(t) >= VMIN^2,   |P_l(t)| <= LINE_CAP_l."""
    def __init__(self, voltage=True, lines=True):
        self.voltage, self.lines = voltage, lines

    def __call__(self, prob, ctx):
        import pulp
        N = _net(); nb = N["nb"]; net = N["net"]
        par = N["parent"]; lof = N["line_of"]; kids = N["children"]
        assets = {k: [] for k in range(nb)}
        for e in ctx["active_ev"]:
            assets[e["bus"]].append(("ev", e))
        for b in ctx["bess"]:
            assets[b["bus"]].append(("b", b))
        order = N["topo"]            # buses from leaves to root
        for t in ctx["T"]:
            sh = N["shape"][t % 48]
            P, v = {}, {}
            for j in range(1, nb):
                P[j] = pulp.LpVariable(f"Pl_{j}_{t}", -10, 10)
                v[j] = pulp.LpVariable(f"v_{j}_{t}", 0.5, 1.2)
            for j in range(1, nb):
                terms = []
                for kind, a in assets[j]:
                    if kind == "ev":
                        lo, hi = a["_window"]
                        if lo <= t < hi:
                            terms += [(ctx["Pch_ev"][a["id"], t], 1e-3), (ctx["Pdis_ev"][a["id"], t], -1e-3)]
                    else:
                        terms += [(ctx["Pch_b"][a["id"], t], 1e-3), (ctx["Pdis_b"][a["id"], t], -1e-3)]
                for c in kids[j]:
                    terms.append((P[c], 1.0))
                prob += P[j] == pulp.LpAffineExpression(terms) + LAM * N["Pn"][j] * sh
                li = lof[j]
                Ql = LAM * N["Qsub"][j] * sh
                vp = 1.0 if par[j] == 0 else v[par[j]]
                prob += v[j] == vp - 2 * (N["r"][li] * P[j] + N["x"][li] * Ql)
                if self.voltage:
                    prob += v[j] >= VMIN ** 2
                if self.lines:      # 2% margin for the losses neglected by LinDistFlow
                    prob += P[j] <= LOSS_MARGIN * N["cap"][li]
                    prob += P[j] >= -LOSS_MARGIN * N["cap"][li]


def check_ac(res):
    """Full AC power flow for every step of the committed schedule: lowest bus voltage, highest line loading
    (|P| relative to the line limit), number of steps violating VMIN and line limits."""
    import pandapower as pp
    N = _net(); import copy; net = copy.deepcopy(N["net"])
    nb = N["nb"]
    vmins, loads = [], []
    for t in range(96):
        P = LAM * N["Pn"] * N["shape"][t % 48]; Q = LAM * N["Qn"] * N["shape"][t % 48]
        P = P.copy()
        for e in res["evs"]:
            P[e["bus"]] += 1e-3 * (res["committed"]["Pch_ev"].get((e["id"], t), 0.0) - res["committed"]["Pdis_ev"].get((e["id"], t), 0.0))
        for b in res["bess"]:
            P[b["bus"]] += 1e-3 * (res["committed"]["Pch_b"].get((b["id"], t), 0.0) - res["committed"]["Pdis_b"].get((b["id"], t), 0.0))
        net.load.drop(net.load.index, inplace=True)
        for k in range(1, nb):
            pp.create_load(net, k, p_mw=P[k], q_mvar=Q[k])
        pp.runpp(net, numba=False)
        vmins.append(float(net.res_bus.vm_pu.min()))
        loads.append(max(abs(net.res_line.p_from_mw[li]) / N["cap"][li] for li in N["lines"]))
    vmins, loads = np.array(vmins), np.array(loads)
    return dict(ac_vmin=float(vmins.min()), ac_v_viol_steps=int((vmins < VMIN - 1e-4).sum()),
                ac_max_line_loading=float(loads.max()), ac_line_viol_steps=int((loads > 1.0 + 1e-4).sum()))
