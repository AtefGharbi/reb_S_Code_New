"""
MILP scheduler for REB-S, revision-6 version (V21).

With all options at their defaults this builds exactly the same model, in the
same order, as scheduler.py (V20), so every V20 result is reproduced. Options:

  terminal_soc   : dict bess_id -> minimum SoC at the end of the solve window
                   (terminal BESS SoC constraint, Reviewer 1, comment 5).
  deg_model      : "linear" (eq. (6), default) or "segment": depth-of-discharge-aware
                   piecewise-linear cycle-ageing cost (SoC split into J equal segments,
                   marginal cost increasing with depth; Xu et al. style), used for the
                   degradation study (R4.12, R5.6).
  seg_cost       : list of J marginal costs (SAR per kWh discharged) for deg_model="segment".
  ev_wear        : SAR per kWh of EV discharge (V2G wear), deducted from V2G revenue.
  extra          : callable(prob, ctx) adding constraints (network model, Supplementary Section S9).
  elastic_on_fail: if the MILP is not solved to optimality, re-solve with elastic
                   departure constraints (penalised shortfall slack) and report it.
Returns the V20 dictionary plus 'status', 'fallback', 'status_first'.
"""
import time
import pulp
from network import ETA_CH, ETA_DIS, PEAK_WEIGHT

ELASTIC_PENALTY = 50.0   # SAR per kWh of planned departure shortfall in the fallback model


def _build(evs, bess, price, v2g, base_load, t0, t_end, init_soc_ev, init_soc_bess, dep_req_ev,
           feeder_max, station_max, dt, bess_derate, terminal_soc, deg_model, seg_cost, ev_wear,
           extra, elastic):
    T = list(range(t0, t_end))
    prob = pulp.LpProblem("REBS_window", pulp.LpMinimize)
    Pch_ev, Pdis_ev, soc_ev = {}, {}, {}
    Pch_b, Pdis_b, soc_b = {}, {}, {}
    bess_derate = bess_derate or {}
    active_ev = [e for e in evs if e["arrival"] < t_end and e["departure"] > t0]
    u_ev, slack = {}, {}
    for e in active_ev:
        i = e["id"]
        lo, hi = max(t0, e["arrival"]), min(t_end, e["departure"])
        soc_ev[i, lo] = init_soc_ev[i]
        for t in range(lo, hi):
            u_ev[i, t] = pulp.LpVariable(f"u_ev_{i}_{t}", cat="Binary")
            Pch_ev[i, t] = pulp.LpVariable(f"Pch_ev_{i}_{t}", 0, e["p_max_kw"])
            Pdis_ev[i, t] = pulp.LpVariable(f"Pdis_ev_{i}_{t}", 0, e["p_max_kw"])
            prob += Pch_ev[i, t] <= u_ev[i, t] * e["p_max_kw"]
            prob += Pdis_ev[i, t] <= (1 - u_ev[i, t]) * e["p_max_kw"]
            soc_ev[i, t + 1] = pulp.LpVariable(f"soc_ev_{i}_{t+1}", e["soc_min"], e["soc_max"])
            prob += soc_ev[i, t + 1] == soc_ev[i, t] + \
                (ETA_CH * Pch_ev[i, t] - Pdis_ev[i, t] / ETA_DIS) * dt / e["cap_kwh"]
        if elastic:
            slack[i] = pulp.LpVariable(f"short_{i}", 0)
            prob += soc_ev[i, hi] + slack[i] >= dep_req_ev.get(i, e["soc_dep_min_true"])
        else:
            prob += soc_ev[i, hi] >= dep_req_ev.get(i, e["soc_dep_min_true"])
        e["_window"] = (lo, hi)

    u_b = {}
    seg = {}
    for bunit in bess:
        b = bunit["id"]
        soc_b[b, t0] = init_soc_bess[b]
        derate = bess_derate.get(b, 0.0)
        for t in T:
            u_b[b, t] = pulp.LpVariable(f"u_b_{b}_{t}", cat="Binary")
            Pch_b[b, t] = pulp.LpVariable(f"Pch_b_{b}_{t}", 0, bunit["p_max_kw"])
            Pdis_b[b, t] = pulp.LpVariable(f"Pdis_b_{b}_{t}", 0, bunit["p_max_kw"] * (1 - derate))
            prob += Pch_b[b, t] <= u_b[b, t] * bunit["p_max_kw"]
            prob += Pdis_b[b, t] <= (1 - u_b[b, t]) * bunit["p_max_kw"] * (1 - derate)
            soc_b[b, t + 1] = pulp.LpVariable(f"soc_b_{b}_{t+1}", bunit["soc_min"], bunit["soc_max"])
            prob += soc_b[b, t + 1] == soc_b[b, t] + \
                (ETA_CH * Pch_b[b, t] - Pdis_b[b, t] / ETA_DIS) * dt / bunit["cap_kwh"]
        if terminal_soc is not None and b in terminal_soc:
            prob += soc_b[b, t_end] >= terminal_soc[b]
        if deg_model == "segment":
            # Depth-of-discharge-aware segment model: the usable SoC range is split into J equal
            # segments; segment j holds energy e_j in [0, E/J]; discharging from deeper segments
            # (lower SoC) has a higher marginal cost, so the convex cost makes the optimiser use
            # shallow segments first without extra binaries.
            J = len(seg_cost)
            E = (bunit["soc_max"] - bunit["soc_min"]) * bunit["cap_kwh"]
            e0 = max(0.0, (init_soc_bess[b] - bunit["soc_min"]) * bunit["cap_kwh"])
            # initial fill: shallow (top) segments are the last ones filled from the bottom
            fill = []
            rem = e0
            for j in range(J):          # j = 0 is the deepest (bottom) segment
                f = min(E / J, rem); fill.append(f); rem -= f
            for j in range(J):
                seg[b, j, t0] = fill[j]
                for t in T:
                    seg[b, j, "c", t] = pulp.LpVariable(f"sc_{b}_{j}_{t}", 0)
                    seg[b, j, "d", t] = pulp.LpVariable(f"sd_{b}_{j}_{t}", 0)
                    seg[b, j, t + 1] = pulp.LpVariable(f"se_{b}_{j}_{t+1}", 0, E / J)
                    prob += seg[b, j, t + 1] == seg[b, j, t] + seg[b, j, "c", t] - seg[b, j, "d", t]
            for t in T:
                prob += pulp.lpSum(seg[b, j, "c", t] for j in range(J)) == ETA_CH * Pch_b[b, t] * dt
                prob += pulp.lpSum(seg[b, j, "d", t] for j in range(J)) == Pdis_b[b, t] / ETA_DIS * dt

    Ppeak = pulp.LpVariable("Ppeak", 0, feeder_max)
    grid = {}
    for t in T:
        grid_import = base_load[t] \
            + pulp.lpSum(Pch_ev[e["id"], t] - Pdis_ev[e["id"], t]
                          for e in active_ev if e["_window"][0] <= t < e["_window"][1]) \
            + pulp.lpSum(Pch_b[b["id"], t] - Pdis_b[b["id"], t] for b in bess)
        grid[t] = grid_import
        prob += grid_import <= feeder_max
        prob += Ppeak >= grid_import
        prob += pulp.lpSum(Pch_ev[e["id"], t] for e in active_ev
                            if e["_window"][0] <= t < e["_window"][1]) <= station_max

    energy_cost = pulp.lpSum(
        price[t] * Pch_ev[e["id"], t] * dt
        for e in active_ev for t in range(*e["_window"])
    ) + pulp.lpSum(
        price[t] * (Pch_b[b["id"], t] - Pdis_b[b["id"], t]) * dt
        for b in bess for t in T
    )
    v2g_revenue = pulp.lpSum(
        (v2g[t] - ev_wear) * Pdis_ev[e["id"], t] * dt
        for e in active_ev for t in range(*e["_window"])
    )
    if deg_model == "segment":
        J = len(seg_cost)
        degr_cost = pulp.lpSum(seg_cost[j] * seg[b["id"], j, "d", t] for b in bess for j in range(J) for t in T)
    else:
        degr_cost = pulp.lpSum(
            b["degr_coeff"] * (Pch_b[b["id"], t] + Pdis_b[b["id"], t]) * dt
            for b in bess for t in T
        )
    obj = energy_cost - v2g_revenue + degr_cost + PEAK_WEIGHT * Ppeak
    if elastic:
        obj = obj + pulp.lpSum(ELASTIC_PENALTY * slack[e["id"]] * e["cap_kwh"] for e in active_ev)
    ctx = dict(T=T, active_ev=active_ev, bess=bess, Pch_ev=Pch_ev, Pdis_ev=Pdis_ev, Pch_b=Pch_b,
               Pdis_b=Pdis_b, base=base_load, dt=dt, grid=grid)
    if extra is not None:
        extra(prob, ctx)
    prob += obj
    return prob, dict(Pch_ev=Pch_ev, Pdis_ev=Pdis_ev, Pch_b=Pch_b, Pdis_b=Pdis_b, soc_b=soc_b,
                      active_ev=active_ev, T=T, slack=slack)


def solve_window(evs, bess, price, v2g, base_load, t0, t_end,
                 init_soc_ev, init_soc_bess, dep_req_ev,
                 feeder_max, station_max, dt, bess_derate=None, terminal_soc=None,
                 deg_model="linear", seg_cost=None, ev_wear=0.0, extra=None, elastic_on_fail=True):
    t_start_wall = time.time()
    args = (evs, bess, price, v2g, base_load, t0, t_end, init_soc_ev, init_soc_bess, dep_req_ev,
            feeder_max, station_max, dt, bess_derate, terminal_soc, deg_model, seg_cost, ev_wear, extra)
    prob, V = _build(*args, elastic=False)
    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    status_first = pulp.LpStatus[prob.status]
    fallback = False
    if status_first != "Optimal" and elastic_on_fail:
        prob, V = _build(*args, elastic=True)
        prob.solve(pulp.PULP_CBC_CMD(msg=False))
        fallback = True
    solve_time = time.time() - t_start_wall
    active_ev, T = V["active_ev"], V["T"]
    val = lambda x: (x.value() or 0.0)
    out = dict(
        Pch_ev={(e["id"], t): val(V["Pch_ev"][e["id"], t]) for e in active_ev for t in range(*e["_window"])},
        Pdis_ev={(e["id"], t): val(V["Pdis_ev"][e["id"], t]) for e in active_ev for t in range(*e["_window"])},
        Pch_b={(b["id"], t): val(V["Pch_b"][b["id"], t]) for b in bess for t in T},
        Pdis_b={(b["id"], t): val(V["Pdis_b"][b["id"], t]) for b in bess for t in T},
        status=pulp.LpStatus[prob.status], status_first=status_first, fallback=fallback,
        planned_short={i: val(s) for i, s in V["slack"].items()},
        solve_time=solve_time, active_ev_ids=[e["id"] for e in active_ev],
        windows={e["id"]: e["_window"] for e in active_ev})
    return out
