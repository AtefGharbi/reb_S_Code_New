"""V21 experiment driver. Usage: python3 exp21.py GROUP [GROUP ...]
Each group writes results/v21_<GROUP>_raw.csv (one row per run) and results/v21_<GROUP>_ev.csv (per EV).
Moderate joint attack (delta_max 0.06, 0.015/step, 40% coverage, tau_max 2 h), 10 EV / 2 BESS unless stated.
Test seeds 1-20; validation seeds 21-40 (used only to tune response parameters in group M3)."""
import os, sys, itertools, json
import numpy as np, pandas as pd
from multiprocessing import Pool
import runner as R

ROLL = R.ROLL
TEST = list(range(1, 21))
VAL = list(range(21, 41))
MODES = {"two-stage": {}, "rolling": dict(CHECKPOINTS=ROLL)}


def G_R():
    """Corrected rolling results (elastic fallback) replacing V20 Tables 10-13 rolling rows."""
    T = []
    r = dict(CHECKPOINTS=ROLL)
    for lab in ["Nominal", "B1", "B2", "B2+BD", "REB-S"]:
        T += [("R0", "rolling", lab, s, r) for s in TEST]
    for d, e in itertools.product(["both", "late", "early"], [1, 2, 4]):
        for lab in ["B2+BD", "REB-S"]:
            T += [("R1", f"rolling, {d} eps {e}", lab, s, dict(r, EPS_MAX=e, EPS_DIR=d)) for s in TEST]
    for name, ab in [("eq11 off", dict(risk_margin=False)), ("eq13 off", dict(reconstruction=False)),
                     ("eq11+eq13 off", dict(risk_margin=False, reconstruction=False)),
                     ("eq14 off", dict(robust_departure=False)),
                     ("EV margin off", dict(ev_margin=False)), ("BESS derating off", dict(bess_derate=False)),
                     ("EV margin off, eq13 off", dict(ev_margin=False, reconstruction=False)),
                     ("BESS derating off, eq13 off", dict(bess_derate=False, reconstruction=False))]:
        T += [("R2", f"rolling, {name}", "REB-S", s, dict(r, ablation=ab)) for s in TEST]
        if name in ("eq11 off", "eq11+eq13 off"):
            T += [("R2", f"rolling, {name}, no attack", "REB-S", s, dict(r, ablation=ab, A=dict(delta_max=0))) for s in TEST]
    T += [("R2", "rolling, no attack", "REB-S", s, dict(r, A=dict(delta_max=0))) for s in TEST]
    for c in [0.025, 0.05, 0.10, 0.15]:
        for lab in ["B1", "B2+BD", "REB-S"]:
            T += [("R3", f"rolling, cdeg {c}", lab, s, dict(r, cdeg=c)) for s in TEST]
    for c in [0.05, 0.10]:
        for lab in ["B1", "B2+BD", "REB-S"]:
            T += [("R3", f"rolling, cev {c}", lab, s, dict(r, cev=c)) for s in TEST]
    T += [("R4", "rolling, LSTM", "REB-S", s, dict(r, det="lstm", thr=0.405)) for s in TEST]
    for lab in ["B2", "B2+BD", "REB-S"]:
        T += [("R4", "rolling, mismatch", lab, s, dict(r, MISMATCH=True)) for s in TEST]
        T += [("R4", "rolling, mismatch + noise", lab, s, dict(r, MISMATCH=True, NOISY_ONLINE=True)) for s in TEST]
    T += [("R4", "rolling, mismatch, LSTM", "REB-S", s, dict(r, MISMATCH=True, det="lstm", thr=0.405)) for s in TEST]
    T += [("R4", "rolling, disconnect", lab, s, dict(r, DISCONNECT=True)) for lab in ["B1", "B2+BD", "REB-S"] for s in TEST]
    return T


def G_M():
    """Mechanism isolation (R1.1, R2.6, R4.8) and terminal SoC (R1.5), both scheduling modes."""
    T = []
    for mode, mc in MODES.items():
        for m, k in itertools.product([0.03, 0.05, 0.08, 0.12], [0.3, 0.6]):
            T += [("M1", f"{mode}, B2+BD margin {m} derate {k}", "B2+BD", s,
                   dict(mc, reactive_margin=m, reactive_derate=k)) for s in TEST]
        for m, k in itertools.product([0.02, 0.03, 0.05, 0.08], [0.0, 0.3]):
            T += [("M2", f"{mode}, fixed margin {m} derate {k}", "Fixed+BD", s,
                   dict(mc, fixed_margin=m, fixed_derate=k)) for s in TEST]
        for lab in ["B1", "B2+BD", "REB-S"]:
            T += [("M5", f"{mode}, terminal SoC", lab, s, dict(mc, terminal=True)) for s in TEST]
        if mode == "two-stage":
            T += [("M0", "two-stage", lab, s, {}) for lab in ["Nominal", "B1", "B2", "B2+BD", "REB-S"] for s in TEST]
    return T


def G_M3():
    """Binary vs graded response with the same detector and an equal tuning budget (4 settings each),
    tuned on validation seeds 21-40 and evaluated on test seeds 1-20 (R2.6)."""
    T = []
    for mode, mc in MODES.items():
        for seeds, split in [(VAL, "val"), (TEST, "test")]:
            for b in [0.03, 0.05, 0.08, 0.12]:
                T += [("M3", f"{mode}|{split}|Transformer binary|{b}", "REB-S", s, dict(mc, resp="binary", buffer=b)) for s in seeds]
                T += [("M3", f"{mode}|{split}|Transformer graded|{b}", "REB-S", s, dict(mc, resp="identity", buffer=b)) for s in seeds]
                T += [("M3", f"{mode}|{split}|CUSUM binary|{b}", "B2+BD", s, dict(mc, reactive_mode="binary", reactive_margin=b, reactive_derate=0.6)) for s in seeds]
                T += [("M3", f"{mode}|{split}|CUSUM graded|{b}", "B2+BD", s, dict(mc, reactive_mode="graded", reactive_margin=b, reactive_derate=0.6)) for s in seeds]
                T += [("M3", f"{mode}|{split}|Fixed (no detector)|{b}", "Fixed+BD", s, dict(mc, fixed_margin=b, fixed_derate=0.0)) for s in seeds]
    return T


GROUPS = dict(R=G_R, M=G_M, M3=G_M3)


def run(group, tasks, nproc=2):
    print(group, len(tasks), "runs", flush=True)
    rows, evs = [], []
    with Pool(nproc, initializer=R.init) as p:
        for i, (row, pe) in enumerate(p.imap_unordered(R.task, tasks, chunksize=2)):
            rows.append(row); evs += pe
            if i % 200 == 0:
                print(group, i, flush=True)
    pd.DataFrame(rows).sort_values(["experiment", "condition", "method", "seed"]).to_csv(f"results/v21_{group}_raw.csv", index=False)
    pd.DataFrame(evs).to_csv(f"results/v21_{group}_ev.csv", index=False)
    print(group, "done", flush=True)


if __name__ == "__main__":
    import importlib
    for g in sys.argv[1:]:
        if g in GROUPS:
            run(g, GROUPS[g]())
        else:
            mod = importlib.import_module("exp21_" + g.lower())
            run(g, mod.tasks(), nproc=1 if g == "C" else 2)
