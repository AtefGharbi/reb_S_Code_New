"""X: additional experiments for the final V24 revision (exploratory).
X1 finer margin grid (0.03-0.12 SoC in steps of 0.01, together with groups M4 and W1) for all six EV-margin policies
X2 stress tests of Table 8 with an equal maximum margin of 0.08: resetting CUSUM alarm, latched alarm, fixed reserve
X3 margin-aware attacker without the stealth constraint, exact and realistic plant
X4 recommended configuration and graded CUSUM on larger fleets, the 33-bus feeder, measured sessions and the other
   degradation models, with the resetting 0.08 alarm as equal-margin reference"""
import json
from exp21 import TEST, VAL, MODES
from exp21_t import SHAPES
import exp21_s, exp21_d
REAL = dict(PLANT=True, NOISY_ONLINE=True)
H = json.load(open("results/calib21.json"))["cusum_real"]["h"]
ND = dict(ablation=dict(bess_derate=False, reconstruction=False))
GC = dict(reactive_mode="graded", reactive_margin=0.08, reactive_derate=0.0)
REC = dict(detector="hybrid", buffer=0.08, **ND)
BIN = dict(reactive_margin=0.08, reactive_derate=0.0)
LAT = dict(BIN, reactive_latch=True)
FIX = dict(fixed_margin=0.08, fixed_derate=0.0)


def tasks():
    T = []
    for mode, mc in MODES.items():
        for seeds, split in [(VAL, "val"), (TEST, "test")]:
            for b in [0.04, 0.06, 0.07, 0.09, 0.10, 0.11]:
                for name, lab, cfg in [
                        ("Transformer graded", "REB-S", dict(ND, buffer=b)),
                        ("Transformer binary", "REB-S", dict(ND, resp="binary", buffer=b)),
                        ("CUSUM graded", "B2+BD", dict(GC, reactive_margin=b)),
                        ("CUSUM binary", "B2+BD", dict(BIN, reactive_margin=b)),
                        ("CUSUM binary latched", "B2+BD", dict(LAT, reactive_margin=b)),
                        ("Fixed (no detector)", "Fixed+BD", dict(FIX, fixed_margin=b))]:
                    T += [("X1", f"{mode}|{split}|{name}|{b}", lab, s, dict(mc, **cfg)) for s in seeds]
        conds = [(n, dict(attack=X)) for n, X in SHAPES] + \
                [(f"adaptive, dmax {d}", dict(A=dict(delta_max=d, ddelta_max=d / 4), adaptive="whitebox")) for d in [0.06, 0.10]]
        for name, cc in conds:
            for pn, lab, cfg in [("CUSUM binary", "B2+BD", BIN), ("CUSUM binary latched", "B2+BD", LAT), ("Fixed+BD", "Fixed+BD", FIX)]:
                T += [("X2", f"{mode}, {name}|{pn}", lab, s, dict(mc, **cc, **cfg)) for s in TEST]
        for d in [0.06, 0.10]:
            ak = dict(A=dict(delta_max=d, ddelta_max=d / 4), adaptive="margin")
            for pn, lab, cfg in [("REB-S-R", "REB-S", REC), ("Graded CUSUM", "B2+BD", GC), ("Fixed+BD 0.08", "Fixed+BD", FIX)]:
                T += [("X3", f"{mode}|exact plant, {d}|{pn}", lab, s, dict(mc, **ak, **cfg)) for s in TEST]
            for pn, lab, cfg in [("REB-S-R (augmented) + m0 0.03", "REB-S", dict(REC, det="aug", cusum_kh=(0.001, H), base_margin=0.03)),
                                 ("Graded CUSUM + m0 0.03", "B2+BD", dict(GC, cusum_kh=(0.001, H), base_margin=0.03)),
                                 ("Fixed+BD 0.08", "Fixed+BD", FIX)]:
                T += [("X3", f"{mode}|realistic plant, {d}|{pn}", lab, s, dict(mc, **REAL, **ak, **cfg)) for s in TEST]
    for e, c, lab, s, cfg in exp21_s.tasks() + exp21_d.tasks():
        if lab != "REB-S" or e not in ("S1", "S2", "S4", "D1") or "aggregate only" in c or "tau_cap" in c:
            continue
        T.append(("X4", f"{c}|REB-S-R", "REB-S", s, dict(cfg, **REC)))
        T.append(("X4", f"{c}|Graded CUSUM", "B2+BD", s, dict(cfg, **GC)))
        if e != "S4":
            T.append(("X4", f"{c}|CUSUM binary", "B2+BD", s, dict(cfg, **BIN)))
    return T
