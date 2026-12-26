"""W: control experiments added in manuscript V23 (exploratory).
W1 latched CUSUM alarm (binary margin kept after the first alarm of an asset), same tuning budget as group M4
W2 Fixed+BD 0.08 (total reserve) in the realistic plant: attack, no attack, combined stress case (Table 10)
W3 recommended configuration under ramp and adaptive attacks in the realistic plant (Table 11)
W4 undisguised ramp to delta_max = 0.10 with the exact plant (bias larger than the maximum margin)
W5 cross-check on measured Palo Alto sessions: oracle nominal estimate, history-based third estimate"""
import json
from exp21 import TEST, VAL, MODES
import palo
REAL = dict(PLANT=True, NOISY_ONLINE=True)
H = json.load(open("results/calib21.json"))["cusum_real"]["h"]
GC = dict(reactive_mode="graded", reactive_margin=0.08, reactive_derate=0.0)
REC = dict(detector="hybrid", buffer=0.08, ablation=dict(bess_derate=False, reconstruction=False))
FIX = dict(fixed_margin=0.08, fixed_derate=0.0)
RAMP = dict(shape="ramp", sign="pos")
A10 = dict(delta_max=0.10, ddelta_max=0.025)


def tasks():
    T = []
    for mode, mc in MODES.items():
        def add(e, c, lab, cfg, seeds=TEST):
            T.extend((e, f"{mode}{c}", lab, s, dict(mc, **cfg)) for s in seeds)
        for seeds, split in [(VAL, "val"), (TEST, "test")]:
            for b in [0.03, 0.05, 0.08, 0.12]:
                add("W1", f"|{split}|CUSUM binary latched|{b}", "B2+BD", dict(reactive_latch=True, reactive_margin=b, reactive_derate=0.0), seeds)
        add("W2", "|realistic plant, attack|Fixed+BD 0.08", "Fixed+BD", dict(REAL, **FIX))
        add("W2", "|realistic plant, no attack|Fixed+BD 0.08", "Fixed+BD", dict(REAL, A=dict(delta_max=0), **FIX))
        add("W2", "|combined|Fixed+BD 0.08", "Fixed+BD", dict(REAL, EPS_MAX=2, EPS_DIR="both", cdeg=0.10, cev=0.05, **FIX))
        pol = [("B2+BD + m0 0.03", "B2+BD", dict(base_margin=0.03)), ("Fixed+BD 0.08", "Fixed+BD", FIX),
               ("Graded CUSUM + m0 0.03", "B2+BD", dict(GC, cusum_kh=(0.001, H), base_margin=0.03)),
               ("REB-S-R (augmented) + m0 0.03", "REB-S", dict(REC, det="aug", cusum_kh=(0.001, H), base_margin=0.03))]
        for an, ak in [("ramp 0.06", dict(attack=RAMP)), ("ramp 0.10", dict(A=A10, attack=RAMP)),
                       ("adaptive 0.06", dict(A=dict(delta_max=0.06, ddelta_max=0.015), adaptive="whitebox"))]:
            for pn, lab, pk in pol:
                add("W3", f"|realistic plant, {an}|{pn}", lab, dict(REAL, **ak, **pk))
        for pn, lab, pk in [("B2+BD", "B2+BD", {}), ("Graded CUSUM", "B2+BD", GC), ("REB-S-R", "REB-S", REC), ("Fixed+BD 0.08", "Fixed+BD", FIX)]:
            add("W4", f"|exact plant, ramp 0.10|{pn}", lab, dict(pk, A=A10, attack=RAMP))
        for att, ak in [("attack", {}), ("no attack", dict(A=dict(delta_max=0)))]:
            for lab in ["B2+BD", "REB-S"]:
                for s in range(1, 21):
                    T.append(("W5", f"{mode}|Palo Alto, oracle nominal + history cross-check, {att}", lab, s,
                              dict(mc, n_ev=20, fleet_fn=palo.PaloFleet(s * 7, "oracle"), prior="history", **ak)))
    return T
