"""T6: model-error reserve under the realistic plant (R1.4, R2.5, R4.6, R5.5). A fixed base reserve m0 is added to every
EV's target (all policies), sized for model uncertainty; the attack response comes on top of it.
Policies: B1 + m0; B2+BD + m0; Fixed+BD (m0 only, no detector); graded CUSUM (h recalibrated 0.064) + m0;
REB-S-R (augmented detector, h 0.064) + m0. m0 in {0.03, 0.05}."""
import json
from exp21 import TEST, MODES
REAL = dict(PLANT=True, NOISY_ONLINE=True)
H = json.load(open("results/calib21.json"))["cusum_real"]["h"]
REC = dict(detector="hybrid", det="aug", buffer=0.08, cusum_kh=(0.001, H), ablation=dict(bess_derate=False, reconstruction=False))
GC = dict(reactive_mode="graded", reactive_margin=0.08, reactive_derate=0.0, cusum_kh=(0.001, H))


def tasks():
    T = []
    for mode, mc in MODES.items():
        conds = [("realistic plant, attack", dict(REAL)), ("realistic plant, no attack", dict(REAL, A=dict(delta_max=0))),
                 ("combined", dict(REAL, EPS_MAX=2, EPS_DIR="both", cdeg=0.10, cev=0.05))]
        for cn, cc in conds:
            for m0 in [0.03, 0.05]:
                pols = [("B1 + m0", "B1", {}), ("B2+BD + m0", "B2+BD", {}), ("Fixed+BD (m0 only)", "Fixed+BD", dict(fixed_margin=0.0, fixed_derate=0.0)),
                        ("Graded CUSUM + m0", "B2+BD", GC), ("REB-S-R (augmented) + m0", "REB-S", REC)]
                for pn, lab, pc in pols:
                    T += [("T6", f"{mode}, {cn}|{pn}|m0 {m0}", lab, s, dict(mc, **cc, **pc, base_margin=m0)) for s in TEST]
    return T
