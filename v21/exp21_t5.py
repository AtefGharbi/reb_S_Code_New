"""T5: recommended configuration under the realistic plant and the combined stress case (R1.4, R2.5, R4.6, R5.5).
Policies (bounded trust, graded margin Buffer 0.08, no derating, no blending):
  REB-S-R (Transformer, h default) | REB-S-R (augmented detector, h recalibrated) | Graded CUSUM (h default) |
  Graded CUSUM (h recalibrated).  h recalibrated = 0.064 (validation seeds, benign alarm rate <= 5%)."""
import json
from exp21 import TEST, MODES
REAL = dict(PLANT=True, NOISY_ONLINE=True)
H = json.load(open("results/calib21.json"))["cusum_real"]["h"]
REC = dict(detector="hybrid", buffer=0.08, ablation=dict(bess_derate=False, reconstruction=False))
GC = dict(reactive_mode="graded", reactive_margin=0.08, reactive_derate=0.0)
POL = [("REB-S-R, Transformer, h 0.016", "REB-S", dict(REC)),
       (f"REB-S-R, augmented, h {H}", "REB-S", dict(REC, det="aug", cusum_kh=(0.001, H))),
       ("Graded CUSUM, h 0.016", "B2+BD", dict(GC)),
       (f"Graded CUSUM, h {H}", "B2+BD", dict(GC, cusum_kh=(0.001, H)))]


def tasks():
    T = []
    for mode, mc in MODES.items():
        conds = [("realistic plant, attack", dict(REAL)), ("realistic plant, no attack", dict(REAL, A=dict(delta_max=0))),
                 ("combined", dict(REAL, EPS_MAX=2, EPS_DIR="both", cdeg=0.10, cev=0.05)),
                 ("combined, late eps", dict(REAL, EPS_MAX=2, EPS_DIR="late", cdeg=0.10, cev=0.05))]
        for cn, cc in conds:
            for pn, lab, pc in POL:
                T += [("T5", f"{mode}, {cn}|{pn}", lab, s, dict(mc, **cc, **pc)) for s in TEST]
    return T
