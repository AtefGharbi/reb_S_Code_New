"""Y: experiments that close the remaining reviewer questions (exploratory; test seeds 1-20).
Y1 three levels of plant uncertainty (half, reference, double) without retuning (Reviewer 5, Comment 5)
Y2 attack onset before arrival, around arrival, and shortly before departure (Reviewer 4, Comment 5)
Y3 re-optimization every 1, 4 and 8 h, in-family attack and a ramp to 0.10 SoC (supports Section VII-K)
Charging-time shift under legitimate extensions (Reviewer 4, Comment 11): early_charging.py"""
import json
from exp21 import TEST, MODES
H = json.load(open("results/calib21.json"))["cusum_real"]["h"]
GC = dict(reactive_mode="graded", reactive_margin=0.08, reactive_derate=0.0)
REC = dict(detector="hybrid", buffer=0.08, ablation=dict(bess_derate=False, reconstruction=False))
FIX = dict(fixed_margin=0.08, fixed_derate=0.0)


def tasks():
    T = []
    for mode, mc in MODES.items():
        for ps in [0.5, 1.0, 2.0]:
            real = dict(PLANT=True, NOISY_ONLINE=True, plant_scale=ps)
            for an, ak in [("attack", {}), ("no attack", dict(A=dict(delta_max=0)))]:
                for pn, lab, cfg in [("B1", "B1", {}), ("REB-S (default)", "REB-S", {}), ("B2+BD + m0 0.03", "B2+BD", dict(base_margin=0.03)),
                                     ("Fixed+BD 0.08", "Fixed+BD", FIX),
                                     ("Graded CUSUM + m0 0.03", "B2+BD", dict(GC, cusum_kh=(0.001, H), base_margin=0.03)),
                                     ("REB-S-R + m0 0.03", "REB-S", dict(REC, det="aug", cusum_kh=(0.001, H), base_margin=0.03)),
                                     ("REB-S-R + m0 0.05", "REB-S", dict(REC, det="aug", cusum_kh=(0.001, H), base_margin=0.05))]:
                    T += [("Y1", f"{mode}|scale {ps}, {an}|{pn}", lab, s, dict(mc, **real, **ak, **cfg)) for s in TEST]
        for on, rg in [("before arrival", (0, 20)), ("around arrival", (30, 44)), ("before departure", (54, 62))]:
            for pn, lab, cfg in [("B1", "B1", {}), ("B2+BD", "B2+BD", {}), ("REB-S (default)", "REB-S", {}), ("Graded CUSUM", "B2+BD", GC), ("REB-S-R", "REB-S", REC)]:
                T += [("Y2", f"{mode}|onset {on}|{pn}", lab, s, dict(mc, attack=dict(onset=rg), **cfg)) for s in TEST]
    for k, hn in [(2, "1 h"), (8, "4 h"), (16, "8 h")]:
        for an, ak in [("in-family", {}), ("ramp 0.10", dict(A=dict(delta_max=0.10, ddelta_max=0.025), attack=dict(shape="ramp", sign="pos")))]:
            for pn, lab, cfg in [("B1", "B1", {}), ("B2+BD", "B2+BD", {}), ("REB-S (default)", "REB-S", {}), ("Graded CUSUM", "B2+BD", GC), ("REB-S-R", "REB-S", REC)]:
                T += [("Y3", f"every {hn}|{an}|{pn}", lab, s, dict(CHECKPOINTS=list(range(0, 96, k)), **ak, **cfg)) for s in TEST]
    for an in ["ramp 0.10"]:        # reference points missing from groups R, T4 and W (B1 and default REB-S under the ramp)
        for mode, mc in MODES.items():
            for pn, lab in [("B1", "B1"), ("REB-S (default)", "REB-S")]:
                T += [("Y3", f"{mode}|{an}|{pn}", lab, s, dict(mc, A=dict(delta_max=0.10, ddelta_max=0.025), attack=dict(shape="ramp", sign="pos"))) for s in TEST]
    return T
