"""M4: EV-margin policies with BESS derating switched off for every variant (cost differences then come from EV
margins only). Same detector for graded vs binary (Transformer; CUSUM), detector-free fixed margin, equal tuning
budget of four margin settings, tuned on validation seeds 21-40 and evaluated on test seeds 1-20 (R2.1, R2.6, R4.8)."""
from exp21 import TEST, VAL, MODES


def tasks():
    T = []
    for mode, mc in MODES.items():
        for seeds, split in [(VAL, "val"), (TEST, "test")]:
            for b in [0.03, 0.05, 0.08, 0.12]:
                nd = dict(mc, ablation=dict(bess_derate=False, reconstruction=False))
                T += [("M4", f"{mode}|{split}|Transformer graded|{b}", "REB-S", s, dict(nd, resp="identity", buffer=b)) for s in seeds]
                T += [("M4", f"{mode}|{split}|Transformer binary|{b}", "REB-S", s, dict(nd, resp="binary", buffer=b)) for s in seeds]
                T += [("M4", f"{mode}|{split}|CUSUM graded|{b}", "B2+BD", s, dict(mc, reactive_mode="graded", reactive_margin=b, reactive_derate=0.0)) for s in seeds]
                T += [("M4", f"{mode}|{split}|CUSUM binary|{b}", "B2+BD", s, dict(mc, reactive_mode="binary", reactive_margin=b, reactive_derate=0.0)) for s in seeds]
                T += [("M4", f"{mode}|{split}|Fixed (no detector)|{b}", "Fixed+BD", s, dict(mc, fixed_margin=b, fixed_derate=0.0)) for s in seeds]
    return T
