"""Threat-model experiments (R1.6, R2.2, R4.3-R4.5, R5.2, R5.3, R3.6)."""
from exp21 import TEST, MODES
SHAPES = [("random walk, damage-directed", dict(shape="rw", sign="pos")),
          ("ramp, random sign", dict(shape="ramp")),
          ("ramp, damage-directed", dict(shape="ramp", sign="pos")),
          ("slow ramp, damage-directed", dict(shape="slow", sign="pos")),
          ("sinusoid", dict(shape="sine")),
          ("abrupt step, damage-directed", dict(shape="step", sign="pos")),
          ("pulses, damage-directed", dict(shape="pulse", sign="pos")),
          ("short windows 2-6 h", dict(dur=(4, 12))),
          ("variable windows 4-30 h", dict(dur=(8, 60))),
          ("rate-limited reset", dict(reset="ramp")),
          ("SoC spoofing only", dict(target="soc")),
          ("departure injection only", dict(target="dep")),
          ("late departure injection", dict(tau="late")),
          ("ramp + late injection", dict(shape="ramp", sign="pos", tau="late"))]


def tasks():
    T = []
    for mode, mc in MODES.items():
        for name, X in SHAPES:
            for lab in ["B1", "B2+BD", "REB-S"]:
                T += [("T1", f"{mode}, {name}", lab, s, dict(mc, attack=X)) for s in TEST]
        for dm in [0.06, 0.10]:
            A = dict(delta_max=dm, ddelta_max=dm / 4)
            for lab in ["B1", "B2+BD", "REB-S"]:
                T += [("T2", f"{mode}, adaptive, dmax {dm}", lab, s, dict(mc, A=A, adaptive="whitebox")) for s in TEST]
            T += [("T2", f"{mode}, adaptive, dmax {dm}, hybrid", "REB-S", s, dict(mc, A=A, adaptive="whitebox", detector="hybrid")) for s in TEST]
            T += [("T2", f"{mode}, adaptive, dmax {dm}, LSTM", "REB-S", s, dict(mc, A=A, adaptive="whitebox", det="lstm", thr=0.405)) for s in TEST]
            T += [("T2", f"{mode}, in-family, dmax {dm}, hybrid", "REB-S", s, dict(mc, A=A, detector="hybrid")) for s in TEST]
        late = dict(tau="late")
        for lab in ["B1", "B2+BD", "REB-S"]:
            T += [("T3", f"{mode}, late injection (reference)", lab, s, dict(mc, attack=late)) for s in TEST]
        for cn in [2, 4]:
            for lab in ["B2+BD", "REB-S"]:
                T += [("T3", f"{mode}, nominal compromised {cn}", lab, s, dict(mc, attack=late, coord_nominal=cn)) for s in TEST]
                T += [("T3", f"{mode}, nominal compromised {cn} + cross-check", lab, s, dict(mc, attack=late, coord_nominal=cn, prior=2)) for s in TEST]
        for lab in ["B2+BD", "REB-S"]:
            T += [("T3", f"{mode}, cross-check, no compromise", lab, s, dict(mc, attack=late, prior=2)) for s in TEST]
            T += [("T3", f"{mode}, cross-check, no attack", lab, s, dict(mc, A=dict(delta_max=0), prior=2)) for s in TEST]
        T += [("T3", f"{mode}, no attack", lab, s, dict(mc, A=dict(delta_max=0))) for lab in ["B2+BD", "REB-S"] for s in TEST]
    return T
