"""T4: recommended configuration under the stress tests. Policies (both with bounded departure trust, graded EV
margin Buffer = 0.08, no BESS derating, no state blending):
  'REB-S-R'      : graded margin driven by the hybrid score max(Transformer score, CUSUM statistic / h)
  'Graded CUSUM' : graded margin driven by the CUSUM statistic alone (B2+BD with graded response)
Conditions: in-family moderate attack, the 14 shapes of group T1, and the adaptive attacker (dmax 0.06, 0.10)."""
from exp21 import TEST, MODES
from exp21_t import SHAPES
REC = dict(detector="hybrid", buffer=0.08, ablation=dict(bess_derate=False, reconstruction=False))
GC = dict(reactive_mode="graded", reactive_margin=0.08, reactive_derate=0.0)


def tasks():
    T = []
    for mode, mc in MODES.items():
        conds = [("in-family", {})] + [(n, dict(attack=X)) for n, X in SHAPES] + \
                [(f"adaptive, dmax {dm}", dict(A=dict(delta_max=dm, ddelta_max=dm / 4), adaptive="whitebox")) for dm in [0.06, 0.10]] + \
                [("no attack", dict(A=dict(delta_max=0)))]
        for name, cc in conds:
            T += [("T4", f"{mode}, {name}|REB-S-R", "REB-S", s, dict(mc, **REC, **cc)) for s in TEST]
            T += [("T4", f"{mode}, {name}|Graded CUSUM", "B2+BD", s, dict(mc, **GC, **cc)) for s in TEST]
    return T
