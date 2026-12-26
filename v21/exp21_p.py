"""Realism experiments (R1.4, R2.5, R3.3, R4.6, R4.7, R4.11, R5.5). Requires results/calib21.json (validation seeds)."""
import json
from exp21 import TEST, MODES
REAL = dict(PLANT=True, NOISY_ONLINE=True)


def tasks():
    K = json.load(open("results/calib21.json"))
    AUG = json.load(open("results/aug_calibration.json"))
    T = []
    iso = lambda tag: (K[tag]["iso_x"], K[tag]["iso_y"])
    for mode, mc in MODES.items():
        # P1 realistic plant: parameter uncertainty, tracking error, 1-step telemetry delay, noisy features
        for att, A in [("attack", {}), ("no attack", dict(delta_max=0))]:
            for lab in ["B1", "B2", "B2+BD", "REB-S"]:
                T += [("P1", f"{mode}, realistic plant, {att}", lab, s, dict(mc, A=A, **REAL)) for s in TEST]
            T += [("P1", f"{mode}, realistic plant, {att}, LSTM", "REB-S", s, dict(mc, A=A, det="lstm", thr=0.405, **REAL)) for s in TEST]
            # P2 remedies (thresholds/maps frozen on validation seeds)
            q = min(0.99, K["transformer|real"]["benign_q95"])   # saturated (1.0) under the realistic plant: capped
            T += [("P2", f"{mode}, {att}, recalibrated deadband", "REB-S", s, dict(mc, A=A, resp="deadband", thr=q, **REAL)) for s in TEST]
            T += [("P2", f"{mode}, {att}, isotonic", "REB-S", s, dict(mc, A=A, resp="isotonic", iso=iso("transformer|real"), **REAL)) for s in TEST]
            T += [("P2", f"{mode}, {att}, augmented detector", "REB-S", s, dict(mc, A=A, det="aug", thr=AUG["aug_threshold"], **REAL)) for s in TEST]
            qa = min(0.99, K["aug|real"]["benign_q95"])
            T += [("P2", f"{mode}, {att}, augmented + deadband", "REB-S", s, dict(mc, A=A, det="aug", resp="deadband", thr=qa, **REAL)) for s in TEST]
            T += [("P2", f"{mode}, {att}, CUSUM recalibrated", "B2+BD", s, dict(mc, A=A, cusum_kh=(0.001, K["cusum_real"]["h"]), **REAL)) for s in TEST]
        # P3 score calibration / transformation / gain sensitivity (exact model)
        for name, c in [("gamma 0.5", dict(gamma=0.5)), ("gamma 1.5", dict(gamma=1.5)), ("gamma 2", dict(gamma=2.0)),
                        ("power 0.5", dict(resp="power", resp_p=0.5)), ("power 2", dict(resp="power", resp_p=2.0)),
                        ("binary", dict(resp="binary")), ("deadband", dict(resp="deadband")),
                        ("isotonic", dict(resp="isotonic", iso=iso("transformer|exact")))]:
            T += [("P3", f"{mode}, Transformer, {name}", "REB-S", s, dict(mc, **c)) for s in TEST]
        for name, c in [("identity", {}), ("binary", dict(resp="binary", thr=0.405)), ("deadband", dict(resp="deadband", thr=0.405)),
                        ("isotonic", dict(resp="isotonic", iso=iso("lstm|exact")))]:
            T += [("P3", f"{mode}, LSTM, {name}", "REB-S", s, dict(mc, det="lstm", thr=0.405, **c) if "thr" not in c else dict(mc, det="lstm", **c)) for s in TEST]
        # P4 combined stress: realistic plant + symmetric +/-1 h nominal error + realistic degradation + EV wear
        comb = dict(mc, EPS_MAX=2, EPS_DIR="both", cdeg=0.10, cev=0.05, **REAL)
        for lab in ["B1", "B2+BD", "REB-S"]:
            T += [("P4", f"{mode}, combined", lab, s, comb) for s in TEST]
        T += [("P4", f"{mode}, combined, recalibrated deadband", "REB-S", s, dict(comb, resp="deadband", thr=q)) for s in TEST]
        T += [("P4", f"{mode}, combined, CUSUM recalibrated", "B2+BD", s, dict(comb, cusum_kh=(0.001, K["cusum_real"]["h"]))) for s in TEST]
        T += [("P4", f"{mode}, combined, late eps", lab, s, dict(comb, EPS_DIR="late")) for lab in ["B1", "B2+BD", "REB-S"] for s in TEST]
        # P5 legitimate extensions (30% of EVs extend by 0.5-4 h, honestly reported) and early departures
        for att, A in [("attack", {}), ("no attack", dict(delta_max=0))]:
            T += [("P5", f"{mode}, legit ext, {att}", "B1", s, dict(mc, A=A, legit_ext=(0.3, 8))) for s in TEST]
            for tc in [0, 2, 4, 8]:
                for lab in ["B2+BD", "REB-S"]:
                    T += [("P5", f"{mode}, legit ext, {att}, tau_cap {tc}", lab, s, dict(mc, A=A, legit_ext=(0.3, 8), tau_cap=tc)) for s in TEST]
            for lab in ["B1", "B2+BD", "REB-S"]:
                T += [("P5", f"{mode}, early departures, {att}", lab, s, dict(mc, A=A, early_dep=(0.2, 4))) for s in TEST]
    return T
