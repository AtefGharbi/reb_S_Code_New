"""Fleet built from measured Palo Alto sessions (data/paloalto.json); see prep_paloalto.py."""
import json, numpy as np
_D = {}


def _days():
    if "d" not in _D:
        _D["d"] = json.load(open("data/paloalto.json"))["days"]
    return _D["d"]


class PaloFleet:
    """Sessions of one test day. nominal: 'history' (independent history-based estimate) or 'oracle' (= true)."""
    def __init__(self, day_idx, nominal="history", p_kw=6.6):
        self.day_idx, self.nominal, self.p = day_idx, nominal, p_kw

    def __call__(self, n, rng):
        days = _days(); day = days[self.day_idx % len(days)]
        S = day["sessions"]
        idx = rng.choice(len(S), size=min(n, len(S)), replace=False)
        evs = []
        for k, j in enumerate(sorted(idx, key=lambda j: S[j]["arr_h"])):
            s = S[j]
            a = int(s["arr_h"] / 0.5)
            d = min(96, a + max(2, int(round(s["dwell_h"] / 0.5))))
            dh = min(96, a + max(1, int(round(s["dwell_hat"] / 0.5))))
            cap = float(rng.choice([50.0, 62.0, 75.0]))
            soc_a = float(rng.uniform(0.2, 0.5))
            emax = 0.9 * self.p * 0.95 * 0.5 * (d - a)
            E = min(s["energy"], emax)
            req = float(min(0.95, soc_a + 0.9 * E / cap))
            e = dict(id=k, arrival=a, departure=d, cap_kwh=cap, soc_arrival=soc_a, soc_dep_min_true=req,
                     p_max_kw=self.p, soc_min=0.10, soc_max=1.0)
            e["hist"] = dh          # history-based estimate, used by the cross-check with prior="history"
            if self.nominal == "history":
                e["nominal"] = dh
            evs.append(e)
        return evs
