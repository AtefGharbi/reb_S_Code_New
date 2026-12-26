"""C: scalability timing with a single worker and no other load (multi-seed; REB-S, two-stage, moderate attack)."""
import exp21_d as D
def tasks():
    return [t for t in D.tasks() if t[0] == "C1"]
