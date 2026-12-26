# REB-S — revision 6 (V21) experiments

This folder extends the V20 code (unchanged files: `network.py`, `attacks.py`, `cusum.py`, `detector.py`,
`metrics.py`, `scheduler.py`, `simulate.py`, trained weights, `calibration.json`) with the experiments added in
response to the IEEE Access reviews. Everything runs on CPU (Python 3.12+, PuLP/CBC, PyTorch, pandapower, rainflow).

```bash
pip install pulp numpy pandas torch matplotlib scikit-learn scipy pandapower rainflow --break-system-packages
python3 regress_v20.py          # sim21 with all options off (and fallback off) reproduces the archived V20 results exactly
python3 exp21.py R M M3 M4      # corrected rolling results, mechanism isolation, equal-budget policy comparison
python3 exp21.py T T4           # out-of-distribution, adaptive and channel-compromise attacks; recommended configuration
python3 detector_aug.py         # noise-augmented Transformer (trained_aug.pt)
python3 calib21.py              # thresholds / isotonic maps / CUSUM h on VALIDATION seeds 21-40 only
python3 exp21.py P T5 T6        # realistic plant, false-alarm remedies, calibration, combined stress, model-error reserve
python3 exp21.py D S            # degradation (segment model, rainflow), larger fleets, IEEE 33-bus, measured sessions
python3 exp21.py C              # scalability timing (Table 4), one process at a time
python3 detbench21.py           # static out-of-distribution detection benchmark
python3 make_fig_policy.py      # Fig. 6 (V22 version; final: make_fig_policy_v23.py)
```

Each group writes `results/v21_<GROUP>_raw.csv` (one row per run: cost, completion, unmet energy, largest shortfall,
EFC, rainflow ageing, detection counts, solver status counts, final BESS SoC, AC power-flow checks where applicable)
and `results/v21_<GROUP>_ev.csv` (per-EV departure margin). The `results/v21_*_stats.txt` files hold the statistics
quoted in the manuscript (paired tests as in V20: exact sign-permutation test on Wilcoxon signed ranks, t-intervals).

## Files
- `scheduler21.py` – MILP; identical to V20 by default; adds solver-status check with elastic fallback, terminal SoC,
  DoD-aware segment degradation, EV wear, network-constraint hook.
- `sim21.py` – simulator; identical to V20 by default (random-number order preserved); adds response policies
  (graded/binary/fixed/score maps/graded CUSUM/hybrid), attack variants and the adaptive attacker (`attacks21.py`),
  realistic plant, legitimate extensions and early departures, compromised nominal channel and cross-check,
  model-error reserve.
- `netw.py` – IEEE 33-bus LinDistFlow constraints (branch-flow form), mixed fleet, AC power-flow check (pandapower).
- `prep_paloalto.py`, `palo.py`, `data/paloalto.json` – measured City of Palo Alto charging sessions and the
  history-based nominal departure estimate. Source data: City of Palo Alto open data portal, "Electric Vehicle Charging
  Station Usage (July 2011 – Dec 2020)"; the copy used here is `stations.csv` from github.com/angiejwkim/EV-charging-analysis.
- `exp21*.py` – experiment groups; `runner.py` – shared task runner; `stats21.py` – statistics helpers.

## Important correction relative to V20
V20 committed the solver output without checking its status. Under re-optimization every 2 h, 6–9% of first solves
are infeasible for the believed state (for every scheduler). V21 re-solves such cases with elastic departure
constraints. All rolling results were recomputed; two-stage results of the main benchmark are unchanged (no infeasible solves there).

## Portability fixes (merged revision, 28 Nov 2026)
No experiment, model or result changed. The package previously depended on files outside this folder:
- `stats21.py` loaded the V20 statistics helpers from an absolute path; `stats_revision.py` (unchanged from V20) is
  now included and loaded from this folder.
- `regress_v20.py` read the archived V20 results from an absolute path; the two archived files it compares against
  (`table2_raw.csv`, `v20_all_raw.csv`) are now in `v20_results/` (override with the `V20_RESULTS` environment
  variable), and the number of worker processes can be set with `NPROC`.
- `queue*.sh` now run from the folder they are in instead of a fixed path.

## Control experiments added for manuscript V23 (group W, 26 Dec 2026)
```bash
python3 exp21.py W        # 1,240 runs
python3 stats_w.py        # results/v21_W_stats.txt
python3 make_fig1_v23.py; python3 make_fig2_v23.py; python3 make_fig_policy_v23.py
```
- W1: CUSUM alarm latched after the first alarm (`reactive_latch=True`), tuned on seeds 21-40, tested on 1-20 (Table 6, Fig. 6).
- W2: fixed 0.08 reserve in the realistic plant (Table 10).
- W3, W4: ramp and adaptive attacks against the recommended configuration (Table 11).
- W5: history-based cross-check on the measured Palo Alto sessions (`prior="history"`; Section VII-I).

`sim21.py` gained the two options named above; with both off, `regress_v20.py` gives the same output as before the change.
Group W was run with PyTorch 2.16.0. With that version, `regress_v20.py` reports small differences from the archive in four
Transformer/LSTM cases (individual rolling runs can differ by one EV); all cases without a learned detector match to round-off.
Group M3 is an earlier equal-budget run with derating and blending on; group M4 (Table 6) supersedes it.

## Manuscript V24 (main paper + supplementary file)
Table, figure and section numbers above refer to V24. No experiment or result changed. `make_fig_trust_v24.py` draws the
new Fig. 4 from the archived results (`../results/tau_cap_sweep_raw.csv`, `eps_*_raw.csv`, and `results/v21_R_raw.csv`).

| Main paper | Results | | Supplementary file | Results |
|---|---|---|---|---|
| Tables 2-3 | V20 main runs | | Tables S3-S9, S14 | V20 runs (see the root README) |
| Table 4 | group C | | Table S10 | `detbench21.py` |
| Table 5 | groups R, M | | Tables S11-S13, S15 | groups R, M |
| Tables 6-7, Fig. 6 | groups M4, W | | Table S16 | groups T, T4 |
| Tables 8-9 | groups T, T4 | | Table S17 | group P |
| Tables 10-11 | groups P, T6, W | | Table S18 | group D |
| Table 12 | group S | | | |
| Table 13 | group D | | | |
