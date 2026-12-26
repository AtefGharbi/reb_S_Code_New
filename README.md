# REB-S Simulation Code

**Numbering.** The table, figure and section numbers in the V20 part of this file refer to an earlier manuscript version.
In manuscript V25 (and V24): Appendix Table A1 = Table S1; B1 = S5; C1 = S14; D1-D2 = S6-S7; Table 3 = Table 2; Table 4 = Table 3;
Table 10 = S11; Table 11 = S12; Table 12 = Table 5; Table 13 = S13; Fig. 6 (ROC/PR) = Fig. 5. See `v21/README_V21.md` for the current map.

> **Current results are in `v21/`** (see `v21/README_V21.md`): infeasible-solve fallback, IEEE 33-bus feeder, measured
> charging sessions, stress tests, control experiments (group W), and the additional V25 experiments (groups X and Y). The rolling re-optimization results in the root `results/`
> folder (V20) are **superseded**, because infeasible solves were not checked in that version. The two-stage results still hold.

Reference implementation used to generate every table and figure in the
REB-S manuscript (Sections 6-7): a resilient MILP scheduler for joint
EV/BESS charging (explicit binary charge/discharge exclusivity), a stealthy
attack threat model, CUSUM/Isolation Forest/LSTM baselines, and a
Transformer-based detector with risk-weighted state reconstruction and
bounded-trust departure-time handling — tied together in a receding-horizon
simulation, with a full statistical validation harness (20+ seeds, paired
significance testing, two ablation studies, a tau_cap sensitivity sweep,
and a properly separated train/validation/test calibration protocol).

## IMPORTANT — synthetic data
This section describes the code in the root folder. The folder `v21/` adds the IEEE 33-bus feeder and measured City of Palo Alto
charging sessions.

`network.py` generates synthetic fleet/feeder parameters representative of
the case study described in the paper. It is NOT real utility data and NOT
a recognized public test feeder (e.g. IEEE 33-bus) or public EV mobility
dataset — this is stated explicitly in the paper (Sections 6.1-6.2, 7.12)
rather than implied. Before treating results as deployment-ready, replace
the generators in `network.py` with real feeder parameters and real fleet
mobility traces — every downstream script works unchanged.

## Files
- `network.py`          - synthetic fleet/BESS/price/feeder parameters
- `attacks.py`           - stealthy SoC-spoofing & departure-time-injection threat model (eqs. 9-10)
- `scheduler.py`         - MILP (PuLP/CBC) implementing eqs. (1)-(8) with explicit binary u_i(t)
- `cusum.py`              - CUSUM reactive baseline detector
- `detector.py`           - Transformer AND LSTM detectors: synthetic training data
                            (domain-matched to the fleet, randomized attack onset,
                            partial-history augmentation, saturation-aware residual)
- `calibrate.py`          - selects Transformer/LSTM threshold and CUSUM (k,h) on a
                            VALIDATION split only (seed 502), frozen before any test-set
                            or operational evaluation; writes `calibration.json`
- `simulate.py`           - receding-horizon simulation driver: scheduler + attacks +
                            detectors + state reconstruction (eq. 13) + bounded-trust
                            departure handling (eq. 14, with tunable tau_cap) + ablation toggles
- `metrics.py`            - operational + detection metrics (pooled confusion-matrix aggregation)
- `run_experiments.py`    - top-level script: Table 3 (20 seeds, mean+/-std, paired stats),
                            two ablation studies (joint-attack and SoC-only), tau_cap sweep,
                            intensity + coverage detection sweeps (30 seeds for coverage),
                            extended scalability (5-200 EVs, measured inference latency)
- `detection_benchmark.py` - static ROC/PR benchmark: Transformer vs. LSTM vs. Isolation
                            Forest vs. CUSUM's fixed calibrated operating point (Figure 6)
- `make_*.py`              - figure-generation scripts, one per paper figure
- `trained_detector.pt` / `trained_lstm.pt` - trained weights used for the paper's results
- `calibration.json`       - frozen validation-selected thresholds (see calibrate.py)
- `results/`               - CSV outputs from the last full run (`run_log.txt` has the
                            full console transcript, including F1 sanity-check assertions)
- `figures/`                - all figures used in the paper, at full resolution

## Reproducing the paper's results
```bash
pip install pulp numpy pandas torch matplotlib scikit-learn scipy --break-system-packages
python3 calibrate.py               # selects thresholds on validation split (seed 502)
python3 run_experiments.py         # ~10-15 minutes on CPU (includes 200-EV scalability point)
python3 detection_benchmark.py     # ROC/PR curves + AUROC/AUPRC (Figure 6)
python3 make_architecture_fig.py
python3 make_case_study_fig.py
python3 make_attention_fig.py
python3 make_grouped_bar_fig.py
python3 make_coverage_ablation_figs.py
python3 make_sensitivity_fig.py
python3 make_soc_only_taucap_figs.py
```
This retrains nothing by default (loads `trained_detector.pt` / `trained_lstm.pt`
and `calibration.json`). To retrain from scratch:
```python
from detector import train_detector, train_lstm
import torch
model = train_detector(seed=1, n_train=8000, n_val=1200, epochs=45, verbose=True)
torch.save(model.state_dict(), "trained_detector.pt")
lstm = train_lstm(seed=1, n_train=8000, n_val=1200, epochs=45, verbose=True)
torch.save(lstm.state_dict(), "trained_lstm.pt")
# then re-run calibrate.py before run_experiments.py / detection_benchmark.py
```
Hardware/software used to produce the paper's numbers: single CPU core,
Python 3.12.3, PyTorch 2.13.0, PuLP 3.3.2 (bundled CBC), Linux x86_64 — no
GPU used or required at these problem sizes (see `results/hardware_info.json`).

## What changed in this (second) revision round
Round 1 fixed a metric-aggregation bug, re-added explicit MILP binaries, and
added the state-reconstruction / robust-departure mechanisms. Round 2,
responding to a second, more detailed review, made these further changes:

- **Found and fixed a second real bug**: the "expected" physics transition
  used for the detection residual didn't account for SoC saturation, which
  inflated benign-window residual variance ~8x whenever a trace neared
  0%/100% SoC (common at BESS-scale C-rates). Fixed by deriving the
  expected transition from the same saturation-aware trajectory used to
  generate the "true" SoC, in both training data and the operational
  simulation. Required retraining both detectors.
- **Proper train/validation/test separation**: `calibrate.py` now selects
  every detector's operating point on a validation split only (seed 502),
  frozen before evaluation on a disjoint test split (seed 501), itself
  disjoint from the training split (seed 500). Documented in the paper
  (Section 6.6) including why window-level independence holds (each window
  is an independently-generated instance, not a sub-window of a shared
  trajectory).
- **Added an LSTM baseline** (`LSTMDetector`, `train_lstm`) — and reported
  honestly that it modestly **outperforms** the Transformer on the static
  ROC/PR benchmark (AUROC 0.939 vs. 0.914). This is not hidden or spun;
  see paper Section 7.6 for the reported explanation and its limits.
- **SoC-spoofing-only ablation** (tau_max=0) added to isolate eq. (13)'s
  standalone contribution from eq. (14)'s. Finding: margin-tightening alone
  already reaches 100% completion under pure SoC attacks at the intensity
  tested; reconstruction alone can *underperform* doing nothing (no margin
  buffer to absorb its own estimation error). Reported as found.
- **tau_cap sensitivity sweep** {0, 0.5, 1, 2} hours — a clean, monotonic
  reliability/flexibility trade-off, replacing the single tau_cap=0
  operating point used in round 1.
- **Coverage sweep redone at 30 seeds** (was 10) — the higher-powered
  result reverses the earlier, noisier finding: CUSUM now exceeds REB-S at
  4 of 5 coverage levels tested. Reported as measured.
- **Scalability extended to 200 EVs** with measured (not estimated)
  detector inference latency at every size, and hardware/software specs
  logged.
- **Full simulation parameter table** added (Table 2 in the paper) so the
  case study is completely specified, not just described qualitatively.
- Two references (TranAD, Li & Li) updated to their published venues
  (VLDB, IEEE Trans. Smart Grid) in place of arXiv preprints.
- Removed manuscript-development language ("first version of this study",
  "original design") per reviewer request; abstract trimmed and its
  detection-comparison claim reworded to be exact rather than favorable.

## Limitations of the V20 code in the root folder
Some of these were addressed in `v21/` (IEEE 33-bus feeder, measured sessions, re-optimization every 1 to 8 h,
depth-aware degradation, unseen and adaptive attacks). Section numbers below refer to an earlier manuscript version.
- Still synthetic data throughout — not a recognized public test feeder or
  public EV mobility dataset, and not real utility data.
- Only 2 re-optimization checkpoints per day, so sub-checkpoint detection
  latency is still not resolved.
- BESS degradation cost uses a linear energy-throughput proxy rather than
  the full piecewise-DoD segments of eq. (6), for MILP tractability.
- The Transformer, not the LSTM, is used in the operational scheduler
  (Sections 7.1-7.4) despite the LSTM's edge on the static benchmark — an
  LSTM-based or hybrid REB-S variant is flagged as future work, not done.

## Revision scripts (paper Sections VII-L to VII-M, Appendices C–D)
All scripts below run on top of the core simulator above and reproduce the
archived results in `results/` exactly (same seeds, deterministic CBC).

| Script | Produces (results/) | Paper |
|---|---|---|
| `sim_ext.py`, `regen_common.py` | (shared helpers: physical disconnection, model mismatch, noisy features, rolling re-optimisation, nominal-departure error, B2+BD) | — |
| `hybrid_full.py` | `hybrid_full_raw.csv` | Table 3 (B2+BD), Table 4 dagger row |
| `b2_sensitivity.py` | `b2_sensitivity_raw.csv` | Appendix Table C1 |
| `eps_and_hybrid.py`, `eps_direction.py` | `eps_symmetric_raw.csv`, `eps_direction_raw.csv` | Appendix Tables D1–D2 |
| `rev5_experiments.py E1/E2/E3` | `rev5_E*_raw.csv`, `rev5_E*_detect.csv` | Table 10 |
| `stats_revision.py` | `stats_revision_output.txt` | Tables 3–4, 10, B1, C1, D1–D2 statistics |
| `v20_experiments.py` | `v20_all_raw.csv`, `v20_lstm_calibration.json` | Tables 11 and 13, LSTM closed loop |
| `v20_shortfall.py`, `v20_extra.py` | `v20_shortfall_raw.csv`, `v20_extra_*.csv` | Table 12 (rolling ablation, 1% SoC tolerance) |
| `v20_stats.py` | `v20_stats_output.txt` | all statistics in Section VII-M |
| `make_fig1_v20.py` | `figures/architecture_v20.png` | Fig. 1 |

```bash
pip install -r requirements.txt
python3 v20_experiments.py      # ~25 min on 2 CPU cores (1,160 runs)
python3 v20_shortfall.py && python3 v20_extra.py
python3 v20_stats.py
```
The revision results were re-generated with PyTorch 2.14 / PuLP 3.3.2 and
match the archived per-seed values exactly. PuLP 4.x does not bundle CBC;
use PuLP 3.3.2.
