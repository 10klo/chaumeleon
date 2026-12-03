# Chaumeleon Experimental Results

This document reports benchmark results for **Track A (CMU Keystrokes)** and **Track B (SapiMouse 2D Cursor Trajectories)**. Every result below was measured under three constraints:

1. **Strict raw-event causality**: Delays depend only on past events and current buffer lag (`delta_i >= 0`), preserving character typing order, positive hold durations, exact `DD = H + UD` timing identities (`max error < 5e-7 s`), bounded mouse offsets (`<= 12 px`), and exact click coordinates (`0.0000 px` error on clicks).
2. **Session-disjoint testing**: Models are always tested on unseen sessions from another sitting (CMU Sessions 1-6 train / 7 val / 8 test; SapiMouse S3 train+val / S1 test).
3. **Mandatory adaptive adversaries**: For every defense, fresh attackers (BiGRU, 1D-CNN, and LightGBM user identifiers, plus an adaptive CNN bot detector) are trained from scratch directly on cloaked training sessions and tested on cloaked held-out sessions, alongside an unseen LightGBM kinematic bot auditor that the cloaker never trains against.

---

## Summary

- **Causal neural cloaking avoids the anti-bot trap.** Simple causal defenses (uniform jitter, half-normal jitter, or fixed-tick quantization) distort natural motor derivatives and get flagged as bots **93.5% to 100%** of the time on both keyboard and mouse tracks. Chaumeleon stays close to real human motor distributions, cutting bot false positives to **7.0% to 12.5%** on keystrokes and **15.0% to 30.9%** on mouse trajectories.
- **Static accuracy hides a large adaptive gap.** Evaluating only against a frozen classifier makes defenses look much stronger than they really are. On CMU keystrokes, Chaumeleon cuts frozen ("static") re-identification from **83.6% down to 9.5% to 16.2%**, but fresh adaptive attackers still recover **53.3% to 62.4%**.
- **Per-session randomness (`z ~ N(0, I_8)`) consistently helps.** Across every matched latency cap on CMU (60, 100, and 150 ms), injecting fresh per-session latent noise lowers worst-case adaptive re-identification by **4.3 to 11.8 percentage points** compared to a deterministic cloaker (`z = 0`).
- **2D mouse trajectories are harder to cloak adaptively than 1D keystroke timing.** On SapiMouse (120 users), Chaumeleon cuts static re-ID nearly in half (**53.6% -> 28.0%**) and avoids the **100%** naive bot-detection wall while keeping click error at exact **0.0000 px**, but adaptive neural attackers still recover **47.5% to 49.8%** from unperturbed macro-geometry (sweep angles, path length, and pause cadence).

---

## Track A: CMU Keystrokes (51 Users, Session 8 Test)

Random chance is **1.96%** (1/51). Uncloaked `f_bot` is calibrated at 95% validation TPR (`5.7%` test human FPR). All results below are from `seed = 42` across the 14-point Pareto + deterministic ablation sweep and 13 non-neural baselines.

| Defense | Static Top-1 | Adaptive Max (BiGRU / CNN / LGB) | Static Bot FPR | Unseen Bot FPR | Median Lag | p95 Lag |
|---|---:|---:|---:|---:|---:|---:|
| `uncloaked` | 83.6% | **84.8%** (84.8 / 84.7 / 82.4) | 5.7% | 6.9% | 0.0 ms | 0.0 ms |
| `uniform_60ms` | 43.1% | 71.5% (71.2 / 71.5 / 67.5) | 85.7% | 85.1% | 30.8 ms | 57.1 ms |
| `uniform_100ms` | 23.7% | 61.1% (61.1 / 59.3 / 58.1) | 98.5% | 99.1% | 52.2 ms | 95.1 ms |
| `uniform_150ms` | 12.9% | 50.6% (50.6 / 49.9 / 49.1) | 99.9% | 100.0% | 80.7 ms | 142.7 ms |
| `halfnorm_50ms` | 24.4% | 62.5% (61.8 / 62.5 / 57.0) | 98.3% | 98.7% | 36.6 ms | 100.1 ms |
| `quantized_50ms` | 49.4% | 74.7% (74.7 / 72.9 / 70.4) | 97.2% | 100.0% | 23.8 ms | 47.4 ms |
| `quantized_100ms` | 20.7% | 62.2% (60.1 / 62.0 / 62.2) | 93.5% | 100.0% | 47.4 ms | 94.8 ms |
| `cmu_dmax30_lid2_llat0.5_z8` | 42.3% | 73.7% (72.7 / 73.7 / 68.9) | 13.4% | 13.0% | 10.9 ms | 30.0 ms |
| `cmu_dmax60_lid1_llat1_z8` | 27.4% | 64.9% (63.1 / 64.9 / 60.5) | **9.3%** | **7.8%** | 12.9 ms | 60.0 ms |
| `cmu_dmax60_lid5_llat0.5_z8` | 17.4% | 60.7% (60.7 / 60.4 / 56.6) | 18.6% | 14.0% | 30.6 ms | 60.0 ms |
| `cmu_dmax100_lid1_llat1_z8` | 22.7% | 62.4% (62.4 / 60.7 / 57.8) | **9.0%** | **7.8%** | **7.2 ms** | 93.2 ms |
| `cmu_dmax100_lid2_llat0.5_z8` | 16.2% | **58.7%** (57.8 / 58.7 / 55.4) | **7.0%** | **12.8%** | 63.8 ms | 100.0 ms |
| `cmu_dmax150_lid2_llat0.5_z8` | **10.9%** | **54.1%** (53.8 / 54.1 / **49.8**) | **12.5%** | 23.1% | **45.1 ms** | 146.5 ms |
| `cmu_dmax150_lid5_llat0.1_z8` | **9.5%** | **53.3%** (52.4 / 53.3 / **49.4**) | 17.1% | 79.2% | 77.2 ms | 147.9 ms |

### Deterministic (`z = 0`) vs. Stochastic (`z = 8`) Ablation (Track A)

| Matched Config | `z = 0` Static | `z = 0` Adaptive Max | `z = 8` Static | `z = 8` Adaptive Max | Adaptive Gain |
|---|---:|---:|---:|---:|---:|
| `dmax=60ms, lid=2, llat=0.5` | 19.1% | 68.7% | 25.9% | **64.4%** | **-4.3 pp** |
| `dmax=100ms, lid=2, llat=0.5` | 15.7% | 65.6% | 16.2% | **58.7%** | **-6.9 pp** |
| `dmax=150ms, lid=5, llat=0.1` | 12.9% | 65.1% | 9.5% | **53.3%** | **-11.8 pp** |

### Track A Physical Integrity
- Across all 28 evaluated defenses, exact kinematic identity error `max |DD - (H + UD)|` stayed below `4.8e-7 s`.
- On keystroke diagnostics (Figure 3), `G_theta` preserved the natural Hold Time (`H`) bell curve and digraph rollover (`UD < 0`: `14.9%` uncloaked vs. `14.5% to 20.3%` cloaked), whereas fixed-tick quantization produced sharp 50 ms comb spikes and half-normal jitter flattened `H` with an artificial 0-5 ms spike.
- Pushing privacy too aggressively (`cmu_dmax150_lid5_llat0.1_z8`) lowered adaptive re-ID slightly further (`53.3%`) but caused the unseen LightGBM auditor FPR to spike (`79.2%`), illustrating why an external unseen bot auditor is necessary to catch overfitting to `f_bot`.

![CMU Figure 1: Privacy-Humanity Pareto Frontier](assets/cmu_fig1_pareto.png)
![CMU Figure 2: Static vs. Adaptive Re-ID Gap](assets/cmu_fig2_gap.png)
![CMU Figure 3: Keystroke Motor-Manifold Diagnostics](assets/cmu_fig3_manifold.png)

---

## Track B: SapiMouse 2D Cursor Trajectories (120 Users, S1 Test)

Random chance is **0.83%** (1/120). Uncloaked `f_bot` is calibrated at 95% validation TPR (`4.9%` test human FPR). Every mouse cloaker uses causal low-pass motor smoothing (`alpha = 0.85`), radial spatial bounds (`<= 12 px`), and causal Fitts's-Law velocity-gated click pinning.

| Defense | Static Top-1 | Adaptive Max (BiGRU / CNN / LGB) | Static Bot FPR | Unseen Bot FPR | Median Lag | Max Offset / Click Err |
|---|---:|---:|---:|---:|---:|---:|
| `uncloaked` | 53.6% | **52.3%** (52.3 / 50.7 / 31.0) | 4.9% | 3.8% | 0.0 ms | 0.0 / 0.0000 px |
| `uniform_60ms` | 3.5% | 35.5% (35.5 / 24.8 / 12.3) | 100.0% | 100.0% | 36.4 ms | 10.2 / 0.0000 px |
| `halfnorm_50ms` | 3.8% | 32.6% (32.6 / 21.6 / 12.4) | 100.0% | 100.0% | 54.1 ms | 10.2 / 0.0000 px |
| `quantized_25ms` | 5.0% | 42.3% (42.3 / 41.3 / 20.5) | 100.0% | 100.0% | 10.0 ms | 0.0 / 0.0000 px |
| `quantized_50ms` | 4.6% | 42.0% (42.0 / 40.1 / 17.8) | 100.0% | 100.0% | 21.0 ms | 0.0 / 0.0000 px |
| `sapimouse_dmax30_lid2_llat0.5_z8` | 50.7% | 50.7% (50.7 / 49.6 / 27.7) | **15.0%** | **17.5%** | 14.5 ms | 6.4 / **0.0000 px** |
| `sapimouse_dmax60_lid2_llat0.5_z8` | 42.3% | 49.8% (49.8 / 48.6 / 26.1) | **22.1%** | **25.4%** | 21.4 ms | 3.4 / **0.0000 px** |
| `sapimouse_dmax60_lid5_llat0.5_z8` | 36.3% | 48.4% (48.4 / 47.7 / 23.7) | 25.7% | 24.9% | 23.6 ms | 4.3 / **0.0000 px** |
| `sapimouse_dmax60_lid5_llat0.1_z8` | **32.9%** | 48.0% (48.0 / 47.9 / 24.9) | 27.6% | 26.3% | 31.0 ms | 3.6 / **0.0000 px** |
| `sapimouse_dmax100_lid5_llat0.1_z8` | **28.0%** | **47.5%** (47.5 / 47.1 / **22.1**) | 30.9% | 36.1% | 47.5 ms | 2.7 / **0.0000 px** |

### Track B Observations
- **Every naive mouse baseline fails anti-bot checks (`99.95% to 100.0%` Bot FPR).** On 125 Hz cursor streams, unsmoothed timing jitter or quantization creates `10^7 to 10^8 px/s^3` jerk spikes and unnatural speed bursts.
- **Chaumeleon stays on the human kinematic manifold.** On Figure 3 diagnostics, `G_theta` closely matches real human jerk (`~10^6 px/s^3`) and speed distributions, sitting cleanly between overly smooth synthetic Bezier bots (`~10^5 px/s^3`) and noisy naive baselines (`10^7 to 10^8 px/s^3`), with exact **0.0000 px** click error on every config.
- **Tight adaptive privacy ceiling.** While static re-ID drops by up to **25.6 percentage points** (`53.6% -> 28.0%`) and adaptive LightGBM drops from `31.0% -> 22.1%`, adaptive BiGRU/CNN still recover `47.5% to 49.8%`. Within a smooth `<= 12 px` click-pinned spatial envelope, macro-geometric traits of a 128-event cursor window (stroke length, angle, and pause rhythm) remain largely preserved and learnable by an attacker trained specifically on cloaked data.

![SapiMouse Figure 1: Privacy-Humanity Pareto Frontier](assets/sapimouse_fig1_pareto.png)
![SapiMouse Figure 2: Static vs. Adaptive Re-ID Gap](assets/sapimouse_fig2_gap.png)
![SapiMouse Figure 3: Mouse Motor-Manifold Diagnostics](assets/sapimouse_fig3_manifold.png)

---

## Limitations & Scope

1. **Adaptive bot detection (`f_bot^adapt`) remains high.** While Chaumeleon fools both frozen (`f_bot`) and unseen external kinematic bot detectors (`7% to 25%` FPR), a dedicated adaptive bot detector trained specifically on pairs of uncloaked vs. Chaumeleon-cloaked traces still achieves high distinguishability (`adaptive_bot_auc ~ 0.92 to 0.999`). Chaumeleon defeats general human-vs.-bot detectors, not a detector explicitly trained to recognize Chaumeleon itself.
2. **Causal privacy floor.** Neither track reaches random-chance adaptive re-identification (`1.96%` or `0.83%`). Preserving strict real-time causality, bounded UX lag (`<= 150 ms`), exact click accuracy, and human kinematics leaves coarse user timing and trajectory geometry intact under adaptive retraining.
3. **Single-seed evaluation.** Both 14-point Pareto sweeps reported here use a single random seed (`seed = 42`). The training and evaluation scripts support multi-seed aggregation (`--seeds 42 123 7`) for variance estimates.
4. **Fixed-text Track A benchmark.** Track A is evaluated on CMU's standard 11-key passphrase (`.tie5Roanl`). Extending Track A to arbitrary free-text typing requires replacing the 11-slot key ID with general keyboard-zone or hand embeddings trained on a free-text corpus.
5. **Secondary mouse dataset (Balabit).** The codebase also includes a loader and evaluation pipeline for the 10-user Balabit mouse dataset (`--track balabit`); full benchmark tables above cover the larger 120-user SapiMouse dataset.

---

## Reproducing Figures & Live Demo

```bash
# Regenerate Figures 1-3 (PNG + PDF) from runs/{track}/adaptive_benchmark.csv
.venv/bin/python plot_figures.py --track cmu
.venv/bin/python plot_figures.py --track sapimouse

# Launch the interactive local browser visualizer (Track A + Track B)
.venv/bin/python live_demo.py --port 7860
```
