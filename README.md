# Chaumeleon: Manifold-Preserving Causal Behavioral Cloaking

Human keyboard typing and cursor movement carry deeply ingrained neuromuscular invariants (habitual digraph timings, key-press overlap/rollover, and micro-acceleration profiles) that enable silent cross-session behavioral fingerprinting. Existing obfuscation approaches typically fail in at least one of three ways: perturbing derived feature vectors offline (violating temporal causality and exact kinematic identities), injecting uncorrelated random jitter (pushing traces off the human motor manifold so kinematic anti-bot detectors flag the user), or applying deterministic transformations that fool frozen classifiers while remaining trivially linkable under adaptive retraining.

This project implements a lightweight, strictly causal neural cloaker that buffers live raw hardware events with bounded non-negative delays ($`\delta_i \ge 0`$) and deterministically recomputes all downstream timing and kinematic features. Trained jointly against a user identifier and a multi-scale derivative human-vs.-bot discriminator with per-repetition stochasticity and population-manifold regularization, the cloaker aims to blend each user's live input into a crowd of plausible human lookalikes, reducing session-disjoint static and adaptive re-identification while keeping anti-bot false-positive rates near uncloaked human levels under bounded perceptual lag.

## Core Constraints

1. **Strict Raw-Event Causality**: Delays depend only on past events and current buffer lag, preserving character typing order, positive hold durations, and exact recomputed kinematic identities.
2. **Human-Manifold Preservation**: Evaluated against both a multi-scale derivative CNN bot detector and an external unseen LightGBM kinematic auditor, alongside non-neural causal baselines (uniform jitter, half-normal jitter, and fixed-tick quantization).
3. **Mandatory Adaptive Adversary Evaluation**: Every defense is audited on strictly session-disjoint held-out sessions by training brand-new adaptive user identifiers (BiGRU, 1D-CNN, and LightGBM) and an adaptive bot detector from scratch on cloaked traces.

```math
\delta_i \in [0, \delta_{\max}], \qquad b_i = \tilde{t}_{i-1} - t_{i-1}, \qquad \widetilde{DD}_k = \tilde{H}_k + \widetilde{UD}_k
```

## Key Results

Full benchmark tables, ablations, and limitations are documented in [RESULTS.md](RESULTS.md).

- **Track A (CMU Keystrokes, 51 users, Session 8 test)**: Cuts static re-identification from `83.6%` to `10.9%–16.2%` and worst-case adaptive re-identification from `84.8%` to `54.1%–58.7%` while keeping static bot false positives at `7.0%–12.5%` (vs. `93.5%–100%` for naive jitter and fixed-tick quantization). Per-session stochasticity (`z ~ N(0, I_8)`) consistently reduces adaptive re-ID by `4.3–11.8 pp` over deterministic cloaking (`z = 0`).
- **Track B (SapiMouse 2D Cursor, 120 users, S1 test)**: Cuts static re-ID from `53.6%` to `28.0%–42.3%` while avoiding the `100%` naive bot-detection wall (`15.0%–30.9%` static bot FPR) with exact `0.0000 px` click error; adaptive neural attackers still recover `47.5%–49.8%` from macro-trajectory geometry inside the `<= 12 px` click-pinned spatial bound.

![CMU Keystrokes Privacy-Humanity Pareto Frontier](assets/cmu_fig1_pareto.png)

![Interactive Live Demo (Track A: Keystroke Dynamics)](assets/live_demo_keystrokes.png)

![Interactive Live Demo (Track B: 2D Mouse Kinematics & Click Pinning)](assets/live_demo_mouse.jpg)

## Repository Layout

- `config.py`: Experiment hyperparameters, sweep grids, and run/config key helpers.
- `data.py`: Dataset loading, 22-event keystroke stream reconstruction (CMU), and 128-event mouse trajectory windowing (SapiMouse and Balabit) with strict session-disjoint splits.
- `causal_stream.py`: Differentiable causal buffering, radial spatial envelope, causal click-endpoint pinning, and exact kinematic feature recomputation.
- `models.py`: BiGRU user identifiers, 1D-CNN verifiers, multi-scale derivative 1D-CNN human-vs.-bot discriminators, and strictly causal 2-layer GRU cloakers for both tracks.
- `baselines.py`: Causal non-neural baselines and synthetic keystroke/mouse bot generators.
- `train_cloaker.py`: Pretraining, two-phase adversarial cloaker training, and resumable sweep runner (`--track cmu`, `--track sapimouse`, `--track balabit`).
- `adaptive_eval.py`: Full static, unseen, and adaptive retraining evaluation benchmark.
- `plot_figures.py`: Generates the Privacy-Humanity Pareto frontier, Static vs. Adaptive Re-ID gap, and motor-manifold diagnostic plots.
- `live_demo.py`: Interactive local FastAPI + browser visualizer for live keystrokes (`.tie5Roanl`) and 2D mouse strokes.
- `RESULTS.md`: Summary of Track A (CMU) and Track B (SapiMouse) benchmark results, ablations, and limitations.
- `tests/`: Unit tests verifying strict causality (zero future Jacobian), kinematic identities, rollover malleability, spatial/click pinning, and session-disjoint splits.

## Usage

### Setup & Unit Tests
```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest -v tests/
```

### Quick Smoke Verification
```bash
.venv/bin/python train_cloaker.py --track cmu --sweep smoke
.venv/bin/python adaptive_eval.py --track cmu --smoke
.venv/bin/python plot_figures.py
```

### Training, Adaptive Evaluation, and Plotting
```bash
# Track A (CMU Keystrokes) or Track B (SapiMouse / Balabit)
.venv/bin/python train_cloaker.py --track cmu --sweep pareto --resume
.venv/bin/python adaptive_eval.py --track cmu --resume
.venv/bin/python plot_figures.py --track cmu
```

### Interactive Live Demo
```bash
.venv/bin/python live_demo.py --port 7860
```
