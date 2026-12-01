# Chaumeleon: Manifold-Preserving Causal Behavioral Cloaking

Human keyboard typing and cursor movement carry deeply ingrained neuromuscular invariants (habitual digraph timings, key-press overlap/rollover, and micro-acceleration profiles) that enable silent cross-session behavioral fingerprinting. Existing obfuscation approaches typically fail in at least one of three ways: perturbing derived feature vectors offline (violating temporal causality and exact kinematic identities), injecting uncorrelated random jitter (pushing traces off the human motor manifold so kinematic anti-bot detectors flag the user), or applying deterministic transformations that fool frozen classifiers while remaining trivially linkable under adaptive retraining.

This project implements a lightweight, strictly causal neural cloaker that buffers live raw hardware events with bounded non-negative delays ($`\delta_i \ge 0`$) and deterministically recomputes all downstream timing and kinematic features. Trained jointly against a user identifier and a multi-scale derivative human-vs.-bot discriminator with per-repetition stochasticity and population-manifold regularization, the cloaker aims to blend each user's live input into a crowd of plausible human lookalikes, reducing session-disjoint static and adaptive re-identification while keeping anti-bot false-positive rates near uncloaked human levels under bounded perceptual lag.

## Core Constraints

1. **Strict Raw-Event Causality**: Delays depend only on past events and current buffer lag, preserving character typing order, positive hold durations, and exact recomputed kinematic identities:

   $$
   \delta_i \in [0, \delta_{\max}], \qquad b_i = \tilde{t}_{i-1} - t_{i-1}, \qquad \widetilde{DD}_k = \tilde{H}_k + \widetilde{UD}_k
   $$
2. **Human-Manifold Preservation**: Evaluated against both a multi-scale derivative CNN bot detector and an external unseen LightGBM kinematic auditor, alongside non-neural causal baselines (uniform jitter, half-normal jitter, and fixed-tick quantization).
3. **Mandatory Adaptive Adversary Evaluation**: Every defense is audited on strictly session-disjoint held-out sessions by training brand-new adaptive user identifiers (BiGRU, 1D-CNN, and LightGBM) and an adaptive bot detector from scratch on cloaked traces.

## Repository Layout

- `config.py`: Experiment hyperparameters, sweep grids, and run/config key helpers.
- `data.py`: Dataset loading, 22-event chronological press/release stream reconstruction, and session-disjoint splits (CMU Sessions 1-6 train, 7 val, 8 test).
- `causal_stream.py`: Differentiable causal buffering and exact kinematic feature recomputation.
- `models.py`: BiGRU user identifier, 1D-CNN verifier, multi-scale derivative 1D-CNN human-vs.-bot discriminator, and strictly causal 2-layer GRU cloaker.
- `baselines.py`: Causal non-neural baselines and synthetic bot generators.
- `train_cloaker.py`: Pretraining, two-phase adversarial cloaker training, and resumable sweep runner.
- `adaptive_eval.py`: Full static, unseen, and adaptive retraining evaluation benchmark.
- `plot_figures.py`: Generates the Privacy-Humanity Pareto frontier, Static vs. Adaptive Re-ID gap, and motor-manifold diagnostic plots.
- `tests/`: Unit tests verifying strict causality (zero future Jacobian), kinematic identities, rollover malleability, and session-disjoint splits.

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
# Targeted Pareto + deterministic (z=0) sweep (use --sweep full for the full 64-point grid)
.venv/bin/python train_cloaker.py --track cmu --sweep pareto --resume
.venv/bin/python adaptive_eval.py --track cmu --resume
.venv/bin/python plot_figures.py
```
