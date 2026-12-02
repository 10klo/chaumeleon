"""Central configuration and run-key utilities for Experiment II (Real Slim Shady)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


PACKAGE_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PACKAGE_ROOT / "data"
DEFAULT_RUNS_DIR = PACKAGE_ROOT / "runs"
DEFAULT_FIGURES_DIR = PACKAGE_ROOT / "figures"

CMU_DATASET_URL = "http://www.cs.cmu.edu/~keystroke/DSL-StrongPasswordData.csv"
SAPIMOUSE_DATASET_URL = "https://www.ms.sapientia.ro/~manyi/sapimouse/sapimouse.zip"
BALABIT_DATASET_URL = "https://github.com/balabit/Mouse-Dynamics-Challenge/archive/refs/heads/master.zip"


@dataclass
class TrackAConfig:
    """Hyperparameters and protocol settings for Track A (CMU Keystroke Dynamics)."""

    track: str = "cmu"
    num_users: int = 51
    num_keys: int = 11
    seq_events: int = 22
    eps_min_sec: float = 0.001  # 1 ms strict physical ordering gap

    # Model architecture dimensions
    id_hidden_dim: int = 128
    id_num_layers: int = 2
    id_dropout: float = 0.2
    bot_channels: int = 64
    cloaker_hidden_dim: int = 64
    cloaker_num_layers: int = 2
    z_dim: int = 8

    # Optimization (Table 4)
    batch_size: int = 64
    lr_disc: float = 1e-3
    lr_gen: float = 5e-4
    weight_decay: float = 1e-4
    epochs_disc: int = 40
    epochs_gen_frozen: int = 15
    epochs_gen_adv: int = 45
    grad_clip: float = 1.0

    # Sweep grids (Table 4)
    delta_max_grid_ms: List[float] = field(default_factory=lambda: [30.0, 60.0, 100.0, 150.0])
    lambda_human: float = 1.0
    lambda_id_grid: List[float] = field(default_factory=lambda: [0.5, 1.0, 2.0, 5.0])
    lambda_lat_grid: List[float] = field(default_factory=lambda: [0.1, 0.5, 1.0, 2.0])
    lambda_div: float = 0.2
    lambda_ms: float = 1.5  # latent mode-seeking diversity weight (when z_dim > 0)
    alpha_p95: float = 0.5  # relative weight on p95 realized lag inside L_lat
    lat_scale_sec: float = 0.1  # 100 ms normalization scale for L_lat

    # Alternating adversarial fine-tuning parameters (Phase 2b)
    adv_shadow_lr: float = 1.5e-3
    adv_shadow_weight: float = 1.0
    adv_shadow_steps: int = 1
    adv_bot_lr: float = 5e-4
    adv_bot_weight: float = 0.5
    adv_every_k_steps: int = 1

    # Adaptive evaluation defaults
    epochs_adapt: int = 40
    seed: int = 42


@dataclass
class TrackBConfig:
    """Hyperparameters and protocol settings for Track B (SapiMouse & Balabit Mouse Dynamics)."""

    track: str = "sapimouse"
    num_users: int = 120
    window_events: int = 128
    eps_min_sec: float = 0.001
    r_max_px: float = 12.0
    pin_v_thresh: float = 120.0
    pin_gamma: float = 0.025

    # Model architecture dimensions
    id_hidden_dim: int = 128
    id_num_layers: int = 2
    id_dropout: float = 0.2
    bot_channels: int = 48
    cloaker_hidden_dim: int = 64
    z_dim: int = 8

    # Optimization
    batch_size: int = 128
    lr_disc: float = 1e-3
    lr_gen: float = 5e-4
    weight_decay: float = 1e-4
    epochs_disc: int = 40
    epochs_gen_frozen: int = 15
    epochs_gen_adv: int = 45
    grad_clip: float = 1.0

    # Sweep grids
    delta_max_grid_ms: List[float] = field(default_factory=lambda: [30.0, 60.0, 100.0, 150.0])
    lambda_human: float = 3.0
    lambda_id_grid: List[float] = field(default_factory=lambda: [0.5, 1.0, 2.0, 5.0])
    lambda_lat_grid: List[float] = field(default_factory=lambda: [0.1, 0.5, 1.0, 2.0])
    lambda_div: float = 0.2
    lambda_ms: float = 1.5
    alpha_p95: float = 0.5
    lat_scale_sec: float = 0.1

    # Alternating adversarial fine-tuning (Phase 2b)
    adv_shadow_lr: float = 1.5e-3
    adv_shadow_weight: float = 1.0
    adv_shadow_steps: int = 1
    adv_bot_lr: float = 5e-4
    adv_bot_weight: float = 0.5
    adv_every_k_steps: int = 1

    epochs_adapt: int = 40
    seed: int = 42


def make_config_key(
    track: str,
    delta_max_ms: float,
    lambda_id: float,
    lambda_lat: float,
    z_dim: int,
) -> str:
    """Create a seed-free configuration key for grouping multi-seed runs."""
    return (
        f"{track}_dmax{int(round(delta_max_ms))}"
        f"_lid{lambda_id:g}_llat{lambda_lat:g}_z{z_dim}"
    )


def make_run_key(
    track: str,
    delta_max_ms: float,
    lambda_id: float,
    lambda_lat: float,
    z_dim: int,
    seed: int,
) -> str:
    """Create a deterministic, filesystem-safe key for a cloaker training config."""
    return f"{make_config_key(track, delta_max_ms, lambda_id, lambda_lat, z_dim)}_s{seed}"


def get_pareto_sweep_points() -> List[tuple[float, float, float, int]]:
    """Return a targeted ~14-point Pareto + ablation sweep: (delta_max_ms, lambda_id, lambda_lat, z_dim)."""
    points: List[tuple[float, float, float, int]] = [
        # Sweep delta_max across all 4 UX caps at balanced loss weights
        (30.0, 2.0, 0.5, 8),
        (60.0, 2.0, 0.5, 8),
        (100.0, 2.0, 0.5, 8),
        (150.0, 2.0, 0.5, 8),
        # Sweep privacy-vs-latency trade-off at 60 ms and 100 ms caps
        (60.0, 1.0, 1.0, 8),
        (60.0, 5.0, 0.5, 8),
        (60.0, 5.0, 0.1, 8),
        (100.0, 1.0, 1.0, 8),
        (100.0, 5.0, 0.5, 8),
        (100.0, 5.0, 0.1, 8),
        (150.0, 5.0, 0.1, 8),
        # Deterministic ablations (z_dim = 0) to demonstrate Static vs. Adaptive Re-ID illusion
        (60.0, 2.0, 0.5, 0),
        (100.0, 2.0, 0.5, 0),
        (150.0, 5.0, 0.1, 0),
    ]
    return points


def get_full_sweep_points(cfg: TrackAConfig) -> List[tuple[float, float, float, int]]:
    """Return the full Table 4 64-point Cartesian grid plus deterministic (z=0) ablations."""
    points: List[tuple[float, float, float, int]] = []
    for dmax in cfg.delta_max_grid_ms:
        for lid in cfg.lambda_id_grid:
            for llat in cfg.lambda_lat_grid:
                points.append((dmax, lid, llat, cfg.z_dim))
    # Include deterministic ablations at representative operating points
    for dmax in [60.0, 100.0, 150.0]:
        points.append((dmax, 2.0, 0.5, 0))
    return points
