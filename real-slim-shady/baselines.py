"""Non-neural causal defenses (uniform/half-normal jitter, fixed-tick quantization)
and synthetic bot generators for training f_bot and external bot auditing.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import Tensor

from causal_stream import apply_causal_delays, recompute_keystroke_features
from data import CMUStats


def apply_uncloaked(
    raw_times: Tensor,
    down_pos: Tensor,
    up_pos: Tensor,
    eps_min: float = 0.001,
    key_ids: Optional[Tensor] = None,
    is_up: Optional[Tensor] = None,
) -> Dict[str, Tensor]:
    """Pass raw timestamps through the causal stream with zero added delay."""
    deltas = torch.zeros_like(raw_times)
    emitted, lag = apply_causal_delays(
        raw_times, deltas, eps_min=eps_min, key_ids=key_ids, is_up=is_up
    )
    feats = recompute_keystroke_features(emitted, down_pos, up_pos)
    feats["deltas"] = deltas
    feats["emitted_times"] = emitted
    feats["realized_lag"] = lag
    return feats


def apply_uniform_causal_jitter(
    raw_times: Tensor,
    down_pos: Tensor,
    up_pos: Tensor,
    delta_max_sec: float,
    eps_min: float = 0.001,
    generator: torch.Generator | None = None,
    key_ids: Optional[Tensor] = None,
    is_up: Optional[Tensor] = None,
) -> Dict[str, Tensor]:
    """Non-neural baseline: i.i.d. uniform causal delay U[0, delta_max_sec]."""
    deltas = torch.rand(
        raw_times.shape, device=raw_times.device, dtype=raw_times.dtype, generator=generator
    ) * float(delta_max_sec)
    emitted, lag = apply_causal_delays(
        raw_times, deltas, eps_min=eps_min, key_ids=key_ids, is_up=is_up
    )
    feats = recompute_keystroke_features(emitted, down_pos, up_pos)
    feats["deltas"] = deltas
    feats["emitted_times"] = emitted
    feats["realized_lag"] = lag
    return feats


def apply_halfnormal_causal_jitter(
    raw_times: Tensor,
    down_pos: Tensor,
    up_pos: Tensor,
    sigma_sec: float,
    delta_max_sec: float = 0.300,
    eps_min: float = 0.001,
    generator: torch.Generator | None = None,
    key_ids: Optional[Tensor] = None,
    is_up: Optional[Tensor] = None,
) -> Dict[str, Tensor]:
    """Non-neural baseline: half-normal causal jitter |N(0, sigma^2)| capped at delta_max."""
    noise = torch.randn(
        raw_times.shape, device=raw_times.device, dtype=raw_times.dtype, generator=generator
    )
    deltas = (noise.abs() * float(sigma_sec)).clamp(max=float(delta_max_sec))
    emitted, lag = apply_causal_delays(
        raw_times, deltas, eps_min=eps_min, key_ids=key_ids, is_up=is_up
    )
    feats = recompute_keystroke_features(emitted, down_pos, up_pos)
    feats["deltas"] = deltas
    feats["emitted_times"] = emitted
    feats["realized_lag"] = lag
    return feats


def apply_fixed_tick_quantization(
    raw_times: Tensor,
    down_pos: Tensor,
    up_pos: Tensor,
    tick_sec: float,
    eps_min: float = 0.001,
    key_ids: Optional[Tensor] = None,
    is_up: Optional[Tensor] = None,
) -> Dict[str, Tensor]:
    """Non-neural baseline: causal quantization onto fixed tick_sec frames (ceil to next tick)."""
    quantized = torch.ceil(raw_times / tick_sec) * tick_sec
    deltas = (quantized - raw_times).clamp(min=0.0)
    emitted, lag = apply_causal_delays(
        raw_times, deltas, eps_min=eps_min, key_ids=key_ids, is_up=is_up
    )
    feats = recompute_keystroke_features(emitted, down_pos, up_pos)
    feats["deltas"] = deltas
    feats["emitted_times"] = emitted
    feats["realized_lag"] = lag
    return feats


def generate_synthetic_bot_batch(
    raw_times: Tensor,
    down_pos: Tensor,
    up_pos: Tensor,
    stats: CMUStats,
    eps_min: float = 0.001,
    include_quantized: bool = True,
    key_ids: Optional[Tensor] = None,
    is_up: Optional[Tensor] = None,
) -> Dict[str, Tensor]:
    """Generate a diverse batch of synthetic keystroke bots (label=0 for f_bot)."""
    B, T = raw_times.shape
    device = raw_times.device
    dtype = raw_times.dtype

    n_types = 4 if include_quantized else 3
    bot_type = torch.randint(0, n_types, (B,), device=device)

    emitted_all = torch.zeros_like(raw_times)

    # Type 0: Constant-rate / population-mean robotic typist
    m0 = bot_type == 0
    if m0.any():
        k0 = int(m0.sum().item())
        dt_pop = stats.dt_mean.to(device).item()
        sigma_robot = torch.empty((k0, 1), device=device, dtype=dtype).uniform_(0.001, 0.006)
        robot_dts = (dt_pop + torch.randn((k0, T - 1), device=device, dtype=dtype) * sigma_robot).clamp(
            min=eps_min
        )
        t_robot = torch.zeros((k0, T), device=device, dtype=dtype)
        t_robot[:, 1:] = torch.cumsum(robot_dts, dim=1)
        emitted_all[m0] = t_robot

    # Type 1: Uniform causal jitter U[0, Delta], Delta ~ U[0.03, 0.15]
    m1 = bot_type == 1
    if m1.any():
        k1 = int(m1.sum().item())
        dmax = torch.empty((k1, 1), device=device, dtype=dtype).uniform_(0.030, 0.150)
        deltas = torch.rand((k1, T), device=device, dtype=dtype) * dmax
        emitted_all[m1], _ = apply_causal_delays(
            raw_times[m1],
            deltas,
            eps_min=eps_min,
            key_ids=key_ids[m1] if key_ids is not None else None,
            is_up=is_up[m1] if is_up is not None else None,
        )

    # Type 2: Half-normal causal jitter |N(0, sigma^2)|, sigma ~ U[0.02, 0.10]
    m2 = bot_type == 2
    if m2.any():
        k2 = int(m2.sum().item())
        sig = torch.empty((k2, 1), device=device, dtype=dtype).uniform_(0.020, 0.100)
        deltas = (torch.randn((k2, T), device=device, dtype=dtype).abs() * sig).clamp(max=0.250)
        emitted_all[m2], _ = apply_causal_delays(
            raw_times[m2],
            deltas,
            eps_min=eps_min,
            key_ids=key_ids[m2] if key_ids is not None else None,
            is_up=is_up[m2] if is_up is not None else None,
        )

    # Type 3: Fixed-tick quantization (25 ms or 50 ms frames)
    if include_quantized:
        m3 = bot_type == 3
        if m3.any():
            k3 = int(m3.sum().item())
            choices = torch.tensor([0.025, 0.050], device=device, dtype=dtype)
            ticks = choices[torch.randint(0, 2, (k3,), device=device)].unsqueeze(1)
            quantized = torch.ceil(raw_times[m3] / ticks) * ticks
            deltas = (quantized - raw_times[m3]).clamp(min=0.0)
            emitted_all[m3], _ = apply_causal_delays(
                raw_times[m3],
                deltas,
                eps_min=eps_min,
                key_ids=key_ids[m3] if key_ids is not None else None,
                is_up=is_up[m3] if is_up is not None else None,
            )

    return recompute_keystroke_features(emitted_all, down_pos, up_pos)
