"""Non-neural causal defenses (uniform/half-normal jitter, fixed-tick quantization)
and synthetic bot generators for training f_bot and external bot auditing.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import Tensor

from causal_stream import (
    apply_causal_delays,
    apply_spatial_envelope_and_pinning,
    compute_causal_pin_weights,
    recompute_keystroke_features,
    recompute_mouse_features,
)
from data import CMUStats, MouseStats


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


def apply_mouse_uncloaked(
    raw_times: Tensor,
    raw_xy: Tensor,
    is_click: Tensor,
    eps_min: float = 0.001,
) -> Dict[str, Tensor]:
    """Pass raw mouse trajectory through the causal stream with zero perturbations."""
    deltas = torch.zeros_like(raw_times)
    emitted, lag = apply_causal_delays(raw_times, deltas, eps_min=eps_min)
    feats = recompute_mouse_features(emitted, raw_xy, is_click, eps_min=eps_min)
    feats["deltas"] = deltas
    feats["emitted_times"] = emitted
    feats["emitted_xy"] = raw_xy
    feats["realized_lag"] = lag
    feats["spatial_offsets"] = torch.zeros_like(raw_xy)
    return feats


def apply_mouse_uniform_jitter(
    raw_times: Tensor,
    raw_xy: Tensor,
    is_click: Tensor,
    delta_max_sec: float,
    spatial_sigma_px: float = 3.0,
    r_max_px: float = 12.0,
    eps_min: float = 0.001,
    generator: Optional[torch.Generator] = None,
) -> Dict[str, Tensor]:
    """Non-neural mouse baseline: uniform causal delay + pinned spatial jitter."""
    deltas = (
        torch.rand(raw_times.shape, device=raw_times.device, dtype=raw_times.dtype, generator=generator)
        * float(delta_max_sec)
    )
    emitted, lag = apply_causal_delays(raw_times, deltas, eps_min=eps_min)
    pin_w = compute_causal_pin_weights(raw_times, raw_xy, is_click, eps_min=eps_min)
    s_logits = (
        torch.randn(raw_xy.shape, device=raw_xy.device, dtype=raw_xy.dtype, generator=generator)
        * (spatial_sigma_px / max(r_max_px, 1.0))
    )
    emitted_xy, offsets = apply_spatial_envelope_and_pinning(raw_xy, s_logits, pin_w, r_max_px=r_max_px)
    feats = recompute_mouse_features(emitted, emitted_xy, is_click, eps_min=eps_min)
    feats["deltas"] = deltas
    feats["emitted_times"] = emitted
    feats["emitted_xy"] = emitted_xy
    feats["realized_lag"] = lag
    feats["spatial_offsets"] = offsets
    return feats


def apply_mouse_halfnormal_jitter(
    raw_times: Tensor,
    raw_xy: Tensor,
    is_click: Tensor,
    sigma_sec: float,
    spatial_sigma_px: float = 3.0,
    delta_max_sec: float = 0.300,
    r_max_px: float = 12.0,
    eps_min: float = 0.001,
    generator: Optional[torch.Generator] = None,
) -> Dict[str, Tensor]:
    """Non-neural mouse baseline: half-normal causal delay + pinned spatial jitter."""
    deltas = (
        torch.randn(raw_times.shape, device=raw_times.device, dtype=raw_times.dtype, generator=generator).abs()
        * float(sigma_sec)
    ).clamp(max=float(delta_max_sec))
    emitted, lag = apply_causal_delays(raw_times, deltas, eps_min=eps_min)
    pin_w = compute_causal_pin_weights(raw_times, raw_xy, is_click, eps_min=eps_min)
    s_logits = (
        torch.randn(raw_xy.shape, device=raw_xy.device, dtype=raw_xy.dtype, generator=generator)
        * (spatial_sigma_px / max(r_max_px, 1.0))
    )
    emitted_xy, offsets = apply_spatial_envelope_and_pinning(raw_xy, s_logits, pin_w, r_max_px=r_max_px)
    feats = recompute_mouse_features(emitted, emitted_xy, is_click, eps_min=eps_min)
    feats["deltas"] = deltas
    feats["emitted_times"] = emitted
    feats["emitted_xy"] = emitted_xy
    feats["realized_lag"] = lag
    feats["spatial_offsets"] = offsets
    return feats


def apply_mouse_quantization(
    raw_times: Tensor,
    raw_xy: Tensor,
    is_click: Tensor,
    tick_sec: float,
    eps_min: float = 0.001,
) -> Dict[str, Tensor]:
    """Non-neural mouse baseline: causal fixed-tick quantization."""
    quantized = torch.ceil(raw_times / tick_sec) * tick_sec
    deltas = (quantized - raw_times).clamp(min=0.0)
    emitted, lag = apply_causal_delays(raw_times, deltas, eps_min=eps_min)
    feats = recompute_mouse_features(emitted, raw_xy, is_click, eps_min=eps_min)
    feats["deltas"] = deltas
    feats["emitted_times"] = emitted
    feats["emitted_xy"] = raw_xy
    feats["realized_lag"] = lag
    feats["spatial_offsets"] = torch.zeros_like(raw_xy)
    return feats


def _sample_bot_timestamps(raw_t: Tensor, eps_min: float = 0.001) -> Tensor:
    """Sample realistic non-constant bot timestamps so f_bot cannot rely on d1_dt == 0 shortcuts.

    Half of trajectories reuse real human timestamps (forcing pure 2D kinematic detection)
    and half use OS-like polling intervals with ~1.5 ms Gaussian jitter.
    """
    K, T = raw_t.shape
    device = raw_t.device
    dtype = raw_t.dtype
    dt_base = torch.empty((K, 1), device=device, dtype=dtype).uniform_(0.008, 0.024)
    dt_jit = (dt_base + torch.randn((K, T), device=device, dtype=dtype) * 0.0015).clamp(min=eps_min)
    dt_jit[:, 0] = 0.0
    t_poll = torch.cumsum(dt_jit, dim=1)
    use_human_t = torch.rand((K, 1), device=device) < 0.5
    return torch.where(use_human_t, raw_t, t_poll)


def generate_bezier_mouse_bot_batch(
    raw_times: Tensor,
    raw_xy: Tensor,
    is_click: Tensor,
    eps_min: float = 0.001,
) -> Dict[str, Tensor]:
    """Generate quadratic Bezier mouse bot trajectories (for Figure 3 manifold anchor & auditing)."""
    B, T = raw_times.shape
    device = raw_times.device
    dtype = raw_times.dtype
    s = torch.linspace(0.0, 1.0, T, device=device, dtype=dtype).unsqueeze(0)
    p0 = raw_xy[:, 0:1, :]
    p1 = raw_xy[:, -1:, :]
    disp = (p1 - p0).norm(dim=-1, keepdim=True)
    p1 = torch.where(disp < 20.0, p0 + torch.randn_like(p0) * 200.0, p1)
    t_out = _sample_bot_timestamps(raw_times, eps_min=eps_min)
    ctrl = 0.5 * (p0 + p1) + torch.randn((B, 1, 2), device=device, dtype=dtype) * 80.0
    one_s = 1.0 - s
    xy_out = (
        one_s.pow(2).unsqueeze(-1) * p0
        + (2.0 * one_s * s).unsqueeze(-1) * ctrl
        + s.pow(2).unsqueeze(-1) * p1
    )
    return recompute_mouse_features(t_out, xy_out, is_click, eps_min=eps_min)


def generate_synthetic_mouse_bot_batch(
    raw_times: Tensor,
    raw_xy: Tensor,
    is_click: Tensor,
    eps_min: float = 0.001,
) -> Dict[str, Tensor]:
    """Generate diverse synthetic mouse bots (label=0 for f_bot):
      0. Linear interpolation with human/jittered polling timestamps
      1. Minimum-jerk / 5th-order polynomial smooth trajectory with realistic timestamps
      2. Quadratic Bezier trajectory with realistic timestamps
      3. Spatio-temporally jittered human trajectories
      4. Fixed-tick quantized mouse trajectories (25-50 ms)
    """
    B, T = raw_times.shape
    device = raw_times.device
    dtype = raw_times.dtype

    bot_type = torch.randint(0, 5, (B,), device=device)
    s = torch.linspace(0.0, 1.0, T, device=device, dtype=dtype).unsqueeze(0)  # [1, T]
    p0 = raw_xy[:, 0:1, :]
    p1 = raw_xy[:, -1:, :]
    # Fallback endpoint if window loops back near origin
    disp = (p1 - p0).norm(dim=-1, keepdim=True)
    p1 = torch.where(disp < 20.0, p0 + torch.randn_like(p0) * 200.0, p1)

    t_out = torch.zeros_like(raw_times)
    xy_out = torch.zeros_like(raw_xy)

    # Type 0: Linear interpolation with realistic timestamps
    m0 = bot_type == 0
    if m0.any():
        k0 = int(m0.sum().item())
        t_out[m0] = _sample_bot_timestamps(raw_times[m0], eps_min=eps_min)
        xy_out[m0] = p0[m0] + s.unsqueeze(-1) * (p1[m0] - p0[m0]) + torch.randn((k0, T, 2), device=device, dtype=dtype) * 0.5

    # Type 1: Minimum-jerk / cubic-spline smooth trajectory with realistic timestamps
    m1 = bot_type == 1
    if m1.any():
        t_out[m1] = _sample_bot_timestamps(raw_times[m1], eps_min=eps_min)
        mj = 10 * s.pow(3) - 15 * s.pow(4) + 6 * s.pow(5)
        xy_out[m1] = p0[m1] + mj.unsqueeze(-1) * (p1[m1] - p0[m1])

    # Type 2: Quadratic Bezier curve with realistic timestamps
    m2 = bot_type == 2
    if m2.any():
        k2 = int(m2.sum().item())
        t_out[m2] = _sample_bot_timestamps(raw_times[m2], eps_min=eps_min)
        ctrl = 0.5 * (p0[m2] + p1[m2]) + torch.randn((k2, 1, 2), device=device, dtype=dtype) * 80.0
        one_s = 1.0 - s
        xy_out[m2] = (
            one_s.pow(2).unsqueeze(-1) * p0[m2]
            + (2 * one_s * s).unsqueeze(-1) * ctrl
            + s.pow(2).unsqueeze(-1) * p1[m2]
        )

    # Type 3: Spatio-temporal jittered human
    m3 = bot_type == 3
    if m3.any():
        k3 = int(m3.sum().item())
        dmax = torch.empty((k3, 1), device=device, dtype=dtype).uniform_(0.025, 0.120)
        deltas = torch.rand((k3, T), device=device, dtype=dtype) * dmax
        t_out[m3], _ = apply_causal_delays(raw_times[m3], deltas, eps_min=eps_min)
        xy_out[m3] = raw_xy[m3] + torch.randn((k3, T, 2), device=device, dtype=dtype) * 4.0

    # Type 4: Fixed-tick quantized human (25-50 ms)
    m4 = bot_type == 4
    if m4.any():
        k4 = int(m4.sum().item())
        ticks = torch.empty((k4, 1), device=device, dtype=dtype).uniform_(0.025, 0.055)
        quant = torch.ceil(raw_times[m4] / ticks) * ticks
        deltas = (quant - raw_times[m4]).clamp(min=0.0)
        t_out[m4], _ = apply_causal_delays(raw_times[m4], deltas, eps_min=eps_min)
        xy_out[m4] = raw_xy[m4]

    return recompute_mouse_features(t_out, xy_out, is_click, eps_min=eps_min)
