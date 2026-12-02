"""Differentiable strictly causal event-stream buffer and kinematic recomputation layer.

Enforces raw chronological event causality with physically exact keyboard constraints:
  1. Perturbations are strictly non-negative causal delays delta_i >= 0 (never emit before press/release).
  2. Character typing order is strictly preserved: t_tilde_down[k] >= t_tilde_down[k-1] + eps_min.
  3. Same-key physical ordering is strictly preserved: t_tilde_up[k] >= t_tilde_down[k] + eps_min.
  4. Cross-key release vs. next-key press may naturally cross (allowing rollover creation/removal
     without scrambling typed characters or leaking an immutable 10-bit rollover fingerprint).
  5. All downstream features (H, DD, UD) and sorted inter-event gaps (stream_dt) are deterministically
     and differentiably recomputed from emitted timestamps, guaranteeing DD_tilde == H_tilde + UD_tilde.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def smooth_bounded_delay(raw_logit: Tensor, delta_max_sec: float) -> Tensor:
    """Map unconstrained network output to [0, delta_max_sec) with non-vanishing gradients."""
    if delta_max_sec <= 0.0:
        return torch.zeros_like(raw_logit)
    return delta_max_sec * torch.tanh(F.softplus(raw_logit))


def apply_causal_delays(
    raw_times: Tensor,
    deltas: Tensor,
    eps_min: float = 0.001,
    key_ids: Optional[Tensor] = None,
    is_up: Optional[Tensor] = None,
    num_keys: int = 11,
) -> Tuple[Tensor, Tensor]:
    """Apply non-negative causal delays to raw chronological event timestamps.

    When key_ids and is_up are provided, enforces physically exact keyboard ordering:
      - Key-down events preserve character order: t_tilde_i >= t_tilde_last_down + eps_min
      - Key-up events follow their own key-down:  t_tilde_i >= t_tilde_down[key_i] + eps_min
    Otherwise falls back to strict global monotonicity: t_tilde_i >= t_tilde_{i-1} + eps_min.

    Args:
        raw_times: [B, T] non-decreasing raw hardware timestamps (seconds).
        deltas:    [B, T] non-negative causal delays (seconds), delta_i >= 0.
        eps_min:   minimum physical separation (seconds, default 1 ms).
        key_ids:   optional [B, T] key index in [0, num_keys - 1].
        is_up:     optional [B, T] event type (0 = keydown, 1 = keyup).
        num_keys:  number of key slots (default 11 for CMU password).

    Returns:
        emitted_times: [B, T] emitted timestamps aligned to raw event slots (seconds).
        realized_lag:  [B, T] realized UX lag (emitted_times - raw_times >= 0).
    """
    if raw_times.shape != deltas.shape:
        raise ValueError(f"Shape mismatch: raw_times {raw_times.shape} vs deltas {deltas.shape}")
    if torch.any(deltas < -1e-9):
        raise ValueError("Causal delays must be non-negative (delta_i >= 0).")

    B, T = raw_times.shape
    device = raw_times.device
    dtype = raw_times.dtype

    if key_ids is None or is_up is None:
        emitted = []
        prev_t = raw_times[:, 0] + deltas[:, 0]
        emitted.append(prev_t)
        for i in range(1, T):
            candidate = raw_times[:, i] + deltas[:, i]
            curr_t = torch.maximum(candidate, prev_t + eps_min)
            emitted.append(curr_t)
            prev_t = curr_t
        emitted_times = torch.stack(emitted, dim=1)
        return emitted_times, emitted_times - raw_times

    key_oh = F.one_hot(key_ids, num_classes=num_keys).to(dtype=dtype)  # [B, T, K]
    key_down_t = torch.zeros(B, num_keys, device=device, dtype=dtype)
    last_down_t = torch.full((B,), -1e9, device=device, dtype=dtype)

    emitted = []
    for i in range(T):
        up_i = is_up[:, i]
        k_oh = key_oh[:, i]
        same_key_down = (key_down_t * k_oh).sum(dim=-1)
        min_allowed = torch.where(up_i == 0, last_down_t + eps_min, same_key_down + eps_min)
        curr_t = torch.maximum(raw_times[:, i] + deltas[:, i], min_allowed)
        emitted.append(curr_t)

        is_down = up_i == 0
        last_down_t = torch.where(is_down, curr_t, last_down_t)
        down_mask = is_down.to(dtype).unsqueeze(-1) * k_oh
        key_down_t = key_down_t * (1.0 - down_mask) + curr_t.unsqueeze(-1) * down_mask

    emitted_times = torch.stack(emitted, dim=1)
    realized_lag = emitted_times - raw_times
    return emitted_times, realized_lag


def finite_diffs(seq: Tensor) -> Tuple[Tensor, Tensor]:
    """Compute zero-padded 1st and 2nd temporal finite differences along dim=1."""
    d1 = torch.zeros_like(seq)
    d1[:, 1:] = seq[:, 1:] - seq[:, :-1]
    d2 = torch.zeros_like(seq)
    d2[:, 2:] = d1[:, 2:] - d1[:, 1:-1]
    return d1, d2


def recompute_keystroke_features(
    emitted_times: Tensor,
    down_pos: Tensor,
    up_pos: Tensor,
) -> Dict[str, Tensor]:
    """Deterministically and differentiably recompute CMU keystroke features from emitted timestamps.

    Args:
        emitted_times: [B, 22] emitted timestamps aligned to raw event indices (seconds).
        down_pos:      [B, 11] indices in [0, 21] for each key's PRESS event.
        up_pos:        [B, 11] indices in [0, 21] for each key's RELEASE event.

    Returns:
        Dictionary containing:
          - H:         [B, 11] hold durations (t_up_k - t_down_k >= eps_min)
          - DD:        [B, 10] down-down digraph latencies (t_down_{k+1} - t_down_k >= eps_min)
          - UD:        [B, 10] up-down digraph latencies (t_down_{k+1} - t_up_k == DD - H)
          - flat_31:   [B, 31] canonical CMU vector [H(11), DD(10), UD(10)]
          - seq_key:   [B, 11, 3] per-key [H_k, DD_k, UD_k] (last DD/UD zero-padded)
          - key_kin:   [B, 11, 9] [H, DD, UD] + 1st & 2nd finite differences
          - stream_dt: [B, 21] chronological inter-event gaps of sorted emitted timestamps (>= 0)
          - dt_kin:    [B, 21, 3] [dt, d1_dt, d2_dt]
    """
    t_down = torch.gather(emitted_times, 1, down_pos)  # [B, 11]
    t_up = torch.gather(emitted_times, 1, up_pos)      # [B, 11]

    H = t_up - t_down                                  # [B, 11]
    DD = t_down[:, 1:] - t_down[:, :-1]                # [B, 10]
    UD = t_down[:, 1:] - t_up[:, :-1]                  # [B, 10] == DD - H[:, :-1]

    flat_31 = torch.cat([H, DD, UD], dim=1)            # [B, 31]

    dd_pad = F.pad(DD, (0, 1), value=0.0)              # [B, 11]
    ud_pad = F.pad(UD, (0, 1), value=0.0)              # [B, 11]
    seq_key = torch.stack([H, dd_pad, ud_pad], dim=-1) # [B, 11, 3]

    d1_key, d2_key = finite_diffs(seq_key)
    key_kin = torch.cat([seq_key, d1_key, d2_key], dim=-1)  # [B, 11, 9]

    # Sort emitted timestamps differentiably so wire-level inter-event gaps are chronological >= 0
    sorted_emitted = torch.sort(emitted_times, dim=1).values
    stream_dt = sorted_emitted[:, 1:] - sorted_emitted[:, :-1]  # [B, 21]
    dt_unsq = stream_dt.unsqueeze(-1)                           # [B, 21, 1]
    d1_dt, d2_dt = finite_diffs(dt_unsq)
    dt_kin = torch.cat([dt_unsq, d1_dt, d2_dt], dim=-1)         # [B, 21, 3]

    return {
        "H": H,
        "DD": DD,
        "UD": UD,
        "flat_31": flat_31,
        "seq_key": seq_key,
        "key_kin": key_kin,
        "stream_dt": stream_dt,
        "dt_kin": dt_kin,
    }


class CausalKeystrokeStream(nn.Module):
    """Module wrapper around causal delay emission + differentiable CMU feature recomputation."""

    def __init__(self, eps_min: float = 0.001, num_keys: int = 11) -> None:
        super().__init__()
        self.eps_min = eps_min
        self.num_keys = num_keys

    def forward(
        self,
        raw_times: Tensor,
        deltas: Tensor,
        down_pos: Tensor,
        up_pos: Tensor,
        key_ids: Optional[Tensor] = None,
        is_up: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        emitted_times, realized_lag = apply_causal_delays(
            raw_times,
            deltas,
            eps_min=self.eps_min,
            key_ids=key_ids,
            is_up=is_up,
            num_keys=self.num_keys,
        )
        feats = recompute_keystroke_features(emitted_times, down_pos, up_pos)
        feats["emitted_times"] = emitted_times
        feats["realized_lag"] = realized_lag
        return feats


def compute_causal_pin_weights(
    raw_times: Tensor,
    raw_xy: Tensor,
    is_click: Tensor,
    eps_min: float = 0.001,
    v_thresh: float = 60.0,
    gamma: float = 0.05,
    ema_alpha: float = 0.35,
) -> Tensor:
    """Compute strictly causal Fitts's-Law velocity-gated click-endpoint pinning weights in [0, 1].

    Uses only past cursor displacements/speeds so future clicks are never peeked at:
      - As a human decelerates toward a UI target, past EMA speed drops and w_i -> 0 smoothly.
      - On any actual click event (is_click == 1), w_i is hard-zeroed (100% click accuracy).
    """
    B, T = raw_times.shape
    device = raw_times.device
    dtype = raw_times.dtype

    dt = torch.full((B, T), eps_min, device=device, dtype=dtype)
    dt[:, 1:] = (raw_times[:, 1:] - raw_times[:, :-1]).clamp(min=eps_min)
    dxy = torch.zeros(B, T, 2, device=device, dtype=dtype)
    dxy[:, 1:] = raw_xy[:, 1:] - raw_xy[:, :-1]
    inst_speed = torch.sqrt(dxy.pow(2).sum(dim=-1) + 1e-8) / dt  # [B, T] px/s
    inst_speed[:, 0] = 0.0

    ema_list = []
    ema_v = torch.zeros(B, device=device, dtype=dtype)
    for i in range(T):
        ema_v = ema_alpha * inst_speed[:, i] + (1.0 - ema_alpha) * ema_v
        ema_list.append(ema_v)
    ema_speed = torch.stack(ema_list, dim=1)  # [B, T]

    vel_gate = torch.sigmoid(gamma * (ema_speed - v_thresh))
    click_mask = (1.0 - is_click.to(dtype=dtype)).clamp(0.0, 1.0)
    return vel_gate * click_mask


def apply_spatial_envelope_and_pinning(
    raw_xy: Tensor,
    spatial_logits: Tensor,
    pin_weights: Tensor,
    r_max_px: float = 12.0,
) -> Tuple[Tensor, Tensor]:
    """Apply radial tanh spatial envelope (||dp||_2 <= r_max_px) and click-endpoint pinning."""
    norms = torch.sqrt(spatial_logits.pow(2).sum(dim=-1, keepdim=True) + 1e-8)
    unit_dir = spatial_logits / norms
    bounded_offset = r_max_px * torch.tanh(norms) * unit_dir
    pinned_offset = bounded_offset * pin_weights.unsqueeze(-1)
    return raw_xy + pinned_offset, pinned_offset


def recompute_mouse_features(
    emitted_times: Tensor,
    emitted_xy: Tensor,
    is_click: Tensor,
    eps_min: float = 0.001,
) -> Dict[str, Tensor]:
    """Differentiably recompute mouse kinematics (dt, v, a, curvature, jerk) from (t_tilde, x_tilde, y_tilde)."""
    dt = (emitted_times[:, 1:] - emitted_times[:, :-1]).clamp(min=eps_min)  # [B, T-1]
    dxy = emitted_xy[:, 1:] - emitted_xy[:, :-1]                            # [B, T-1, 2]
    ds = torch.sqrt(dxy.pow(2).sum(dim=-1) + 1e-6)                          # [B, T-1]

    vx = dxy[..., 0] / dt
    vy = dxy[..., 1] / dt
    v = ds / dt

    # Acceleration [B, T-1] (0 at index 0)
    dvx = torch.zeros_like(vx)
    dvx[:, 1:] = vx[:, 1:] - vx[:, :-1]
    dvy = torch.zeros_like(vy)
    dvy[:, 1:] = vy[:, 1:] - vy[:, :-1]
    dv = torch.zeros_like(v)
    dv[:, 1:] = v[:, 1:] - v[:, :-1]

    ax = dvx / dt
    ay = dvy / dt
    a = dv / dt

    # Curvature kappa = |vx*ay - vy*ax| / (v^2 + c)^(3/2) stabilized for low speeds
    cross = (vx * ay - vy * ax).abs()
    kappa = cross / (v.pow(2) + 25.0).pow(1.5)

    # Jerk j = da / dt [B, T-1]
    da = torch.zeros_like(a)
    da[:, 1:] = a[:, 1:] - a[:, :-1]
    jerk = da / dt

    # Smooth signed log-compression (asinh) prevents duplicate-tick spikes from blowing up neural stds
    dx_log = torch.asinh(dxy[..., 0] / 10.0)
    dy_log = torch.asinh(dxy[..., 1] / 10.0)
    vx_log = torch.asinh(vx / 200.0)
    vy_log = torch.asinh(vy / 200.0)
    v_log = torch.asinh(v / 200.0)
    a_log = torch.asinh(a / 2000.0)
    kappa_log = torch.asinh(kappa / 0.05)
    jerk_log = torch.asinh(jerk / 20000.0)

    click_seq = is_click[:, 1:].to(dtype=dt.dtype)
    id_seq = torch.stack(
        [dt, dx_log, dy_log, vx_log, vy_log, v_log, a_log, click_seq], dim=-1
    )  # [B, T-1, 8]

    d1_dt, d2_dt = finite_diffs(dt.unsqueeze(-1))
    bot_kin = torch.cat(
        [
            torch.stack([dt, v_log, a_log, kappa_log, jerk_log], dim=-1),
            d1_dt,
            d2_dt,
        ],
        dim=-1,
    )  # [B, T-1, 7]

    return {
        "dt": dt,
        "dxy": dxy,
        "v": v,
        "a": a,
        "kappa": kappa,
        "jerk": jerk,
        "v_log": v_log,
        "jerk_log": jerk_log,
        "id_seq": id_seq,
        "bot_kin": bot_kin,
    }


class CausalMouseStream(nn.Module):
    """Differentiable causal buffer + radial spatial envelope + click pinning + mouse kinematics."""

    def __init__(
        self,
        eps_min: float = 0.001,
        r_max_px: float = 12.0,
        v_thresh: float = 60.0,
        gamma: float = 0.05,
    ) -> None:
        super().__init__()
        self.eps_min = eps_min
        self.r_max_px = r_max_px
        self.v_thresh = v_thresh
        self.gamma = gamma

    def forward(
        self,
        raw_times: Tensor,
        raw_xy: Tensor,
        deltas: Tensor,
        spatial_logits: Tensor,
        is_click: Tensor,
    ) -> Dict[str, Tensor]:
        emitted_times, realized_lag = apply_causal_delays(
            raw_times, deltas, eps_min=self.eps_min
        )
        pin_w = compute_causal_pin_weights(
            raw_times, raw_xy, is_click, eps_min=self.eps_min, v_thresh=self.v_thresh, gamma=self.gamma
        )
        emitted_xy, spatial_offsets = apply_spatial_envelope_and_pinning(
            raw_xy, spatial_logits, pin_w, r_max_px=self.r_max_px
        )
        feats = recompute_mouse_features(emitted_times, emitted_xy, is_click, eps_min=self.eps_min)
        feats["deltas"] = deltas
        feats["emitted_times"] = emitted_times
        feats["emitted_xy"] = emitted_xy
        feats["realized_lag"] = realized_lag
        feats["spatial_offsets"] = spatial_offsets
        feats["pin_weights"] = pin_w
        return feats
