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
