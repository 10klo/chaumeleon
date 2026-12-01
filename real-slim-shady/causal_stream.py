"""Differentiable strictly causal event-stream buffer and kinematic recomputation layer.

Enforces raw chronological event causality:
  1. Perturbations are strictly non-negative causal delays delta_i >= 0.
  2. Emitted timestamps satisfy t_tilde_i = max(t_i + delta_i, t_tilde_{i-1} + eps_min),
     preserving strict physical event ordering (no key released before pressed, no scrambled order).
  3. All downstream features (H, DD, UD) are deterministically and differentiably recomputed
     from emitted timestamps, guaranteeing DD_tilde == H_tilde + UD_tilde identically.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def smooth_bounded_delay(raw_logit: Tensor, delta_max_sec: float) -> Tensor:
    """Map unconstrained network output to [0, delta_max_sec) with non-vanishing gradients.

    Uses delta_max * tanh(softplus(x) / delta_max), which behaves like softplus(x) near 0
    while smoothly saturating below delta_max_sec without hard-clamping gradients to zero.
    """
    if delta_max_sec <= 0.0:
        return torch.zeros_like(raw_logit)
    sp = F.softplus(raw_logit)
    return delta_max_sec * torch.tanh(sp / delta_max_sec)


def apply_causal_delays(
    raw_times: Tensor,
    deltas: Tensor,
    eps_min: float = 0.001,
) -> Tuple[Tensor, Tensor]:
    """Apply non-negative causal delays to raw chronological event timestamps.

    Args:
        raw_times: [B, T] non-decreasing raw hardware timestamps (seconds).
        deltas:    [B, T] non-negative causal delays (seconds), delta_i >= 0.
        eps_min:   minimum physical inter-event separation (seconds, default 1 ms).

    Returns:
        emitted_times: [B, T] strictly increasing emitted timestamps (seconds).
        realized_lag:  [B, T] realized UX lag (emitted_times - raw_times >= 0).
    """
    if raw_times.shape != deltas.shape:
        raise ValueError(f"Shape mismatch: raw_times {raw_times.shape} vs deltas {deltas.shape}")
    if torch.any(deltas < -1e-9):
        raise ValueError("Causal delays must be non-negative (delta_i >= 0).")

    _, T = raw_times.shape
    emitted = []
    prev_t = raw_times[:, 0] + deltas[:, 0]
    emitted.append(prev_t)
    for i in range(1, T):
        candidate = raw_times[:, i] + deltas[:, i]
        curr_t = torch.maximum(candidate, prev_t + eps_min)
        emitted.append(curr_t)
        prev_t = curr_t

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
        emitted_times: [B, 22] emitted chronological event timestamps (seconds).
        down_pos:      [B, 11] indices in [0, 21] for each key's PRESS event.
        up_pos:        [B, 11] indices in [0, 21] for each key's RELEASE event.

    Returns:
        Dictionary containing:
          - H:         [B, 11] hold durations (t_up_k - t_down_k)
          - DD:        [B, 10] down-down digraph latencies (t_down_{k+1} - t_down_k)
          - UD:        [B, 10] up-down digraph latencies (t_down_{k+1} - t_up_k == DD - H)
          - flat_31:   [B, 31] canonical CMU vector [H(11), DD(10), UD(10)]
          - seq_key:   [B, 11, 3] per-key [H_k, DD_k, UD_k] (last DD/UD zero-padded)
          - key_kin:   [B, 11, 9] [H, DD, UD] + 1st & 2nd finite differences
          - stream_dt: [B, 21] inter-event gaps (t_tilde_{i+1} - t_tilde_i)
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

    stream_dt = emitted_times[:, 1:] - emitted_times[:, :-1]  # [B, 21]
    dt_unsq = stream_dt.unsqueeze(-1)                         # [B, 21, 1]
    d1_dt, d2_dt = finite_diffs(dt_unsq)
    dt_kin = torch.cat([dt_unsq, d1_dt, d2_dt], dim=-1)       # [B, 21, 3]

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

    def __init__(self, eps_min: float = 0.001) -> None:
        super().__init__()
        self.eps_min = eps_min

    def forward(
        self,
        raw_times: Tensor,
        deltas: Tensor,
        down_pos: Tensor,
        up_pos: Tensor,
    ) -> Dict[str, Tensor]:
        emitted_times, realized_lag = apply_causal_delays(
            raw_times, deltas, eps_min=self.eps_min
        )
        feats = recompute_keystroke_features(emitted_times, down_pos, up_pos)
        feats["emitted_times"] = emitted_times
        feats["realized_lag"] = realized_lag
        return feats
