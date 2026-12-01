"""Neural architectures for Experiment II:
  - UserIdentifierBiGRU (f_id): 2-layer BiGRU + attention pooling + linear head
  - UserIdentifierCNN: external cross-architecture 1D-CNN verifier
  - HumanBotDiscriminatorCNN (f_bot): multi-scale (3,5,7) 1D-CNN on raw deltas + derivatives
  - CausalCloakerGRU (G_theta): strictly unidirectional 2-layer GRUCell with buffer lag feedback
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from causal_stream import apply_causal_delays, recompute_keystroke_features
from data import CMUStats


class UserIdentifierBiGRU(nn.Module):
    """2-layer Bidirectional GRU + additive attention pooling for user re-identification."""

    def __init__(
        self,
        input_dim: int = 3,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_users: int = 51,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        out_dim = hidden_dim * 2
        self.attn = nn.Sequential(
            nn.Linear(out_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(out_dim, num_users)

    def forward(self, seq_key: Tensor, stats: Optional[CMUStats] = None) -> Tensor:
        """Args: seq_key [B, 11, 3]. Returns logits [B, num_users]."""
        x = seq_key
        if stats is not None:
            x = (x - stats.seq_key_mean) / stats.seq_key_std
        if not self.training and x.requires_grad:
            # cuDNN RNN backward requires training mode; native kernel supports eval-mode grads.
            with torch.backends.cudnn.flags(enabled=False):
                h, _ = self.gru(x)
        else:
            h, _ = self.gru(x)  # [B, 11, 2*H]
        weights = torch.softmax(self.attn(h), dim=1)  # [B, 11, 1]
        pooled = (h * weights).sum(dim=1)  # [B, 2*H]
        pooled = self.dropout(self.norm(pooled))
        return self.head(pooled)


class UserIdentifierCNN(nn.Module):
    """External cross-architecture 1D-CNN verifier for adaptive re-ID."""

    def __init__(
        self,
        input_dim: int = 3,
        channels: int = 96,
        num_users: int = 51,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.conv_k3 = nn.Conv1d(input_dim, channels, kernel_size=3, padding=1)
        self.conv_k5 = nn.Conv1d(input_dim, channels, kernel_size=5, padding=2)
        self.mix = nn.Conv1d(channels * 2, channels * 2, kernel_size=3, padding=1)
        self.norm = nn.LayerNorm(channels * 4)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(channels * 4, channels * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels * 2, num_users),
        )

    def forward(self, seq_key: Tensor, stats: Optional[CMUStats] = None) -> Tensor:
        x = seq_key
        if stats is not None:
            x = (x - stats.seq_key_mean) / stats.seq_key_std
        xt = x.transpose(1, 2)  # [B, C, L]
        h = torch.cat([F.gelu(self.conv_k3(xt)), F.gelu(self.conv_k5(xt))], dim=1)
        h = F.gelu(self.mix(h))
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        return self.classifier(self.norm(pooled))


class _MultiScaleStem(nn.Module):
    """Parallel 1D-CNN branches with kernel sizes (3, 5, 7) and mean/std/max pooling."""

    def __init__(self, in_channels: int, branch_channels: int = 48) -> None:
        super().__init__()
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(in_channels, branch_channels, kernel_size=k, padding=k // 2),
                    nn.GELU(),
                    nn.Conv1d(branch_channels, branch_channels, kernel_size=k, padding=k // 2),
                    nn.GELU(),
                )
                for k in (3, 5, 7)
            ]
        )
        self.out_dim = branch_channels * 3 * 3  # 3 branches * (mean, std, max)

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, L, C]
        xt = x.transpose(1, 2)  # [B, C, L]
        feats = []
        for branch in self.branches:
            h = branch(xt)
            mean_p = h.mean(dim=-1)
            std_p = h.var(dim=-1, unbiased=False).add(1e-6).sqrt()
            max_p = h.amax(dim=-1)
            feats.extend([mean_p, std_p, max_p])
        return torch.cat(feats, dim=-1)


class HumanBotDiscriminatorCNN(nn.Module):
    """Multi-scale 1D-CNN operating on raw timing deltas and higher-order derivatives.

    Inspects both keystroke-level kinematics (H, DD, UD + 1st/2nd diffs) and raw
    event-stream inter-event intervals (dt + 1st/2nd diffs) so uncorrelated jitter,
    constant-rate templates, or fixed-tick quantization are sharply penalized.
    """

    def __init__(self, branch_channels: int = 48, dropout: float = 0.2) -> None:
        super().__init__()
        self.key_stem = _MultiScaleStem(in_channels=9, branch_channels=branch_channels)
        self.dt_stem = _MultiScaleStem(in_channels=3, branch_channels=branch_channels)
        total_dim = self.key_stem.out_dim + self.dt_stem.out_dim
        self.norm = nn.LayerNorm(total_dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(total_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        key_kin: Tensor,
        dt_kin: Tensor,
        stats: Optional[CMUStats] = None,
    ) -> Tensor:
        """Returns scalar human logit [B] (higher => more human)."""
        kk = key_kin
        dk = dt_kin
        if stats is not None:
            kk = (kk - stats.key_kin_mean) / stats.key_kin_std
            dk = (dk - stats.dt_kin_mean) / stats.dt_kin_std
        feat = torch.cat([self.key_stem(kk), self.dt_stem(dk)], dim=-1)
        return self.head(self.norm(feat)).squeeze(-1)


class CausalCloakerGRU(nn.Module):
    """Strictly causal 2-layer unidirectional GRUCell cloaker with lag feedback & latent z.

    At chronological event step i = 0..T-1, the cloaker observes ONLY:
      - raw inter-event delta (t_i - t_{i-1})
      - current event identity (key_id one-hot + is_up)
      - current accumulated buffer lag b_i = t_tilde_{i-1} - t_{i-1}
      - per-session/repetition latent noise z ~ N(0, I_{z_dim})
    and immediately emits causal delay delta_i in [0, delta_max_sec) and emitted t_tilde_i.
    """

    def __init__(
        self,
        num_keys: int = 11,
        hidden_dim: int = 64,
        z_dim: int = 8,
        delta_max_sec: float = 0.060,
        eps_min: float = 0.001,
    ) -> None:
        super().__init__()
        self.num_keys = num_keys
        self.hidden_dim = hidden_dim
        self.z_dim = z_dim
        self.delta_max_sec = float(delta_max_sec)
        self.eps_min = float(eps_min)

        # Input per step: raw_dt (1) + key_onehot (11) + is_up (1) + lag_b_i (1) + z (z_dim)
        in_dim = 1 + num_keys + 1 + 1 + max(z_dim, 0)
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.z_init1 = nn.Linear(z_dim, hidden_dim) if z_dim > 0 else None
        self.z_init2 = nn.Linear(z_dim, hidden_dim) if z_dim > 0 else None
        self.cell1 = nn.GRUCell(hidden_dim, hidden_dim)
        self.cell2 = nn.GRUCell(hidden_dim, hidden_dim)
        self.out_head = nn.Linear(hidden_dim, 1)
        # Initialize bias negatively so initial delays start gently (~12% of delta_max)
        nn.init.constant_(self.out_head.bias, -2.0)

    def forward(
        self,
        raw_times: Tensor,
        key_ids: Tensor,
        is_up: Tensor,
        down_pos: Tensor,
        up_pos: Tensor,
        z: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """Unroll strictly causally over raw chronological events and recompute features."""
        B, T = raw_times.shape
        device = raw_times.device
        dtype = raw_times.dtype

        if self.z_dim > 0:
            if z is None:
                z = torch.randn(B, self.z_dim, device=device, dtype=dtype)
        else:
            z = torch.empty(B, 0, device=device, dtype=dtype)

        key_oh = F.one_hot(key_ids, num_classes=self.num_keys).to(dtype=dtype)  # [B, T, K]
        is_up_f = is_up.to(dtype=dtype).unsqueeze(-1)                          # [B, T, 1]

        raw_dt = torch.zeros_like(raw_times)
        raw_dt[:, 1:] = raw_times[:, 1:] - raw_times[:, :-1]
        # Scale timings to ~100 ms units so network inputs are well-conditioned O(1)
        raw_dt_scaled = (raw_dt / 0.1).unsqueeze(-1)  # [B, T, 1]

        if self.z_dim > 0 and self.z_init1 is not None and self.z_init2 is not None:
            h1 = torch.tanh(self.z_init1(z))
            h2 = torch.tanh(self.z_init2(z))
        else:
            h1 = torch.zeros(B, self.hidden_dim, device=device, dtype=dtype)
            h2 = torch.zeros(B, self.hidden_dim, device=device, dtype=dtype)
        prev_lag = torch.zeros(B, device=device, dtype=dtype)
        key_down_t = torch.zeros(B, self.num_keys, device=device, dtype=dtype)
        last_down_t = torch.full((B,), -1e9, device=device, dtype=dtype)

        deltas_list = []
        emitted_list = []
        lags_list = []

        for i in range(T):
            step_in = torch.cat(
                [
                    raw_dt_scaled[:, i],             # [B, 1]
                    key_oh[:, i],                    # [B, K]
                    is_up_f[:, i],                   # [B, 1]
                    (prev_lag / 0.1).unsqueeze(-1),  # [B, 1]
                    z,                               # [B, z_dim]
                ],
                dim=-1,
            )
            x_emb = F.gelu(self.in_proj(step_in))
            h1 = self.cell1(x_emb, h1)
            h2 = self.cell2(h1, h2)

            logit = self.out_head(h2).squeeze(-1)
            if self.delta_max_sec > 0.0:
                delta_i = self.delta_max_sec * torch.tanh(F.softplus(logit))
            else:
                delta_i = torch.zeros(B, device=device, dtype=dtype)

            # Physically exact keyboard causality:
            # - Key-down preserves character order (>= last_down_t + eps_min)
            # - Key-up follows its own key-down (>= key_down_t[k_i] + eps_min)
            up_i = is_up[:, i]
            k_oh = key_oh[:, i]
            same_key_down = (key_down_t * k_oh).sum(dim=-1)
            min_allowed = torch.where(up_i == 0, last_down_t + self.eps_min, same_key_down + self.eps_min)
            emitted_i = torch.maximum(raw_times[:, i] + delta_i, min_allowed)

            lag_i = emitted_i - raw_times[:, i]

            deltas_list.append(delta_i)
            emitted_list.append(emitted_i)
            lags_list.append(lag_i)

            is_down = up_i == 0
            last_down_t = torch.where(is_down, emitted_i, last_down_t)
            down_mask = is_down.to(dtype).unsqueeze(-1) * k_oh
            key_down_t = key_down_t * (1.0 - down_mask) + emitted_i.unsqueeze(-1) * down_mask
            prev_lag = lag_i

        deltas = torch.stack(deltas_list, dim=1)         # [B, T]
        emitted_times = torch.stack(emitted_list, dim=1) # [B, T]
        realized_lag = torch.stack(lags_list, dim=1)     # [B, T]

        feats = recompute_keystroke_features(emitted_times, down_pos, up_pos)
        feats["deltas"] = deltas
        feats["emitted_times"] = emitted_times
        feats["realized_lag"] = realized_lag
        return feats
