"""Dataset loading, exact chronological event-stream reconstruction, and strict session-disjoint splits."""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from config import CMU_DATASET_URL, DEFAULT_DATA_DIR


def download_cmu_dataset(data_dir: Path = DEFAULT_DATA_DIR) -> Path:
    """Download DSL-StrongPasswordData.csv atomically if not already cached."""
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "DSL-StrongPasswordData.csv"
    if csv_path.exists() and csv_path.stat().st_size > 1_000_000:
        return csv_path

    tmp_path = data_dir / "DSL-StrongPasswordData.csv.tmp"
    urllib.request.urlretrieve(CMU_DATASET_URL, tmp_path)
    os.replace(tmp_path, csv_path)
    return csv_path


def reconstruct_cmu_events_row(
    h_vals: np.ndarray,
    dd_vals: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct the exact 22-event chronological press/release stream for one CMU row.

    Args:
        h_vals:  [11] hold times H_0..H_10 (seconds).
        dd_vals: [10] down-down latencies DD_0..DD_9 (seconds).

    Returns:
        raw_times: [22] float32 sorted event timestamps starting at 0.0
        key_ids:   [22] int64 key index in [0, 10]
        is_up:     [22] int64 event type (0 = keydown, 1 = keyup)
        down_pos:  [11] int64 index in [0, 21] of each key's press event
        up_pos:    [11] int64 index in [0, 21] of each key's release event
    """
    t_down = np.zeros(11, dtype=np.float64)
    t_down[1:] = np.cumsum(dd_vals, dtype=np.float64)
    t_up = t_down + h_vals.astype(np.float64)

    events = []
    for k in range(11):
        # Tuple sort order: (timestamp, is_up, key_id) -> keydown (0) before keyup (1) on ties
        events.append((float(t_down[k]), 0, k))
        events.append((float(t_up[k]), 1, k))

    events.sort(key=lambda x: (x[0], x[1], x[2]))

    raw_times = np.array([e[0] for e in events], dtype=np.float32)
    is_up = np.array([e[1] for e in events], dtype=np.int64)
    key_ids = np.array([e[2] for e in events], dtype=np.int64)

    down_pos = np.zeros(11, dtype=np.int64)
    up_pos = np.zeros(11, dtype=np.int64)
    for idx, (_, up_flag, k) in enumerate(events):
        if up_flag == 0:
            down_pos[k] = idx
        else:
            up_pos[k] = idx

    return raw_times, key_ids, is_up, down_pos, up_pos


@dataclass
class CMUStats:
    """Training-split population statistics for normalization and L_var matching."""

    seq_key_mean: torch.Tensor   # [1, 1, 3]
    seq_key_std: torch.Tensor    # [1, 1, 3]
    flat_31_mean: torch.Tensor   # [1, 31]
    flat_31_std: torch.Tensor    # [1, 31]
    flat_31_corr: torch.Tensor   # [31, 31] population correlation matrix
    within_h_std: torch.Tensor   # scalar: mean within-sequence std of H
    within_dd_std: torch.Tensor  # scalar: mean within-sequence std of DD
    dt_mean: torch.Tensor        # [1, 1]
    dt_std: torch.Tensor         # [1, 1]
    key_kin_mean: torch.Tensor   # [1, 1, 9]
    key_kin_std: torch.Tensor    # [1, 1, 9]
    dt_kin_mean: torch.Tensor    # [1, 1, 3]
    dt_kin_std: torch.Tensor     # [1, 1, 3]

    def to(self, device: torch.device) -> "CMUStats":
        return CMUStats(
            seq_key_mean=self.seq_key_mean.to(device),
            seq_key_std=self.seq_key_std.to(device),
            flat_31_mean=self.flat_31_mean.to(device),
            flat_31_std=self.flat_31_std.to(device),
            flat_31_corr=self.flat_31_corr.to(device),
            within_h_std=self.within_h_std.to(device),
            within_dd_std=self.within_dd_std.to(device),
            dt_mean=self.dt_mean.to(device),
            dt_std=self.dt_std.to(device),
            key_kin_mean=self.key_kin_mean.to(device),
            key_kin_std=self.key_kin_std.to(device),
            dt_kin_mean=self.dt_kin_mean.to(device),
            dt_kin_std=self.dt_kin_std.to(device),
        )


class CMUKeystrokeDataset(Dataset):
    """PyTorch Dataset holding reconstructed 22-event streams and session metadata."""

    def __init__(
        self,
        raw_times: np.ndarray,
        key_ids: np.ndarray,
        is_up: np.ndarray,
        down_pos: np.ndarray,
        up_pos: np.ndarray,
        user_ids: np.ndarray,
        session_ids: np.ndarray,
        rep_ids: np.ndarray,
    ) -> None:
        self.raw_times = torch.from_numpy(raw_times).float()
        self.key_ids = torch.from_numpy(key_ids).long()
        self.is_up = torch.from_numpy(is_up).long()
        self.down_pos = torch.from_numpy(down_pos).long()
        self.up_pos = torch.from_numpy(up_pos).long()
        self.user_ids = torch.from_numpy(user_ids).long()
        self.session_ids = torch.from_numpy(session_ids).long()
        self.rep_ids = torch.from_numpy(rep_ids).long()

    def __len__(self) -> int:
        return self.raw_times.shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "raw_times": self.raw_times[idx],
            "key_ids": self.key_ids[idx],
            "is_up": self.is_up[idx],
            "down_pos": self.down_pos[idx],
            "up_pos": self.up_pos[idx],
            "user_id": self.user_ids[idx],
            "session_id": self.session_ids[idx],
            "rep_id": self.rep_ids[idx],
        }


def load_cmu_splits(
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Tuple[Dict[str, CMUKeystrokeDataset], CMUStats, pd.DataFrame]:
    """Load CMU dataset and build strictly session-disjoint Train/Val/Test splits.

    Split protocol (Spec Section 2.4):
      - Train: Sessions 1..6 (15,300 samples)
      - Val:   Session 7     (2,550 samples)
      - Test:  Session 8     (2,550 samples)
    """
    csv_path = download_cmu_dataset(data_dir)
    df = pd.read_csv(csv_path)

    h_cols = [c for c in df.columns if c.startswith("H.")]
    dd_cols = [c for c in df.columns if c.startswith("DD.")]
    ud_cols = [c for c in df.columns if c.startswith("UD.")]
    if len(h_cols) != 11 or len(dd_cols) != 10 or len(ud_cols) != 10:
        raise ValueError(
            f"Unexpected CMU schema: H={len(h_cols)}, DD={len(dd_cols)}, UD={len(ud_cols)}"
        )

    subjects = sorted(df["subject"].unique().tolist())
    subj_to_id = {s: i for i, s in enumerate(subjects)}

    h_mat = df[h_cols].to_numpy(dtype=np.float64)
    dd_mat = df[dd_cols].to_numpy(dtype=np.float64)

    n = len(df)
    raw_times = np.zeros((n, 22), dtype=np.float32)
    key_ids = np.zeros((n, 22), dtype=np.int64)
    is_up = np.zeros((n, 22), dtype=np.int64)
    down_pos = np.zeros((n, 11), dtype=np.int64)
    up_pos = np.zeros((n, 11), dtype=np.int64)

    for i in range(n):
        rt, kid, up, dp, up_p = reconstruct_cmu_events_row(h_mat[i], dd_mat[i])
        raw_times[i] = rt
        key_ids[i] = kid
        is_up[i] = up
        down_pos[i] = dp
        up_pos[i] = up_p

    user_ids = df["subject"].map(subj_to_id).to_numpy(dtype=np.int64)
    session_ids = df["sessionIndex"].to_numpy(dtype=np.int64)
    rep_ids = df["rep"].to_numpy(dtype=np.int64)

    masks = {
        "train": session_ids <= 6,
        "val": session_ids == 7,
        "test": session_ids == 8,
    }

    datasets: Dict[str, CMUKeystrokeDataset] = {}
    for split_name, mask in masks.items():
        datasets[split_name] = CMUKeystrokeDataset(
            raw_times=raw_times[mask],
            key_ids=key_ids[mask],
            is_up=is_up[mask],
            down_pos=down_pos[mask],
            up_pos=up_pos[mask],
            user_ids=user_ids[mask],
            session_ids=session_ids[mask],
            rep_ids=rep_ids[mask],
        )

    stats = compute_cmu_train_stats(datasets["train"])
    return datasets, stats, df


def compute_cmu_train_stats(train_ds: CMUKeystrokeDataset, eps_min: float = 0.001) -> CMUStats:
    """Compute population mean/std strictly from the uncloaked Train split (with causal baseline)."""
    from causal_stream import apply_causal_delays, recompute_keystroke_features

    zeros = torch.zeros_like(train_ds.raw_times)
    emitted, _ = apply_causal_delays(
        train_ds.raw_times,
        zeros,
        eps_min=eps_min,
        key_ids=train_ds.key_ids,
        is_up=train_ds.is_up,
    )
    feats = recompute_keystroke_features(emitted, train_ds.down_pos, train_ds.up_pos)

    seq_key = feats["seq_key"]   # [N, 11, 3]
    flat_31 = feats["flat_31"]   # [N, 31]
    stream_dt = feats["stream_dt"]  # [N, 21]
    key_kin = feats["key_kin"]   # [N, 11, 9]
    dt_kin = feats["dt_kin"]     # [N, 21, 3]

    f31_mean = flat_31.mean(dim=0, keepdim=True)
    f31_std = flat_31.std(dim=0, keepdim=True).clamp(min=1e-4)
    f31_norm = (flat_31 - f31_mean) / f31_std
    f31_corr = (f31_norm.T @ f31_norm) / float(f31_norm.shape[0])

    within_h_std = feats["H"].std(dim=1, unbiased=False).mean()
    within_dd_std = feats["DD"].std(dim=1, unbiased=False).mean()

    return CMUStats(
        seq_key_mean=seq_key.mean(dim=(0, 1), keepdim=True),
        seq_key_std=seq_key.std(dim=(0, 1), keepdim=True).clamp(min=1e-4),
        flat_31_mean=f31_mean,
        flat_31_std=f31_std,
        flat_31_corr=f31_corr,
        within_h_std=within_h_std,
        within_dd_std=within_dd_std,
        dt_mean=stream_dt.mean().view(1, 1),
        dt_std=stream_dt.std().clamp(min=1e-4).view(1, 1),
        key_kin_mean=key_kin.mean(dim=(0, 1), keepdim=True),
        key_kin_std=key_kin.std(dim=(0, 1), keepdim=True).clamp(min=1e-4),
        dt_kin_mean=dt_kin.mean(dim=(0, 1), keepdim=True),
        dt_kin_std=dt_kin.std(dim=(0, 1), keepdim=True).clamp(min=1e-4),
    )
