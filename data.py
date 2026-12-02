"""Dataset loading, exact chronological event-stream reconstruction, and strict session-disjoint splits."""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from config import (
    BALABIT_DATASET_URL,
    CMU_DATASET_URL,
    DEFAULT_DATA_DIR,
    SAPIMOUSE_DATASET_URL,
)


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


def _download_zip(url: str, dest_path: Path) -> Path:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 1_000_000:
        return dest_path
    tmp_path = dest_path.with_suffix(".zip.tmp")
    urllib.request.urlretrieve(url, tmp_path)
    os.replace(tmp_path, dest_path)
    return dest_path


def _extract_mouse_windows(
    df: pd.DataFrame,
    ts_scale: float = 1.0,
    window_events: int = 128,
    max_gap_sec: float = 2.0,
    min_path_px: float = 40.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Segment one mouse session DataFrame into active fixed-length 128-event windows."""
    if df.empty or len(df) < window_events:
        return (
            np.zeros((0, window_events), dtype=np.float32),
            np.zeros((0, window_events, 2), dtype=np.float32),
            np.zeros((0, window_events), dtype=np.int64),
        )

    ts = pd.to_numeric(df["client timestamp"], errors="coerce").to_numpy(dtype=np.float64) * ts_scale
    x = pd.to_numeric(df["x"], errors="coerce").to_numpy(dtype=np.float64)
    y = pd.to_numeric(df["y"], errors="coerce").to_numpy(dtype=np.float64)
    state = df["state"].astype(str).to_numpy()

    valid = np.isfinite(ts) & np.isfinite(x) & np.isfinite(y)
    ts, x, y, state = ts[valid], x[valid], y[valid], state[valid]
    if len(ts) < window_events:
        return (
            np.zeros((0, window_events), dtype=np.float32),
            np.zeros((0, window_events, 2), dtype=np.float32),
            np.zeros((0, window_events), dtype=np.int64),
        )

    order = np.argsort(ts, kind="mergesort")
    ts, x, y, state = ts[order], x[order], y[order], state[order]
    is_click = np.isin(state, ["Pressed", "Released"]).astype(np.int64)

    # Coalesce duplicate / sub-0.1ms OS timestamp bursts while preserving click flags
    if len(ts) > 1:
        new_grp = np.empty(len(ts), dtype=bool)
        new_grp[0] = True
        new_grp[1:] = (ts[1:] - ts[:-1]) >= 1e-4
        if not new_grp.all():
            grp_starts = np.flatnonzero(new_grp)
            grp_ends = np.empty_like(grp_starts)
            grp_ends[:-1] = grp_starts[1:] - 1
            grp_ends[-1] = len(ts) - 1
            ts = ts[grp_ends]
            x = x[grp_ends]
            y = y[grp_ends]
            is_click = np.maximum.reduceat(is_click, grp_starts)

    if len(ts) < window_events:
        return (
            np.zeros((0, window_events), dtype=np.float32),
            np.zeros((0, window_events, 2), dtype=np.float32),
            np.zeros((0, window_events), dtype=np.int64),
        )

    # Split at idle gaps > max_gap_sec
    dts = np.diff(ts, prepend=ts[0])
    split_idx = np.where(dts > max_gap_sec)[0]
    bounds = [0] + split_idx.tolist() + [len(ts)]

    rt_list, xy_list, clk_list = [], [], []
    for s, e in zip(bounds[:-1], bounds[1:]):
        if e - s < window_events:
            continue
        for start in range(s, e - window_events + 1, window_events):
            end = start + window_events
            w_xy = np.stack([x[start:end] - x[start], y[start:end] - y[start]], axis=-1)
            path_len = float(np.sqrt((np.diff(w_xy, axis=0) ** 2).sum(axis=-1) + 1e-8).sum())
            if path_len < min_path_px:
                continue
            w_t = ts[start:end] - ts[start]
            rt_list.append(w_t.astype(np.float32))
            xy_list.append(w_xy.astype(np.float32))
            clk_list.append(is_click[start:end])

    if not rt_list:
        return (
            np.zeros((0, window_events), dtype=np.float32),
            np.zeros((0, window_events, 2), dtype=np.float32),
            np.zeros((0, window_events), dtype=np.int64),
        )
    return np.stack(rt_list), np.stack(xy_list), np.stack(clk_list)


@dataclass
class MouseStats:
    """Training-split population statistics for Track B normalization and L_var matching."""

    id_seq_mean: torch.Tensor   # [1, 1, 8]
    id_seq_std: torch.Tensor    # [1, 1, 8]
    bot_kin_mean: torch.Tensor  # [1, 1, 7]
    bot_kin_std: torch.Tensor   # [1, 1, 7]
    bot_kin_corr: torch.Tensor  # [7, 7]
    within_v_std: torch.Tensor  # scalar
    within_j_std: torch.Tensor  # scalar
    v_mean: torch.Tensor        # scalar (px/s)

    def to(self, device: torch.device) -> "MouseStats":
        return MouseStats(
            id_seq_mean=self.id_seq_mean.to(device),
            id_seq_std=self.id_seq_std.to(device),
            bot_kin_mean=self.bot_kin_mean.to(device),
            bot_kin_std=self.bot_kin_std.to(device),
            bot_kin_corr=self.bot_kin_corr.to(device),
            within_v_std=self.within_v_std.to(device),
            within_j_std=self.within_j_std.to(device),
            v_mean=self.v_mean.to(device),
        )


class MouseTrajectoryDataset(Dataset):
    """PyTorch Dataset holding fixed-length mouse trajectory windows."""

    def __init__(
        self,
        raw_times: np.ndarray,
        raw_xy: np.ndarray,
        is_click: np.ndarray,
        user_ids: np.ndarray,
    ) -> None:
        self.raw_times = torch.from_numpy(raw_times).float()
        self.raw_xy = torch.from_numpy(raw_xy).float()
        self.is_click = torch.from_numpy(is_click).long()
        self.user_ids = torch.from_numpy(user_ids).long()

    def __len__(self) -> int:
        return self.raw_times.shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "raw_times": self.raw_times[idx],
            "raw_xy": self.raw_xy[idx],
            "is_click": self.is_click[idx],
            "user_id": self.user_ids[idx],
        }


def compute_mouse_train_stats(train_ds: MouseTrajectoryDataset, eps_min: float = 0.001) -> MouseStats:
    """Compute population statistics strictly from the uncloaked mouse Train split."""
    from causal_stream import apply_causal_delays, recompute_mouse_features

    zeros = torch.zeros_like(train_ds.raw_times)
    emitted, _ = apply_causal_delays(train_ds.raw_times, zeros, eps_min=eps_min)
    feats = recompute_mouse_features(emitted, train_ds.raw_xy, train_ds.is_click, eps_min=eps_min)

    id_seq = feats["id_seq"]
    bot_kin = feats["bot_kin"]

    bk_mean = bot_kin.mean(dim=(0, 1), keepdim=True)
    bk_std = bot_kin.std(dim=(0, 1), keepdim=True).clamp(min=1e-4)
    bk_norm = ((bot_kin - bk_mean) / bk_std).reshape(-1, bot_kin.size(-1))
    bk_corr = (bk_norm.T @ bk_norm) / float(bk_norm.size(0))

    return MouseStats(
        id_seq_mean=id_seq.mean(dim=(0, 1), keepdim=True),
        id_seq_std=id_seq.std(dim=(0, 1), keepdim=True).clamp(min=1e-4),
        bot_kin_mean=bk_mean,
        bot_kin_std=bk_std,
        bot_kin_corr=bk_corr,
        within_v_std=feats["v_log"].std(dim=1, unbiased=False).mean(),
        within_j_std=feats["jerk_log"].std(dim=1, unbiased=False).mean(),
        v_mean=feats["v"].mean(),
    )


def _assemble_mouse_splits(
    split_buckets: Dict[str, List[Tuple[np.ndarray, np.ndarray, np.ndarray, int]]],
    window_events: int = 128,
) -> Tuple[Dict[str, MouseTrajectoryDataset], MouseStats]:
    datasets: Dict[str, MouseTrajectoryDataset] = {}
    for split_name, items in split_buckets.items():
        if not items:
            datasets[split_name] = MouseTrajectoryDataset(
                np.zeros((0, window_events), dtype=np.float32),
                np.zeros((0, window_events, 2), dtype=np.float32),
                np.zeros((0, window_events), dtype=np.int64),
                np.zeros((0,), dtype=np.int64),
            )
            continue
        rts = np.concatenate([x[0] for x in items], axis=0)
        xys = np.concatenate([x[1] for x in items], axis=0)
        clks = np.concatenate([x[2] for x in items], axis=0)
        uids = np.concatenate([np.full(len(x[0]), x[3], dtype=np.int64) for x in items], axis=0)
        datasets[split_name] = MouseTrajectoryDataset(rts, xys, clks, uids)

    stats = compute_mouse_train_stats(datasets["train"])
    return datasets, stats


def load_sapimouse_splits(
    data_dir: Path = DEFAULT_DATA_DIR,
    window_events: int = 128,
) -> Tuple[Dict[str, MouseTrajectoryDataset], MouseStats, int]:
    """Load SapiMouse (120 users) with strict S3 (80% train / 20% val) vs S1 (test) splits."""
    import zipfile

    zip_path = _download_zip(SAPIMOUSE_DATASET_URL, data_dir / "sapimouse.zip")
    user_files: Dict[str, Dict[str, List[str]]] = {}
    with zipfile.ZipFile(zip_path) as zf:
        for name in sorted(zf.namelist()):
            if not name.endswith(".csv"):
                continue
            parts = name.split("/")
            if len(parts) < 3:
                continue
            user = parts[1]
            bucket = user_files.setdefault(user, {"s3": [], "s1": []})
            if "1min" in parts[-1]:
                bucket["s1"].append(name)
            else:
                bucket["s3"].append(name)

        users = sorted(
            user_files.keys(),
            key=lambda u: (int(u.replace("user", "")) if u.replace("user", "").isdigit() else 9999, u),
        )
        buckets: Dict[str, List[Tuple[np.ndarray, np.ndarray, np.ndarray, int]]] = {
            "train": [],
            "val": [],
            "test": [],
        }

        for uid, u_name in enumerate(users):
            s3_rt, s3_xy, s3_ck = [], [], []
            for fname in user_files[u_name]["s3"]:
                df = pd.read_csv(zf.open(fname))
                rt, xy, ck = _extract_mouse_windows(df, ts_scale=0.001, window_events=window_events)
                if len(rt) > 0:
                    s3_rt.append(rt)
                    s3_xy.append(xy)
                    s3_ck.append(ck)

            if s3_rt:
                rt_all = np.concatenate(s3_rt, axis=0)
                xy_all = np.concatenate(s3_xy, axis=0)
                ck_all = np.concatenate(s3_ck, axis=0)
                n_s3 = len(rt_all)
                n_tr = max(1, int(round(0.8 * n_s3)))
                if n_s3 > 1 and n_tr == n_s3:
                    n_tr = n_s3 - 1
                buckets["train"].append((rt_all[:n_tr], xy_all[:n_tr], ck_all[:n_tr], uid))
                if n_tr < n_s3:
                    buckets["val"].append((rt_all[n_tr:], xy_all[n_tr:], ck_all[n_tr:], uid))

            for fname in user_files[u_name]["s1"]:
                df = pd.read_csv(zf.open(fname))
                rt, xy, ck = _extract_mouse_windows(df, ts_scale=0.001, window_events=window_events)
                if len(rt) > 0:
                    buckets["test"].append((rt, xy, ck, uid))

    datasets, stats = _assemble_mouse_splits(buckets, window_events=window_events)
    return datasets, stats, len(users)


def load_balabit_splits(
    data_dir: Path = DEFAULT_DATA_DIR,
    window_events: int = 128,
) -> Tuple[Dict[str, MouseTrajectoryDataset], MouseStats, int]:
    """Load Balabit Mouse Dynamics Challenge training_files (10 users) with session-disjoint splits."""
    import zipfile

    zip_path = _download_zip(BALABIT_DATASET_URL, data_dir / "balabit.zip")
    user_sessions: Dict[str, List[str]] = {}
    with zipfile.ZipFile(zip_path) as zf:
        for name in sorted(zf.namelist()):
            if "training_files/" in name and "/session_" in name and not name.endswith("/"):
                parts = name.split("/")
                user = parts[-2]
                user_sessions.setdefault(user, []).append(name)

        users = sorted(user_sessions.keys())
        buckets: Dict[str, List[Tuple[np.ndarray, np.ndarray, np.ndarray, int]]] = {
            "train": [],
            "val": [],
            "test": [],
        }

        for uid, u_name in enumerate(users):
            sess_list = sorted(user_sessions[u_name])
            if len(sess_list) < 3:
                continue
            train_sess = sess_list[:-2]
            val_sess = [sess_list[-2]]
            test_sess = [sess_list[-1]]

            for split_name, s_files in [("train", train_sess), ("val", val_sess), ("test", test_sess)]:
                for fname in s_files:
                    df = pd.read_csv(zf.open(fname))
                    rt, xy, ck = _extract_mouse_windows(df, ts_scale=1.0, window_events=window_events)
                    if len(rt) > 0:
                        buckets[split_name].append((rt, xy, ck, uid))

    datasets, stats = _assemble_mouse_splits(buckets, window_events=window_events)
    return datasets, stats, len(users)
