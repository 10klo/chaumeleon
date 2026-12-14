"""Generate Target Deliverable Figures 1-3 for Experiment II (Track A: CMU Keystrokes).

  - Figure 1: The Privacy-Humanity Pareto Frontier (Adaptive Re-ID vs. Bot FPR across latencies)
  - Figure 2: Static vs. Adaptive Re-ID Gap (Uncloaked vs. Deterministic z=0 vs. Stochastic z~N(0,I))
  - Figure 3: Motor-Manifold Diagnostics (Digraph Rollover UD < 0 & Hold Time H distributions)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from baselines import (
    apply_fixed_tick_quantization,
    apply_halfnormal_causal_jitter,
    apply_mouse_halfnormal_jitter,
    apply_mouse_quantization,
    apply_mouse_uncloaked,
    apply_uncloaked,
    generate_bezier_mouse_bot_batch,
)
from config import (
    DEFAULT_DATA_DIR,
    DEFAULT_FIGURES_DIR,
    DEFAULT_RUNS_DIR,
    TrackAConfig,
    TrackBConfig,
)
from data import load_balabit_splits, load_cmu_splits, load_sapimouse_splits
from models import CausalCloakerGRU, CausalMouseCloakerGRU
from train_cloaker import get_device


plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 180,
        "axes.grid": True,
        "grid.alpha": 0.28,
    }
)


def _ensure_config_key(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "config_key" not in df.columns:
        df["config_key"] = df["name"]
    else:
        df["config_key"] = df["config_key"].fillna(df["name"])
    return df


def _pareto_indices(xs: np.ndarray, ys: np.ndarray) -> List[int]:
    """Return indices of lower-left non-dominated Pareto frontier points (minimize x and y)."""
    order = sorted(range(len(xs)), key=lambda i: (float(xs[i]), float(ys[i])))
    frontier: List[int] = []
    best_y = float("inf")
    for idx in order:
        if float(ys[idx]) < best_y - 1e-6:
            frontier.append(idx)
            best_y = float(ys[idx])
    return frontier


def _annotate_non_overlapping(
    ax: plt.Axes,
    candidates: List[tuple[float, float, str, str]],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    avoid_pts: List[tuple[float, float]] | None = None,
) -> None:
    """Place short latency annotations with greedy collision avoidance against labels and markers."""
    placed: List[tuple[float, float]] = []
    markers = avoid_pts or []
    # Candidate offsets in data coordinates (dx, dy) prioritizing clean spacing outside clusters
    base_offsets = [
        (-13.5, 4.0),
        (13.0, 4.0),
        (-13.5, -6.5),
        (13.0, -6.5),
        (0.0, -9.0),
        (0.0, 9.0),
        (-16.0, 11.5),
        (15.5, 11.5),
        (-16.0, -13.0),
        (15.5, -13.0),
    ]
    x_min, x_max = xlim
    y_min, y_max = ylim
    box_w, box_h = 10.2, 5.8

    for px, py, text, color in candidates:
        offsets = (
            [o for o in base_offsets if o[1] < 0] + [o for o in base_offsets if o[1] >= 0]
            if py > 86.0
            else ([o for o in base_offsets if o[1] > 0] + [o for o in base_offsets if o[1] <= 0] if py < 14.0 else base_offsets)
        )
        chosen = None
        for dx, dy in offsets:
            tx, ty = px + dx, py + dy
            if not (x_min + 4.5 <= tx <= x_max - 6.0 and y_min + 3.5 <= ty <= y_max - 4.0):
                continue
            label_ok = all(abs(tx - ox) >= box_w or abs(ty - oy) >= box_h for ox, oy in placed)
            marker_ok = all(abs(tx - mx) >= 5.5 or abs(ty - my) >= 4.2 for mx, my in markers)
            if label_ok and marker_ok:
                chosen = (tx, ty)
                break
        if chosen is None:
            continue
        placed.append(chosen)
        ax.annotate(
            text,
            xy=(px, py),
            xytext=chosen,
            fontsize=7.5,
            fontweight="bold",
            color=color,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.88),
            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.75, alpha=0.7, shrinkA=2, shrinkB=4),
            zorder=8,
        )


def plot_figure1_pareto(df: pd.DataFrame, out_dir: Path, track: str = "cmu", num_users: int = 51) -> None:
    """Figure 1: Adaptive User Re-ID Accuracy vs. Bot-Detection FPR Pareto Frontier."""
    df = _ensure_config_key(df)
    agg = (
        df.groupby(["config_key", "family"], as_index=False)
        .agg(
            reid_mean=("adaptive_max_reid_top1", "mean"),
            reid_std=("adaptive_max_reid_top1", "std"),
            bot_stat_mean=("static_bot_fpr", "mean"),
            bot_unseen_mean=("unseen_bot_fpr", "mean"),
            lag_mean=("median_lag_ms", "mean"),
        )
        .fillna(0.0)
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2), sharey=True)
    styles = {
        "uncloaked": dict(color="#222222", marker="*", s=175, label="Uncloaked Human", zorder=7),
        "uniform_jitter": dict(color="#d62728", marker="s", s=52, label="Uniform Jitter", zorder=3),
        "halfnormal_jitter": dict(color="#ff7f0e", marker="^", s=58, label="Half-Normal Jitter", zorder=3),
        "fixed_quantization": dict(color="#9467bd", marker="D", s=52, label="Fixed-Tick Quant.", zorder=3),
        "causal_cloaker_det": dict(color="#7f7f7f", marker="X", s=68, label=r"Causal $G_\theta$ ($\mathbf{z}=0$)", zorder=4),
        "causal_cloaker_stoch": dict(color="#1f77b4", marker="o", s=68, label=r"Causal $G_\theta$ ($\mathbf{z}\sim\mathcal{N}(0,I_8)$)", zorder=5),
    }

    bot_cols = [
        ("bot_stat_mean", r"vs. Static Multi-Scale Bot Detector $f_{\mathrm{bot}}$"),
        ("bot_unseen_mean", "vs. External Unseen LightGBM Bot Auditor"),
    ]
    chance_pct = 100.0 / max(num_users, 1)
    xlim = (-1.0, 102.0)
    ylim = (-3.0, 105.0)

    for ax, (bot_col, subtitle) in zip(axes, bot_cols):
        ax.axvline(chance_pct, color="#2ca02c", ls="--", lw=1.2, label=f"Random Chance ({chance_pct:.2f}%)")
        ax.axhline(5.0, color="#555555", ls=":", lw=1.2, label="Calibrated Human FPR (5%)")

        label_candidates: List[tuple[float, float, str, str]] = []

        for fam, st in styles.items():
            sub = agg[agg["family"] == fam].sort_values("lag_mean").reset_index(drop=True)
            if sub.empty:
                continue
            x = (sub["reid_mean"] * 100.0).to_numpy()
            y = (sub[bot_col] * 100.0).to_numpy()
            lags = sub["lag_mean"].to_numpy()

            if fam in ("uniform_jitter", "halfnormal_jitter", "fixed_quantization"):
                ax.plot(x, y, color=st["color"], lw=1.25, alpha=0.65, zorder=2)
            ax.scatter(x, y, **{k: v for k, v in st.items() if k != "label"}, label=st["label"])

            if fam == "causal_cloaker_stoch":
                pf_idx = _pareto_indices(x, y)
                if len(pf_idx) >= 2:
                    ax.plot(x[pf_idx], y[pf_idx], color="#1f77b4", lw=1.8, ls="-", alpha=0.85, zorder=4)
                for idx in pf_idx:
                    label_candidates.append((float(x[idx]), float(y[idx]), f"{lags[idx]:.0f}ms", "#104e8b"))
            elif fam == "uniform_jitter" and len(sub) >= 1:
                for idx in sorted({0, len(sub) - 1}):
                    label_candidates.append((float(x[idx]), float(y[idx]), f"{lags[idx]:.0f}ms", "#a61c1c"))
            elif fam == "fixed_quantization" and len(sub) >= 1:
                idx = len(sub) - 1
                label_candidates.append((float(x[idx]), float(y[idx]), f"{lags[idx]:.0f}ms", "#6a3d9a"))

        all_pts = [(float(r["reid_mean"]) * 100.0, float(r[bot_col]) * 100.0) for _, r in agg.iterrows()]
        _annotate_non_overlapping(ax, label_candidates, xlim, ylim, avoid_pts=all_pts)
        ax.set_title(subtitle)
        ax.set_xlabel("Worst-Case Adaptive Re-ID Top-1 Accuracy (%)  [Lower = Better]")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)

    axes[0].set_ylabel("Bot-Detection FPR at 95% TPR (%)  [Lower = Better]")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=True,
        framealpha=0.95,
        bbox_to_anchor=(0.5, 0.935),
    )
    fig.suptitle(f"Figure 1: The Privacy-Humanity Pareto Frontier ({track})", fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.82))
    prefix = "" if track == "cmu" else f"{track}_"
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{prefix}fig1_pareto_frontier.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_figure2_static_vs_adaptive(df: pd.DataFrame, out_dir: Path, track: str = "cmu", num_users: int = 51) -> None:
    """Figure 2: Static vs. Adaptive Re-ID Gap exposing deterministic relabeling illusion."""
    df = _ensure_config_key(df)
    groups = []
    uncloaked = df[df["family"] == "uncloaked"]
    if not uncloaked.empty:
        groups.append(("Uncloaked\nBaseline", uncloaked))

    det = df[df["family"] == "causal_cloaker_det"]
    stoch = df[df["family"] == "causal_cloaker_stoch"]
    matched_title_suffix = ""
    if not det.empty and not stoch.empty and {"delta_max_ms", "lambda_id", "lambda_lat"}.issubset(df.columns):
        det_agg = det.groupby(["config_key", "delta_max_ms", "lambda_id", "lambda_lat"], as_index=False).mean(numeric_only=True)
        stoch_agg = stoch.groupby(["config_key", "delta_max_ms", "lambda_id", "lambda_lat"], as_index=False).mean(numeric_only=True)
        pairs = stoch_agg.merge(
            det_agg[["config_key", "delta_max_ms", "lambda_id", "lambda_lat"]],
            on=["delta_max_ms", "lambda_id", "lambda_lat"],
            suffixes=("_stoch", "_det"),
        )
        if not pairs.empty:
            feas = pairs[
                (pairs["static_bot_fpr"] <= 0.25)
                & (pairs["unseen_bot_fpr"] <= 0.30)
                & (pairs["median_lag_ms"] <= 80.0)
            ]
            if feas.empty:
                feas = pairs[pairs["static_bot_fpr"] <= 0.25]
            cand = feas if not feas.empty else pairs
            best_row = cand.loc[cand["adaptive_max_reid_top1"].idxmin()]
            best_det_key = str(best_row["config_key_det"])
            best_stoch_key = str(best_row["config_key_stoch"])
            matched_title_suffix = (
                f", matched dmax={int(round(float(best_row['delta_max_ms'])))}ms"
            )
            groups.append((r"Deterministic $G_\theta$" + "\n" + r"($\mathbf{z}=0$)", det[det["config_key"] == best_det_key]))
            groups.append((r"Stochastic $G_\theta$" + "\n" + r"($\mathbf{z}\sim\mathcal{N}(0,I_8)$)", stoch[stoch["config_key"] == best_stoch_key]))
        else:
            best_det_key = det.groupby("config_key")["static_reid_top1"].mean().idxmin()
            groups.append((r"Deterministic $G_\theta$" + "\n" + r"($\mathbf{z}=0$)", det[det["config_key"] == best_det_key]))
            feas = stoch_agg[(stoch_agg["static_bot_fpr"] <= 0.25) & (stoch_agg["unseen_bot_fpr"] <= 0.30) & (stoch_agg["median_lag_ms"] <= 80.0)]
            cand = feas if not feas.empty else stoch_agg
            best_stoch_key = cand.loc[cand["adaptive_max_reid_top1"].idxmin(), "config_key"]
            groups.append((r"Stochastic $G_\theta$" + "\n" + r"($\mathbf{z}\sim\mathcal{N}(0,I_8)$)", stoch[stoch["config_key"] == best_stoch_key]))
    else:
        if not det.empty:
            best_det_key = det.groupby("config_key")["static_reid_top1"].mean().idxmin()
            groups.append((r"Deterministic $G_\theta$" + "\n" + r"($\mathbf{z}=0$)", det[det["config_key"] == best_det_key]))
        if not stoch.empty:
            stoch_agg = stoch.groupby("config_key", as_index=False).mean(numeric_only=True)
            feasible = stoch_agg[(stoch_agg["static_bot_fpr"] <= 0.25) & (stoch_agg["unseen_bot_fpr"] <= 0.30) & (stoch_agg["median_lag_ms"] <= 80.0)]
            cand = feasible if not feasible.empty else stoch_agg
            best_stoch_key = cand.loc[cand["adaptive_max_reid_top1"].idxmin(), "config_key"]
            groups.append((r"Stochastic $G_\theta$" + "\n" + r"($\mathbf{z}\sim\mathcal{N}(0,I_8)$)", stoch[stoch["config_key"] == best_stoch_key]))

    if len(groups) < 2:
        return

    metrics = [
        ("static_reid_top1", r"Static $f_{\mathrm{id}}$ (BiGRU)", "#4c72b0"),
        ("adaptive_bigru_top1", "Adaptive BiGRU", "#dd8452"),
        ("adaptive_cnn_top1", "Adaptive 1D-CNN", "#55a868"),
        ("adaptive_lgbm_top1", "Adaptive LightGBM", "#c44e52"),
    ]

    x = np.arange(len(groups))
    width = 0.19
    fig, ax = plt.subplots(figsize=(8.6, 4.6))

    all_means: List[float] = []
    for idx, (col, label, color) in enumerate(metrics):
        means = [g_df[col].mean() * 100.0 for _, g_df in groups]
        all_means.extend(means)
        has_multi = any(len(g_df) > 1 for _, g_df in groups)
        stds = [g_df[col].std(ddof=0) * 100.0 if len(g_df) > 1 else 0.0 for _, g_df in groups]
        bars = ax.bar(
            x + (idx - 1.5) * width,
            means,
            width,
            yerr=stds if has_multi else None,
            capsize=3 if has_multi else 0,
            label=label,
            color=color,
        )
        for b, m in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2.0, m + 1.2, f"{m:.1f}%", ha="center", va="bottom", fontsize=7.8)

    chance_pct = 100.0 / max(num_users, 1)
    y_top = min(108.0, max(all_means) + 22.0) if all_means else 108.0
    ax.axhline(chance_pct, color="#222222", ls="--", lw=1.2, label=f"Random Chance ({chance_pct:.2f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels([name for name, _ in groups])
    ax.set_ylim(0, y_top)
    ax.set_ylabel("Session-Disjoint User Re-ID Top-1 Accuracy (%)")
    ax.set_title(f"Figure 2: Static vs. Adaptive Re-ID Gap ({track}{matched_title_suffix})", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, ncol=2 if y_top < 85 else 1)
    fig.tight_layout()
    prefix = "" if track == "cmu" else f"{track}_"
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{prefix}fig2_static_vs_adaptive_gap.{ext}", bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def plot_figure3_manifold(
    df: pd.DataFrame,
    runs_dir: Path,
    data_dir: Path,
    out_dir: Path,
    device: torch.device,
) -> None:
    """Figure 3: Motor-Manifold Diagnostics (UD rollover & Hold time H distributions)."""
    cfg = TrackAConfig()
    datasets, _, _ = load_cmu_splits(data_dir)
    test_loader = DataLoader(datasets["test"], batch_size=256, shuffle=False)

    # Pick best stochastic cloaker from benchmark
    stoch = df[df["family"] == "causal_cloaker_stoch"]
    if stoch.empty:
        return
    stoch_agg = stoch.groupby("name", as_index=False).mean(numeric_only=True)
    feasible = stoch_agg[(stoch_agg["static_bot_fpr"] <= 0.25) & (stoch_agg["unseen_bot_fpr"] <= 0.30)]
    if feasible.empty:
        feasible = stoch_agg[stoch_agg["static_bot_fpr"] <= 0.25]
    cand = feasible if not feasible.empty else stoch_agg
    best_name = cand.loc[cand["adaptive_max_reid_top1"].idxmin(), "name"]

    summary_path = runs_dir / "cmu" / best_name / "train_summary.json"
    ckpt_path = runs_dir / "cmu" / best_name / "cloaker_best.pt"
    if not (summary_path.exists() and ckpt_path.exists()):
        return
    with open(summary_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    cloaker = CausalCloakerGRU(
        num_keys=cfg.num_keys,
        hidden_dim=cfg.cloaker_hidden_dim,
        z_dim=int(meta["z_dim"]),
        delta_max_sec=float(meta["delta_max_ms"]) / 1000.0,
        eps_min=cfg.eps_min_sec,
    ).to(device)
    cloaker.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    cloaker.eval()

    traces: Dict[str, Dict[str, List[np.ndarray]]] = {
        k: {"UD": [], "H": [], "dt": []}
        for k in ("Real Human", "Half-Normal Jitter (50ms)", "Fixed-Tick Quant (50ms)", r"Causal Cloaker $G_\theta$")
    }

    torch.manual_seed(42)
    for b in test_loader:
        rt = b["raw_times"].to(device)
        ki = b["key_ids"].to(device)
        iu = b["is_up"].to(device)
        dp = b["down_pos"].to(device)
        up = b["up_pos"].to(device)

        outputs = {
            "Real Human": apply_uncloaked(rt, dp, up, cfg.eps_min_sec, ki, iu),
            "Half-Normal Jitter (50ms)": apply_halfnormal_causal_jitter(rt, dp, up, 0.050, 0.300, cfg.eps_min_sec, None, ki, iu),
            "Fixed-Tick Quant (50ms)": apply_fixed_tick_quantization(rt, dp, up, 0.050, cfg.eps_min_sec, ki, iu),
            r"Causal Cloaker $G_\theta$": cloaker(rt, ki, iu, dp, up),
        }
        for label, fdict in outputs.items():
            traces[label]["UD"].append(fdict["UD"].cpu().numpy().reshape(-1) * 1000.0)
            traces[label]["H"].append(fdict["H"].cpu().numpy().reshape(-1) * 1000.0)
            traces[label]["dt"].append(fdict["stream_dt"].cpu().numpy().reshape(-1) * 1000.0)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
    palette = {
        "Real Human": ("#222222", "-"),
        "Half-Normal Jitter (50ms)": ("#ff7f0e", "--"),
        "Fixed-Tick Quant (50ms)": ("#9467bd", ":"),
        r"Causal Cloaker $G_\theta$": ("#1f77b4", "-"),
    }

    for label, (col, ls) in palette.items():
        ud_vals = np.concatenate(traces[label]["UD"])
        h_vals = np.concatenate(traces[label]["H"])
        ud_clip = ud_vals[(ud_vals >= -150) & (ud_vals <= 450)]
        h_clip = h_vals[(h_vals >= 0) & (h_vals <= 260)]
        roll_pct = (ud_vals < 0).mean() * 100.0

        axes[0].hist(
            ud_clip,
            bins=75,
            density=True,
            histtype="step",
            lw=1.8,
            ls=ls,
            color=col,
            label=f"{label} (UD<0: {roll_pct:.1f}%)",
        )
        axes[1].hist(
            h_clip,
            bins=65,
            density=True,
            histtype="step",
            lw=1.8,
            ls=ls,
            color=col,
            label=label,
        )

    axes[0].axvline(0.0, color="#d62728", ls="-.", lw=1.1, label="Rollover Boundary (UD = 0)")
    axes[0].set_title("Digraph Up-Down (UD) & Rollover Preservation")
    axes[0].set_xlabel("Up-Down Latency UD (ms)  [< 0 indicates key rollover]")
    axes[0].set_ylabel("Density")
    axes[0].legend(fontsize=8)

    axes[1].set_title("Key Hold Duration (H) Distribution")
    axes[1].set_xlabel("Hold Time H (ms)")
    axes[1].set_ylabel("Density")
    axes[1].legend(fontsize=8)

    fig.suptitle(f"Figure 3: Motor-Manifold Diagnostics ({best_name})", fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig3_manifold_diagnostics.{ext}", bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def plot_figure3_mouse_manifold(
    df: pd.DataFrame,
    runs_dir: Path,
    data_dir: Path,
    out_dir: Path,
    device: torch.device,
    track: str,
) -> None:
    """Figure 3 (Track B): Mouse jerk (da/dt) and cursor speed diagnostics."""
    datasets, _, n_users = (
        load_sapimouse_splits(data_dir) if track == "sapimouse" else load_balabit_splits(data_dir)
    )
    cfg = TrackBConfig(track=track, num_users=n_users)
    test_loader = DataLoader(datasets["test"], batch_size=256, shuffle=False)

    stoch = df[df["family"] == "causal_cloaker_stoch"].copy()
    if stoch.empty:
        return
    if "config_key" not in stoch.columns:
        stoch["config_key"] = stoch["name"]
    stoch["config_key"] = stoch["config_key"].fillna(stoch["name"])
    stoch_agg = stoch.groupby("config_key", as_index=False).mean(numeric_only=True)
    feasible = stoch_agg[(stoch_agg["static_bot_fpr"] <= 0.25) & (stoch_agg["unseen_bot_fpr"] <= 0.30)]
    if feasible.empty:
        feasible = stoch_agg[stoch_agg["static_bot_fpr"] <= 0.25]
    cand = feasible if not feasible.empty else stoch_agg
    best_cfg = cand.loc[cand["adaptive_max_reid_top1"].idxmin(), "config_key"]
    best_name = str(stoch[stoch["config_key"] == best_cfg].iloc[0]["name"])

    summary_path = runs_dir / track / best_name / "train_summary.json"
    ckpt_path = runs_dir / track / best_name / "cloaker_best.pt"
    if not (summary_path.exists() and ckpt_path.exists()):
        return
    with open(summary_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    cloaker = CausalMouseCloakerGRU(
        hidden_dim=cfg.cloaker_hidden_dim,
        z_dim=int(meta["z_dim"]),
        delta_max_sec=float(meta["delta_max_ms"]) / 1000.0,
        r_max_px=cfg.r_max_px,
        eps_min=cfg.eps_min_sec,
        v_thresh=cfg.pin_v_thresh,
        gamma=cfg.pin_gamma,
    ).to(device)
    cloaker.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    cloaker.eval()

    traces: Dict[str, Dict[str, List[np.ndarray]]] = {
        k: {"jerk": [], "v": []}
        for k in (
            "Real Human",
            "Quadratic Bezier Bot",
            "Half-Normal Jitter (50ms)",
            "Fixed-Tick Quant (50ms)",
            r"Causal Cloaker $G_\theta$",
        )
    }
    torch.manual_seed(42)
    for b in test_loader:
        rt = b["raw_times"].to(device)
        xy = b["raw_xy"].to(device)
        ck = b["is_click"].to(device)
        outputs = {
            "Real Human": apply_mouse_uncloaked(rt, xy, ck, cfg.eps_min_sec),
            "Quadratic Bezier Bot": generate_bezier_mouse_bot_batch(rt, xy, ck, cfg.eps_min_sec),
            "Half-Normal Jitter (50ms)": apply_mouse_halfnormal_jitter(rt, xy, ck, 0.050, 3.0, 0.300, cfg.r_max_px, cfg.eps_min_sec),
            "Fixed-Tick Quant (50ms)": apply_mouse_quantization(rt, xy, ck, 0.050, cfg.eps_min_sec),
            r"Causal Cloaker $G_\theta$": cloaker(rt, xy, ck),
        }
        for label, fdict in outputs.items():
            traces[label]["jerk"].append(np.log10(np.abs(fdict["jerk"].cpu().numpy().reshape(-1)) + 1.0))
            traces[label]["v"].append(np.log10(fdict["v"].cpu().numpy().reshape(-1) + 1.0))

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
    palette = {
        "Real Human": ("#222222", "-"),
        "Quadratic Bezier Bot": ("#d62728", "-."),
        "Half-Normal Jitter (50ms)": ("#ff7f0e", "--"),
        "Fixed-Tick Quant (50ms)": ("#9467bd", ":"),
        r"Causal Cloaker $G_\theta$": ("#1f77b4", "-"),
    }
    for label, (col, ls) in palette.items():
        j_vals = np.concatenate(traces[label]["jerk"])
        v_vals = np.concatenate(traces[label]["v"])
        axes[0].hist(j_vals, bins=60, range=(1, 8), density=True, histtype="step", lw=1.8, ls=ls, color=col, label=label)
        axes[1].hist(v_vals, bins=60, range=(0, 5), density=True, histtype="step", lw=1.8, ls=ls, color=col, label=label)

    axes[0].set_title("Mouse Jerk (log10 |da/dt|) Distribution")
    axes[0].set_xlabel("log10(|Jerk| + 1)  (px/s^3)")
    axes[0].set_ylabel("Density")
    axes[0].legend(fontsize=8)
    axes[1].set_title("Cursor Speed (log10 v) Distribution")
    axes[1].set_xlabel("log10(Speed + 1)  (px/s)")
    axes[1].set_ylabel("Density")
    axes[1].legend(fontsize=8)
    fig.suptitle(f"Figure 3: Motor-Manifold Diagnostics ({track}: {best_name})", fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{track}_fig3_manifold_diagnostics.{ext}", bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot Experiment II Figures 1-3.")
    p.add_argument("--track", type=str, default="cmu", choices=["cmu", "sapimouse", "balabit"])
    p.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.runs_dir / args.track / "adaptive_benchmark.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Benchmark CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    device = get_device(args.device)
    n_users = 51 if args.track == "cmu" else (120 if args.track == "sapimouse" else 10)
    plot_figure1_pareto(df, args.figures_dir, track=args.track, num_users=n_users)
    plot_figure2_static_vs_adaptive(df, args.figures_dir, track=args.track, num_users=n_users)
    if args.track == "cmu":
        plot_figure3_manifold(df, args.runs_dir, args.data_dir, args.figures_dir, device)
    else:
        plot_figure3_mouse_manifold(df, args.runs_dir, args.data_dir, args.figures_dir, device, args.track)
    print(f"Saved Figures 1-3 ({args.track}) to {args.figures_dir}")


if __name__ == "__main__":
    main()
