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

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True)
    styles = {
        "uncloaked": dict(color="#222222", marker="*", s=160, label="Uncloaked Human", zorder=6),
        "uniform_jitter": dict(color="#d62728", marker="s", s=55, label="Uniform Jitter", zorder=3),
        "halfnormal_jitter": dict(color="#ff7f0e", marker="^", s=60, label="Half-Normal Jitter", zorder=3),
        "fixed_quantization": dict(color="#9467bd", marker="D", s=55, label="Fixed-Tick Quant.", zorder=3),
        "causal_cloaker_det": dict(color="#7f7f7f", marker="X", s=70, label="Causal G_theta (z=0)", zorder=4),
        "causal_cloaker_stoch": dict(color="#1f77b4", marker="o", s=70, label="Causal G_theta (z~N(0,I))", zorder=5),
    }

    bot_cols = [
        ("bot_stat_mean", "vs. Static Multi-Scale Bot Detector f_bot"),
        ("bot_unseen_mean", "vs. External Unseen LightGBM Bot Auditor"),
    ]
    chance_pct = 100.0 / max(num_users, 1)

    for ax, (bot_col, subtitle) in zip(axes, bot_cols):
        ax.axvline(chance_pct, color="#2ca02c", ls="--", lw=1.2, label=f"Random Chance ({chance_pct:.2f}%)")
        ax.axhline(5.0, color="#555555", ls=":", lw=1.2, label="Uncloaked Calibrated FPR (5%)")

        for fam, st in styles.items():
            sub = agg[agg["family"] == fam].sort_values("lag_mean")
            if sub.empty:
                continue
            x = sub["reid_mean"] * 100.0
            y = sub[bot_col] * 100.0
            if fam in ("uniform_jitter", "halfnormal_jitter", "fixed_quantization"):
                ax.plot(x, y, color=st["color"], lw=1.2, alpha=0.65)
            ax.scatter(x, y, **{k: v for k, v in st.items() if k != "label"}, label=st["label"])
            for _, row in sub.iterrows():
                if fam in ("causal_cloaker_stoch", "uniform_jitter", "fixed_quantization"):
                    ax.annotate(
                        f"{row['lag_mean']:.0f}ms",
                        (row["reid_mean"] * 100.0 + 0.8, row[bot_col] * 100.0 + 0.8),
                        fontsize=7,
                        alpha=0.8,
                    )

        ax.set_title(subtitle)
        ax.set_xlabel("Worst-Case Adaptive Re-ID Top-1 Accuracy (%)  [Lower = Better]")
        ax.set_xlim(-1.0, 102.0)
        ax.set_ylim(-2.0, 104.0)

    axes[0].set_ylabel("Bot-Detection FPR at 95% TPR (%)  [Lower = Better]")
    axes[1].legend(loc="upper left", frameon=True, framealpha=0.9)
    fig.suptitle(f"Figure 1: The Privacy–Humanity Pareto Frontier ({track})", fontweight="bold")
    fig.tight_layout()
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
    if not det.empty:
        best_det_key = det.groupby("config_key")["static_reid_top1"].mean().idxmin()
        groups.append(("Deterministic G_theta\n(z=0)", det[det["config_key"] == best_det_key]))

    stoch = df[df["family"] == "causal_cloaker_stoch"]
    if not stoch.empty:
        stoch_agg = stoch.groupby("config_key", as_index=False).mean(numeric_only=True)
        feasible = stoch_agg[(stoch_agg["static_bot_fpr"] <= 0.25) & (stoch_agg["median_lag_ms"] <= 80.0)]
        cand = feasible if not feasible.empty else stoch_agg
        best_stoch_key = cand.loc[cand["adaptive_max_reid_top1"].idxmin(), "config_key"]
        groups.append(("Stochastic G_theta\n(z~N(0,I_8))", stoch[stoch["config_key"] == best_stoch_key]))

    if len(groups) < 2:
        return

    metrics = [
        ("static_reid_top1", "Static f_id (BiGRU)", "#4c72b0"),
        ("adaptive_bigru_top1", "Adaptive BiGRU", "#dd8452"),
        ("adaptive_cnn_top1", "Adaptive 1D-CNN", "#55a868"),
        ("adaptive_lgbm_top1", "Adaptive LightGBM", "#c44e52"),
    ]

    x = np.arange(len(groups))
    width = 0.19
    fig, ax = plt.subplots(figsize=(8.6, 4.6))

    for idx, (col, label, color) in enumerate(metrics):
        means = [g_df[col].mean() * 100.0 for _, g_df in groups]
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
            ax.text(b.get_x() + b.get_width() / 2.0, m + 1.5, f"{m:.1f}%", ha="center", va="bottom", fontsize=7.5)

    chance_pct = 100.0 / max(num_users, 1)
    ax.axhline(chance_pct, color="#222222", ls="--", lw=1.2, label=f"Random Chance ({chance_pct:.2f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels([name for name, _ in groups])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Session-Disjoint User Re-ID Top-1 Accuracy (%)")
    ax.set_title(f"Figure 2: Static vs. Adaptive Re-ID Gap ({track})", fontweight="bold")
    ax.legend(loc="upper right", frameon=True)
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
        for k in ("Real Human", "Half-Normal Jitter (50ms)", "Fixed-Tick Quant (50ms)", "Causal Cloaker G_theta")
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
            "Causal Cloaker G_theta": cloaker(rt, ki, iu, dp, up),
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
        "Causal Cloaker G_theta": ("#1f77b4", "-"),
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
            "Causal Cloaker G_theta",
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
            "Causal Cloaker G_theta": cloaker(rt, xy, ck),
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
        "Causal Cloaker G_theta": ("#1f77b4", "-"),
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
