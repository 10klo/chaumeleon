"""Mandatory Adaptive Adversary Protocol for Experiment II (Track A: CMU Keystrokes).

Evaluates every defense (Uncloaked, Uniform Jitter, Half-Normal Jitter, Fixed-Tick Quantization,
Deterministic G_theta [z=0], Stochastic G_theta [z ~ N(0, I_8)]) against:
  1. Static pretrained f_id and f_bot (for Static-vs-Adaptive gap exposure).
  2. Freshly retrained Adaptive User Identifiers from scratch on cloaked training sessions:
       - Adaptive BiGRU (f_id^adapt)
       - Adaptive 1D-CNN (cross-architecture neural verifier)
       - Adaptive LightGBM (tabular kinematic summary verifier)
  3. Freshly retrained Adaptive Bot Detector (f_bot^adapt) distinguishing uncloaked humans vs. cloaked traces.
  4. External Unseen Kinematic Bot Detector (LightGBM trained only on uncloaked humans vs. synthetic bots).
  5. Exact physical integrity & UX latency metrics (p50/p95 lag, max |DD - (H + UD)|, rollover fraction).
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch import Tensor
from torch.utils.data import DataLoader

from baselines import (
    apply_fixed_tick_quantization,
    apply_halfnormal_causal_jitter,
    apply_mouse_halfnormal_jitter,
    apply_mouse_quantization,
    apply_mouse_uncloaked,
    apply_mouse_uniform_jitter,
    apply_uncloaked,
    apply_uniform_causal_jitter,
    generate_synthetic_bot_batch,
    generate_synthetic_mouse_bot_batch,
)
from config import DEFAULT_DATA_DIR, DEFAULT_RUNS_DIR, TrackAConfig, TrackBConfig, make_config_key
from data import (
    CMUKeystrokeDataset,
    CMUStats,
    MouseStats,
    MouseTrajectoryDataset,
    load_balabit_splits,
    load_cmu_splits,
    load_sapimouse_splits,
)
from models import (
    CausalCloakerGRU,
    CausalMouseCloakerGRU,
    HumanBotDiscriminatorCNN,
    MouseBotDiscriminatorCNN,
    MouseIdentifierBiGRU,
    MouseIdentifierCNN,
    UserIdentifierBiGRU,
    UserIdentifierCNN,
)
from train_cloaker import (
    atomic_write_json,
    get_device,
    pretrain_discriminators,
    pretrain_mouse_discriminators,
    set_seed,
)


def extract_tabular_features(feats: Dict[str, Tensor]) -> np.ndarray:
    """Build rich kinematic summary features per sample for LightGBM adaptive & unseen audits."""
    H = feats["H"].cpu().numpy()              # [N, 11]
    DD = feats["DD"].cpu().numpy()            # [N, 10]
    UD = feats["UD"].cpu().numpy()            # [N, 10]
    dt = feats["stream_dt"].cpu().numpy()     # [N, 21]
    flat_31 = feats["flat_31"].cpu().numpy()  # [N, 31]

    rollover_frac = (UD < 0.0).mean(axis=1, keepdims=True)
    total_dur = H.sum(axis=1, keepdims=True) + DD.sum(axis=1, keepdims=True)
    h_stats = np.column_stack([H.mean(1), H.std(1), np.median(H, 1), H.min(1), H.max(1)])
    dd_stats = np.column_stack([DD.mean(1), DD.std(1), np.median(DD, 1), DD.min(1), DD.max(1)])
    ud_stats = np.column_stack([UD.mean(1), UD.std(1), np.median(UD, 1), UD.min(1), UD.max(1)])

    # Timing derivatives & quantization-grid / robotic smoothness indicators
    d1_dt = np.diff(dt, axis=1)
    d2_dt = np.diff(d1_dt, axis=1)
    dt_stats = np.column_stack(
        [
            dt.mean(1),
            dt.std(1),
            np.abs(d1_dt).mean(1),
            np.abs(d2_dt).mean(1),
            np.std(d2_dt, axis=1),
            # Grid residual near 25 ms and 50 ms quantization ticks
            np.abs((dt / 0.025) - np.round(dt / 0.025)).mean(1),
            np.abs((dt / 0.050) - np.round(dt / 0.050)).mean(1),
        ]
    )
    return np.concatenate([flat_31, rollover_frac, total_dur, h_stats, dd_stats, ud_stats, dt_stats], axis=1)


@torch.no_grad()
def transform_dataset(
    ds: CMUKeystrokeDataset,
    transform_fn: Callable[[Dict[str, torch.Tensor]], Dict[str, torch.Tensor]],
    device: torch.device,
    batch_size: int = 256,
    seed: int = 100,
) -> Dict[str, Any]:
    """Transform an entire dataset split through a causal defense with fresh stochasticity."""
    rng_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    torch.manual_seed(seed)

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    seq_key_l, key_kin_l, dt_kin_l, flat_31_l = [], [], [], []
    ud_l, h_l, dd_l, lag_l, labels_l = [], [], [], [], []
    tab_l = []

    for batch in loader:
        b_dev = {k: v.to(device) for k, v in batch.items()}
        feats = transform_fn(b_dev)
        seq_key_l.append(feats["seq_key"].cpu())
        key_kin_l.append(feats["key_kin"].cpu())
        dt_kin_l.append(feats["dt_kin"].cpu())
        flat_31_l.append(feats["flat_31"].cpu())
        h_l.append(feats["H"].cpu())
        dd_l.append(feats["DD"].cpu())
        ud_l.append(feats["UD"].cpu())
        lag_l.append((feats["realized_lag"] * 1000.0).cpu())
        labels_l.append(batch["user_id"])
        tab_l.append(extract_tabular_features(feats))

    torch.set_rng_state(rng_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state_all(cuda_state)

    H = torch.cat(h_l, dim=0)
    DD = torch.cat(dd_l, dim=0)
    UD = torch.cat(ud_l, dim=0)
    lags_ms = torch.cat(lag_l, dim=0).numpy().reshape(-1)
    max_id_err = float((DD - (H[:, :-1] + UD)).abs().max().item())

    return {
        "seq_key": torch.cat(seq_key_l, dim=0),
        "key_kin": torch.cat(key_kin_l, dim=0),
        "dt_kin": torch.cat(dt_kin_l, dim=0),
        "flat_31": torch.cat(flat_31_l, dim=0),
        "UD": UD.numpy(),
        "H": H.numpy(),
        "tab_X": np.concatenate(tab_l, axis=0),
        "labels": torch.cat(labels_l, dim=0),
        "median_lag_ms": float(np.median(lags_ms)),
        "p95_lag_ms": float(np.quantile(lags_ms, 0.95)),
        "rollover_rate": float((UD.numpy() < 0.0).mean()),
        "max_dd_identity_err": max_id_err,
    }


@torch.no_grad()
def _batched_logits(model: nn.Module, x: Tensor, stats: Any, batch_size: int = 256) -> Tensor:
    outs = [model(x[i : i + batch_size], stats) for i in range(0, x.size(0), batch_size)]
    return torch.cat(outs, dim=0)


def train_adaptive_neural_id(
    model: nn.Module,
    train_data: Dict[str, Any],
    val_data: Dict[str, Any],
    test_data: Dict[str, Any],
    stats: Any,
    device: torch.device,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 1e-3,
    seq_field: str = "seq_key",
    num_users: int = 51,
) -> Tuple[float, float]:
    """Train a fresh adaptive neural User Identifier strictly on cloaked Train, eval on Test."""
    model = model.to(device)
    tr_x = train_data[seq_field].to(device)
    tr_y = train_data["labels"].to(device)
    n_tr = tr_x.size(0)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    best_val = -1.0
    best_state = copy.deepcopy(model.state_dict())

    val_x = val_data[seq_field].to(device)
    val_y = val_data["labels"].to(device)
    test_x = test_data[seq_field].to(device)
    test_y = test_data["labels"].to(device)
    k_top = min(5, num_users)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            loss = F.cross_entropy(model(tr_x[idx], stats), tr_y[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            v_logits = _batched_logits(model, val_x, stats)
            v_acc = float((v_logits.argmax(dim=-1) == val_y).float().mean().item())
            if v_acc > best_val:
                best_val = v_acc
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        t_logits = _batched_logits(model, test_x, stats)
        top1 = float((t_logits.argmax(dim=-1) == test_y).float().mean().item())
        top5 = float((t_logits.topk(k_top, dim=-1).indices == test_y.unsqueeze(-1)).any(dim=-1).float().mean().item())
    return top1, top5


def _lgb_fit(clf: lgb.LGBMClassifier, X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray, rounds: int) -> None:
    if "eval_X" in inspect.signature(clf.fit).parameters:
        clf.fit(
            X_tr,
            y_tr,
            eval_X=X_va,
            eval_y=y_va,
            callbacks=[lgb.early_stopping(stopping_rounds=rounds, verbose=False)],
        )
    else:
        clf.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(stopping_rounds=rounds, verbose=False)],
        )


def train_adaptive_lightgbm_id(
    train_data: Dict[str, Any],
    val_data: Dict[str, Any],
    test_data: Dict[str, Any],
    num_users: int,
    seed: int = 42,
) -> float:
    """Train a fresh LightGBM User Identifier on tabular summary stats of cloaked traces."""
    clf = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=num_users,
        n_estimators=250,
        learning_rate=0.06,
        num_leaves=31,
        subsample_for_bin=10000,
        colsample_bytree=0.8,
        subsample=0.8,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    _lgb_fit(clf, train_data["tab_X"], train_data["labels"].numpy(), val_data["tab_X"], val_data["labels"].numpy(), 25)
    preds = clf.predict(test_data["tab_X"])
    return float((preds == test_data["labels"].numpy()).mean())


def train_adaptive_bot_detector(
    uncloaked_train: Dict[str, Any],
    uncloaked_val: Dict[str, Any],
    uncloaked_test: Dict[str, Any],
    cloaked_train: Dict[str, Any],
    cloaked_val: Dict[str, Any],
    cloaked_test: Dict[str, Any],
    stats: CMUStats,
    device: torch.device,
    epochs: int = 30,
    batch_size: int = 64,
) -> Tuple[float, float]:
    """Train f_bot^adapt from scratch to distinguish uncloaked humans (1) vs cloaked traces (0).

    Returns:
      - adaptive_bot_auc: ROC-AUC on held-out Test (0.50 = indistinguishable from real humans).
      - adaptive_bot_fpr_at_95tpr: Fraction of cloaked Test traces flagged as bots when
        threshold is calibrated at 95% TPR on uncloaked Val humans.
    """
    model = HumanBotDiscriminatorCNN(branch_channels=48, dropout=0.2).to(device)
    x_key = torch.cat([uncloaked_train["key_kin"], cloaked_train["key_kin"]], dim=0).to(device)
    x_dt = torch.cat([uncloaked_train["dt_kin"], cloaked_train["dt_kin"]], dim=0).to(device)
    y = torch.cat(
        [
            torch.ones(uncloaked_train["key_kin"].size(0), device=device),
            torch.zeros(cloaked_train["key_kin"].size(0), device=device),
        ],
        dim=0,
    )
    n_tr = x_key.size(0)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    best_auc = -1.0
    best_state = copy.deepcopy(model.state_dict())

    vk_h, vd_h = uncloaked_val["key_kin"].to(device), uncloaked_val["dt_kin"].to(device)
    vk_c, vd_c = cloaked_val["key_kin"].to(device), cloaked_val["dt_kin"].to(device)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            loss = F.binary_cross_entropy_with_logits(model(x_key[idx], x_dt[idx], stats), y[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            sh = model(vk_h, vd_h, stats).cpu().numpy()
            sc = model(vk_c, vd_c, stats).cpu().numpy()
            auc = float(
                roc_auc_score(
                    np.concatenate([np.ones_like(sh), np.zeros_like(sc)]),
                    np.concatenate([sh, sc]),
                )
            )
            if auc > best_auc:
                best_auc = auc
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        vh = model(vk_h, vd_h, stats).cpu().numpy()
        thresh_95 = float(np.quantile(vh, 0.05))
        th = model(uncloaked_test["key_kin"].to(device), uncloaked_test["dt_kin"].to(device), stats).cpu().numpy()
        tc = model(cloaked_test["key_kin"].to(device), cloaked_test["dt_kin"].to(device), stats).cpu().numpy()

    test_auc = float(
        roc_auc_score(
            np.concatenate([np.ones_like(th), np.zeros_like(tc)]),
            np.concatenate([th, tc]),
        )
    )
    fpr_at_95tpr = float((tc < thresh_95).mean())
    return test_auc, fpr_at_95tpr


def fit_unseen_kinematic_bot_auditor(
    datasets: Dict[str, CMUKeystrokeDataset],
    uncloaked_train: Dict[str, Any],
    uncloaked_val: Dict[str, Any],
    stats: CMUStats,
    device: torch.device,
    eps_min: float,
    seed: int = 42,
) -> Tuple[lgb.LGBMClassifier, float]:
    """Train an external LightGBM bot auditor solely on uncloaked humans vs. synthetic bots."""
    rng_state = torch.get_rng_state()
    torch.manual_seed(seed)

    def _bot_tab(ds: CMUKeystrokeDataset) -> np.ndarray:
        loader = DataLoader(ds, batch_size=256, shuffle=False)
        tabs = []
        for b in loader:
            bf = generate_synthetic_bot_batch(
                b["raw_times"].to(device),
                b["down_pos"].to(device),
                b["up_pos"].to(device),
                stats,
                eps_min=eps_min,
                include_quantized=True,
                key_ids=b["key_ids"].to(device),
                is_up=b["is_up"].to(device),
            )
            tabs.append(extract_tabular_features(bf))
        return np.concatenate(tabs, axis=0)

    bot_train_X = _bot_tab(datasets["train"])
    bot_val_X = _bot_tab(datasets["val"])
    torch.set_rng_state(rng_state)

    X_tr = np.concatenate([uncloaked_train["tab_X"], bot_train_X], axis=0)
    y_tr = np.concatenate([np.ones(len(uncloaked_train["tab_X"])), np.zeros(len(bot_train_X))])

    clf = lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    X_va = np.concatenate([uncloaked_val["tab_X"], bot_val_X], axis=0)
    y_va = np.concatenate([np.ones(len(uncloaked_val["tab_X"])), np.zeros(len(bot_val_X))])
    _lgb_fit(clf, X_tr, y_tr, X_va, y_va, 20)

    val_human_probs = clf.predict_proba(uncloaked_val["tab_X"])[:, 1]
    thresh_95 = float(np.quantile(val_human_probs, 0.05))
    return clf, thresh_95


@torch.no_grad()
def evaluate_static_models(
    f_id: UserIdentifierBiGRU,
    f_bot: HumanBotDiscriminatorCNN,
    data: Dict[str, Any],
    stats: CMUStats,
    bot_thresh: float,
    device: torch.device,
) -> Tuple[float, float, float]:
    f_id.eval()
    f_bot.eval()
    id_logits = _batched_logits(f_id, data["seq_key"].to(device), stats)
    y = data["labels"].to(device)
    top1 = float((id_logits.argmax(dim=-1) == y).float().mean().item())
    top5 = float((id_logits.topk(5, dim=-1).indices == y.unsqueeze(-1)).any(dim=-1).float().mean().item())
    bot_logits = f_bot(data["key_kin"].to(device), data["dt_kin"].to(device), stats).cpu().numpy()
    bot_fpr = float((bot_logits < bot_thresh).mean())
    return top1, top5, bot_fpr


def evaluate_defense(
    name: str,
    family: str,
    meta_extra: Dict[str, Any],
    transform_fn: Callable[[Dict[str, torch.Tensor]], Dict[str, torch.Tensor]],
    datasets: Dict[str, CMUKeystrokeDataset],
    uncloaked_splits: Dict[str, Dict[str, Any]],
    f_id: UserIdentifierBiGRU,
    f_bot: HumanBotDiscriminatorCNN,
    bot_thresh: float,
    unseen_bot_clf: lgb.LGBMClassifier,
    unseen_bot_thresh: float,
    stats: CMUStats,
    cfg: TrackAConfig,
    device: torch.device,
    seed: int = 42,
    run_adaptive_bot: bool = True,
) -> Dict[str, Any]:
    """Run the full Static + Mandatory Adaptive Adversary evaluation for one defense."""
    set_seed(seed)
    tr_c = transform_dataset(datasets["train"], transform_fn, device, seed=seed * 10 + 1)
    va_c = transform_dataset(datasets["val"], transform_fn, device, seed=seed * 10 + 2)
    te_c = transform_dataset(datasets["test"], transform_fn, device, seed=seed * 10 + 3)

    static_top1, static_top5, static_bot_fpr = evaluate_static_models(
        f_id, f_bot, te_c, stats, bot_thresh, device
    )

    unseen_probs = unseen_bot_clf.predict_proba(te_c["tab_X"])[:, 1]
    unseen_bot_fpr = float((unseen_probs < unseen_bot_thresh).mean())

    adapt_gru = UserIdentifierBiGRU(
        hidden_dim=cfg.id_hidden_dim,
        num_layers=cfg.id_num_layers,
        dropout=cfg.id_dropout,
        num_users=cfg.num_users,
    )
    adapt_gru_top1, adapt_gru_top5 = train_adaptive_neural_id(
        adapt_gru, tr_c, va_c, te_c, stats, device, epochs=cfg.epochs_adapt, batch_size=cfg.batch_size
    )

    adapt_cnn = UserIdentifierCNN(num_users=cfg.num_users)
    adapt_cnn_top1, _ = train_adaptive_neural_id(
        adapt_cnn, tr_c, va_c, te_c, stats, device, epochs=cfg.epochs_adapt, batch_size=cfg.batch_size
    )

    adapt_lgb_top1 = train_adaptive_lightgbm_id(tr_c, va_c, te_c, cfg.num_users, seed=seed)

    if run_adaptive_bot and family != "uncloaked":
        adapt_bot_auc, adapt_bot_fpr = train_adaptive_bot_detector(
            uncloaked_splits["train"],
            uncloaked_splits["val"],
            uncloaked_splits["test"],
            tr_c,
            va_c,
            te_c,
            stats,
            device,
            epochs=min(cfg.epochs_adapt, 30),
            batch_size=cfg.batch_size,
        )
    else:
        adapt_bot_auc, adapt_bot_fpr = 0.50, static_bot_fpr

    record = {
        "name": name,
        "family": family,
        "seed": seed,
        **meta_extra,
        "static_reid_top1": static_top1,
        "static_reid_top5": static_top5,
        "adaptive_bigru_top1": adapt_gru_top1,
        "adaptive_bigru_top5": adapt_gru_top5,
        "adaptive_cnn_top1": adapt_cnn_top1,
        "adaptive_lgbm_top1": adapt_lgb_top1,
        "adaptive_max_reid_top1": max(adapt_gru_top1, adapt_cnn_top1, adapt_lgb_top1),
        "static_bot_fpr": static_bot_fpr,
        "unseen_bot_fpr": unseen_bot_fpr,
        "adaptive_bot_auc": adapt_bot_auc,
        "adaptive_bot_fpr": adapt_bot_fpr,
        "median_lag_ms": te_c["median_lag_ms"],
        "p95_lag_ms": te_c["p95_lag_ms"],
        "rollover_rate": te_c["rollover_rate"],
        "max_dd_identity_err": te_c["max_dd_identity_err"],
    }
    print(
        f"[Audit] {name:34s} | Static={static_top1:.3f} | "
        f"Adapt(BiGRU={adapt_gru_top1:.3f}, CNN={adapt_cnn_top1:.3f}, LGB={adapt_lgb_top1:.3f}) | "
        f"BotFPR(stat={static_bot_fpr:.3f}, unseen={unseen_bot_fpr:.3f}, adapt={adapt_bot_fpr:.3f}) | "
        f"p50={te_c['median_lag_ms']:.1f}ms p95={te_c['p95_lag_ms']:.1f}ms"
    )
    return record


def load_existing_jsonl(path: Path) -> Dict[str, Dict[str, Any]]:
    records: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return records
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            records[f"{rec['name']}__s{rec['seed']}"] = rec
    return records


def save_benchmark_outputs(records_map: Dict[str, Dict[str, Any]], out_dir: Path) -> None:
    rows = list(records_map.values())
    jsonl_tmp = out_dir / "adaptive_benchmark.jsonl.tmp"
    with open(jsonl_tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(jsonl_tmp, out_dir / "adaptive_benchmark.jsonl")
    pd.DataFrame(rows).to_csv(out_dir / "adaptive_benchmark.csv", index=False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Mandatory Adaptive Adversary Evaluation (Track A & Track B).")
    p.add_argument("--track", type=str, default="cmu", choices=["cmu", "sapimouse", "balabit"])
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    p.add_argument("--seeds", type=int, nargs="+", default=[42], help="Seeds for baseline audits (and optional eval override).")
    p.add_argument("--eval-seeds", type=int, nargs="+", default=None, help="Optional explicit eval seeds per checkpoint; defaults to each checkpoint's train_seed.")
    p.add_argument("--epochs-adapt", type=int, default=40)
    p.add_argument("--skip-baselines", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Track B (Mouse Dynamics) Tabular Features, Adaptive Audit, & Runner
# ---------------------------------------------------------------------------


def extract_mouse_tabular_features(feats: Dict[str, Tensor]) -> np.ndarray:
    """Build kinematic summary statistics per mouse window for LightGBM adaptive & unseen audits."""
    dt = feats["dt"].cpu().numpy()
    v = feats["v"].cpu().numpy()
    a = feats["a"].cpu().numpy()
    kappa = feats["kappa"].cpu().numpy()
    jerk = feats["jerk"].cpu().numpy()
    dxy = feats["dxy"].cpu().numpy()

    path_len = np.sqrt((dxy ** 2).sum(axis=-1) + 1e-8).sum(axis=1, keepdims=True)
    tot_time = dt.sum(axis=1, keepdims=True)
    disp = np.sqrt((dxy.sum(axis=1) ** 2).sum(axis=-1, keepdims=True) + 1e-8)
    straightness = disp / np.maximum(path_len, 1e-4)

    def _stats(arr: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [
                arr.mean(1),
                arr.std(1),
                np.median(arr, 1),
                np.percentile(arr, 95, axis=1),
                arr.min(1),
                arr.max(1),
            ]
        )

    q_res = np.column_stack(
        [
            np.abs((dt / 0.025) - np.round(dt / 0.025)).mean(1),
            np.abs((dt / 0.050) - np.round(dt / 0.050)).mean(1),
        ]
    )
    return np.concatenate(
        [path_len, tot_time, straightness, _stats(dt), _stats(v), _stats(a), _stats(kappa), _stats(jerk), q_res],
        axis=1,
    )


@torch.no_grad()
def transform_mouse_dataset(
    ds: MouseTrajectoryDataset,
    transform_fn: Callable[[Dict[str, Tensor]], Dict[str, Tensor]],
    device: torch.device,
    batch_size: int = 256,
    seed: int = 100,
) -> Dict[str, Any]:
    rng_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    torch.manual_seed(seed)

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    id_seq_l, bot_kin_l, tab_l, lag_l, labels_l = [], [], [], [], []
    max_sp = 0.0
    max_clk = 0.0

    for b in loader:
        bd = {k: v.to(device) for k, v in b.items()}
        feats = transform_fn(bd)
        sp_norm = feats["spatial_offsets"].norm(dim=-1)
        max_sp = max(max_sp, float(sp_norm.max().item()))
        ck = bd["is_click"]
        if (ck == 1).any():
            max_clk = max(max_clk, float(sp_norm[ck == 1].max().item()))
        id_seq_l.append(feats["id_seq"].cpu())
        bot_kin_l.append(feats["bot_kin"].cpu())
        lag_l.append((feats["realized_lag"] * 1000.0).cpu())
        labels_l.append(b["user_id"])
        tab_l.append(extract_mouse_tabular_features(feats))

    torch.set_rng_state(rng_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state_all(cuda_state)

    lags_ms = torch.cat(lag_l, dim=0).numpy().reshape(-1)
    return {
        "id_seq": torch.cat(id_seq_l, dim=0),
        "bot_kin": torch.cat(bot_kin_l, dim=0),
        "tab_X": np.concatenate(tab_l, axis=0),
        "labels": torch.cat(labels_l, dim=0),
        "median_lag_ms": float(np.median(lags_ms)),
        "p95_lag_ms": float(np.quantile(lags_ms, 0.95)),
        "max_spatial_offset_px": max_sp,
        "max_click_offset_px": max_clk,
    }


def train_adaptive_mouse_bot_detector(
    uncloaked_train: Dict[str, Any],
    uncloaked_val: Dict[str, Any],
    uncloaked_test: Dict[str, Any],
    cloaked_train: Dict[str, Any],
    cloaked_val: Dict[str, Any],
    cloaked_test: Dict[str, Any],
    stats: MouseStats,
    device: torch.device,
    epochs: int = 30,
    batch_size: int = 64,
) -> Tuple[float, float]:
    if (
        uncloaked_train["bot_kin"].size(0) == 0
        or cloaked_train["bot_kin"].size(0) == 0
        or uncloaked_val["bot_kin"].size(0) == 0
        or uncloaked_test["bot_kin"].size(0) == 0
    ):
        return 0.5, 0.0
    model = MouseBotDiscriminatorCNN(branch_channels=48, dropout=0.2).to(device)
    x_bk = torch.cat([uncloaked_train["bot_kin"], cloaked_train["bot_kin"]], dim=0).to(device)
    y = torch.cat(
        [
            torch.ones(uncloaked_train["bot_kin"].size(0), device=device),
            torch.zeros(cloaked_train["bot_kin"].size(0), device=device),
        ],
        dim=0,
    )
    n_tr = x_bk.size(0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    best_auc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    vb_h = uncloaked_val["bot_kin"].to(device)
    vb_c = cloaked_val["bot_kin"].to(device)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            loss = F.binary_cross_entropy_with_logits(model(x_bk[idx], stats), y[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            sh = _batched_logits(model, vb_h, stats).cpu().numpy()
            sc = _batched_logits(model, vb_c, stats).cpu().numpy()
            auc = float(roc_auc_score(np.concatenate([np.ones_like(sh), np.zeros_like(sc)]), np.concatenate([sh, sc])))
            if auc > best_auc:
                best_auc = auc
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        vh = _batched_logits(model, vb_h, stats).cpu().numpy()
        thresh_95 = float(np.quantile(vh, 0.05))
        th = _batched_logits(model, uncloaked_test["bot_kin"].to(device), stats).cpu().numpy()
        tc = _batched_logits(model, cloaked_test["bot_kin"].to(device), stats).cpu().numpy()
    test_auc = float(roc_auc_score(np.concatenate([np.ones_like(th), np.zeros_like(tc)]), np.concatenate([th, tc])))
    return test_auc, float((tc < thresh_95).mean())


def fit_unseen_mouse_bot_auditor(
    datasets: Dict[str, MouseTrajectoryDataset],
    uncloaked_train: Dict[str, Any],
    uncloaked_val: Dict[str, Any],
    device: torch.device,
    eps_min: float,
    seed: int = 42,
) -> Tuple[lgb.LGBMClassifier, float]:
    rng_state = torch.get_rng_state()
    torch.manual_seed(seed)

    def _bot_tab(ds: MouseTrajectoryDataset) -> np.ndarray:
        loader = DataLoader(ds, batch_size=256, shuffle=False)
        tabs = []
        for b in loader:
            bf = generate_synthetic_mouse_bot_batch(
                b["raw_times"].to(device), b["raw_xy"].to(device), b["is_click"].to(device), eps_min=eps_min
            )
            tabs.append(extract_mouse_tabular_features(bf))
        return np.concatenate(tabs, axis=0)

    b_tr = _bot_tab(datasets["train"])
    b_va = _bot_tab(datasets["val"])
    torch.set_rng_state(rng_state)

    clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=seed, n_jobs=-1, verbose=-1)
    _lgb_fit(
        clf,
        np.concatenate([uncloaked_train["tab_X"], b_tr], axis=0),
        np.concatenate([np.ones(len(uncloaked_train["tab_X"])), np.zeros(len(b_tr))]),
        np.concatenate([uncloaked_val["tab_X"], b_va], axis=0),
        np.concatenate([np.ones(len(uncloaked_val["tab_X"])), np.zeros(len(b_va))]),
        20,
    )
    thresh_95 = float(np.quantile(clf.predict_proba(uncloaked_val["tab_X"])[:, 1], 0.05))
    return clf, thresh_95


def run_mouse_adaptive_eval(args: argparse.Namespace, device: torch.device, out_dir: Path) -> None:
    if args.track == "sapimouse":
        datasets, stats, n_users = load_sapimouse_splits(args.data_dir)
    else:
        datasets, stats, n_users = load_balabit_splits(args.data_dir)
    cfg = TrackBConfig(track=args.track, num_users=n_users, epochs_adapt=3 if args.smoke else args.epochs_adapt)
    stats = stats.to(device)

    f_id, f_bot, disc_meta = pretrain_mouse_discriminators(cfg, datasets, stats, out_dir, device, resume=True)
    bot_thresh = float(disc_meta["bot_threshold_95tpr"])

    uncloaked = {
        sp: transform_mouse_dataset(
            ds, lambda b: apply_mouse_uncloaked(b["raw_times"], b["raw_xy"], b["is_click"], cfg.eps_min_sec), device, seed=99
        )
        for sp, ds in datasets.items()
    }
    unseen_clf, unseen_thresh = fit_unseen_mouse_bot_auditor(
        datasets, uncloaked["train"], uncloaked["val"], device, cfg.eps_min_sec
    )
    records_map = load_existing_jsonl(out_dir / "adaptive_benchmark.jsonl") if args.resume else {}

    def _run(name: str, config_key: str, family: str, meta: Dict[str, Any], fn: Callable, seed: int) -> None:
        key = f"{name}__s{seed}"
        if args.resume and key in records_map:
            print(f"[Resume] Skipping completed audit {key}")
            return
        set_seed(seed)
        tr_c = transform_mouse_dataset(datasets["train"], fn, device, seed=seed * 10 + 1)
        va_c = transform_mouse_dataset(datasets["val"], fn, device, seed=seed * 10 + 2)
        te_c = transform_mouse_dataset(datasets["test"], fn, device, seed=seed * 10 + 3)

        f_id.eval()
        f_bot.eval()
        with torch.no_grad():
            idl = _batched_logits(f_id, te_c["id_seq"].to(device), stats)
            y = te_c["labels"].to(device)
            k_top = min(5, cfg.num_users)
            st1 = float((idl.argmax(dim=-1) == y).float().mean().item())
            st5 = float((idl.topk(k_top, dim=-1).indices == y.unsqueeze(-1)).any(dim=-1).float().mean().item())
            sb_fpr = float((_batched_logits(f_bot, te_c["bot_kin"].to(device), stats).cpu().numpy() < bot_thresh).mean())

        unseen_fpr = float((unseen_clf.predict_proba(te_c["tab_X"])[:, 1] < unseen_thresh).mean())

        ag1, ag5 = train_adaptive_neural_id(
            MouseIdentifierBiGRU(hidden_dim=cfg.id_hidden_dim, num_layers=cfg.id_num_layers, dropout=cfg.id_dropout, num_users=cfg.num_users),
            tr_c, va_c, te_c, stats, device, epochs=cfg.epochs_adapt, batch_size=cfg.batch_size, seq_field="id_seq", num_users=cfg.num_users,
        )
        ac1, _ = train_adaptive_neural_id(
            MouseIdentifierCNN(num_users=cfg.num_users),
            tr_c, va_c, te_c, stats, device, epochs=cfg.epochs_adapt, batch_size=cfg.batch_size, seq_field="id_seq", num_users=cfg.num_users,
        )
        algb = train_adaptive_lightgbm_id(tr_c, va_c, te_c, cfg.num_users, seed=seed)

        if family != "uncloaked":
            ab_auc, ab_fpr = train_adaptive_mouse_bot_detector(
                uncloaked["train"], uncloaked["val"], uncloaked["test"], tr_c, va_c, te_c,
                stats, device, epochs=min(cfg.epochs_adapt, 30), batch_size=cfg.batch_size,
            )
        else:
            ab_auc, ab_fpr = 0.50, sb_fpr

        rec = {
            "name": name, "config_key": config_key, "family": family, "seed": seed, **meta,
            "static_reid_top1": st1, "static_reid_top5": st5,
            "adaptive_bigru_top1": ag1, "adaptive_bigru_top5": ag5,
            "adaptive_cnn_top1": ac1, "adaptive_lgbm_top1": algb,
            "adaptive_max_reid_top1": max(ag1, ac1, algb),
            "static_bot_fpr": sb_fpr, "unseen_bot_fpr": unseen_fpr,
            "adaptive_bot_auc": ab_auc, "adaptive_bot_fpr": ab_fpr,
            "median_lag_ms": te_c["median_lag_ms"], "p95_lag_ms": te_c["p95_lag_ms"],
            "max_spatial_offset_px": te_c["max_spatial_offset_px"],
            "max_click_offset_px": te_c["max_click_offset_px"],
        }
        print(
            f"[Mouse Audit] {name:34s} | Static={st1:.3f} | "
            f"Adapt(BiGRU={ag1:.3f}, CNN={ac1:.3f}, LGB={algb:.3f}) | "
            f"BotFPR(stat={sb_fpr:.3f}, unseen={unseen_fpr:.3f}, adapt={ab_fpr:.3f}) | "
            f"p50={te_c['median_lag_ms']:.1f}ms maxClk={te_c['max_click_offset_px']:.4f}px"
        )
        records_map[key] = rec
        save_benchmark_outputs(records_map, out_dir)

    if not args.skip_baselines:
        bs = args.seeds[0]
        _run("uncloaked", "uncloaked", "uncloaked", {"param": 0.0},
             lambda b: apply_mouse_uncloaked(b["raw_times"], b["raw_xy"], b["is_click"], cfg.eps_min_sec), bs)
        for d_ms in ([30.0, 60.0] if args.smoke else [20.0, 40.0, 60.0, 100.0]):
            bn = f"uniform_{int(d_ms)}ms"
            _run(bn, bn, "uniform_jitter", {"delta_max_ms": d_ms},
                 lambda b, d=d_ms / 1000.0: apply_mouse_uniform_jitter(b["raw_times"], b["raw_xy"], b["is_click"], d, 3.0, cfg.r_max_px, cfg.eps_min_sec), bs)
        for s_ms in ([30.0, 60.0] if args.smoke else [15.0, 30.0, 50.0, 80.0]):
            bn = f"halfnorm_{int(s_ms)}ms"
            _run(bn, bn, "halfnormal_jitter", {"sigma_ms": s_ms},
                 lambda b, s=s_ms / 1000.0: apply_mouse_halfnormal_jitter(b["raw_times"], b["raw_xy"], b["is_click"], s, 3.0, 0.300, cfg.r_max_px, cfg.eps_min_sec), bs)
        for q_ms in ([25.0, 50.0] if args.smoke else [25.0, 50.0]):
            bn = f"quantized_{int(q_ms)}ms"
            _run(bn, bn, "fixed_quantization", {"tick_ms": q_ms},
                 lambda b, q=q_ms / 1000.0: apply_mouse_quantization(b["raw_times"], b["raw_xy"], b["is_click"], q, cfg.eps_min_sec), bs)

    for run_dir in sorted(out_dir.iterdir()):
        sp, cp = run_dir / "train_summary.json", run_dir / "cloaker_best.pt"
        if not (run_dir.is_dir() and sp.exists() and cp.exists()):
            continue
        with open(sp, "r", encoding="utf-8") as f:
            ts = json.load(f)
        rk = ts["run_key"]
        dmax = float(ts["delta_max_ms"])
        zd = int(ts["z_dim"])
        tseed = int(ts["seed"])
        ck = ts.get("config_key") or make_config_key(cfg.track, dmax, float(ts["lambda_id"]), float(ts["lambda_lat"]), zd)
        fam = "causal_cloaker_det" if zd == 0 else "causal_cloaker_stoch"

        cloaker = CausalMouseCloakerGRU(
            hidden_dim=cfg.cloaker_hidden_dim, z_dim=zd, delta_max_sec=dmax / 1000.0,
            r_max_px=cfg.r_max_px, eps_min=cfg.eps_min_sec, v_thresh=cfg.pin_v_thresh, gamma=cfg.pin_gamma,
        ).to(device)
        cloaker.load_state_dict(torch.load(cp, map_location=device, weights_only=True))
        cloaker.eval()
        for es in (args.eval_seeds if args.eval_seeds is not None else [tseed]):
            _run(rk, ck, fam, {"delta_max_ms": dmax, "lambda_id": ts["lambda_id"], "lambda_lat": ts["lambda_lat"], "z_dim": zd, "train_seed": tseed},
                 lambda b, m=cloaker: m(b["raw_times"], b["raw_xy"], b["is_click"]), es)


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    out_dir = args.runs_dir / args.track
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.track != "cmu":
        run_mouse_adaptive_eval(args, device, out_dir)
        return
    cfg = TrackAConfig(epochs_adapt=3 if args.smoke else args.epochs_adapt)

    datasets, stats, _ = load_cmu_splits(args.data_dir)
    stats = stats.to(device)

    f_id, f_bot, disc_meta = pretrain_discriminators(
        cfg, datasets, stats, out_dir, device, resume=True
    )
    bot_thresh = float(disc_meta["bot_threshold_95tpr"])

    # Precompute uncloaked splits and external unseen bot detector
    uncloaked_splits = {
        split: transform_dataset(
            ds,
            lambda b: apply_uncloaked(
                b["raw_times"], b["down_pos"], b["up_pos"], cfg.eps_min_sec, b["key_ids"], b["is_up"]
            ),
            device,
            seed=99,
        )
        for split, ds in datasets.items()
    }
    unseen_bot_clf, unseen_bot_thresh = fit_unseen_kinematic_bot_auditor(
        datasets, uncloaked_splits["train"], uncloaked_splits["val"], stats, device, cfg.eps_min_sec
    )

    records_map = load_existing_jsonl(out_dir / "adaptive_benchmark.jsonl") if args.resume else {}

    def _run_if_needed(
        name: str, config_key: str, family: str, meta: Dict[str, Any], fn: Callable, seed: int
    ) -> None:
        key = f"{name}__s{seed}"
        if args.resume and key in records_map:
            print(f"[Resume] Skipping completed audit {key}")
            return
        rec = evaluate_defense(
            name=name,
            family=family,
            meta_extra={"config_key": config_key, **meta},
            transform_fn=fn,
            datasets=datasets,
            uncloaked_splits=uncloaked_splits,
            f_id=f_id,
            f_bot=f_bot,
            bot_thresh=bot_thresh,
            unseen_bot_clf=unseen_bot_clf,
            unseen_bot_thresh=unseen_bot_thresh,
            stats=stats,
            cfg=cfg,
            device=device,
            seed=seed,
        )
        records_map[key] = rec
        save_benchmark_outputs(records_map, out_dir)

    # 1. Uncloaked & Non-Neural Baselines
    if not args.skip_baselines:
        base_seed = args.seeds[0]
        _run_if_needed(
            "uncloaked",
            "uncloaked",
            "uncloaked",
            {"param": 0.0},
            lambda b: apply_uncloaked(
                b["raw_times"], b["down_pos"], b["up_pos"], cfg.eps_min_sec, b["key_ids"], b["is_up"]
            ),
            base_seed,
        )
        u_grid = [30.0, 60.0] if args.smoke else [20.0, 40.0, 60.0, 100.0, 150.0]
        for d_ms in u_grid:
            bname = f"uniform_{int(d_ms)}ms"
            _run_if_needed(
                bname,
                bname,
                "uniform_jitter",
                {"delta_max_ms": d_ms},
                lambda b, d=d_ms / 1000.0: apply_uniform_causal_jitter(
                    b["raw_times"], b["down_pos"], b["up_pos"], d, cfg.eps_min_sec, None, b["key_ids"], b["is_up"]
                ),
                base_seed,
            )
        hn_grid = [30.0, 60.0] if args.smoke else [15.0, 30.0, 50.0, 80.0, 120.0]
        for s_ms in hn_grid:
            bname = f"halfnorm_{int(s_ms)}ms"
            _run_if_needed(
                bname,
                bname,
                "halfnormal_jitter",
                {"sigma_ms": s_ms},
                lambda b, s=s_ms / 1000.0: apply_halfnormal_causal_jitter(
                    b["raw_times"], b["down_pos"], b["up_pos"], s, 0.300, cfg.eps_min_sec, None, b["key_ids"], b["is_up"]
                ),
                base_seed,
            )
        q_grid = [25.0, 50.0] if args.smoke else [25.0, 50.0, 100.0]
        for q_ms in q_grid:
            bname = f"quantized_{int(q_ms)}ms"
            _run_if_needed(
                bname,
                bname,
                "fixed_quantization",
                {"tick_ms": q_ms},
                lambda b, q=q_ms / 1000.0: apply_fixed_tick_quantization(
                    b["raw_times"], b["down_pos"], b["up_pos"], q, cfg.eps_min_sec, b["key_ids"], b["is_up"]
                ),
                base_seed,
            )

    # 2. All trained CausalCloakerGRU runs in out_dir
    for run_dir in sorted(out_dir.iterdir()):
        summary_path = run_dir / "train_summary.json"
        ckpt_path = run_dir / "cloaker_best.pt"
        if not (run_dir.is_dir() and summary_path.exists() and ckpt_path.exists()):
            continue
        with open(summary_path, "r", encoding="utf-8") as f:
            tr_summary = json.load(f)
        run_key = tr_summary["run_key"]
        dmax_ms = float(tr_summary["delta_max_ms"])
        z_dim = int(tr_summary["z_dim"])
        train_seed = int(tr_summary["seed"])
        config_key = tr_summary.get("config_key") or make_config_key(
            cfg.track, dmax_ms, float(tr_summary["lambda_id"]), float(tr_summary["lambda_lat"]), z_dim
        )
        family = "causal_cloaker_det" if z_dim == 0 else "causal_cloaker_stoch"

        cloaker = CausalCloakerGRU(
            num_keys=cfg.num_keys,
            hidden_dim=cfg.cloaker_hidden_dim,
            z_dim=z_dim,
            delta_max_sec=dmax_ms / 1000.0,
            eps_min=cfg.eps_min_sec,
        ).to(device)
        cloaker.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        cloaker.eval()

        # Default to evaluating each trained checkpoint with its own matching seed (no train x eval cross-product)
        eval_seeds = args.eval_seeds if args.eval_seeds is not None else [train_seed]
        for eval_seed in eval_seeds:
            _run_if_needed(
                run_key,
                config_key,
                family,
                {
                    "delta_max_ms": dmax_ms,
                    "lambda_id": tr_summary["lambda_id"],
                    "lambda_lat": tr_summary["lambda_lat"],
                    "z_dim": z_dim,
                    "train_seed": train_seed,
                },
                lambda b, m=cloaker: m(
                    b["raw_times"], b["key_ids"], b["is_up"], b["down_pos"], b["up_pos"]
                ),
                eval_seed,
            )


if __name__ == "__main__":
    main()
