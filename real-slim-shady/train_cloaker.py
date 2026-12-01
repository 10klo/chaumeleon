"""Training pipeline for Experiment II (Track A: CMU Keystrokes).

Stage 1: Pretrain UserIdentifierBiGRU (f_id) and HumanBotDiscriminatorCNN (f_bot).
Stage 2: Train CausalCloakerGRU (G_theta) across (delta_max, lambda_id, lambda_lat, z_dim)
         with Phase 2a (frozen discriminators) + Phase 2b (alternating shadow adaptive updates).
Supports atomic checkpointing, JSONL logging, and --resume for Colab Pro reliability.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from baselines import apply_uncloaked, generate_synthetic_bot_batch
from config import (
    DEFAULT_DATA_DIR,
    DEFAULT_RUNS_DIR,
    TrackAConfig,
    get_full_sweep_points,
    get_pareto_sweep_points,
    make_config_key,
    make_run_key,
)
from data import CMUStats, load_cmu_splits
from models import CausalCloakerGRU, HumanBotDiscriminatorCNN, UserIdentifierBiGRU


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def atomic_torch_save(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def get_device(device_arg: str = "auto") -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


@torch.no_grad()
def evaluate_f_id_uncloaked(
    model: nn.Module,
    loader: DataLoader,
    stats: CMUStats,
    device: torch.device,
    eps_min: float,
) -> Tuple[float, float]:
    model.eval()
    correct1 = 0
    correct5 = 0
    total = 0
    for batch in loader:
        raw_times = batch["raw_times"].to(device)
        key_ids = batch["key_ids"].to(device)
        is_up = batch["is_up"].to(device)
        down_pos = batch["down_pos"].to(device)
        up_pos = batch["up_pos"].to(device)
        labels = batch["user_id"].to(device)
        feats = apply_uncloaked(
            raw_times, down_pos, up_pos, eps_min=eps_min, key_ids=key_ids, is_up=is_up
        )
        logits = model(feats["seq_key"], stats)
        preds1 = logits.argmax(dim=-1)
        correct1 += int((preds1 == labels).sum().item())
        top5 = logits.topk(5, dim=-1).indices
        correct5 += int((top5 == labels.unsqueeze(-1)).any(dim=-1).sum().item())
        total += labels.size(0)
    return correct1 / max(total, 1), correct5 / max(total, 1)


@torch.no_grad()
def evaluate_f_bot_uncloaked(
    model: nn.Module,
    loader: DataLoader,
    stats: CMUStats,
    device: torch.device,
    eps_min: float,
    seed: int = 1234,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """Evaluate f_bot ROC-AUC and return raw human logits + bot logits."""
    model.eval()
    rng_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    torch.manual_seed(seed)

    human_logits_list = []
    bot_logits_list = []
    for batch in loader:
        raw_times = batch["raw_times"].to(device)
        key_ids = batch["key_ids"].to(device)
        is_up = batch["is_up"].to(device)
        down_pos = batch["down_pos"].to(device)
        up_pos = batch["up_pos"].to(device)

        h_feats = apply_uncloaked(
            raw_times, down_pos, up_pos, eps_min=eps_min, key_ids=key_ids, is_up=is_up
        )
        b_feats = generate_synthetic_bot_batch(
            raw_times,
            down_pos,
            up_pos,
            stats,
            eps_min=eps_min,
            include_quantized=True,
            key_ids=key_ids,
            is_up=is_up,
        )
        h_logits = model(h_feats["key_kin"], h_feats["dt_kin"], stats)
        b_logits = model(b_feats["key_kin"], b_feats["dt_kin"], stats)
        human_logits_list.append(h_logits.cpu().numpy())
        bot_logits_list.append(b_logits.cpu().numpy())

    torch.set_rng_state(rng_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state_all(cuda_state)

    human_logits = np.concatenate(human_logits_list)
    bot_logits = np.concatenate(bot_logits_list)
    y_true = np.concatenate([np.ones_like(human_logits), np.zeros_like(bot_logits)])
    y_score = np.concatenate([human_logits, bot_logits])
    auc = float(roc_auc_score(y_true, y_score))
    # Calibrate threshold at 95% TPR on humans -> 5th percentile of human logits
    thresh_95tpr = float(np.quantile(human_logits, 0.05))
    return auc, thresh_95tpr, human_logits, bot_logits


def pretrain_discriminators(
    cfg: TrackAConfig,
    datasets: Dict[str, Any],
    stats: CMUStats,
    out_dir: Path,
    device: torch.device,
    resume: bool = False,
) -> Tuple[UserIdentifierBiGRU, HumanBotDiscriminatorCNN, Dict[str, Any]]:
    """Train or load pretrained static f_id and f_bot on the uncloaked Train split."""
    disc_dir = out_dir / "pretrained"
    done_path = disc_dir / "disc_done.json"
    fid_path = disc_dir / "f_id.pt"
    fbot_path = disc_dir / "f_bot.pt"
    meta_path = disc_dir / "disc_meta.json"

    f_id = UserIdentifierBiGRU(
        hidden_dim=cfg.id_hidden_dim,
        num_layers=cfg.id_num_layers,
        dropout=cfg.id_dropout,
        num_users=cfg.num_users,
    ).to(device)
    f_bot = HumanBotDiscriminatorCNN(branch_channels=48, dropout=0.2).to(device)

    if resume and done_path.exists() and fid_path.exists() and fbot_path.exists():
        f_id.load_state_dict(torch.load(fid_path, map_location=device, weights_only=True))
        f_bot.load_state_dict(torch.load(fbot_path, map_location=device, weights_only=True))
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        print(
            f"[Resume] Loaded pretrained f_id (test top1={meta['f_id_test_top1']:.3f}) "
            f"& f_bot (val AUC={meta['f_bot_val_auc']:.4f})."
        )
        return f_id, f_bot, meta

    train_loader = DataLoader(datasets["train"], batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(datasets["val"], batch_size=128, shuffle=False)
    test_loader = DataLoader(datasets["test"], batch_size=128, shuffle=False)

    # 1. Train Static User Identifier f_id
    opt_id = torch.optim.AdamW(f_id.parameters(), lr=cfg.lr_disc, weight_decay=cfg.weight_decay)
    sched_id = torch.optim.lr_scheduler.CosineAnnealingLR(opt_id, T_max=max(cfg.epochs_disc, 1))
    best_val_top1 = -1.0
    best_id_state = copy.deepcopy(f_id.state_dict())

    for epoch in range(1, cfg.epochs_disc + 1):
        f_id.train()
        total_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            raw_times = batch["raw_times"].to(device)
            key_ids = batch["key_ids"].to(device)
            is_up = batch["is_up"].to(device)
            down_pos = batch["down_pos"].to(device)
            up_pos = batch["up_pos"].to(device)
            labels = batch["user_id"].to(device)

            feats = apply_uncloaked(
                raw_times, down_pos, up_pos, eps_min=cfg.eps_min_sec, key_ids=key_ids, is_up=is_up
            )
            logits = f_id(feats["seq_key"], stats)
            loss = F.cross_entropy(logits, labels)

            opt_id.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(f_id.parameters(), cfg.grad_clip)
            opt_id.step()
            total_loss += float(loss.item())
            n_batches += 1
        sched_id.step()

        val_top1, val_top5 = evaluate_f_id_uncloaked(f_id, val_loader, stats, device, cfg.eps_min_sec)
        if val_top1 > best_val_top1:
            best_val_top1 = val_top1
            best_id_state = copy.deepcopy(f_id.state_dict())
        if epoch == 1 or epoch % 10 == 0 or epoch == cfg.epochs_disc:
            print(
                f"[f_id] Epoch {epoch:02d}/{cfg.epochs_disc:02d} | "
                f"loss={total_loss / max(n_batches,1):.4f} | val_top1={val_top1:.3f} | val_top5={val_top5:.3f}"
            )

    f_id.load_state_dict(best_id_state)
    id_val_top1, id_val_top5 = evaluate_f_id_uncloaked(f_id, val_loader, stats, device, cfg.eps_min_sec)
    id_test_top1, id_test_top5 = evaluate_f_id_uncloaked(f_id, test_loader, stats, device, cfg.eps_min_sec)

    # 2. Train Static Human-vs.-Bot Discriminator f_bot
    opt_bot = torch.optim.AdamW(f_bot.parameters(), lr=cfg.lr_disc, weight_decay=cfg.weight_decay)
    sched_bot = torch.optim.lr_scheduler.CosineAnnealingLR(opt_bot, T_max=max(cfg.epochs_disc, 1))
    best_bot_auc = -1.0
    best_bot_state = copy.deepcopy(f_bot.state_dict())

    for epoch in range(1, cfg.epochs_disc + 1):
        f_bot.train()
        total_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            raw_times = batch["raw_times"].to(device)
            key_ids = batch["key_ids"].to(device)
            is_up = batch["is_up"].to(device)
            down_pos = batch["down_pos"].to(device)
            up_pos = batch["up_pos"].to(device)

            h_feats = apply_uncloaked(
                raw_times, down_pos, up_pos, eps_min=cfg.eps_min_sec, key_ids=key_ids, is_up=is_up
            )
            b_feats = generate_synthetic_bot_batch(
                raw_times,
                down_pos,
                up_pos,
                stats,
                eps_min=cfg.eps_min_sec,
                include_quantized=True,
                key_ids=key_ids,
                is_up=is_up,
            )
            key_kin = torch.cat([h_feats["key_kin"], b_feats["key_kin"]], dim=0)
            dt_kin = torch.cat([h_feats["dt_kin"], b_feats["dt_kin"]], dim=0)
            targets = torch.cat(
                [
                    torch.ones(raw_times.size(0), device=device),
                    torch.zeros(raw_times.size(0), device=device),
                ],
                dim=0,
            )

            logits = f_bot(key_kin, dt_kin, stats)
            loss = F.binary_cross_entropy_with_logits(logits, targets)

            opt_bot.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(f_bot.parameters(), cfg.grad_clip)
            opt_bot.step()
            total_loss += float(loss.item())
            n_batches += 1
        sched_bot.step()

        val_auc, _, _, _ = evaluate_f_bot_uncloaked(f_bot, val_loader, stats, device, cfg.eps_min_sec)
        if val_auc > best_bot_auc:
            best_bot_auc = val_auc
            best_bot_state = copy.deepcopy(f_bot.state_dict())
        if epoch == 1 or epoch % 10 == 0 or epoch == cfg.epochs_disc:
            print(
                f"[f_bot] Epoch {epoch:02d}/{cfg.epochs_disc:02d} | "
                f"loss={total_loss / max(n_batches,1):.4f} | val_auc={val_auc:.4f}"
            )

    f_bot.load_state_dict(best_bot_state)
    bot_val_auc, thresh_95tpr, _, _ = evaluate_f_bot_uncloaked(
        f_bot, val_loader, stats, device, cfg.eps_min_sec
    )
    bot_test_auc, _, test_human_logits, test_bot_logits = evaluate_f_bot_uncloaked(
        f_bot, test_loader, stats, device, cfg.eps_min_sec
    )
    test_human_fpr = float((test_human_logits < thresh_95tpr).mean())
    test_bot_tpr = float((test_bot_logits < thresh_95tpr).mean())

    meta = {
        "f_id_val_top1": id_val_top1,
        "f_id_val_top5": id_val_top5,
        "f_id_test_top1": id_test_top1,
        "f_id_test_top5": id_test_top5,
        "f_bot_val_auc": bot_val_auc,
        "f_bot_test_auc": bot_test_auc,
        "bot_threshold_95tpr": thresh_95tpr,
        "test_human_fpr_at_95tpr": test_human_fpr,
        "test_bot_tpr_at_95tpr": test_bot_tpr,
    }
    atomic_torch_save(fid_path, f_id.state_dict())
    atomic_torch_save(fbot_path, f_bot.state_dict())
    atomic_write_json(meta_path, meta)
    atomic_write_json(done_path, {"done": True})
    print(
        f"[Pretrained] f_id test top1={id_test_top1:.3f} (top5={id_test_top5:.3f}) | "
        f"f_bot test AUC={bot_test_auc:.4f}, uncloaked human FPR={test_human_fpr:.3f}"
    )
    return f_id, f_bot, meta


@torch.no_grad()
def evaluate_cloaker_static(
    cloaker: CausalCloakerGRU,
    f_id: UserIdentifierBiGRU,
    f_bot: HumanBotDiscriminatorCNN,
    loader: DataLoader,
    stats: CMUStats,
    bot_threshold: float,
    device: torch.device,
    seed: int = 777,
) -> Dict[str, float]:
    """Evaluate cloaker against frozen static f_id and f_bot plus UX lag metrics."""
    cloaker.eval()
    f_id.eval()
    f_bot.eval()

    rng_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    torch.manual_seed(seed)

    correct1 = 0
    correct5 = 0
    total = 0
    flagged_bots = 0
    all_lags = []
    max_identity_err = 0.0

    for batch in loader:
        raw_times = batch["raw_times"].to(device)
        key_ids = batch["key_ids"].to(device)
        is_up = batch["is_up"].to(device)
        down_pos = batch["down_pos"].to(device)
        up_pos = batch["up_pos"].to(device)
        labels = batch["user_id"].to(device)

        feats = cloaker(raw_times, key_ids, is_up, down_pos, up_pos)
        id_err = float((feats["DD"] - (feats["H"][:, :-1] + feats["UD"])).abs().max().item())
        max_identity_err = max(max_identity_err, id_err)

        id_logits = f_id(feats["seq_key"], stats)
        bot_logits = f_bot(feats["key_kin"], feats["dt_kin"], stats)

        correct1 += int((id_logits.argmax(dim=-1) == labels).sum().item())
        top5 = id_logits.topk(5, dim=-1).indices
        correct5 += int((top5 == labels.unsqueeze(-1)).any(dim=-1).sum().item())
        flagged_bots += int((bot_logits < bot_threshold).sum().item())
        total += labels.size(0)
        all_lags.append((feats["realized_lag"] * 1000.0).cpu().numpy())

    torch.set_rng_state(rng_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state_all(cuda_state)

    lags_ms = np.concatenate(all_lags, axis=0).reshape(-1)
    return {
        "static_reid_top1": correct1 / max(total, 1),
        "static_reid_top5": correct5 / max(total, 1),
        "static_bot_fpr": flagged_bots / max(total, 1),
        "median_lag_ms": float(np.median(lags_ms)),
        "p95_lag_ms": float(np.quantile(lags_ms, 0.95)),
        "max_dd_identity_err": max_identity_err,
    }


def compute_cloaker_losses(
    feats: Dict[str, Tensor],
    f_id: nn.Module,
    f_bot: nn.Module,
    stats: CMUStats,
    cfg: TrackAConfig,
    lambda_id: float,
    lambda_lat: float,
    shadow_id: nn.Module | None = None,
    shadow_bot: nn.Module | None = None,
    feats_alt: Dict[str, Tensor] | None = None,
    z1: Tensor | None = None,
    z2: Tensor | None = None,
) -> Tuple[Tensor, Dict[str, float]]:
    """Compute joint cloaker objective L(G_theta) with manifold, rhythm, and z-diversity terms."""
    id_logits = f_id(feats["seq_key"], stats)
    log_probs = F.log_softmax(id_logits, dim=-1)
    l_id = (-log_probs.mean(dim=-1) - math.log(cfg.num_users)).mean()

    if shadow_id is not None:
        s_log_probs = F.log_softmax(shadow_id(feats["seq_key"], stats), dim=-1)
        l_id_shadow = (-s_log_probs.mean(dim=-1) - math.log(cfg.num_users)).mean()
        l_id_total = 0.25 * l_id + 0.75 * cfg.adv_shadow_weight * l_id_shadow
    else:
        l_id_total = l_id

    bot_logits = f_bot(feats["key_kin"], feats["dt_kin"], stats)
    l_human = F.binary_cross_entropy_with_logits(bot_logits, torch.ones_like(bot_logits))

    if shadow_bot is not None:
        s_bot_logits = shadow_bot(feats["key_kin"], feats["dt_kin"], stats)
        l_human_shadow = F.binary_cross_entropy_with_logits(
            s_bot_logits, torch.ones_like(s_bot_logits)
        )
        l_human_total = l_human + cfg.adv_bot_weight * l_human_shadow
    else:
        l_human_total = l_human

    lag_norm = feats["realized_lag"] / cfg.lat_scale_sec
    mean_lag = lag_norm.mean()
    p95_lag = torch.quantile(lag_norm.reshape(-1), 0.95)
    l_lat = mean_lag + cfg.alpha_p95 * p95_lag

    # Population mean/variance + CORAL correlation + within-sequence rhythm matching
    z_feat = (feats["flat_31"] - stats.flat_31_mean) / stats.flat_31_std
    batch_mean = z_feat.mean(dim=0)
    batch_var = z_feat.var(dim=0, unbiased=False)
    batch_corr = (z_feat.T @ z_feat) / float(z_feat.shape[0])
    coral_loss = (batch_corr - stats.flat_31_corr).pow(2).mean()
    within_h_err = ((feats["H"].std(dim=1, unbiased=False) - stats.within_h_std) / 0.02).pow(2).mean()
    within_dd_err = ((feats["DD"].std(dim=1, unbiased=False) - stats.within_dd_std) / 0.05).pow(2).mean()
    l_var = batch_mean.pow(2).mean() + (batch_var - 1.0).pow(2).mean() + 2.0 * coral_loss + within_h_err + 0.5 * within_dd_err

    # Bounded mode-seeking diversity loss across z1 vs z2 (normalized by sqrt(z_dim))
    l_ms = torch.zeros((), device=z_feat.device, dtype=z_feat.dtype)
    if feats_alt is not None and z1 is not None and z2 is not None and z1.size(-1) > 0:
        z_feat_2 = (feats_alt["flat_31"] - stats.flat_31_mean) / stats.flat_31_std
        feat_diff = (z_feat - z_feat_2).abs().mean(dim=-1)
        z_diff = (z1 - z2).norm(p=2, dim=-1).div(math.sqrt(z1.size(-1))).clamp(min=1e-4)
        l_ms = -torch.clamp(feat_diff / z_diff, max=0.8).mean()

    total = (
        lambda_id * l_id_total
        + cfg.lambda_human * l_human_total
        + lambda_lat * l_lat
        + cfg.lambda_div * l_var
        + cfg.lambda_ms * l_ms
    )
    metrics = {
        "loss_total": float(total.item()),
        "l_id": float(l_id.item()),
        "l_human": float(l_human.item()),
        "l_lat": float(l_lat.item()),
        "l_var": float(l_var.item()),
        "l_ms": float(l_ms.item()),
    }
    return total, metrics


def train_single_cloaker(
    cfg: TrackAConfig,
    datasets: Dict[str, Any],
    stats: CMUStats,
    f_id: UserIdentifierBiGRU,
    f_bot: HumanBotDiscriminatorCNN,
    disc_meta: Dict[str, Any],
    delta_max_ms: float,
    lambda_id: float,
    lambda_lat: float,
    z_dim: int,
    seed: int,
    out_dir: Path,
    device: torch.device,
    resume: bool = False,
) -> Path:
    """Train one CausalCloakerGRU config (frozen phase + adversarial shadow fine-tuning)."""
    config_key = make_config_key(cfg.track, delta_max_ms, lambda_id, lambda_lat, z_dim)
    run_key = make_run_key(cfg.track, delta_max_ms, lambda_id, lambda_lat, z_dim, seed)
    run_dir = out_dir / run_key
    done_path = run_dir / "done.json"
    best_ckpt_path = run_dir / "cloaker_best.pt"
    last_ckpt_path = run_dir / "cloaker_last.pt"

    if resume and done_path.exists() and best_ckpt_path.exists():
        print(f"[Resume] Skipping completed cloaker {run_key}")
        return run_dir

    set_seed(seed)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Keep small CMU training tensors GPU-resident to avoid per-epoch CPU DataLoader overhead
    tr_ds = datasets["train"]
    tr_rt = tr_ds.raw_times.to(device)
    tr_ki = tr_ds.key_ids.to(device)
    tr_iu = tr_ds.is_up.to(device)
    tr_dp = tr_ds.down_pos.to(device)
    tr_up = tr_ds.up_pos.to(device)
    tr_y = tr_ds.user_ids.to(device)
    n_tr = tr_rt.size(0)

    val_loader = DataLoader(datasets["val"], batch_size=256, shuffle=False)
    test_loader = DataLoader(datasets["test"], batch_size=256, shuffle=False)

    cloaker = CausalCloakerGRU(
        num_keys=cfg.num_keys,
        hidden_dim=cfg.cloaker_hidden_dim,
        z_dim=z_dim,
        delta_max_sec=delta_max_ms / 1000.0,
        eps_min=cfg.eps_min_sec,
    ).to(device)

    for p in f_id.parameters():
        p.requires_grad_(False)
    for p in f_bot.parameters():
        p.requires_grad_(False)
    f_id.eval()
    f_bot.eval()

    # Fresh shadow_id adversary (initialized randomly, NOT from uncloaked f_id) + shadow_bot
    def _new_shadow_id() -> Tuple[UserIdentifierBiGRU, torch.optim.Optimizer]:
        m = UserIdentifierBiGRU(
            hidden_dim=cfg.id_hidden_dim,
            num_layers=cfg.id_num_layers,
            dropout=cfg.id_dropout,
            num_users=cfg.num_users,
        ).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=cfg.adv_shadow_lr, weight_decay=cfg.weight_decay)
        return m, opt

    shadow_id, opt_shadow_id = _new_shadow_id()

    shadow_bot = copy.deepcopy(f_bot).to(device)
    for p in shadow_bot.parameters():
        p.requires_grad_(True)
    opt_shadow_bot = torch.optim.AdamW(
        shadow_bot.parameters(), lr=cfg.adv_bot_lr, weight_decay=cfg.weight_decay
    )

    total_epochs = cfg.epochs_gen_frozen + cfg.epochs_gen_adv
    opt_g = torch.optim.AdamW(cloaker.parameters(), lr=cfg.lr_gen, weight_decay=cfg.weight_decay)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=max(total_epochs, 1))

    bot_thresh = float(disc_meta["bot_threshold_95tpr"])
    best_score = float("inf")
    best_epoch = -1
    best_val_metrics: Dict[str, float] = {}
    history: List[Dict[str, Any]] = []

    def _warmup_shadow_id(n_epochs: int) -> None:
        cloaker.eval()
        shadow_id.train()
        for _ in range(n_epochs):
            perm = torch.randperm(n_tr, device=device)
            for start in range(0, n_tr - cfg.batch_size + 1, cfg.batch_size):
                idx = perm[start : start + cfg.batch_size]
                with torch.no_grad():
                    cf = cloaker(tr_rt[idx], tr_ki[idx], tr_iu[idx], tr_dp[idx], tr_up[idx])
                s_loss = F.cross_entropy(shadow_id(cf["seq_key"], stats), tr_y[idx])
                opt_shadow_id.zero_grad()
                s_loss.backward()
                nn.utils.clip_grad_norm_(shadow_id.parameters(), cfg.grad_clip)
                opt_shadow_id.step()
        shadow_id.eval()
        cloaker.train()

    step_idx = 0
    midpoint_adv = cfg.epochs_gen_frozen + max(cfg.epochs_gen_adv // 2, 1)
    epochs_since_reset = 0
    for epoch in range(1, total_epochs + 1):
        in_adv_phase = epoch > cfg.epochs_gen_frozen
        if epoch == cfg.epochs_gen_frozen + 1 and cfg.epochs_gen_adv > 2:
            # Fresh adaptive shadow warmup right as Phase 2b starts
            _warmup_shadow_id(n_epochs=3)
            epochs_since_reset = 0
        elif epoch == midpoint_adv and cfg.epochs_gen_adv >= 10:
            # Reset shadow_id mid-way so G_theta cannot co-adapt with a stale adversary
            shadow_id, opt_shadow_id = _new_shadow_id()
            _warmup_shadow_id(n_epochs=3)
            epochs_since_reset = 0
        elif in_adv_phase:
            epochs_since_reset += 1

        cloaker.train()
        ep_losses: List[float] = []
        perm = torch.randperm(n_tr, device=device)

        for start in range(0, n_tr - cfg.batch_size + 1, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            raw_times = tr_rt[idx]
            key_ids = tr_ki[idx]
            is_up = tr_iu[idx]
            down_pos = tr_dp[idx]
            up_pos = tr_up[idx]
            labels = tr_y[idx]

            # Generator step (batch [z1; z2] in a single cloaker pass when z_dim > 0)
            if z_dim > 0:
                bsz = raw_times.size(0)
                z1 = torch.randn(bsz, z_dim, device=device)
                z2 = torch.randn(bsz, z_dim, device=device)
                feats_both = cloaker(
                    torch.cat([raw_times, raw_times], dim=0),
                    torch.cat([key_ids, key_ids], dim=0),
                    torch.cat([is_up, is_up], dim=0),
                    torch.cat([down_pos, down_pos], dim=0),
                    torch.cat([up_pos, up_pos], dim=0),
                    z=torch.cat([z1, z2], dim=0),
                )
                feats = {k: v[:bsz] for k, v in feats_both.items()}
                feats_alt = {k: v[bsz:] for k, v in feats_both.items()}
            else:
                z1, z2, feats_alt = None, None, None
                feats = cloaker(raw_times, key_ids, is_up, down_pos, up_pos)

            loss, _ = compute_cloaker_losses(
                feats=feats,
                f_id=f_id,
                f_bot=f_bot,
                stats=stats,
                cfg=cfg,
                lambda_id=lambda_id,
                lambda_lat=lambda_lat,
                shadow_id=shadow_id if in_adv_phase else None,
                shadow_bot=shadow_bot if in_adv_phase else None,
                feats_alt=feats_alt,
                z1=z1,
                z2=z2,
            )
            opt_g.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(cloaker.parameters(), cfg.grad_clip)
            opt_g.step()
            ep_losses.append(float(loss.item()))

            # Alternating shadow adversary updates during Phase 2b (uses BOTH z1 & z2 draws)
            if in_adv_phase and (step_idx % cfg.adv_every_k_steps == 0):
                if feats_alt is not None:
                    detached_seq = torch.cat(
                        [feats["seq_key"].detach(), feats_alt["seq_key"].detach()], dim=0
                    )
                    shadow_labels = torch.cat([labels, labels], dim=0)
                else:
                    detached_seq = feats["seq_key"].detach()
                    shadow_labels = labels
                detached_key_kin = feats["key_kin"].detach()
                detached_dt_kin = feats["dt_kin"].detach()

                shadow_id.train()
                for _ in range(cfg.adv_shadow_steps):
                    s_logits = shadow_id(detached_seq, stats)
                    s_id_loss = F.cross_entropy(s_logits, shadow_labels)
                    opt_shadow_id.zero_grad()
                    s_id_loss.backward()
                    nn.utils.clip_grad_norm_(shadow_id.parameters(), cfg.grad_clip)
                    opt_shadow_id.step()
                shadow_id.eval()

                with torch.no_grad():
                    h_feats = apply_uncloaked(
                        raw_times, down_pos, up_pos, eps_min=cfg.eps_min_sec, key_ids=key_ids, is_up=is_up
                    )
                    b_feats = generate_synthetic_bot_batch(
                        raw_times,
                        down_pos,
                        up_pos,
                        stats,
                        eps_min=cfg.eps_min_sec,
                        include_quantized=True,
                        key_ids=key_ids,
                        is_up=is_up,
                    )
                shadow_bot.train()
                half = raw_times.size(0) // 2
                neg_key = torch.cat([b_feats["key_kin"][:half], detached_key_kin[half:]], dim=0)
                neg_dt = torch.cat([b_feats["dt_kin"][:half], detached_dt_kin[half:]], dim=0)
                all_key = torch.cat([h_feats["key_kin"], neg_key], dim=0)
                all_dt = torch.cat([h_feats["dt_kin"], neg_dt], dim=0)
                targets = torch.cat(
                    [
                        torch.full((raw_times.size(0),), 0.95, device=device),
                        torch.full((raw_times.size(0),), 0.05, device=device),
                    ],
                    dim=0,
                )
                s_bot_loss = F.binary_cross_entropy_with_logits(
                    shadow_bot(all_key, all_dt, stats), targets
                )
                opt_shadow_bot.zero_grad()
                s_bot_loss.backward()
                nn.utils.clip_grad_norm_(shadow_bot.parameters(), cfg.grad_clip)
                opt_shadow_bot.step()
                shadow_bot.eval()

            step_idx += 1

        sched_g.step()

        val_m = evaluate_cloaker_static(
            cloaker, f_id, f_bot, val_loader, stats, bot_thresh, device, seed=777
        )
        # During Phase 2b also measure shadow_id accuracy on val as adaptive proxy
        if in_adv_phase:
            sh_m = evaluate_cloaker_static(
                cloaker, shadow_id, f_bot, val_loader, stats, bot_thresh, device, seed=778
            )
            val_m["val_shadow_reid_top1"] = sh_m["static_reid_top1"]
        else:
            val_m["val_shadow_reid_top1"] = val_m["static_reid_top1"]

        bot_penalty = 2.0 * max(0.0, val_m["static_bot_fpr"] - 0.12)
        reid_proxy = val_m["val_shadow_reid_top1"] if in_adv_phase else val_m["static_reid_top1"]
        score = reid_proxy + bot_penalty
        # Cooldown after shadow_id reset prevents picking an epoch while shadow_id is undertrained
        cooldown_ok = (epochs_since_reset >= 5) or (cfg.epochs_gen_adv < 10)
        can_select = (in_adv_phase and cooldown_ok) or (total_epochs <= 6)
        if can_select and (score < best_score):
            best_score = score
            best_epoch = epoch
            best_val_metrics = val_m
            atomic_torch_save(best_ckpt_path, cloaker.state_dict())

        row = {"epoch": epoch, "adv_phase": in_adv_phase, "train_loss": float(np.mean(ep_losses)), **val_m}
        history.append(row)

        if epoch == 1 or epoch % 10 == 0 or epoch == total_epochs:
            print(
                f"[{run_key}] Ep {epoch:02d}/{total_epochs:02d} ({'ADV' if in_adv_phase else 'FRZ'}) | "
                f"loss={row['train_loss']:.3f} | stat_reid={val_m['static_reid_top1']:.3f} | "
                f"shad_reid={val_m['val_shadow_reid_top1']:.3f} | "
                f"botFPR={val_m['static_bot_fpr']:.3f} | p50={val_m['median_lag_ms']:.1f}ms"
            )

    atomic_torch_save(last_ckpt_path, cloaker.state_dict())
    if not best_ckpt_path.exists():
        best_epoch = total_epochs
        best_val_metrics = history[-1]
        atomic_torch_save(best_ckpt_path, cloaker.state_dict())

    cloaker.load_state_dict(torch.load(best_ckpt_path, map_location=device, weights_only=True))
    test_m = evaluate_cloaker_static(
        cloaker, f_id, f_bot, test_loader, stats, bot_thresh, device, seed=888
    )

    summary = {
        "config_key": config_key,
        "run_key": run_key,
        "track": cfg.track,
        "delta_max_ms": delta_max_ms,
        "lambda_id": lambda_id,
        "lambda_lat": lambda_lat,
        "lambda_human": cfg.lambda_human,
        "lambda_div": cfg.lambda_div,
        "z_dim": z_dim,
        "seed": seed,
        "best_epoch": best_epoch,
        "val_metrics": best_val_metrics,
        "test_static_metrics": test_m,
    }
    atomic_write_json(run_dir / "train_summary.json", summary)
    with open(run_dir / "history.jsonl", "w", encoding="utf-8") as f:
        for h in history:
            f.write(json.dumps(h) + "\n")
    atomic_write_json(done_path, {"done": True, "run_key": run_key})
    return run_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Experiment II Causal Cloakers (Track A: CMU).")
    p.add_argument("--track", type=str, default="cmu", choices=["cmu"])
    p.add_argument("--sweep", type=str, default="pareto", choices=["smoke", "single", "pareto", "full"])
    p.add_argument("--delta-max-ms", type=float, default=60.0)
    p.add_argument("--lambda-id", type=float, default=2.0)
    p.add_argument("--lambda-lat", type=float, default=0.5)
    p.add_argument("--z-dim", type=int, default=8)
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_RUNS_DIR)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrackAConfig()
    if args.sweep == "smoke":
        cfg.epochs_disc = 3
        cfg.epochs_gen_frozen = 2
        cfg.epochs_gen_adv = 2

    device = get_device(args.device)
    print(f"Using device: {device} | output_dir: {args.output_dir}")

    set_seed(args.seeds[0])
    datasets, stats, _ = load_cmu_splits(args.data_dir)
    stats = stats.to(device)

    out_dir = args.output_dir / args.track
    out_dir.mkdir(parents=True, exist_ok=True)

    f_id, f_bot, disc_meta = pretrain_discriminators(
        cfg, datasets, stats, out_dir, device, resume=args.resume
    )

    if args.sweep in ("smoke", "single"):
        points = [(args.delta_max_ms, args.lambda_id, args.lambda_lat, args.z_dim)]
    elif args.sweep == "pareto":
        points = get_pareto_sweep_points()
    else:
        points = get_full_sweep_points(cfg)

    for seed in args.seeds:
        for dmax, lid, llat, zdim in points:
            train_single_cloaker(
                cfg=cfg,
                datasets=datasets,
                stats=stats,
                f_id=f_id,
                f_bot=f_bot,
                disc_meta=disc_meta,
                delta_max_ms=dmax,
                lambda_id=lid,
                lambda_lat=llat,
                z_dim=zdim,
                seed=seed,
                out_dir=out_dir,
                device=device,
                resume=args.resume,
            )


if __name__ == "__main__":
    main()
