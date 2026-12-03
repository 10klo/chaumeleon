"""Milestone 3: Interactive FastAPI + Browser Behavioral Cloaking Visualizer (Tracks A & B).

Launch locally:
  .venv/bin/python live_demo.py --port 7860

Then open http://127.0.0.1:7860 in Chrome/Firefox to:
  1. Type `.tie5Roanl` + Enter live (or load held-out CMU Session 8 users) and compare
     Uncloaked vs. Causal Cloaker G_theta vs. Naive Causal Jitter & Fixed-Tick Quantization
     on Re-ID Confidence, Humanity Score (f_bot), Buffer Lag, and Rollover (UD < 0).
  2. Draw/click live Fitts's-Law mouse strokes (or load held-out SapiMouse windows) and
     inspect bounded spatial cloaking, exact click pinning (0.0000 px), and velocity gating.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from baselines import (
    apply_fixed_tick_quantization,
    apply_halfnormal_causal_jitter,
    apply_mouse_halfnormal_jitter,
    apply_mouse_quantization,
    apply_mouse_uncloaked,
    apply_uncloaked,
)
from causal_stream import recompute_keystroke_features
from config import DEFAULT_DATA_DIR, DEFAULT_RUNS_DIR, TrackAConfig, TrackBConfig
from data import load_cmu_splits, load_sapimouse_splits
from models import (
    CausalCloakerGRU,
    CausalMouseCloakerGRU,
    HumanBotDiscriminatorCNN,
    MouseBotDiscriminatorCNN,
    MouseIdentifierBiGRU,
    UserIdentifierBiGRU,
)

CMU_KEY_LABELS = [".", "t", "i", "e", "5", "R", "o", "a", "n", "l", "Enter"]


class KeyEventIn(BaseModel):
    t_ms: float
    key_id: int = Field(ge=0, le=10)
    is_up: int = Field(ge=0, le=1)


class KeystrokeAnalyzeRequest(BaseModel):
    events: List[KeyEventIn]
    checkpoint: Optional[str] = None
    baseline_sigma_ms: float = Field(default=50.0, ge=5.0, le=200.0)
    tick_ms: float = Field(default=50.0, ge=5.0, le=200.0)
    z_seed: int = 42


class MouseEventIn(BaseModel):
    t_ms: float
    x: float
    y: float
    is_click: int = Field(default=0, ge=0, le=1)


class MouseAnalyzeRequest(BaseModel):
    events: List[MouseEventIn]
    checkpoint: Optional[str] = None
    baseline_sigma_ms: float = Field(default=50.0, ge=5.0, le=200.0)
    tick_ms: float = Field(default=50.0, ge=5.0, le=200.0)
    z_seed: int = 42


def _seeded_generator(device: torch.device, seed: int) -> torch.Generator:
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    return gen


def _reconstruct_browser_keystrokes(events: List[KeyEventIn]) -> Dict[str, Any]:
    """Validate and convert browser keydown/keyup events into [1, 22] causal tensors."""
    if len(events) != 22:
        raise HTTPException(
            status_code=400,
            detail=f"Expected 22 keystroke events (11 presses + 11 releases), got {len(events)}.",
        )

    ordered = sorted(
        [(float(e.t_ms), int(e.is_up), int(e.key_id)) for e in events],
        key=lambda item: (item[0], item[1], item[2]),
    )
    t0 = ordered[0][0]
    raw_times = np.maximum(0.0, (np.array([x[0] for x in ordered], dtype=np.float64) - t0) / 1000.0)
    raw_times = np.maximum.accumulate(raw_times).astype(np.float32)
    is_up = np.array([x[1] for x in ordered], dtype=np.int64)
    key_ids = np.array([x[2] for x in ordered], dtype=np.int64)

    down_pos = np.full(11, -1, dtype=np.int64)
    up_pos = np.full(11, -1, dtype=np.int64)
    for idx, (_, up_flag, kid) in enumerate(ordered):
        if up_flag == 0 and down_pos[kid] == -1:
            down_pos[kid] = idx
        elif up_flag == 1 and up_pos[kid] == -1:
            up_pos[kid] = idx

    if np.any(down_pos < 0) or np.any(up_pos < 0):
        raise HTTPException(
            status_code=400,
            detail="Incomplete key press/release pairs for '.tie5Roanl' + Enter.",
        )

    return {
        "raw_times": torch.from_numpy(raw_times).unsqueeze(0),
        "key_ids": torch.from_numpy(key_ids).unsqueeze(0),
        "is_up": torch.from_numpy(is_up).unsqueeze(0),
        "down_pos": torch.from_numpy(down_pos).unsqueeze(0),
        "up_pos": torch.from_numpy(up_pos).unsqueeze(0),
    }


def _reconstruct_browser_mouse(events: List[MouseEventIn]) -> Dict[str, Any]:
    """Validate and convert browser pointer events into [1, T] causal mouse tensors."""
    if len(events) < 12:
        raise HTTPException(
            status_code=400,
            detail=f"Need at least 12 pointer events for kinematic analysis, got {len(events)}.",
        )
    if len(events) > 256:
        events = events[-256:]

    ordered = sorted(
        [(float(e.t_ms), float(e.x), float(e.y), int(e.is_click)) for e in events],
        key=lambda item: item[0],
    )
    t0, x0, y0 = ordered[0][0], ordered[0][1], ordered[0][2]
    ts = np.maximum(0.0, (np.array([p[0] for p in ordered], dtype=np.float64) - t0) / 1000.0)
    # Coalesce exact-duplicate browser ticks while preserving clicks
    dedup: List[List[float]] = []
    for t_s, x, y, clk in zip(ts, [p[1] - x0 for p in ordered], [p[2] - y0 for p in ordered], [p[3] for p in ordered]):
        if dedup and (t_s - dedup[-1][0]) < 1e-4:
            dedup[-1][1] = x
            dedup[-1][2] = y
            dedup[-1][3] = max(dedup[-1][3], float(clk))
        else:
            dedup.append([t_s, x, y, float(clk)])

    if len(dedup) < 10:
        raise HTTPException(status_code=400, detail="Trajectory too short after coalescing duplicate ticks.")

    arr = np.array(dedup, dtype=np.float64)
    rt = torch.from_numpy(arr[:, 0].astype(np.float32)).unsqueeze(0)
    xy = torch.from_numpy(arr[:, 1:3].astype(np.float32)).unsqueeze(0)
    ck = torch.from_numpy(arr[:, 3].astype(np.int64)).unsqueeze(0)
    return {"raw_times": rt, "raw_xy": xy, "is_click": ck}


def _compute_id_and_bot_metrics(
    id_logits: Tensor,
    bot_logit: Tensor,
    bot_thresh: float,
    labels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    probs = torch.softmax(id_logits, dim=-1).squeeze(0)
    num_users = probs.numel()
    entropy = -(probs * torch.log(probs.clamp(min=1e-12))).sum().item()
    entropy_norm = float(entropy / max(math.log(num_users), 1e-6))

    k_top = min(3, num_users)
    top_vals, top_idxs = torch.topk(probs, k=k_top)
    top3 = [
        {
            "user": labels[int(idx.item())] if labels else f"user_{int(idx.item()):03d}",
            "prob_pct": round(float(val.item()) * 100.0, 2),
        }
        for val, idx in zip(top_vals, top_idxs)
    ]

    bl = float(bot_logit.squeeze().item())
    margin = bl - float(bot_thresh)
    human_score = float(torch.sigmoid(torch.tensor(margin)).item() * 100.0)
    return {
        "reid_top1_user": top3[0]["user"],
        "reid_top1_prob_pct": top3[0]["prob_pct"],
        "reid_top3": top3,
        "reid_entropy_norm_pct": round(entropy_norm * 100.0, 1),
        "bot_logit": round(bl, 3),
        "bot_thresh": round(float(bot_thresh), 3),
        "human_score_pct": round(human_score, 1),
        "is_human_pass": bool(bl >= float(bot_thresh)),
    }


class DemoEngine:
    """Loads Track A & Track B checkpoints and provides single-stream inference for live_demo."""

    def __init__(
        self,
        data_dir: Path = DEFAULT_DATA_DIR,
        runs_dir: Path = DEFAULT_RUNS_DIR,
        device: Optional[torch.device] = None,
    ) -> None:
        self.data_dir = data_dir
        self.runs_dir = runs_dir
        self.device = device or torch.device("cpu")

        self.cmu_ready = False
        self.cmu_datasets: Dict[str, Any] = {}
        self.cmu_stats: Any = None
        self.cmu_subjects: List[str] = []
        self.cmu_f_id: Optional[UserIdentifierBiGRU] = None
        self.cmu_f_bot: Optional[HumanBotDiscriminatorCNN] = None
        self.cmu_bot_thresh: float = 0.0
        self.cmu_cloakers: Dict[str, CausalCloakerGRU] = {}
        self.cmu_cloaker_meta: Dict[str, Dict[str, Any]] = {}

        self.mouse_ready = False
        self.mouse_datasets: Dict[str, Any] = {}
        self.mouse_stats: Any = None
        self.mouse_f_id: Optional[MouseIdentifierBiGRU] = None
        self.mouse_f_bot: Optional[MouseBotDiscriminatorCNN] = None
        self.mouse_bot_thresh: float = 0.0
        self.mouse_cloakers: Dict[str, CausalMouseCloakerGRU] = {}
        self.mouse_cloaker_meta: Dict[str, Dict[str, Any]] = {}

        self._load_cmu()
        self._load_mouse()

    def _load_cmu(self) -> None:
        pre_dir = self.runs_dir / "cmu" / "pretrained"
        if not ((pre_dir / "f_id.pt").exists() and (pre_dir / "f_bot.pt").exists() and (pre_dir / "disc_meta.json").exists()):
            return
        datasets, stats, df_raw = load_cmu_splits(self.data_dir)
        cfg = TrackAConfig()
        self.cmu_datasets = datasets
        self.cmu_stats = stats.to(self.device)
        self.cmu_subjects = sorted(df_raw["subject"].unique().tolist())

        with open(pre_dir / "disc_meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.cmu_bot_thresh = float(meta["bot_threshold_95tpr"])

        f_id = UserIdentifierBiGRU(
            hidden_dim=cfg.id_hidden_dim,
            num_layers=cfg.id_num_layers,
            dropout=cfg.id_dropout,
            num_users=cfg.num_users,
        ).to(self.device)
        f_id.load_state_dict(torch.load(pre_dir / "f_id.pt", map_location=self.device, weights_only=True))
        f_id.eval()

        f_bot_sd = torch.load(pre_dir / "f_bot.pt", map_location=self.device, weights_only=True)
        bot_ch = int(f_bot_sd["key_stem.branches.0.0.bias"].shape[0])
        f_bot = HumanBotDiscriminatorCNN(branch_channels=bot_ch, dropout=cfg.id_dropout).to(self.device)
        f_bot.load_state_dict(f_bot_sd)
        f_bot.eval()

        self.cmu_f_id = f_id
        self.cmu_f_bot = f_bot
        self.cmu_ready = True
        self.refresh_checkpoints()

    def _load_mouse(self) -> None:
        pre_dir = self.runs_dir / "sapimouse" / "pretrained"
        if not ((pre_dir / "f_id.pt").exists() and (pre_dir / "f_bot.pt").exists() and (pre_dir / "disc_meta.json").exists()):
            return
        datasets, stats, n_users = load_sapimouse_splits(self.data_dir)
        cfg = TrackBConfig(track="sapimouse", num_users=n_users)
        self.mouse_datasets = datasets
        self.mouse_stats = stats.to(self.device)

        with open(pre_dir / "disc_meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.mouse_bot_thresh = float(meta["bot_threshold_95tpr"])

        f_id = MouseIdentifierBiGRU(
            hidden_dim=cfg.id_hidden_dim,
            num_layers=cfg.id_num_layers,
            dropout=cfg.id_dropout,
            num_users=n_users,
        ).to(self.device)
        f_id.load_state_dict(torch.load(pre_dir / "f_id.pt", map_location=self.device, weights_only=True))
        f_id.eval()

        f_bot_sd = torch.load(pre_dir / "f_bot.pt", map_location=self.device, weights_only=True)
        bot_ch = int(f_bot_sd["stem.branches.0.0.bias"].shape[0])
        f_bot = MouseBotDiscriminatorCNN(branch_channels=bot_ch, dropout=cfg.id_dropout).to(self.device)
        f_bot.load_state_dict(f_bot_sd)
        f_bot.eval()

        self.mouse_f_id = f_id
        self.mouse_f_bot = f_bot
        self.mouse_ready = True
        self.refresh_checkpoints()

    def refresh_checkpoints(self) -> None:
        """Scan runs directory for newly finished cloaker checkpoints."""
        if self.cmu_ready:
            cfg = TrackAConfig()
            cmu_dir = self.runs_dir / "cmu"
            for d in sorted(cmu_dir.iterdir()):
                sp, cp = d / "train_summary.json", d / "cloaker_best.pt"
                if not (d.is_dir() and sp.exists() and cp.exists()):
                    continue
                if d.name in self.cmu_cloakers:
                    continue
                with open(sp, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                m = CausalCloakerGRU(
                    num_keys=cfg.num_keys,
                    hidden_dim=cfg.cloaker_hidden_dim,
                    z_dim=int(meta["z_dim"]),
                    delta_max_sec=float(meta["delta_max_ms"]) / 1000.0,
                    eps_min=cfg.eps_min_sec,
                ).to(self.device)
                m.load_state_dict(torch.load(cp, map_location=self.device, weights_only=True))
                m.eval()
                self.cmu_cloakers[d.name] = m
                self.cmu_cloaker_meta[d.name] = meta

        if self.mouse_ready:
            cfg_b = TrackBConfig(track="sapimouse", num_users=120)
            m_dir = self.runs_dir / "sapimouse"
            for d in sorted(m_dir.iterdir()):
                sp, cp = d / "train_summary.json", d / "cloaker_best.pt"
                if not (d.is_dir() and sp.exists() and cp.exists()):
                    continue
                if d.name in self.mouse_cloakers:
                    continue
                with open(sp, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                m = CausalMouseCloakerGRU(
                    hidden_dim=cfg_b.cloaker_hidden_dim,
                    z_dim=int(meta["z_dim"]),
                    delta_max_sec=float(meta["delta_max_ms"]) / 1000.0,
                    r_max_px=cfg_b.r_max_px,
                    eps_min=cfg_b.eps_min_sec,
                    v_thresh=cfg_b.pin_v_thresh,
                    gamma=cfg_b.pin_gamma,
                ).to(self.device)
                m.load_state_dict(torch.load(cp, map_location=self.device, weights_only=True))
                m.eval()
                self.mouse_cloakers[d.name] = m
                self.mouse_cloaker_meta[d.name] = meta

    @staticmethod
    def _select_default(
        cloakers: Dict[str, Any],
        meta_map: Dict[str, Dict[str, Any]],
        preferred_prefixes: List[str],
    ) -> Optional[str]:
        if not cloakers:
            return None
        for pref in preferred_prefixes:
            for k in sorted(cloakers.keys()):
                if k.startswith(pref):
                    return k
        stoch = sorted(k for k, m in meta_map.items() if int(m.get("z_dim", 0)) > 0)
        return stoch[0] if stoch else sorted(cloakers.keys())[0]

    def _pick_cmu_checkpoint(self, requested: Optional[str]) -> str:
        self.refresh_checkpoints()
        if not self.cmu_cloakers:
            raise HTTPException(status_code=503, detail="No trained CMU cloaker checkpoint found under runs/cmu/.")
        if requested and requested in self.cmu_cloakers:
            return requested
        chosen = self._select_default(
            self.cmu_cloakers,
            self.cmu_cloaker_meta,
            ["cmu_dmax100_lid2_llat0.5_z8", "cmu_dmax150_lid2_llat0.5_z8"],
        )
        assert chosen is not None
        return chosen

    def _pick_mouse_checkpoint(self, requested: Optional[str]) -> str:
        self.refresh_checkpoints()
        if not self.mouse_cloakers:
            raise HTTPException(status_code=503, detail="No trained SapiMouse cloaker checkpoint found under runs/sapimouse/.")
        if requested and requested in self.mouse_cloakers:
            return requested
        chosen = self._select_default(
            self.mouse_cloakers,
            self.mouse_cloaker_meta,
            ["sapimouse_dmax60_lid2_llat0.5_z8", "sapimouse_dmax60_lid5_llat0.1_z8"],
        )
        assert chosen is not None
        return chosen

    def get_status(self) -> Dict[str, Any]:
        self.refresh_checkpoints()
        return {
            "cmu": {
                "ready": self.cmu_ready,
                "num_users": len(self.cmu_subjects),
                "test_samples": len(self.cmu_datasets["test"]) if self.cmu_ready else 0,
                "checkpoints": sorted(self.cmu_cloakers.keys()),
                "default_checkpoint": self._select_default(
                    self.cmu_cloakers,
                    self.cmu_cloaker_meta,
                    ["cmu_dmax100_lid2_llat0.5_z8", "cmu_dmax150_lid2_llat0.5_z8"],
                ),
            },
            "sapimouse": {
                "ready": self.mouse_ready,
                "num_users": 120 if self.mouse_ready else 0,
                "test_samples": len(self.mouse_datasets["test"]) if self.mouse_ready else 0,
                "checkpoints": sorted(self.mouse_cloakers.keys()),
                "default_checkpoint": self._select_default(
                    self.mouse_cloakers,
                    self.mouse_cloaker_meta,
                    ["sapimouse_dmax60_lid2_llat0.5_z8", "sapimouse_dmax60_lid5_llat0.1_z8"],
                ),
            },
        }

    def sample_cmu_test(self, idx: int) -> Dict[str, Any]:
        if not self.cmu_ready:
            raise HTTPException(status_code=503, detail="Track A (CMU) pretrained models are not loaded.")
        ds = self.cmu_datasets["test"]
        safe_idx = int(idx) % len(ds)
        item = ds[safe_idx]
        uid = int(item["user_id"].item())
        rt = item["raw_times"].numpy()
        ki = item["key_ids"].numpy()
        iu = item["is_up"].numpy()
        events = [
            {
                "t_ms": round(float(rt[i]) * 1000.0, 3),
                "key_id": int(ki[i]),
                "char": CMU_KEY_LABELS[int(ki[i])],
                "is_up": int(iu[i]),
            }
            for i in range(22)
        ]
        return {
            "idx": safe_idx,
            "subject": self.cmu_subjects[uid],
            "session_id": int(item["session_id"].item()),
            "rep_id": int(item["rep_id"].item()),
            "events": events,
        }

    def sample_mouse_test(self, idx: int) -> Dict[str, Any]:
        if not self.mouse_ready:
            raise HTTPException(status_code=503, detail="Track B (SapiMouse) pretrained models are not loaded.")
        ds = self.mouse_datasets["test"]
        safe_idx = int(idx) % len(ds)
        item = ds[safe_idx]
        rt = item["raw_times"].numpy()
        xy = item["raw_xy"].numpy()
        ck = item["is_click"].numpy()
        return {
            "idx": safe_idx,
            "user_id": f"mouse_{int(item['user_id'].item()):03d}",
            "events": [
                {
                    "t_ms": round(float(rt[i]) * 1000.0, 2),
                    "x": round(float(xy[i, 0]), 2),
                    "y": round(float(xy[i, 1]), 2),
                    "is_click": int(ck[i]),
                }
                for i in range(len(rt))
            ],
        }

    @torch.no_grad()
    def analyze_keystrokes(self, req: KeystrokeAnalyzeRequest) -> Dict[str, Any]:
        if not self.cmu_ready or self.cmu_f_id is None or self.cmu_f_bot is None:
            raise HTTPException(status_code=503, detail="Track A pretrained models not available under runs/cmu/.")

        ckpt_name = self._pick_cmu_checkpoint(req.checkpoint)
        cloaker = self.cmu_cloakers[ckpt_name]
        meta = self.cmu_cloaker_meta[ckpt_name]

        sample = _reconstruct_browser_keystrokes(req.events)
        rt = sample["raw_times"].to(self.device)
        ki = sample["key_ids"].to(self.device)
        iu = sample["is_up"].to(self.device)
        dp = sample["down_pos"].to(self.device)
        up = sample["up_pos"].to(self.device)

        gen_z = _seeded_generator(self.device, req.z_seed)
        z = (
            torch.randn((1, cloaker.z_dim), device=self.device, generator=gen_z)
            if cloaker.z_dim > 0
            else torch.empty((1, 0), device=self.device)
        )
        gen_hn = _seeded_generator(self.device, req.z_seed + 101)

        defenses = {
            "uncloaked": apply_uncloaked(rt, dp, up, eps_min=0.001, key_ids=ki, is_up=iu),
            "cloaker": cloaker(rt, ki, iu, dp, up, z=z),
            "halfnorm": apply_halfnormal_causal_jitter(
                rt,
                dp,
                up,
                sigma_sec=req.baseline_sigma_ms / 1000.0,
                delta_max_sec=0.300,
                eps_min=0.001,
                generator=gen_hn,
                key_ids=ki,
                is_up=iu,
            ),
            "quantized": apply_fixed_tick_quantization(
                rt, dp, up, tick_sec=req.tick_ms / 1000.0, eps_min=0.001, key_ids=ki, is_up=iu
            ),
        }

        summary: Dict[str, Any] = {}
        for dname, fdict in defenses.items():
            id_logits = self.cmu_f_id(fdict["seq_key"], self.cmu_stats)
            bot_logit = self.cmu_f_bot(fdict["key_kin"], fdict["dt_kin"], self.cmu_stats)
            clf_metrics = _compute_id_and_bot_metrics(
                id_logits, bot_logit, self.cmu_bot_thresh, labels=self.cmu_subjects
            )
            lags_ms = fdict["realized_lag"].squeeze(0).cpu().numpy() * 1000.0
            dd_err = (fdict["DD"] - (fdict["H"][:, :-1] + fdict["UD"])).abs().max().item()
            ud_np = fdict["UD"].squeeze(0).cpu().numpy()
            summary[dname] = {
                **clf_metrics,
                "median_lag_ms": round(float(np.median(lags_ms)), 2),
                "p95_lag_ms": round(float(np.quantile(lags_ms, 0.95)), 2),
                "rollover_count": int((ud_np < 0).sum()),
                "rollover_rate_pct": round(float((ud_np < 0).mean()) * 100.0, 1),
                "max_dd_identity_err": float(dd_err),
            }

        def _arr_ms(feats: Dict[str, torch.Tensor], key: str) -> List[float]:
            return [round(float(x) * 1000.0, 2) for x in feats[key].squeeze(0).cpu().tolist()]

        events_timeline = []
        raw_ms = rt.squeeze(0).cpu().numpy() * 1000.0
        clk_ms = defenses["cloaker"]["emitted_times"].squeeze(0).cpu().numpy() * 1000.0
        lag_ms = defenses["cloaker"]["realized_lag"].squeeze(0).cpu().numpy() * 1000.0
        ki_np = ki.squeeze(0).cpu().numpy()
        iu_np = iu.squeeze(0).cpu().numpy()
        for i in range(22):
            events_timeline.append(
                {
                    "idx": i,
                    "char": CMU_KEY_LABELS[int(ki_np[i])],
                    "is_up": int(iu_np[i]),
                    "raw_t_ms": round(float(raw_ms[i]), 2),
                    "cloaked_t_ms": round(float(clk_ms[i]), 2),
                    "lag_ms": round(float(lag_ms[i]), 2),
                }
            )

        return {
            "checkpoint": ckpt_name,
            "checkpoint_meta": {
                "delta_max_ms": meta.get("delta_max_ms"),
                "z_dim": meta.get("z_dim"),
                "lambda_id": meta.get("lambda_id"),
                "lambda_lat": meta.get("lambda_lat"),
            },
            "key_labels": CMU_KEY_LABELS,
            "summary": summary,
            "profiles": {
                "H_ms": {k: _arr_ms(v, "H") for k, v in defenses.items()},
                "UD_ms": {k: _arr_ms(v, "UD") for k, v in defenses.items()},
                "DD_ms": {k: _arr_ms(v, "DD") for k, v in defenses.items()},
            },
            "events_timeline": events_timeline,
        }

    @torch.no_grad()
    def analyze_mouse(self, req: MouseAnalyzeRequest) -> Dict[str, Any]:
        if not self.mouse_ready or self.mouse_f_id is None or self.mouse_f_bot is None:
            raise HTTPException(
                status_code=503,
                detail="Track B (SapiMouse) pretrained models not found under runs/sapimouse/.",
            )

        ckpt_name = self._pick_mouse_checkpoint(req.checkpoint)
        cloaker = self.mouse_cloakers[ckpt_name]
        meta = self.mouse_cloaker_meta[ckpt_name]

        sample = _reconstruct_browser_mouse(req.events)
        rt = sample["raw_times"].to(self.device)
        xy = sample["raw_xy"].to(self.device)
        ck = sample["is_click"].to(self.device)

        gen_z = _seeded_generator(self.device, req.z_seed)
        z = (
            torch.randn((1, cloaker.z_dim), device=self.device, generator=gen_z)
            if cloaker.z_dim > 0
            else torch.empty((1, 0), device=self.device)
        )
        gen_hn = _seeded_generator(self.device, req.z_seed + 202)

        defenses = {
            "uncloaked": apply_mouse_uncloaked(rt, xy, ck, eps_min=0.001),
            "cloaker": cloaker(rt, xy, ck, z=z),
            "halfnorm": apply_mouse_halfnormal_jitter(
                rt,
                xy,
                ck,
                sigma_sec=req.baseline_sigma_ms / 1000.0,
                spatial_sigma_px=3.0,
                delta_max_sec=0.300,
                r_max_px=12.0,
                eps_min=0.001,
                generator=gen_hn,
            ),
            "quantized": apply_mouse_quantization(rt, xy, ck, tick_sec=req.tick_ms / 1000.0, eps_min=0.001),
        }

        summary: Dict[str, Any] = {}
        for dname, fdict in defenses.items():
            id_logits = self.mouse_f_id(fdict["id_seq"], self.mouse_stats)
            bot_logit = self.mouse_f_bot(fdict["bot_kin"], self.mouse_stats)
            clf_metrics = _compute_id_and_bot_metrics(id_logits, bot_logit, self.mouse_bot_thresh)
            lags_ms = fdict["realized_lag"].squeeze(0).cpu().numpy() * 1000.0
            sp_norms = fdict["spatial_offsets"].norm(dim=-1).squeeze(0).cpu().numpy()
            clk_mask = ck.squeeze(0).cpu().numpy() == 1
            max_clk_err = float(sp_norms[clk_mask].max()) if clk_mask.any() else 0.0
            summary[dname] = {
                **clf_metrics,
                "median_lag_ms": round(float(np.median(lags_ms)), 2),
                "p95_lag_ms": round(float(np.quantile(lags_ms, 0.95)), 2),
                "max_spatial_offset_px": round(float(sp_norms.max()), 3),
                "max_click_offset_px": round(max_clk_err, 5),
            }

        raw_xy_np = xy.squeeze(0).cpu().numpy()
        clk_xy_np = defenses["cloaker"]["emitted_xy"].squeeze(0).cpu().numpy()
        pin_w_np = defenses["cloaker"]["pin_weights"].squeeze(0).cpu().numpy()
        lag_np = defenses["cloaker"]["realized_lag"].squeeze(0).cpu().numpy() * 1000.0
        ck_np = ck.squeeze(0).cpu().numpy()
        raw_v = [0.0] + [round(float(x), 1) for x in defenses["uncloaked"]["v"].squeeze(0).cpu().tolist()]
        clk_v = [0.0] + [round(float(x), 1) for x in defenses["cloaker"]["v"].squeeze(0).cpu().tolist()]

        return {
            "checkpoint": ckpt_name,
            "checkpoint_meta": {
                "delta_max_ms": meta.get("delta_max_ms"),
                "z_dim": meta.get("z_dim"),
                "lambda_id": meta.get("lambda_id"),
                "lambda_lat": meta.get("lambda_lat"),
            },
            "summary": summary,
            "trajectory": {
                "raw_xy": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in raw_xy_np],
                "cloaked_xy": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in clk_xy_np],
                "is_click": [int(x) for x in ck_np],
                "pin_weights": [round(float(x), 3) for x in pin_w_np],
                "lag_ms": [round(float(x), 2) for x in lag_np],
                "raw_speed": raw_v,
                "cloaked_speed": clk_v,
            },
        }


DEMO_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <meta name="color-scheme" content="light dark">
  <title>Chaumeleon: Live Causal Behavioral Cloaking Lab</title>
  <style>
    :root {
      --bg-light: #f4f6f9;
      --surface-light: #ffffff;
      --surface-alt-light: #eef2f7;
      --border-light: #d4dce6;
      --text-light: #132030;
      --muted-light: #516075;

      --bg-dark: #0c121b;
      --surface-dark: #131c29;
      --surface-alt-dark: #1a2638;
      --border-dark: #28384f;
      --text-dark: #edf3fb;
      --muted-dark: #93a6c0;

      --accent-light: #0a66c2;
      --accent-dark: #38bdf8;
      --pass-light: #0f7b4b;
      --pass-dark: #34d399;
      --warn-light: #b45309;
      --warn-dark: #fbbf24;
      --fail-light: #b91c1c;
      --fail-dark: #f87171;

      --bg: var(--bg-dark);
      --surface: var(--surface-dark);
      --surface-alt: var(--surface-alt-dark);
      --border: var(--border-dark);
      --text: var(--text-dark);
      --muted: var(--muted-dark);
      --accent: var(--accent-dark);
      --pass: var(--pass-dark);
      --warn: var(--warn-dark);
      --fail: var(--fail-dark);

      color-scheme: light dark;
      accent-color: var(--accent);
    }

    @media (prefers-color-scheme: light) {
      :root {
        --bg: var(--bg-light);
        --surface: var(--surface-light);
        --surface-alt: var(--surface-alt-light);
        --border: var(--border-light);
        --text: var(--text-light);
        --muted: var(--muted-light);
        --accent: var(--accent-light);
        --pass: var(--pass-light);
        --warn: var(--warn-light);
        --fail: var(--fail-light);
      }
    }

    @supports (color: light-dark(white, black)) {
      :root {
        --bg: light-dark(var(--bg-light), var(--bg-dark));
        --surface: light-dark(var(--surface-light), var(--surface-dark));
        --surface-alt: light-dark(var(--surface-alt-light), var(--surface-alt-dark));
        --border: light-dark(var(--border-light), var(--border-dark));
        --text: light-dark(var(--text-light), var(--text-dark));
        --muted: light-dark(var(--muted-light), var(--muted-dark));
        --accent: light-dark(var(--accent-light), var(--accent-dark));
        --pass: light-dark(var(--pass-light), var(--pass-dark));
        --warn: light-dark(var(--warn-light), var(--warn-dark));
        --fail: light-dark(var(--fail-light), var(--fail-dark));
      }
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }

    .shell {
      max-width: 1240px;
      margin: 0 auto;
      padding: 1.25rem;
      display: grid;
      gap: 1rem;
    }

    header.topbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 1rem;
      padding: 1rem 1.25rem;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
    }

    .brand h1 {
      margin: 0;
      font-size: 1.35rem;
      letter-spacing: -0.01em;
    }

    .brand p {
      margin: 0.2rem 0 0;
      color: var(--muted);
      font-size: 0.9rem;
    }

    .toolbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.6rem;
    }

    .tabs {
      display: flex;
      gap: 0.5rem;
    }

    button, select, input {
      font: inherit;
      color: inherit;
    }

    button {
      cursor: pointer;
      border: 1px solid var(--border);
      background: var(--surface-alt);
      color: var(--text);
      padding: 0.48rem 0.85rem;
      border-radius: 9px;
      font-weight: 600;
      font-size: 0.88rem;
    }

    button:hover:not(:disabled) {
      border-color: var(--accent);
    }

    button[aria-pressed="true"], button.primary {
      background: var(--accent);
      color: #08111c;
      border-color: var(--accent);
    }

    button:disabled {
      opacity: 0.45;
      cursor: not-allowed;
    }

    select, input[type="text"], input[type="number"] {
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.42rem 0.65rem;
      font-size: 0.88rem;
    }

    .panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1.15rem 1.25rem;
      content-visibility: auto;
      contain-intrinsic-size: auto 900px auto 520px;
    }

    @supports not (content-visibility: auto) {
      .panel { contain: layout style paint; }
    }

    .controls-row {
      display: flex;
      flex-wrap: wrap;
      align-items: end;
      gap: 0.85rem;
      margin-bottom: 1rem;
    }

    .field {
      display: grid;
      gap: 0.3rem;
      font-size: 0.84rem;
      color: var(--muted);
    }

    .prompt-strip {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.45rem;
      margin-bottom: 0.75rem;
    }

    .key-chip {
      min-width: 2.3rem;
      height: 2.35rem;
      padding: 0 0.55rem;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--surface-alt);
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-weight: 700;
      font-size: 0.98rem;
    }

    .key-chip[data-state="active"] {
      border-color: var(--accent);
      outline: 2px solid color-mix(in srgb, var(--accent) 40%, transparent);
    }

    .key-chip[data-state="down"] {
      border-color: var(--warn);
      background: color-mix(in srgb, var(--warn) 18%, var(--surface-alt));
    }

    .key-chip[data-state="done"] {
      border-color: var(--pass);
      color: var(--pass);
    }

    .typing-row {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 0.75rem;
      align-items: center;
    }

    .typing-box {
      width: 100%;
      padding: 0.8rem 1rem;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 1.15rem;
      border-radius: 10px;
      border: 2px solid var(--border);
      background: var(--surface-alt);
    }

    .typing-box:focus {
      outline: none;
      border-color: var(--accent);
    }

    .status-line {
      margin: 0.6rem 0 0;
      font-size: 0.86rem;
      color: var(--muted);
    }

    .status-line.error { color: var(--fail); font-weight: 600; }

    .cards-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(245px, 1fr));
      gap: 0.85rem;
      margin-top: 1rem;
    }

    .metric-card {
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 0.9rem 1rem;
      display: grid;
      gap: 0.55rem;
    }

    .metric-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 0.5rem;
    }

    .metric-head h3 {
      margin: 0;
      font-size: 0.96rem;
    }

    .badge {
      font-size: 0.72rem;
      font-weight: 700;
      padding: 0.18rem 0.5rem;
      border-radius: 999px;
      border: 1px solid currentColor;
      text-transform: uppercase;
      letter-spacing: 0.03em;
      white-space: nowrap;
      flex-shrink: 0;
    }

    .badge.pass { color: var(--pass); }
    .badge.fail { color: var(--fail); }
    .badge.neutral { color: var(--muted); }

    .gauge-row {
      display: grid;
      gap: 0.25rem;
      font-size: 0.84rem;
    }

    .gauge-labels {
      display: flex;
      justify-content: space-between;
      gap: 0.5rem;
    }

    .bar-track {
      height: 8px;
      background: color-mix(in srgb, var(--border) 65%, transparent);
      border-radius: 999px;
      overflow: hidden;
    }

    .bar-fill {
      height: 100%;
      width: var(--pct, 0%);
      background: var(--bar-color, var(--accent));
      transition: width 180ms ease-out;
    }

    .mini-stats {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 0.35rem 0.6rem;
      font-size: 0.8rem;
      color: var(--muted);
      padding-top: 0.25rem;
      border-top: 1px solid var(--border);
    }

    .mini-stats strong {
      color: var(--text);
      font-variant-numeric: tabular-nums;
    }

    .charts-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
      gap: 1rem;
      margin-top: 1rem;
    }

    .chart-box {
      background: var(--surface-alt);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 0.85rem 1rem;
    }

    .chart-box h3 {
      margin: 0 0 0.55rem;
      font-size: 0.92rem;
      color: var(--muted);
    }

    canvas {
      display: block;
      width: 100%;
      height: auto;
      border-radius: 8px;
      background: color-mix(in srgb, var(--bg) 75%, var(--surface));
    }

    .hidden { display: none !important; }

    footer {
      text-align: center;
      color: var(--muted);
      font-size: 0.82rem;
      padding: 0.4rem 0 0.8rem;
    }
  </style>
</head>
<body>
  <div class="shell">
    <header class="topbar">
      <div class="brand">
        <h1>Chaumeleon: Live Causal Behavioral Cloaking</h1>
        <p>Strictly raw-event causal defense: preserves motor-cognitive manifold while defeating re-identification.</p>
      </div>
      <div class="toolbar">
        <div class="tabs" role="group" aria-label="Modality tracks">
          <button id="tab-keystrokes" type="button" aria-pressed="true">Track A: Keystrokes</button>
          <button id="tab-mouse" type="button" aria-pressed="false">Track B: 2D Mouse</button>
        </div>
        <label class="field" aria-label="Color theme">
          <select id="theme-select" aria-label="Color theme">
            <option value="light dark">Theme: Auto</option>
            <option value="dark">Theme: Dark</option>
            <option value="light">Theme: Light</option>
          </select>
        </label>
      </div>
    </header>

    <main>
      <section id="view-keystrokes" class="panel" aria-labelledby="ks-heading">
        <div class="controls-row">
          <div>
            <h2 id="ks-heading" style="margin:0 0 0.25rem; font-size:1.1rem;">Track A: CMU Keystroke Dynamics (<code>.tie5Roanl</code> + Enter)</h2>
            <p style="margin:0; font-size:0.86rem; color:var(--muted);">Type the 11-character passphrase at your natural rhythm or load a held-out Session 8 human rep.</p>
          </div>
          <label class="field">
            Cloaker Checkpoint
            <select id="ks-ckpt"></select>
          </label>
          <label class="field">
            Half-Normal Jitter (ms)
            <input id="ks-sigma" type="number" min="10" max="150" step="5" value="50" style="width:92px;">
          </label>
          <button id="ks-sample-btn" type="button">Load Session 8 Human</button>
          <button id="ks-resample-btn" type="button">Resample Latent z</button>
          <button id="ks-reset-btn" type="button">Reset Capture</button>
        </div>

        <div id="ks-chips" class="prompt-strip" aria-label="Expected passphrase characters"></div>

        <div class="typing-row">
          <input id="ks-input" class="typing-box" type="text" placeholder="Focus here and type: .tie5Roanl then press Enter" aria-label="Type passphrase .tie5Roanl and press Enter" spellcheck="false" autocomplete="off">
          <button id="ks-run-btn" class="primary" type="button" disabled>Analyze Trace</button>
        </div>
        <p id="ks-status" class="status-line" aria-live="polite">Ready: click the box above and type <code>.tie5Roanl</code> + <code>Enter</code>.</p>

        <div id="ks-cards" class="cards-grid"></div>

        <div class="charts-grid">
          <div class="chart-box">
            <h3>Digraph Up-Down Latency (UD, ms: Rollover &lt; 0 Regime)</h3>
            <canvas id="ks-ud-canvas" width="560" height="260" aria-label="Digraph up-down latency chart"></canvas>
          </div>
          <div class="chart-box">
            <h3>Causal Buffer Emission Lag (Raw vs. G_theta t_tilde_i, ms)</h3>
            <canvas id="ks-lag-canvas" width="560" height="260" aria-label="Causal buffer emission timeline"></canvas>
          </div>
        </div>
      </section>

      <section id="view-mouse" class="panel hidden" aria-labelledby="ms-heading">
        <div class="controls-row">
          <div>
            <h2 id="ms-heading" style="margin:0 0 0.25rem; font-size:1.1rem;">Track B: SapiMouse 2D Cursor Kinematics &amp; Click Pinning</h2>
            <p style="margin:0; font-size:0.86rem; color:var(--muted);">Click the numbered targets inside the arena below (or load a held-out SapiMouse Test window).</p>
          </div>
          <label class="field">
            Mouse Cloaker Checkpoint
            <select id="ms-ckpt"></select>
          </label>
          <label class="field">
            Half-Normal Jitter (ms)
            <input id="ms-sigma" type="number" min="10" max="150" step="5" value="50" style="width:92px;">
          </label>
          <button id="ms-sample-btn" type="button">Load SapiMouse Test Stroke</button>
          <button id="ms-resample-btn" type="button">Resample Latent z</button>
          <button id="ms-reset-btn" type="button">New Target Course</button>
        </div>

        <p id="ms-status" class="status-line" aria-live="polite">Click Target 1 inside the canvas to begin capturing your cursor trajectory.</p>

        <div class="charts-grid">
          <div class="chart-box">
            <h3>2D Target Arena &amp; Cloaked Path (Click Endpoints Pinned = 0.00 px)</h3>
            <canvas id="ms-arena-canvas" width="560" height="320" aria-label="Interactive mouse trajectory canvas"></canvas>
          </div>
          <div class="chart-box">
            <h3>Fitts's-Law Pin Weight w_i &amp; Cursor Speed (px/s)</h3>
            <canvas id="ms-vel-canvas" width="560" height="320" aria-label="Velocity and click pinning weight chart"></canvas>
          </div>
        </div>

        <div id="ms-cards" class="cards-grid"></div>
      </section>
    </main>

    <footer>
      Chaumeleon local telemetry lab &bull; all inference runs locally on your saved checkpoints
    </footer>
  </div>

  <script>
    (() => {
      const TARGET_SEQ = [".", "t", "i", "e", "5", "R", "o", "a", "n", "l", "Enter"];
      const KEY_LABELS = [".", "t", "i", "e", "5", "R", "o", "a", "n", "l", "↵"];
      const DEFENSE_META = [
        { key: "uncloaked", title: "Uncloaked (Raw)", color: "#94a3b8" },
        { key: "cloaker", title: "Causal Cloaker (G_theta)", color: "#38bdf8" },
        { key: "halfnorm", title: "Naive Half-Normal Jitter", color: "#fbbf24" },
        { key: "quantized", title: "Fixed-Tick Quant (50ms)", color: "#c084fc" },
      ];

      let statusData = null;
      let ksSampleIdx = 0;
      let msSampleIdx = 0;
      let ksSeed = 42;
      let msSeed = 42;
      let lastKsEvents = null;
      let lastMsEvents = null;

      // Keystroke capture state
      let ksEvents = [];
      let ksActiveDown = new Map(); // slotIdx -> raw key string
      let ksNextSlot = 0;

      // Mouse arena state
      let msTargets = [];
      let msTargetIdx = 0;
      let msRecording = false;
      let msCaptured = [];

      const el = (id) => document.getElementById(id);

      function canvasInk() {
        const bodyColor = getComputedStyle(document.body).color;
        return {
          text: bodyColor || "#cbd5e1",
          muted: getComputedStyle(document.body).opacity ? bodyColor : "#94a3b8",
        };
      }

      el("theme-select").addEventListener("change", (ev) => {
        document.documentElement.style.colorScheme = ev.target.value;
      });

      function switchTab(track) {
        const isKs = track === "cmu";
        el("tab-keystrokes").setAttribute("aria-pressed", String(isKs));
        el("tab-mouse").setAttribute("aria-pressed", String(!isKs));
        el("view-keystrokes").classList.toggle("hidden", !isKs);
        el("view-mouse").classList.toggle("hidden", isKs);
      }

      el("tab-keystrokes").addEventListener("click", () => switchTab("cmu"));
      el("tab-mouse").addEventListener("click", () => switchTab("sapimouse"));

      function buildChips() {
        const wrap = el("ks-chips");
        wrap.innerHTML = "";
        KEY_LABELS.forEach((lbl, idx) => {
          const span = document.createElement("span");
          span.className = "key-chip";
          span.dataset.idx = String(idx);
          span.textContent = lbl;
          wrap.appendChild(span);
        });
        updateChips();
      }

      function updateChips() {
        const chips = el("ks-chips").children;
        for (let i = 0; i < chips.length; i++) {
          let state = "pending";
          if (i < ksNextSlot) {
            state = ksActiveDown.has(i) ? "down" : "done";
          } else if (i === ksNextSlot) {
            state = "active";
          }
          chips[i].dataset.state = state;
        }
      }

      function resetKeystrokeCapture(msg) {
        ksEvents = [];
        ksActiveDown.clear();
        ksNextSlot = 0;
        el("ks-input").value = "";
        el("ks-run-btn").disabled = true;
        const st = el("ks-status");
        st.classList.remove("error");
        st.textContent = msg || "Ready: focus the input box and type .tie5Roanl then press Enter.";
        updateChips();
      }

      function setKeystrokeError(msg) {
        const st = el("ks-status");
        st.classList.add("error");
        st.textContent = msg;
      }

      function matchExpectedKey(evKey, slotIdx) {
        if (slotIdx >= TARGET_SEQ.length) return false;
        const expected = TARGET_SEQ[slotIdx];
        if (expected === "R") return evKey === "R" || evKey === "r";
        return evKey === expected;
      }

      el("ks-input").addEventListener("keydown", (ev) => {
        if (["Shift", "CapsLock", "Control", "Alt", "Meta"].includes(ev.key)) return;
        if (ev.repeat) { ev.preventDefault(); return; }
        if (ev.key === "Backspace" || ev.key === "Escape") {
          ev.preventDefault();
          resetKeystrokeCapture("Capture cleared — type .tie5Roanl + Enter again.");
          return;
        }
        if (ksNextSlot >= TARGET_SEQ.length) return;
        const t = performance.now();
        if (!matchExpectedKey(ev.key, ksNextSlot)) {
          ev.preventDefault();
          resetKeystrokeCapture(`Expected '${KEY_LABELS[ksNextSlot]}' instead of '${ev.key}'. Resetting capture.`);
          setKeystrokeError(`Mismatch on character ${ksNextSlot + 1}: expected '${KEY_LABELS[ksNextSlot]}', got '${ev.key}'. Sequence reset.`);
          return;
        }
        const slot = ksNextSlot;
        ksActiveDown.set(slot, ev.code || ev.key.toLowerCase());
        ksEvents.push({ t_ms: t, key_id: slot, is_up: 0 });
        ksNextSlot += 1;
        updateChips();

        // Fallback if OS suppresses Enter keyup slightly after submit
        if (slot === 10) {
          ev.preventDefault();
          el("ks-input").value = ".tie5Roanl↵";
          setTimeout(() => {
            if (ksEvents.length === 21 && ksActiveDown.has(10)) {
              ksEvents.push({ t_ms: performance.now(), key_id: 10, is_up: 1 });
              ksActiveDown.delete(10);
              updateChips();
              finalizeKeystrokeCapture();
            }
          }, 120);
        }
      });

      el("ks-input").addEventListener("keyup", (ev) => {
        if (["Shift", "CapsLock", "Control", "Alt", "Meta"].includes(ev.key)) return;
        const t = performance.now();
        const evCode = ev.code || ev.key.toLowerCase();
        let matchedSlot = null;
        for (const [slot, code] of ksActiveDown.entries()) {
          if (code === evCode || (slot === 10 && ev.key === "Enter") || (TARGET_SEQ[slot].toLowerCase() === ev.key.toLowerCase())) {
            matchedSlot = slot;
            break;
          }
        }
        if (matchedSlot === null) return;
        ksActiveDown.delete(matchedSlot);
        ksEvents.push({ t_ms: t, key_id: matchedSlot, is_up: 1 });
        updateChips();
        if (ksEvents.length === 22 && ksNextSlot === 11) {
          finalizeKeystrokeCapture();
        }
      });

      function finalizeKeystrokeCapture() {
        lastKsEvents = ksEvents.slice();
        el("ks-run-btn").disabled = false;
        el("ks-status").classList.remove("error");
        el("ks-status").textContent = "Captured all 22 key events cleanly. Running behavioral audit...";
        analyzeKeystrokes(lastKsEvents);
      }

      function renderCards(containerId, summary, isMouse) {
        const container = el(containerId);
        container.innerHTML = "";
        for (const def of DEFENSE_META) {
          const m = summary[def.key];
          if (!m) continue;
          const card = document.createElement("article");
          card.className = "metric-card";
          const passClass = m.is_human_pass ? "pass" : "fail";
          const badgeText = m.is_human_pass ? "HUMAN PASS" : "BOT FLAGGED";
          const extraStat = isMouse
            ? `<span>Max Offset: <strong>${m.max_spatial_offset_px} px</strong></span><span>Click Err: <strong>${m.max_click_offset_px.toFixed(4)} px</strong></span>`
            : `<span>Rollover: <strong>${m.rollover_rate_pct}%</strong></span><span>p95 Lag: <strong>${m.p95_lag_ms} ms</strong></span>`;

          card.innerHTML = `
            <div class="metric-head">
              <h3>${def.title}</h3>
              <span class="badge ${passClass}">${badgeText}</span>
            </div>
            <div class="gauge-row">
              <div class="gauge-labels"><span>Re-ID Confidence (${m.reid_top1_user})</span><strong>${m.reid_top1_prob_pct}%</strong></div>
              <div class="bar-track"><div class="bar-fill" style="--pct:${Math.min(100, m.reid_top1_prob_pct)}%; --bar-color:${def.color};"></div></div>
            </div>
            <div class="gauge-row">
              <div class="gauge-labels"><span>Humanity Score (logit ${m.bot_logit} / thr ${m.bot_thresh})</span><strong>${m.human_score_pct}%</strong></div>
              <div class="bar-track"><div class="bar-fill" style="--pct:${m.human_score_pct}%; --bar-color:${m.is_human_pass ? "var(--pass)" : "var(--fail)"};"></div></div>
            </div>
            <div class="mini-stats">
              <span>Median Lag: <strong>${m.median_lag_ms} ms</strong></span>
              <span>ID Entropy: <strong>${m.reid_entropy_norm_pct}%</strong></span>
              ${extraStat}
            </div>
          `;
          container.appendChild(card);
        }
      }

      function drawUdChart(data) {
        const canvas = el("ks-ud-canvas");
        const ctx = canvas.getContext("2d");
        const W = canvas.width, H = canvas.height;
        ctx.clearRect(0, 0, W, H);

        const padL = 48, padR = 16, padT = 20, padB = 34;
        const plotW = W - padL - padR, plotH = H - padT - padB;
        const raw = data.profiles.UD_ms.uncloaked;
        const clk = data.profiles.UD_ms.cloaker;
        const jit = data.profiles.UD_ms.halfnorm;
        const allVals = [...raw, ...clk, ...jit, 0];
        const minV = Math.min(-60, ...allVals) - 15;
        const maxV = Math.max(220, ...allVals) + 20;
        const yFor = (v) => padT + ((maxV - v) / (maxV - minV)) * plotH;

        const yZero = yFor(0);
        // Shade rollover UD < 0 region
        ctx.fillStyle = "rgba(56, 189, 248, 0.08)";
        ctx.fillRect(padL, yZero, plotW, padT + plotH - yZero);
        ctx.strokeStyle = "rgba(148, 163, 184, 0.5)";
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(padL, yZero);
        ctx.lineTo(W - padR, yZero);
        ctx.stroke();
        ctx.setLineDash([]);

        const ink = canvasInk();
        ctx.fillStyle = ink.text;
        ctx.font = "11px monospace";
        ctx.fillText("0ms", 8, yZero + 4);
        ctx.fillText("Rollover (UD < 0)", padL + 6, yZero + 14);

        const groupW = plotW / raw.length;
        const bw = Math.max(4, groupW * 0.23);
        const series = [
          { arr: raw, color: "#94a3b8", off: -bw * 1.1 },
          { arr: clk, color: "#38bdf8", off: 0 },
          { arr: jit, color: "#fbbf24", off: bw * 1.1 },
        ];
        for (let k = 0; k < raw.length; k++) {
          const cx = padL + (k + 0.5) * groupW;
          for (const s of series) {
            const yVal = yFor(s.arr[k]);
            ctx.fillStyle = s.color;
            const topY = Math.min(yVal, yZero);
            const h = Math.max(1.5, Math.abs(yVal - yZero));
            ctx.fillRect(cx + s.off - bw / 2, topY, bw, h);
          }
          ctx.fillStyle = ink.text;
          ctx.textAlign = "center";
          ctx.fillText(`${KEY_LABELS[k]}${KEY_LABELS[k + 1]}`, cx, H - 10);
        }
        ctx.textAlign = "left";
      }

      function drawLagChart(data) {
        const canvas = el("ks-lag-canvas");
        const ctx = canvas.getContext("2d");
        const W = canvas.width, H = canvas.height;
        ctx.clearRect(0, 0, W, H);
        const tl = data.events_timeline;
        const padL = 48, padR = 16, padT = 24, padB = 34;
        const plotW = W - padL - padR, plotH = H - padT - padB;
        const maxLag = Math.max(40, ...tl.map((e) => e.lag_ms)) * 1.15;

        ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
        ctx.beginPath();
        ctx.moveTo(padL, padT + plotH);
        ctx.lineTo(W - padR, padT + plotH);
        ctx.stroke();

        const ink = canvasInk();
        const step = plotW / tl.length;
        tl.forEach((ev, idx) => {
          const x = padL + idx * step + step * 0.18;
          const bw = Math.max(6, step * 0.64);
          const barH = (ev.lag_ms / maxLag) * plotH;
          ctx.fillStyle = ev.is_up ? "#38bdf8" : "#34d399";
          ctx.fillRect(x, padT + plotH - barH, bw, Math.max(1.5, barH));
          ctx.fillStyle = ink.text;
          ctx.font = "10px monospace";
          ctx.textAlign = "center";
          ctx.fillText(ev.is_up ? "↑" : "↓", x + bw / 2, H - 18);
          ctx.fillText(ev.char === "Enter" ? "↵" : ev.char, x + bw / 2, H - 6);
        });
        ctx.textAlign = "left";
        ctx.fillStyle = ink.text;
        ctx.font = "11px monospace";
        ctx.fillText(`${Math.round(maxLag)}ms`, 6, padT + 8);
        ctx.fillText("↓ keydown  ↑ keyup (added delay ms)", padL, 14);
      }

      async function analyzeKeystrokes(events) {
        if (!events || events.length !== 22) return;
        const body = {
          events,
          checkpoint: el("ks-ckpt").value || null,
          baseline_sigma_ms: Number(el("ks-sigma").value) || 50,
          tick_ms: 50,
          z_seed: ksSeed,
        };
        const res = await fetch("/api/analyze/keystroke", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
        const data = await res.json();
        if (!res.ok) {
          setKeystrokeError(data.detail || "Analysis failed.");
          return;
        }
        el("ks-status").classList.remove("error");
        el("ks-status").textContent =
          `Cloaker ${data.checkpoint} (delta_max=${data.checkpoint_meta.delta_max_ms}ms, z_dim=${data.checkpoint_meta.z_dim}, seed=${ksSeed})`;
        renderCards("ks-cards", data.summary, false);
        drawUdChart(data);
        drawLagChart(data);
      }

      el("ks-run-btn").addEventListener("click", () => analyzeKeystrokes(lastKsEvents));
      el("ks-reset-btn").addEventListener("click", () => resetKeystrokeCapture());
      el("ks-resample-btn").addEventListener("click", () => {
        ksSeed = Math.floor(Math.random() * 100000);
        if (lastKsEvents) analyzeKeystrokes(lastKsEvents);
      });
      el("ks-ckpt").addEventListener("change", () => {
        if (lastKsEvents) analyzeKeystrokes(lastKsEvents);
      });

      el("ks-sample-btn").addEventListener("click", async () => {
        const res = await fetch(`/api/sample/keystroke?idx=${ksSampleIdx}`);
        const s = await res.json();
        ksSampleIdx += 37;
        lastKsEvents = s.events.map((e) => ({ t_ms: e.t_ms, key_id: e.key_id, is_up: e.is_up }));
        ksNextSlot = 11;
        ksActiveDown.clear();
        updateChips();
        el("ks-input").value = ".tie5Roanl↵";
        el("ks-run-btn").disabled = false;
        el("ks-status").classList.remove("error");
        el("ks-status").textContent = `Loaded Session 8 human rep: ${s.subject} (rep ${s.rep_id}). Running audit...`;
        analyzeKeystrokes(lastKsEvents);
      });

      // ---------------- Mouse Arena Logic ----------------
      function resetMouseArena() {
        msTargets = [
          { x: 75, y: 70 },
          { x: 475, y: 85 },
          { x: 145, y: 245 },
          { x: 465, y: 250 },
        ];
        msTargetIdx = 0;
        msRecording = false;
        msCaptured = [];
        lastMsEvents = null;
        el("ms-status").classList.remove("error");
        el("ms-status").textContent = "Click Target 1 inside the canvas, move smoothly across Targets 2 -> 3 -> 4.";
        drawMouseArena(null);
      }

      function drawMouseArena(trajectory) {
        const canvas = el("ms-arena-canvas");
        const ctx = canvas.getContext("2d");
        const W = canvas.width, H = canvas.height;
        ctx.clearRect(0, 0, W, H);

        if (trajectory) {
          const ptsR = trajectory.raw_xy;
          const ptsC = trajectory.cloaked_xy;
          const xs = ptsR.map((p) => p[0]).concat(ptsC.map((p) => p[0]));
          const ys = ptsR.map((p) => p[1]).concat(ptsC.map((p) => p[1]));
          const minX = Math.min(...xs), maxX = Math.max(...xs);
          const minY = Math.min(...ys), maxY = Math.max(...ys);
          const span = Math.max(maxX - minX, maxY - minY, 40);
          const pad = 28;
          const scale = Math.min((W - 2 * pad) / span, (H - 2 * pad) / span);
          const sx = (x) => pad + (x - minX) * scale;
          const sy = (y) => pad + (y - minY) * scale;

          ctx.lineWidth = 2;
          ctx.strokeStyle = "rgba(148, 163, 184, 0.85)";
          ctx.beginPath();
          ptsR.forEach((p, i) => (i === 0 ? ctx.moveTo(sx(p[0]), sy(p[1])) : ctx.lineTo(sx(p[0]), sy(p[1]))));
          ctx.stroke();

          ctx.strokeStyle = "#38bdf8";
          ctx.beginPath();
          ptsC.forEach((p, i) => (i === 0 ? ctx.moveTo(sx(p[0]), sy(p[1])) : ctx.lineTo(sx(p[0]), sy(p[1]))));
          ctx.stroke();

          ptsR.forEach((p, i) => {
            if (trajectory.is_click[i] === 1) {
              ctx.fillStyle = "#34d399";
              ctx.beginPath();
              ctx.arc(sx(p[0]), sy(p[1]), 5.5, 0, Math.PI * 2);
              ctx.fill();
            }
          });
          const ink = canvasInk();
          ctx.fillStyle = ink.text;
          ctx.font = "11px monospace";
          ctx.fillText("Gray: Raw   Cyan: G_theta   Green Dots: Pinned Clicks (0.00px)", 12, 18);
          return;
        }

        // Live target arena
        if (msCaptured.length > 1) {
          ctx.strokeStyle = "#94a3b8";
          ctx.lineWidth = 2;
          ctx.beginPath();
          msCaptured.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
          ctx.stroke();
        }
        const ink = canvasInk();
        msTargets.forEach((tgt, idx) => {
          const active = idx === msTargetIdx;
          const done = idx < msTargetIdx;
          ctx.beginPath();
          ctx.arc(tgt.x, tgt.y, active ? 18 : 13, 0, Math.PI * 2);
          ctx.fillStyle = done ? "rgba(52, 211, 153, 0.22)" : active ? "rgba(56, 189, 248, 0.25)" : "rgba(148, 163, 184, 0.15)";
          ctx.fill();
          ctx.lineWidth = active ? 2.5 : 1.5;
          ctx.strokeStyle = done ? "#34d399" : active ? "#38bdf8" : "#64748b";
          ctx.stroke();
          ctx.fillStyle = ink.text;
          ctx.font = "bold 12px sans-serif";
          ctx.textAlign = "center";
          ctx.fillText(String(idx + 1), tgt.x, tgt.y + 4);
        });
        ctx.textAlign = "left";
      }

      function drawMouseVelChart(trajectory) {
        const canvas = el("ms-vel-canvas");
        const ctx = canvas.getContext("2d");
        const W = canvas.width, H = canvas.height;
        ctx.clearRect(0, 0, W, H);
        const rawV = trajectory.raw_speed;
        const clkV = trajectory.cloaked_speed;
        const pw = trajectory.pin_weights;
        const padL = 48, padR = 42, padT = 24, padB = 28;
        const plotW = W - padL - padR, plotH = H - padT - padB;
        const maxV = Math.max(400, ...rawV, ...clkV);

        const drawSeries = (arr, maxVal, color, dashed) => {
          ctx.save();
          ctx.strokeStyle = color;
          ctx.lineWidth = 1.9;
          if (dashed) ctx.setLineDash([4, 3]);
          ctx.beginPath();
          arr.forEach((v, i) => {
            const x = padL + (i / Math.max(1, arr.length - 1)) * plotW;
            const y = padT + plotH - (Math.min(v, maxVal) / maxVal) * plotH;
            if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
          });
          ctx.stroke();
          ctx.restore();
        };

        drawSeries(rawV, maxV, "#94a3b8", false);
        drawSeries(clkV, maxV, "#38bdf8", false);
        drawSeries(pw, 1.05, "#34d399", true);

        ctx.fillStyle = canvasInk().text;
        ctx.font = "11px monospace";
        ctx.fillText("Gray/Cyan: Speed (px/s)   Green Dashed: Pin Weight w_i [0..1]", 12, 16);
      }

      const arena = el("ms-arena-canvas");
      arena.addEventListener("pointerdown", (ev) => {
        const rect = arena.getBoundingClientRect();
        const x = (ev.clientX - rect.left) * (arena.width / rect.width);
        const y = (ev.clientY - rect.top) * (arena.height / rect.height);
        const tgt = msTargets[msTargetIdx];
        if (!tgt) return;
        const dist = Math.hypot(x - tgt.x, y - tgt.y);
        if (dist > 34) return;
        if (!msRecording) {
          msRecording = true;
          msCaptured = [];
        }
        msCaptured.push({ t_ms: performance.now(), x, y, is_click: 1 });
        msTargetIdx += 1;
        if (msTargetIdx >= msTargets.length) {
          msRecording = false;
          lastMsEvents = msCaptured.slice();
          el("ms-status").textContent = `Captured ${lastMsEvents.length} pointer events across 4 targets. Running audit...`;
          analyzeMouse(lastMsEvents);
        } else {
          el("ms-status").textContent = `Captured Target ${msTargetIdx}. Now move smoothly to Target ${msTargetIdx + 1}.`;
          drawMouseArena(null);
        }
      });

      arena.addEventListener("pointermove", (ev) => {
        if (!msRecording || msCaptured.length >= 240) return;
        const rect = arena.getBoundingClientRect();
        const x = (ev.clientX - rect.left) * (arena.width / rect.width);
        const y = (ev.clientY - rect.top) * (arena.height / rect.height);
        msCaptured.push({ t_ms: performance.now(), x, y, is_click: 0 });
        drawMouseArena(null);
      });

      async function analyzeMouse(events) {
        if (!events || events.length < 12) return;
        const res = await fetch("/api/analyze/mouse", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            events,
            checkpoint: el("ms-ckpt").value || null,
            baseline_sigma_ms: Number(el("ms-sigma").value) || 50,
            tick_ms: 50,
            z_seed: msSeed,
          }),
        });
        const data = await res.json();
        if (!res.ok) {
          el("ms-status").classList.add("error");
          el("ms-status").textContent = data.detail || "Mouse analysis failed.";
          return;
        }
        el("ms-status").classList.remove("error");
        el("ms-status").textContent =
          `Mouse cloaker ${data.checkpoint} (maxClickErr=${data.summary.cloaker.max_click_offset_px.toFixed(4)}px, maxOffset=${data.summary.cloaker.max_spatial_offset_px}px)`;
        renderCards("ms-cards", data.summary, true);
        drawMouseArena(data.trajectory);
        drawMouseVelChart(data.trajectory);
      }

      el("ms-reset-btn").addEventListener("click", resetMouseArena);
      el("ms-resample-btn").addEventListener("click", () => {
        msSeed = Math.floor(Math.random() * 100000);
        if (lastMsEvents) analyzeMouse(lastMsEvents);
      });
      el("ms-ckpt").addEventListener("change", () => {
        if (lastMsEvents) analyzeMouse(lastMsEvents);
      });
      el("ms-sample-btn").addEventListener("click", async () => {
        const res = await fetch(`/api/sample/mouse?idx=${msSampleIdx}`);
        const s = await res.json();
        if (!res.ok) {
          el("ms-status").classList.add("error");
          el("ms-status").textContent = s.detail || "Track B checkpoints unavailable.";
          return;
        }
        msSampleIdx += 19;
        lastMsEvents = s.events;
        el("ms-status").textContent = `Loaded SapiMouse Test window (${s.user_id}). Running audit...`;
        analyzeMouse(lastMsEvents);
      });

      async function bootstrap() {
        buildChips();
        resetMouseArena();
        const res = await fetch("/api/status");
        statusData = await res.json();

        const ksSel = el("ks-ckpt");
        ksSel.innerHTML = "";
        (statusData.cmu.checkpoints || []).forEach((name) => {
          const opt = document.createElement("option");
          opt.value = name;
          opt.textContent = name;
          if (name === statusData.cmu.default_checkpoint) opt.selected = true;
          ksSel.appendChild(opt);
        });

        const msSel = el("ms-ckpt");
        msSel.innerHTML = "";
        (statusData.sapimouse.checkpoints || []).forEach((name) => {
          const opt = document.createElement("option");
          opt.value = name;
          opt.textContent = name;
          if (name === statusData.sapimouse.default_checkpoint) opt.selected = true;
          msSel.appendChild(opt);
        });
        if (!statusData.sapimouse.ready || (statusData.sapimouse.checkpoints || []).length === 0) {
          el("tab-mouse").disabled = true;
        }

        // Auto-load one Session 8 sample immediately so gauges render on first paint
        if (statusData.cmu.ready && (statusData.cmu.checkpoints || []).length > 0) {
          el("ks-sample-btn").click();
        }
      }

      bootstrap();
    })();
  </script>
</body>
</html>
"""


def create_app(engine: DemoEngine) -> FastAPI:
    app = FastAPI(title="chaumeleon Live Demo", version="1.0.0")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return DEMO_HTML

    @app.get("/api/status")
    def api_status() -> Dict[str, Any]:
        return engine.get_status()

    @app.get("/api/sample/keystroke")
    def api_sample_keystroke(idx: int = Query(default=0, ge=0)) -> Dict[str, Any]:
        return engine.sample_cmu_test(idx)

    @app.get("/api/sample/mouse")
    def api_sample_mouse(idx: int = Query(default=0, ge=0)) -> Dict[str, Any]:
        return engine.sample_mouse_test(idx)

    @app.post("/api/analyze/keystroke")
    def api_analyze_keystroke(req: KeystrokeAnalyzeRequest) -> Dict[str, Any]:
        return engine.analyze_keystrokes(req)

    @app.post("/api/analyze/mouse")
    def api_analyze_mouse(req: MouseAnalyzeRequest) -> Dict[str, Any]:
        return engine.analyze_mouse(req)

    return app


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run local chaumeleon interactive behavioral cloaking demo.")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    p.add_argument("--device", type=str, default="cpu", help="Inference device ('cpu' recommended while training runs).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device)
    engine = DemoEngine(data_dir=args.data_dir, runs_dir=args.runs_dir, device=device)
    app = create_app(engine)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
