"""Tests for CMU dataset download, session-disjoint splits, and 22-event reconstruction."""

from __future__ import annotations

import numpy as np
import torch

from causal_stream import apply_causal_delays, recompute_keystroke_features
from data import load_cmu_splits, reconstruct_cmu_events_row


def test_reconstruction_roundtrip_synthetic():
    """Reconstructing 22-event stream and recomputing (H, DD, UD) recovers exact inputs."""
    rng = np.random.default_rng(7)
    h = rng.uniform(0.05, 0.15, size=11)
    dd = rng.uniform(0.06, 0.30, size=10)
    ud = dd - h[:-1]

    rt, kid, is_up, dp, up = reconstruct_cmu_events_row(h, dd)
    assert rt.shape == (22,)
    assert np.all(np.diff(rt) >= -1e-9)

    feats = recompute_keystroke_features(
        torch.from_numpy(rt).unsqueeze(0),
        torch.from_numpy(dp).unsqueeze(0),
        torch.from_numpy(up).unsqueeze(0),
    )
    assert np.allclose(feats["H"][0].numpy(), h, atol=1e-6)
    assert np.allclose(feats["DD"][0].numpy(), dd, atol=1e-6)
    assert np.allclose(feats["UD"][0].numpy(), ud, atol=1e-6)


def test_cmu_session_disjointness_and_roundtrip():
    """Verify strict session-disjoint splits (1-6 vs 7 vs 8) and zero leakage on real CMU data."""
    datasets, stats, df = load_cmu_splits()

    assert len(df) == 20_400
    assert len(datasets["train"]) == 15_300
    assert len(datasets["val"]) == 2_550
    assert len(datasets["test"]) == 2_550

    train_sess = set(datasets["train"].session_ids.numpy().tolist())
    val_sess = set(datasets["val"].session_ids.numpy().tolist())
    test_sess = set(datasets["test"].session_ids.numpy().tolist())

    assert train_sess == {1, 2, 3, 4, 5, 6}
    assert val_sess == {7}
    assert test_sess == {8}
    assert train_sess.isdisjoint(val_sess)
    assert train_sess.isdisjoint(test_sess)
    assert val_sess.isdisjoint(test_sess)

    # Verify causal zero-delay recomputation satisfies exact identity DD = H + UD
    tr = datasets["train"]
    zeros = torch.zeros_like(tr.raw_times[:128])
    emitted, lag = apply_causal_delays(tr.raw_times[:128], zeros, eps_min=0.001)
    feats = recompute_keystroke_features(emitted, tr.down_pos[:128], tr.up_pos[:128])
    id_err = (feats["DD"] - (feats["H"][:, :-1] + feats["UD"])).abs().max().item()
    assert id_err < 1e-6
    assert torch.isfinite(stats.seq_key_mean).all()
    assert torch.isfinite(stats.seq_key_std).all()
