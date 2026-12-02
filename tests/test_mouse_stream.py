"""Unit tests verifying Track B mouse causality, spatial envelope, click pinning, and dataset splits."""

from __future__ import annotations

import torch

from data import load_balabit_splits, load_sapimouse_splits
from models import CausalMouseCloakerGRU


def _make_synthetic_mouse_batch(batch_size: int = 4, seq_len: int = 64):
    torch.manual_seed(77)
    dt = torch.empty(batch_size, seq_len).uniform_(0.008, 0.025)
    dt[:, 0] = 0.0
    raw_times = torch.cumsum(dt, dim=1)
    dxy = torch.empty(batch_size, seq_len, 2).uniform_(-15.0, 15.0)
    dxy[:, 0] = 0.0
    raw_xy = torch.cumsum(dxy, dim=1)
    is_click = torch.zeros(batch_size, seq_len, dtype=torch.long)
    if seq_len > 15:
        is_click[:, 15] = 1
    if seq_len > 45:
        is_click[:, 45] = 1
    return raw_times, raw_xy, is_click


def test_mouse_strict_causality_future_perturbation():
    """Perturbing future mouse events j > i must cause zero change in emitted[:, :j] and xy[:, :j]."""
    rt, xy, ck = _make_synthetic_mouse_batch(batch_size=3, seq_len=48)
    cloaker = CausalMouseCloakerGRU(hidden_dim=32, z_dim=8, delta_max_sec=0.060, r_max_px=12.0, eps_min=0.001)
    cloaker.eval()
    z = torch.randn(3, 8)

    with torch.no_grad():
        base = cloaker(rt, xy, ck, z=z)

    for split_idx in [1, 10, 25, 40]:
        p_rt = rt.clone()
        p_xy = xy.clone()
        p_rt[:, split_idx:] += 0.300
        p_xy[:, split_idx:] += 50.0
        with torch.no_grad():
            pert = cloaker(p_rt, p_xy, ck, z=z)

        t_diff = (pert["emitted_times"][:, :split_idx] - base["emitted_times"][:, :split_idx]).abs().max().item()
        xy_diff = (pert["emitted_xy"][:, :split_idx] - base["emitted_xy"][:, :split_idx]).abs().max().item()
        assert t_diff == 0.0, f"Future time leakage at {split_idx}: {t_diff}"
        assert xy_diff == 0.0, f"Future spatial leakage at {split_idx}: {xy_diff}"


def test_mouse_autograd_jacobian_causality():
    """Autograd Jacobian d(t_tilde_i)/d(t_j) must be 0 for all j > i."""
    rt, xy, ck = _make_synthetic_mouse_batch(batch_size=1, seq_len=32)
    rt = rt.clone().requires_grad_(True)
    cloaker = CausalMouseCloakerGRU(hidden_dim=32, z_dim=8, delta_max_sec=0.060, r_max_px=12.0, eps_min=0.001)
    z = torch.zeros(1, 8)

    out = cloaker(rt, xy, ck, z=z)
    emitted = out["emitted_times"][0]
    for i in [0, 8, 20]:
        grad = torch.autograd.grad(emitted[i], rt, retain_graph=True)[0][0]
        assert grad[i + 1 :].abs().max().item() == 0.0


def test_mouse_spatial_envelope_and_click_pinning():
    """Spatial offsets must satisfy ||dp||_2 <= r_max_px everywhere and == 0.0 on clicks."""
    rt, xy, ck = _make_synthetic_mouse_batch(batch_size=8, seq_len=64)
    r_max = 12.0
    cloaker = CausalMouseCloakerGRU(hidden_dim=32, z_dim=8, delta_max_sec=0.060, r_max_px=r_max, eps_min=0.001)
    with torch.no_grad():
        out = cloaker(rt, xy, ck)

    norms = out["spatial_offsets"].norm(dim=-1)
    assert torch.all(norms <= r_max + 1e-5)
    assert torch.all(norms[ck == 1] == 0.0), "Click endpoints must have zero spatial offset!"
    assert torch.all(out["emitted_times"] >= rt - 1e-7)
    assert torch.all((out["emitted_times"][:, 1:] - out["emitted_times"][:, :-1]) >= 0.001 - 1e-6)


def test_mouse_end_to_end_gradient_flow():
    """Gradients from recomputed (v, a, kappa, jerk) and lag must flow cleanly to all weights."""
    rt, xy, ck = _make_synthetic_mouse_batch(batch_size=4, seq_len=64)
    cloaker = CausalMouseCloakerGRU(hidden_dim=32, z_dim=8, delta_max_sec=0.060, r_max_px=12.0, eps_min=0.001)
    out = cloaker(rt, xy, ck)
    loss = out["bot_kin"].pow(2).mean() + out["realized_lag"].mean()
    loss.backward()

    for name, p in cloaker.named_parameters():
        assert p.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
        assert p.grad.abs().sum().item() > 0.0, f"Zero grad on {name}"


def test_sapimouse_and_balabit_loaders():
    """Verify SapiMouse (120 users) and Balabit (10 users) load cleanly with origin-shifted windows."""
    s_ds, s_st, s_u = load_sapimouse_splits()
    assert s_u == 120
    assert len(s_ds["train"]) > 1000 and len(s_ds["val"]) > 200 and len(s_ds["test"]) > 500
    assert torch.allclose(s_ds["train"].raw_xy[:, 0, :], torch.zeros(len(s_ds["train"]), 2))
    assert torch.isfinite(s_st.bot_kin_std).all()

    b_ds, b_st, b_u = load_balabit_splits()
    assert b_u == 10
    assert len(b_ds["train"]) > 500 and len(b_ds["val"]) > 100 and len(b_ds["test"]) > 100
    assert torch.allclose(b_ds["train"].raw_xy[:, 0, :], torch.zeros(len(b_ds["train"]), 2))
    assert torch.isfinite(b_st.bot_kin_std).all()
