"""Unit tests verifying strict physical causality, kinematic identities, and gradient flow."""

from __future__ import annotations

import torch

from causal_stream import apply_causal_delays, recompute_keystroke_features
from models import CausalCloakerGRU


def _make_synthetic_keystroke_batch(batch_size: int = 8, eps: float = 0.005):
    """Create valid chronological 22-event streams with realistic rollover."""
    torch.manual_seed(123)
    h = torch.empty(batch_size, 11).uniform_(0.06, 0.14)
    dd = torch.empty(batch_size, 10).uniform_(0.08, 0.25)
    t_down = torch.zeros(batch_size, 11)
    t_down[:, 1:] = torch.cumsum(dd, dim=1)
    t_up = t_down + h

    raw_times = torch.zeros(batch_size, 22)
    key_ids = torch.zeros(batch_size, 22, dtype=torch.long)
    is_up = torch.zeros(batch_size, 22, dtype=torch.long)
    down_pos = torch.zeros(batch_size, 11, dtype=torch.long)
    up_pos = torch.zeros(batch_size, 11, dtype=torch.long)

    for b in range(batch_size):
        events = []
        for k in range(11):
            events.append((float(t_down[b, k]), 0, k))
            events.append((float(t_up[b, k]), 1, k))
        events.sort(key=lambda x: (x[0], x[1], x[2]))
        for idx, (ts, up_flag, kid) in enumerate(events):
            raw_times[b, idx] = ts
            is_up[b, idx] = up_flag
            key_ids[b, idx] = kid
            if up_flag == 0:
                down_pos[b, kid] = idx
            else:
                up_pos[b, kid] = idx
    return raw_times, key_ids, is_up, down_pos, up_pos


def test_strict_causality_future_perturbation_invariance():
    """Perturbing raw event j > i must produce EXACTLY zero change in emitted_times[:, :j]."""
    raw_times, key_ids, is_up, down_pos, up_pos = _make_synthetic_keystroke_batch(batch_size=4)
    cloaker = CausalCloakerGRU(num_keys=11, hidden_dim=32, z_dim=8, delta_max_sec=0.060, eps_min=0.001)
    cloaker.eval()
    z = torch.randn(4, 8)

    with torch.no_grad():
        base_out = cloaker(raw_times, key_ids, is_up, down_pos, up_pos, z=z)

    for split_idx in [1, 5, 11, 18]:
        pert_times = raw_times.clone()
        # Shift all future timestamps [split_idx:] forward by +0.500 s
        pert_times[:, split_idx:] += 0.500
        pert_key_ids = key_ids.clone()
        pert_key_ids[:, split_idx:] = (pert_key_ids[:, split_idx:] + 3) % 11

        with torch.no_grad():
            pert_out = cloaker(pert_times, pert_key_ids, is_up, down_pos, up_pos, z=z)

        diff = (pert_out["emitted_times"][:, :split_idx] - base_out["emitted_times"][:, :split_idx]).abs().max()
        assert diff.item() == 0.0, f"Future leakage detected before index {split_idx}: max diff={diff.item()}"


def test_strict_causality_autograd_jacobian():
    """Autograd Jacobian d(t_tilde_i)/d(t_j) must be strictly zero for all j > i."""
    raw_times, key_ids, is_up, down_pos, up_pos = _make_synthetic_keystroke_batch(batch_size=1)
    raw_times = raw_times.clone().requires_grad_(True)
    cloaker = CausalCloakerGRU(num_keys=11, hidden_dim=32, z_dim=8, delta_max_sec=0.060, eps_min=0.001)
    z = torch.zeros(1, 8)

    out = cloaker(raw_times, key_ids, is_up, down_pos, up_pos, z=z)
    emitted = out["emitted_times"][0]
    for i in [0, 4, 10, 17]:
        grad = torch.autograd.grad(emitted[i], raw_times, retain_graph=True)[0][0]
        future_grad = grad[i + 1 :].abs().max().item()
        assert future_grad == 0.0, f"Non-zero future Jacobian at i={i}: {future_grad}"


def test_monotonicity_and_exact_kinematic_identities():
    """Emitted stream must preserve character order, positive holds, non-negative delays, and DD == H + UD."""
    raw_times, key_ids, is_up, down_pos, up_pos = _make_synthetic_keystroke_batch(batch_size=16)
    eps_min = 0.001
    dmax = 0.100
    cloaker = CausalCloakerGRU(num_keys=11, hidden_dim=64, z_dim=8, delta_max_sec=dmax, eps_min=eps_min)

    with torch.no_grad():
        out = cloaker(raw_times, key_ids, is_up, down_pos, up_pos)

    emitted = out["emitted_times"]
    deltas = out["deltas"]
    assert torch.all(deltas >= 0.0)
    assert torch.all(deltas <= dmax + 1e-7)
    assert torch.all(emitted >= raw_times - 1e-7), "Event emitted before raw hardware timestamp!"
    # Character press order (DD >= eps_min) and same-key press-before-release (H >= eps_min)
    assert torch.all(out["DD"] >= eps_min - 1e-6), f"Character press order violated: min DD={out['DD'].min().item()}"
    assert torch.all(out["H"] >= eps_min - 1e-6), f"Hold time violated: min H={out['H'].min().item()}"
    # Chronological wire-level stream_dt must be non-negative
    assert torch.all(out["stream_dt"] >= -1e-7), f"Negative sorted stream_dt: {out['stream_dt'].min().item()}"

    id_err = (out["DD"] - (out["H"][:, :-1] + out["UD"])).abs().max().item()
    assert id_err < 1e-6, f"Kinematic identity DD = H + UD violated: max err={id_err}"


def test_rollover_malleability_under_causal_ordering():
    """Physically exact keyboard ordering must allow causal delays to both create and remove rollover (UD < 0)."""
    # Build a 2-key sequence (padded to 11 keys) with key 0 -> key 1:
    # Sample 0: non-rollover (UD_0 = +20 ms > 0); delaying key 0 UP by 50 ms should create rollover (UD_0 = -30 ms < 0).
    # Sample 1: rollover (UD_0 = -20 ms < 0); delaying key 1 DOWN by 50 ms should remove rollover (UD_0 = +30 ms > 0).
    h = torch.full((2, 11), 0.100)
    dd = torch.full((2, 10), 0.200)
    dd[0, 0] = 0.120  # UD_0 = +0.020 s (no rollover)
    dd[1, 0] = 0.080  # UD_0 = -0.020 s (rollover)

    t_down = torch.zeros(2, 11)
    t_down[:, 1:] = torch.cumsum(dd, dim=1)
    t_up = t_down + h

    raw_times = torch.zeros(2, 22)
    key_ids = torch.zeros(2, 22, dtype=torch.long)
    is_up = torch.zeros(2, 22, dtype=torch.long)
    down_pos = torch.zeros(2, 11, dtype=torch.long)
    up_pos = torch.zeros(2, 11, dtype=torch.long)
    for b in range(2):
        events = []
        for k in range(11):
            events.append((float(t_down[b, k]), 0, k))
            events.append((float(t_up[b, k]), 1, k))
        events.sort(key=lambda x: (x[0], x[1], x[2]))
        for idx, (ts, uf, kid) in enumerate(events):
            raw_times[b, idx] = ts
            is_up[b, idx] = uf
            key_ids[b, idx] = kid
            if uf == 0:
                down_pos[b, kid] = idx
            else:
                up_pos[b, kid] = idx

    deltas = torch.zeros(2, 22)
    deltas[0, up_pos[0, 0]] = 0.050    # delay key 0 UP by 50 ms -> creates rollover
    deltas[1, down_pos[1, 1]] = 0.050  # delay key 1 DOWN by 50 ms -> removes rollover

    emitted, lag = apply_causal_delays(raw_times, deltas, eps_min=0.001, key_ids=key_ids, is_up=is_up)
    feats = recompute_keystroke_features(emitted, down_pos, up_pos)

    assert feats["UD"][0, 0].item() < -0.020, "Failed to create causal rollover!"
    assert feats["UD"][1, 0].item() > 0.020, "Failed to remove causal rollover!"
    assert torch.all(feats["H"] >= 0.001 - 1e-6)
    assert torch.all(feats["DD"] >= 0.001 - 1e-6)
    assert (feats["DD"] - (feats["H"][:, :-1] + feats["UD"])).abs().max().item() < 1e-6


def test_end_to_end_gradient_flow():
    """Gradients from recomputed (H, DD, UD) and realized_lag must flow cleanly to all G_theta weights."""
    raw_times, key_ids, is_up, down_pos, up_pos = _make_synthetic_keystroke_batch(batch_size=8)
    cloaker = CausalCloakerGRU(num_keys=11, hidden_dim=32, z_dim=8, delta_max_sec=0.060, eps_min=0.001)

    out = cloaker(raw_times, key_ids, is_up, down_pos, up_pos)
    loss = out["flat_31"].pow(2).mean() + out["realized_lag"].mean()
    loss.backward()

    for name, param in cloaker.named_parameters():
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero gradient on {name}"
