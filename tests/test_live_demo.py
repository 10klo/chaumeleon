"""Unit and integration tests for Milestone 3 (live_demo.py FastAPI engine & HTTP server)."""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.request

import pytest
import uvicorn
from fastapi import HTTPException

from live_demo import (
    DemoEngine,
    KeyEventIn,
    KeystrokeAnalyzeRequest,
    MouseAnalyzeRequest,
    MouseEventIn,
    _reconstruct_browser_keystrokes,
    _reconstruct_browser_mouse,
    create_app,
)


def _sample_keystroke_events():
    events = []
    t = 100.0
    for k in range(11):
        # Include cross-key rollover (down before previous up) on alternating keys
        events.append(KeyEventIn(t_ms=t, key_id=k, is_up=0))
        hold = 120.0 if (k % 2 == 0) else 75.0
        events.append(KeyEventIn(t_ms=t + hold, key_id=k, is_up=1))
        t += 105.0
    return events


def test_browser_keystroke_and_mouse_reconstruction():
    """Verify browser keystroke rollover reconstruction and duplicate-tick mouse coalescing."""
    ks_events = _sample_keystroke_events()
    out = _reconstruct_browser_keystrokes(ks_events)
    assert out["raw_times"].shape == (1, 22)
    assert out["down_pos"].shape == (1, 11)
    assert out["up_pos"].shape == (1, 11)
    assert float(out["raw_times"][0, 0].item()) == 0.0

    with pytest.raises(HTTPException):
        _reconstruct_browser_keystrokes(ks_events[:10])

    ms_events = [
        MouseEventIn(t_ms=10.0 + i * 15.0, x=i * 12.0, y=i * 4.0, is_click=(1 if i == 15 else 0))
        for i in range(20)
    ]
    # Inject duplicate timestamp carrying a click
    ms_events.insert(6, MouseEventIn(t_ms=ms_events[5].t_ms, x=70.0, y=22.0, is_click=1))
    m_out = _reconstruct_browser_mouse(ms_events)
    assert m_out["raw_times"].shape == (1, 20)
    assert int(m_out["is_click"][0, 5].item()) == 1
    assert int(m_out["is_click"][0, 15].item()) == 1


def test_live_demo_engine_and_http_roundtrip():
    """Verify DemoEngine inference on Track A/B and live HTTP endpoints via uvicorn."""
    engine = DemoEngine()
    status = engine.get_status()
    if not (status["cmu"]["ready"] and status["cmu"]["checkpoints"]):
        pytest.skip("Pretrained CMU checkpoints not present in runs/cmu/ (fresh clone).")

    # Direct keystroke analysis
    sample_ks = engine.sample_cmu_test(5)
    ks_req = KeystrokeAnalyzeRequest(
        events=[KeyEventIn(t_ms=e["t_ms"], key_id=e["key_id"], is_up=e["is_up"]) for e in sample_ks["events"]],
        z_seed=42,
    )
    ks_res = engine.analyze_keystrokes(ks_req)
    for d in ("uncloaked", "cloaker", "halfnorm", "quantized"):
        assert d in ks_res["summary"]
        assert ks_res["summary"][d]["max_dd_identity_err"] < 1e-5
    assert len(ks_res["events_timeline"]) == 22

    # Direct mouse analysis (if sapimouse checkpoints present)
    if status["sapimouse"]["ready"] and status["sapimouse"]["checkpoints"]:
        sample_ms = engine.sample_mouse_test(3)
        ms_req = MouseAnalyzeRequest(
            events=[MouseEventIn(**e) for e in sample_ms["events"]],
            z_seed=42,
        )
        ms_res = engine.analyze_mouse(ms_req)
        assert ms_res["summary"]["cloaker"]["max_click_offset_px"] == 0.0
        assert ms_res["summary"]["cloaker"]["max_spatial_offset_px"] <= 12.0 + 1e-3

    # Real HTTP server roundtrip on an ephemeral localhost port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    app = create_app(engine)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        for _ in range(40):
            try:
                with urllib.request.urlopen(f"{base_url}/api/status", timeout=1.0) as resp:
                    if resp.status == 200:
                        break
            except Exception:
                time.sleep(0.1)

        with urllib.request.urlopen(f"{base_url}/", timeout=2.0) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "Chaumeleon: Live Causal Behavioral Cloaking" in html

        req = urllib.request.Request(
            f"{base_url}/api/analyze/keystroke",
            data=json.dumps(ks_req.model_dump()).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            assert resp.status == 200
            assert payload["summary"]["cloaker"]["max_dd_identity_err"] < 1e-5
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)
