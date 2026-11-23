"""Live inspection WITHOUT a network (LAN cable unplugged): the page must not depend on WebRTC.

WebRTC (aioice and the browser) only connects on the IP address of a network adapter, never on 127.0.0.1 - with no
adapter address live video failed. Local mode: the backend reads the camera / test video itself and the page shows its
annotated frames as an MJPEG image from 127.0.0.1.

Real Flask server + real headless Edge + the deployed 3.6 kW model on a production recording, in a TEMPORARY copy of
the workspace (the live inspection history is never touched).
  1. no network adapter address  -> the page goes straight to local mode, no WebRTC peer is created
  2. network present but WebRTC fails -> the page falls back to local mode by itself
  3. Stop closes the MJPEG stream and the source (no encoder / reader left running)

Run:  python -m pytest tests/test_offline_video.py -q -s      (~1-2 min; skipped without Edge / the model)
"""
import os
import shutil
import threading
import time
from pathlib import Path

import pytest

from browser import Browser, find_browser, free_port

pytestmark = pytest.mark.slow
ROOT = Path(__file__).resolve().parents[1]
WS = ROOT / "workspace"
MODEL = "model_v019_882cd6"
VIDEO = max((WS / "inspection_engine" / "recordings").rglob("*.mp4"), key=lambda f: f.stat().st_size, default=None) \
    if (WS / "inspection_engine" / "recordings").exists() else None              # the longest recorded cycle
if find_browser() is None:
    pytest.skip("no Edge / Chrome for the browser tests", allow_module_level=True)
if not (WS / "models" / MODEL).exists() or VIDEO is None:
    pytest.skip("deployed 3.6 kW model / a recorded cycle not available", allow_module_level=True)


def small_workspace(dst):
    for d in ("catalog", "ownership", "verification", "qualification", "recognition"):
        if (WS / d).exists():
            shutil.copytree(WS / d, dst / d)
    shutil.copy(WS / "settings.json", dst / "settings.json")
    (dst / "models").mkdir()
    for f in ("registry.json", "architectures.json"):
        shutil.copy(WS / "models" / f, dst / "models" / f)
    from vision_platform.config import load_config
    profs = ((load_config().get("inspection_engine") or {}).get("profiles") or {}).get("3_6kw/standard") or []
    for m in dict.fromkeys([MODEL] + [x["model_id"] for x in profs]):  # the deployed one may be any profile's
        if (WS / "models" / m).exists():
            shutil.copytree(WS / "models" / m, dst / "models" / m)
    for f in ("active_profiles.json",):
        if (WS / "inspection_engine" / f).exists():
            (dst / "inspection_engine").mkdir(exist_ok=True)
            shutil.copy(WS / "inspection_engine" / f, dst / "inspection_engine" / f)
    if (WS / "models" / "specialists").exists():                 # the registered P2 / P3 classifier
        shutil.copytree(WS / "models" / "specialists", dst / "models" / "specialists")
    shutil.copytree(WS / "inspection_engine" / "specialists", dst / "inspection_engine" / "specialists",
                    dirs_exist_ok=True)


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    from werkzeug.serving import make_server

    from vision_platform.config import load_config
    from vision_platform.core import Platform
    from vision_platform.web import create_app, shutdown
    ws = tmp_path_factory.mktemp("offline_ws")
    small_workspace(ws)
    old = os.environ.get("POC_PLATFORM_WORKSPACE")
    os.environ["POC_PLATFORM_WORKSPACE"] = str(ws)
    p = Platform(load_config())
    app = create_app(p)
    port = free_port()
    srv = make_server("127.0.0.1", port, app, threaded=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    b = Browser(1400, 900)
    yield {"url": f"http://127.0.0.1:{port}", "b": b, "p": p, "app": app}
    b.close()
    try:
        app.config.get("LIVE") and app.config["LIVE"].close()
    except Exception:
        pass
    shutdown(app)
    srv.shutdown()
    if old is None:
        os.environ.pop("POC_PLATFORM_WORKSPACE", None)
    else:
        os.environ["POC_PLATFORM_WORKSPACE"] = old


def hub(env):
    from vision_platform.web import live as live_mod
    return next(v for v in env["app"].extensions.values() if isinstance(v, live_mod.LiveHub)) \
        if any(isinstance(v, live_mod.LiveHub) for v in env["app"].extensions.values()) else None


def run_video_cycle(env, b):
    b.goto("about:blank")
    b.goto(env["url"] + "/inspection")
    b.eval("localStorage.setItem('vp.context', JSON.stringify({product_id:'3_6kw', variant_id:'standard'})); true")
    b.goto("about:blank")
    b.goto(env["url"] + "/inspection")
    try:
        b.wait("document.querySelector('#op-config-status') && /ready/i.test(document.querySelector('#op-config-status').innerText)", 60)
    except TimeoutError:
        raise AssertionError(b.eval("JSON.stringify({url: location.href, sel: document.querySelector('#op-variant')?.value, "
                                    "product: document.querySelector('#op-product')?.innerText})") + str(b.errors[:5]))
    b.click("[data-src=video]")
    b.wait("document.querySelector('#op-vid-dz')", 20)
    b.set_files("#op-vid-dz input[type=file]", [str(VIDEO)])
    b.wait("document.querySelector('#op-vid-dz').innerText.includes('Selected')", 60)
    b.wait("document.querySelector('#op-start') && !document.querySelector('#op-start').disabled", 30)
    b.click("#op-start")
    b.wait("document.querySelector('#cam-state').dataset.state === 'Inspecting'", 180)


def assert_local_and_streaming(env, b):
    import json
    import urllib.request
    get = lambda path: json.loads(urllib.request.urlopen(env["url"] + path, timeout=30).read())["data"]
    info = b.eval("document.querySelector('#stage-info').textContent")        # before the video can end
    assert b.eval("document.querySelector('#video').hidden && !document.querySelector('#stage-img').hidden")
    assert b.eval("document.querySelector('#stage-img').src.includes('/api/live/stream')")
    assert "Local video mode" in info, info
    b.wait("document.querySelector('#stage-img').naturalWidth > 0", 30)          # an MJPEG frame was decoded
    s1 = get("/api/live/state")["frame_seq"]
    time.sleep(2)
    s2 = get("/api/live/state")
    assert s2["frame_seq"] > s1, "annotated frames keep arriving"
    assert not get("/api/rtc/state")["active"], "no WebRTC peer in local mode"
    return get, info


def stop_and_check_released(env, b, get):
    b.click("#op-stop")
    b.wait("document.querySelector('#cam-state').dataset.state === 'Stopped'", 30)
    assert not b.eval("document.querySelector('#stage-img').hasAttribute('src')")
    end = time.time() + 10
    while time.time() < end and get("/api/live/state")["source_running"]:
        time.sleep(0.3)
    assert not get("/api/live/state")["source_running"]
    errs = [e for e in b.errors if "favicon" not in e and "Failed to load resource" not in e]
    assert not errs, errs


def test_no_network_uses_local_mode(env, monkeypatch):
    from vision_platform.web import rtc
    monkeypatch.setattr(rtc, "network_status", lambda: {"possible": False, "addresses": [],
                                                       "reason": "no network adapter has an IP address"})
    b = env["b"]
    b.errors.clear()
    run_video_cycle(env, b)
    get, info = assert_local_and_streaming(env, b)
    assert get("/api/live/transport")["use"] == "local"
    assert "no network" in info, info
    stop_and_check_released(env, b, get)


def test_webrtc_failure_falls_back_to_local_mode(env, monkeypatch):
    from vision_platform.web import rtc
    monkeypatch.setattr(rtc, "network_status", lambda: {"possible": True, "addresses": ["10.0.0.5"], "reason": ""})

    def broken_offer(self, *a, **k):
        raise rtc.RtcError("WebRTC signalling failed: no usable network address")
    monkeypatch.setattr(rtc.RtcHub, "offer", broken_offer)
    b = env["b"]
    b.errors.clear()
    run_video_cycle(env, b)
    get, info = assert_local_and_streaming(env, b)
    assert "WebRTC unavailable" in info, info
    b.errors[:] = [e for e in b.errors if "signalling failed" not in e]          # the expected, handled 409
    stop_and_check_released(env, b, get)


def test_no_network_browser_camera_frames_over_local_http(env, monkeypatch):
    """Camera mode with no network: the BROWSER keeps the camera (endpoint protection - Kaspersky webcam control on
    the station - gives python.exe only black frames) and posts its frames to 127.0.0.1; the backend never opens a
    camera, no WebRTC peer exists, the engine receives real frames and the annotated picture is shown."""
    import json
    import urllib.request
    from vision_platform.web import rtc
    from vision_platform.services import inspection as insp
    monkeypatch.setattr(rtc, "network_status", lambda: {"possible": False, "addresses": [],
                                                       "reason": "no network adapter has an IP address"})
    opened = []
    real_open = insp.open_source
    monkeypatch.setattr(insp, "open_source", lambda *a, **k: opened.append((a, k)) or real_open(*a, **k))
    get = lambda path: json.loads(urllib.request.urlopen(env["url"] + path, timeout=30).read())["data"]
    b = Browser(1400, 900, extra_args=("--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"))
    try:
        b.goto(env["url"] + "/inspection")
        b.eval("localStorage.setItem('vp.context', JSON.stringify({product_id:'3_6kw', variant_id:'standard'})); true")
        b.goto("about:blank")
        b.goto(env["url"] + "/inspection")
        b.wait("document.querySelector('#op-config-status') && /ready/i.test(document.querySelector('#op-config-status').innerText)", 60)
        b.wait("document.querySelector('#op-start') && !document.querySelector('#op-start').disabled", 30)
        b.click("#op-start")
        b.wait("document.querySelector('#cam-state').dataset.state === 'Inspecting'", 180)
        info = b.eval("document.querySelector('#stage-info').textContent")
        assert "browser camera's frames go to the station" in info, info
        b.wait("document.querySelector('#stage-img').naturalWidth > 0", 30)
        st1 = get("/api/live/state")
        time.sleep(3)
        st2 = get("/api/live/state")
        assert st2["frames_read"] > st1["frames_read"] + 10, (st1["frames_read"], st2["frames_read"])   # ~20 fps
        assert st2["frame_size"] and st2["frame_size"][0] >= 640
        assert not st2["source_running"] and not get("/api/rtc/state")["active"]
        assert not opened, "the backend must not open a camera in this mode"
        b.click("#op-stop")
        b.wait("document.querySelector('#cam-state').dataset.state === 'Stopped'", 30)
        n = get("/api/live/state")["frames_read"]
        time.sleep(1.5)
        assert get("/api/live/state")["frames_read"] == n, "no frames after Stop"
        assert get("/api/live/state")["camera_owner"] is None
        errs = [e for e in b.errors if "favicon" not in e and "Failed to load resource" not in e]
        assert not errs, errs
    finally:
        b.close()
