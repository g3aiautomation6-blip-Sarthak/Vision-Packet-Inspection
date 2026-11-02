"""Responsive layout, sticky Live Inspection camera and product switching - in a real headless browser.

  * every page (and the dataset / report tabs) at desktop 1440, tablet 1024 / 768 and mobile 390 px: no horizontal
    page overflow, no control sticking out of the viewport or its card, no clipped button / badge text, no JS error;
  * Live Inspection: the camera column is sticky below the header while the details scroll (desktop), and stacked,
    not sticky, on narrow screens;
  * switching the product in the header refreshes Training, Model Check, Model Registry and Logs to THAT product, and
    the header shows no global model / training / evaluation badge.

Run:  python -m pytest tests/test_responsive_ui.py -q          (~3 min; skipped without Edge / Chrome)
"""
import json
import os
import threading
import time
from pathlib import Path

import pytest

from browser import Browser, find_browser, free_port

if find_browser() is None:
    pytest.skip("no Edge / Chrome for the browser tests", allow_module_level=True)

AUDIT_JS = r"""
(() => {
  const vw = document.documentElement.clientWidth, out = [];
  if (document.documentElement.scrollWidth > vw + 1) out.push({kind: 'page', what: 'document', by: document.documentElement.scrollWidth - vw});
  const box = (el) => el.getBoundingClientRect();
  const visible = (el) => { const r = box(el); const cs = getComputedStyle(el); return r.width > 0 && r.height > 0 && cs.visibility !== 'hidden' && cs.display !== 'none'; };
  const name = (el) => (el.id ? '#' + el.id : el.tagName.toLowerCase() + (typeof el.className === 'string' && el.className ? '.' + el.className.split(' ').filter(Boolean).slice(0, 2).join('.') : '')) + ' "' + (el.innerText || el.value || '').trim().slice(0, 40).replace(/\s+/g, ' ') + '"';
  for (const el of document.querySelectorAll('button, .btn, input, select, textarea, label, .pill, .badge, h1, h2, .alert, table, .modal, .card, img, video, figure')) {
    if (!visible(el) || el.closest('[hidden]')) continue;
    let p = el.parentElement, scroller = false;                // content inside an intentional horizontal scroller
    while (p && p !== document.body) { const cs = getComputedStyle(p); if (/(auto|scroll)/.test(cs.overflowX) && p.scrollWidth > p.clientWidth) { scroller = true; break; } p = p.parentElement; }
    if (scroller) continue;
    const r = box(el);
    if (r.right > vw + 1) { out.push({kind: 'viewport', what: name(el), by: Math.round(r.right - vw)}); continue; }
    const c = el.parentElement && el.parentElement.closest('.card, .modal, section, .topbar, .alert');
    if (c && c !== el) { const cr = box(c); if (r.right > cr.right + 2) out.push({kind: 'container', what: name(el), by: Math.round(r.right - cr.right)}); }
    if (el.matches('button, .btn, .pill, .badge') && el.scrollWidth > el.clientWidth + 2) out.push({kind: 'clipped-text', what: name(el), by: el.scrollWidth - el.clientWidth});
  }
  return JSON.stringify(out.slice(0, 20));
})()
"""
PAGES = ["/", "/inspection", "/products", "/datasets#tab=browse", "/datasets#tab=import",
         "/datasets#tab=readiness", "/annotation", "/training", "/evaluation", "/models", "/reports#tab=audit",
         "/reports#tab=records", "/settings"]
WIDTHS = (1440, 1024, 768, 390)


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    """A workspace with TWO products, each with its own versions and a (stand-in) training job."""
    import vision_platform.services.training as tr
    from test_split_grouping import _add
    from vision_platform.config import load_config
    from vision_platform.core import Platform
    from vision_platform.web import create_app
    from werkzeug.serving import make_server
    tmp = tmp_path_factory.mktemp("resp")
    mp = pytest.MonkeyPatch()
    mp.setenv("POC_PLATFORM_WORKSPACE", str(tmp / "ws"))
    p = Platform(load_config())
    kits = {}
    for name, codes in (("Alpha kit", ["A1", "A2", "A3"]), ("Beta kit", ["B1"])):
        pr = p.catalog.add_product(name)
        pid, vid = pr["id"], pr["variants"][0]["id"]
        pts = [p.catalog.create_product_packet_type(pid, c) for c in codes]
        p.catalog.create_revision(pid, vid, [{"packet_type_id": x["id"]} for x in pts])
        cls = [x["class_name"] for x in pts]
        for i in range(6):
            _add(p, tmp, pid, vid, f"{pid}_{i}.png", cls, split=("train", "train", "train", "val", "test", "train")[i], group=f"g{i}")
        kits[name] = (pid, vid)

    class Idle:                                               # training is a separate process: an idle stand-in
        pid = os.getpid()

        def poll(self):
            return None
    mp.setattr(tr.subprocess, "Popen", lambda *a, **k: Idle())
    mp.setattr(p.training, "preflight", lambda *a, **k: ([], Path(__file__)))
    for name in ("Alpha kit", "Beta kit", "Alpha kit"):
        v = p.datasets.create_version(None, name, scope=kits[name])
    job = p.training.start(v["version"], {"type": "weights", "path": __file__}, epochs=4)
    mp.undo()                                                 # only the job start uses the stand-in (not the browser)
    mp.setenv("POC_PLATFORM_WORKSPACE", str(tmp / "ws"))
    srv = make_server("127.0.0.1", port := free_port(), create_app(p), threaded=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield {"url": f"http://127.0.0.1:{port}", "p": p, "kits": kits, "job": job}
    srv.shutdown()
    mp.undo()


def _open(b, url, ctx=None, settle=1.5):
    if ctx:
        b.goto("about:blank")
        b.goto(url.split("/", 3)[0] + "//" + url.split("/", 3)[2] + "/")
        b.eval(f"localStorage.setItem('vp.context', JSON.stringify({{product_id:'{ctx[0]}', variant_id:'{ctx[1]}'}})); true")
    b.goto("about:blank")
    b.errors.clear()
    b.goto(url)
    time.sleep(settle)
    b.pump(0.3)


def _errors(b):
    return [e for e in b.errors if "favicon" not in e and "Failed to load resource" not in e]


@pytest.mark.parametrize("width", WIDTHS)
def test_every_page_fits_the_screen(env, width):
    b = Browser(width, 900)
    try:
        bad = {}
        for i, pg in enumerate(PAGES):
            _open(b, env["url"] + pg, env["kits"]["Alpha kit"] if i == 0 else None)
            res = json.loads(b.eval(AUDIT_JS))
            if res or _errors(b):
                bad[pg] = {"overflow": res, "js": _errors(b)[:3]}
        assert not bad, json.dumps(bad, indent=1)[:3000]
    finally:
        b.close()


def test_live_inspection_camera_is_sticky_on_desktop_and_stacked_on_mobile(env):
    b = Browser(1440, 560)                                     # short window: the details column must scroll
    try:
        _open(b, env["url"] + "/inspection", env["kits"]["Alpha kit"])
        b.wait("!!document.querySelector('#op-camera') && !!document.querySelector('#op-details')", 20)
        assert b.eval("getComputedStyle(document.querySelector('#op-camera')).position") == "sticky"
        # camera LEFT, details RIGHT, side by side
        assert b.eval("document.querySelector('#op-details').getBoundingClientRect().left > document.querySelector('#op-camera').getBoundingClientRect().right - 1")
        # the details column holds the long content (products, expected packets, detections, review) - not the camera
        assert b.eval("!!document.querySelector('#op-details #packets') && !!document.querySelector('#op-details #detections')")
        assert not b.eval("!!document.querySelector('#op-camera #packets')")
        # no nested scroll trap: neither column scrolls on its own, the page does
        for col in ("#op-camera", "#op-details"):
            assert b.eval(f"getComputedStyle(document.querySelector('{col}')).overflowY") in ("visible", "clip")
        b.eval("document.querySelector('#op-details').style.minHeight = '2400px'; true")   # long details
        b.pump(0.3)
        top0 = b.eval("document.querySelector('#op-camera').getBoundingClientRect().top")
        b.eval("window.scrollTo(0, 900); true")
        b.pump(0.4)
        topbar = b.eval("document.querySelector('.topbar').getBoundingClientRect().bottom")
        cam = json.loads(b.eval("JSON.stringify(document.querySelector('#op-camera').getBoundingClientRect())"))
        det = b.eval("document.querySelector('#op-details').getBoundingClientRect().top")
        assert b.eval("window.scrollY") >= 800
        assert cam["top"] >= topbar - 1 and cam["top"] <= topbar + 40, (cam, topbar, top0)  # stays under the header
        assert cam["bottom"] > 0 and det < top0 - 500                                    # details scrolled, camera did not
        assert not _errors(b), _errors(b)
    finally:
        b.close()
    for w in (768, 390):
        b = Browser(w, 800)
        try:
            _open(b, env["url"] + "/inspection", env["kits"]["Alpha kit"])
            b.wait("!!document.querySelector('#op-camera')", 20)
            assert b.eval("getComputedStyle(document.querySelector('#op-camera')).position") == "static"
            assert b.eval("document.querySelector('#op-details').getBoundingClientRect().top >= document.querySelector('#op-camera').getBoundingClientRect().bottom - 1")
            assert b.eval("document.documentElement.scrollWidth <= document.documentElement.clientWidth + 1")
        finally:
            b.close()


def _switch(b, pid, vid):
    b.eval(f"const s=document.querySelector('#ctx-product'); s.value='{pid}'; s.dispatchEvent(new Event('change')); true")
    b.pump(0.2)
    b.eval(f"const v=document.querySelector('#ctx-variant'); if (v && [...v.options].some(o => o.value === '{vid}')) {{ v.value='{vid}'; v.dispatchEvent(new Event('change')); }} true")


def test_switching_product_refreshes_every_workflow_page(env):
    a, bb = env["kits"]["Alpha kit"], env["kits"]["Beta kit"]
    b = Browser(1280, 900)
    try:
        # header: no global model / training / evaluation badges any more
        _open(b, env["url"] + "/training", a)
        assert not b.eval("!!document.querySelector('#pill-model, #pill-training, #ctx-status')")
        # Training: Alpha's job is shown with its product version label and the epochs given to the worker
        b.wait("document.querySelectorAll('#jobs tbody tr').length === 1", 20)
        assert "0/4" in b.eval("document.querySelector('#jobs').innerText")
        assert "Alpha kit v2" in b.eval("document.querySelector('#jobs').innerText + document.querySelector('#job').innerText")
        assert not b.eval("!!document.querySelector('#t-start')")                     # manual form removed
        _switch(b, *bb)
        b.wait("!document.querySelector('#jobs tbody tr') || document.querySelector('#jobs').innerText.includes('No training jobs')", 20)
        assert "Alpha" not in b.eval("document.querySelector('#jobs').innerText + document.querySelector('#job').innerText")
        assert "Alpha" not in (b.eval("document.querySelector('#page-status').textContent") or "")
        # Model Check / Model Registry / Logs: nothing of Alpha while Beta is selected
        for pg in ("/evaluation", "/models", "/reports#tab=training"):
            _open(b, env["url"] + pg, bb, settle=2)
            # (product pickers legitimately list every product: their options are not "data")
            text = b.eval("(() => { const c = document.querySelector('#content').cloneNode(true); c.querySelectorAll('select').forEach(x => x.remove()); "
                          "return c.textContent + ' ' + (document.querySelector('#page-status').hidden ? '' : document.querySelector('#page-status').textContent); })()")
            assert "Alpha" not in text, (pg, text[:600])
            assert not _errors(b), (pg, _errors(b))
        _open(b, env["url"] + "/reports#tab=training", a, settle=2)
        assert "1 training job(s) · Alpha kit" in b.eval("document.querySelector('#tj-scope').textContent")
    finally:
        b.close()
