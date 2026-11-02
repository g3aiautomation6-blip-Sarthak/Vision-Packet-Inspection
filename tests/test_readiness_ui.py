"""Real-browser test of the Readiness & versions repair flow (headless Edge / Chrome via tests/browser.py).

Readiness lists every affected image by filename -> "Open & Fix" opens exactly that image (its saved boxes loaded) in
the annotation editor -> the user relabels + saves -> the readiness check is re-run and the remaining count shown ->
"Next affected image" -> "Back to readiness" re-runs the check and shows the updated count.

Run:  python -m pytest tests/test_readiness_ui.py -q
"""
import threading

import pytest

from browser import Browser, find_browser, free_port
from test_services import make_catalog, write_images

pytestmark = pytest.mark.skipif(find_browser() is None, reason="no Edge / Chrome installed")


@pytest.fixture
def site(platform, tmp_path):
    from werkzeug.serving import make_server

    from vision_platform.web import create_app, shutdown
    p = platform
    p.cfg["readiness"]["tags_require_boxes"] = True        # this flow repairs the configured strict tag rule
    cat, a, b, pid, vid = make_catalog(p)
    own = {"product_id": pid, "variant_id": vid}           # images belong to a product (never annotated with all classes)
    good = write_images(p, tmp_path, 2, lambda i: [("PK_A", 10, 10, 60, 60)], {**own, "group": "g1", "packet_type_ids": [a["id"]]},
                        "train")
    # tagged P2 (PK_B) but the box was saved as PK_A: the real-world failure
    bad = write_images(p, tmp_path, 3, lambda i: [("PK_A", 20, 20, 90, 90)], {**own, "group": "g2", "packet_type_ids": [b["id"]]},
                       "train")
    app = create_app(p)
    port = free_port()
    srv = make_server("127.0.0.1", port, app, threaded=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    br = Browser(1500, 950)
    yield {"p": p, "url": f"http://127.0.0.1:{port}", "b": br, "bad": bad, "good": good}
    br.close()
    shutdown(app)
    srv.shutdown()


def _open(b, url, ready, timeout=60):
    b.goto("about:blank")
    b.goto(url)
    b.wait(ready, timeout)


def test_readiness_lists_opens_repairs_and_rechecks(site):
    b, p, url, bad = site["b"], site["p"], site["url"], site["bad"]
    names = {i: p.datasets.get_meta(i)["original_name"] for i in bad}
    # 1) identification: the completeness check is expanded and lists every affected image by filename
    _open(b, url + "/datasets#tab=readiness&recheck=1", "document.querySelectorAll('[data-open-fix]').length > 0")
    rep = b.eval("window.__ready.report()")
    ck = next(c for c in rep["checks"] if c["check"] == "label completeness")
    assert ck["status"] == "BLOCKED" and ck["count"] == 3 and sorted(ck["images"]) == sorted(bad)
    listed = b.eval("Array.from(document.querySelectorAll('[data-open-fix]')).map(a => a.closest('tr').querySelector('b').textContent)")
    assert sorted(listed) == sorted(names.values())
    text = b.eval("document.querySelector('[data-chk=\"label completeness\"]').textContent")
    assert "missing PK_B" in text and "labelled PK_A" in text and "3 affected" in text
    # 2) Open & Fix opens exactly that image with its saved boxes
    first = ck["images"][0]
    href = b.eval(f"document.querySelector('[data-open-fix=\"{first}\"]').getAttribute('href')")
    _open(b, url + href, "window.__annot && window.__annot.state().id && document.querySelector('#boxes select')")
    st = b.eval("window.__annot.state()")
    assert st["id"] == first and st["revision"] == 1 and [x["class_name"] for x in st["boxes"]] == ["PK_A"]
    assert st["cls"] == "PK_B"                                   # drawing class = the tagged class that lacks a box
    assert b.eval("document.querySelector('#list-count').textContent") == "3"
    assert b.eval("!document.querySelector('#back-ready').hidden && !document.querySelector('#next-affected').hidden")
    # 3) relabel + save -> backend revision 2 -> readiness re-run -> remaining count
    b.eval("(() => { const s = document.querySelector('#boxes select[data-i=\"0\"]'); s.value = 'PK_B'; s.dispatchEvent(new Event('change')); })()")
    b.click("#save")
    b.wait("/remaining/.test(document.querySelector('#ready-progress').textContent)", 60)
    msg = b.eval("document.querySelector('#ready-progress').textContent")
    assert "Fixed" in msg and "2 image(s) remaining" in msg, msg
    a = p.datasets.get_annotation(first)
    assert a["revision"] == 2 and a["boxes"][0]["class_name"] == "PK_B" and len(p.datasets.annotation_history(first)) == 1
    # 4) next affected image skips the fixed one
    b.click("#next-affected")
    b.wait(f"window.__annot.state().id && window.__annot.state().id !== '{first}'", 30)
    assert b.eval("window.__annot.state().id") in bad[1:] or b.eval("window.__annot.state().id") in ck["images"][1:]
    # 5) back to readiness -> fresh check, updated count, the fixed image is gone
    b.click("#back-ready")
    b.wait("location.pathname === '/datasets' && window.__ready && window.__ready.report() && document.querySelector('.chk')", 60)
    rep = b.eval("window.__ready.report()")
    ck2 = next(c for c in rep["checks"] if c["check"] == "label completeness")
    assert ck2["count"] == 2 and first not in ck2["images"] and rep["stale"] is False
    assert names[first] not in b.eval("document.querySelector('[data-chk=\"label completeness\"]').textContent")
    errs = [e for e in b.errors if "favicon" not in e and "Failed to load resource" not in e]
    assert not errs, errs
