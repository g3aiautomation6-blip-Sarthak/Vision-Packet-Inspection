"""Expected-packets panel of Live Inspection, in a real browser (headless Edge / Chrome via tests/browser.py).

Regression for "Detections confirmed P1-P6, verdict PASS, but every expected packet shows Waiting": the panel took the
packet status from an optional per-packet field and showed "Waiting" when it was absent (here: a server started before
the update sent verdicts without it). The panel's row is now derived from the VERDICT itself (its confirmed counts /
missing / duplicates / uncertain) - a PASS can never be shown next to a required packet that is not OK - and the page
warns when the running server is older than the code on disk.

Run:  python -m pytest tests/test_expected_packets_ui.py -q
"""
import json
import threading

import pytest

from browser import Browser, find_browser, free_port

pytestmark = pytest.mark.skipif(find_browser() is None, reason="no Edge / Chrome installed")


@pytest.fixture
def site(platform):
    from werkzeug.serving import make_server

    from vision_platform.web import create_app, shutdown
    app = create_app(platform)
    port = free_port()
    srv = make_server("127.0.0.1", port, app, threaded=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    br = Browser(1200, 900)
    br.goto(f"http://127.0.0.1:{port}/inspection")
    br.wait("document.querySelector('#op-product') !== null", 60)
    yield {"b": br, "url": f"http://127.0.0.1:{port}", "app": app}
    br.close()
    shutdown(app)
    srv.shutdown()


# any product: generic slots / classes / quantities (nothing of the 3.6 kW recipe is assumed)
PACKETS = [{"slot": f"S{k}", "class_name": c, "qty": q} for k, (c, q) in
           enumerate([("P1_x", 1), ("P2_x", 1), ("P3_x", 2), ("P4_x", 1), ("P5_x", 1), ("HID_x", 1)], 1)]


def rows(site, verdict, done):
    js = (f"import('/static/js/inspection.js').then(m => JSON.stringify({json.dumps(PACKETS)}"
          f".map(p => m.expectedPacketRow(p, {json.dumps(verdict)}, {str(done).lower()}))))")
    return {p["class_name"]: r for p, r in zip(PACKETS, json.loads(site["b"].eval(js)))}


def test_pass_shows_every_required_packet_ok_even_without_packet_states(site):
    detected = {p["class_name"]: p["qty"] for p in PACKETS}
    # the exact shape that produced the bug: a PASS verdict from a server that sends no packet_states
    r = rows(site, {"result": "PASS", "detected": detected, "missing": {}, "uncertain": {}}, True)
    assert all(x["text"] == "OK" and x["n"] == p["qty"] for p, x in zip(PACKETS, r.values())), r
    # with packet_states (current server) the result is the same
    ps = {c: {"state": "OK", "count": n} for c, n in detected.items()}
    r2 = rows(site, {"result": "PASS", "detected": detected, "packet_states": ps}, True)
    assert r2 == r


def test_statuses_follow_the_verdict(site):
    v = {"result": "FAIL", "detected": {"P1_x": 1, "P2_x": 2, "P3_x": 1},
         "missing": {"P4_x": 1}, "uncertain": {"P5_x": 1}, "unverifiable": {},
         "packet_states": {"P3_x": {"state": "CONFIRMING"}, "HID_x": {"state": "CONFIRMING"}}}
    r = rows(site, v, True)
    assert (r["P1_x"]["text"], r["P1_x"]["n"]) == ("OK", 1)
    assert (r["P2_x"]["text"], r["P2_x"]["n"]) == ("Duplicate", 2)
    assert (r["P3_x"]["text"], r["P3_x"]["n"]) == ("Confirming…", 1)            # 1 of 2 confirmed, 2nd confirming
    assert r["P4_x"]["text"] == "Missing" and r["P5_x"]["text"] == "Uncertain"
    assert r["HID_x"]["text"] == "Confirming…"
    mid = rows(site, {"detected": {}, "missing": {"P4_x": 1}}, False)            # cycle still running
    assert mid["P4_x"]["text"] == "Waiting" and mid["P1_x"]["n"] == 0             # nothing is "Missing" yet


def test_no_pass_with_waiting_rows_for_any_verdict(site):
    for detected in ({c["class_name"]: c["qty"] for c in PACKETS},
                     {c["class_name"]: c["qty"] + 1 for c in PACKETS[:1]} | {c["class_name"]: c["qty"] for c in PACKETS[1:]}):
        r = rows(site, {"result": "PASS", "detected": detected}, True)
        assert not [k for k, x in r.items() if x["text"] == "Waiting"]


def test_live_state_reports_an_outdated_server(site, monkeypatch):
    from vision_platform.web import build
    b = site["b"]
    st = json.loads(b.eval("fetch('/api/live/state', {headers: {'X-VP-Request': '1'}}).then(r => r.text())"))
    assert st["data"]["code_outdated"] is False
    monkeypatch.setattr(build, "STARTED", (0.0, 0))                                  # as if started before an update
    monkeypatch.setitem(build._cache, "t", 0.0)
    st = json.loads(b.eval("fetch('/api/live/state', {headers: {'X-VP-Request': '1'}}).then(r => r.text())"))
    assert st["data"]["code_outdated"] is True
