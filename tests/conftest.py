import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: real-model end-to-end tests (POC2 model + data, CPU training)")


@pytest.fixture
def platform(tmp_path, monkeypatch):
    """A Platform on an empty temporary workspace."""
    monkeypatch.setenv("POC_PLATFORM_WORKSPACE", str(tmp_path / "ws"))
    from vision_platform.config import load_config
    from vision_platform.core import Platform
    cfg = load_config(readiness={"min_train_instances_per_class": 3, "min_val_instances_per_class": 1,
                                 "min_images_per_variant": 2, "min_images_per_new_appearance": 2},
                      acceptance={"min_eval_instances_per_class": 2},
                      evidence={"min_heldout_instances_per_class": 2, "min_heldout_instances_high_risk": 3})
    return Platform(cfg)


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Failure classification (informational - outcomes are never changed and nothing is skipped): functional
    failures vs resource exhaustion / timeouts / environment problems (services/resources.classify_failure)."""
    reps = terminalreporter.stats.get("failed", []) + terminalreporter.stats.get("error", [])
    if not reps:
        return
    from vision_platform.services.resources import classify_failure
    out = {}
    for r in reps:
        txt = str(r.longrepr) + chr(10) + chr(10).join(c for _, c in getattr(r, "sections", []))
        out.setdefault(classify_failure(txt, min_ai_fps=10), []).append(r.nodeid)
    terminalreporter.write_sep("-", "failure classification (informational)")
    for kind in ("functional", "resource", "timeout", "environment"):
        for n in out.get(kind, []):
            terminalreporter.write_line(f"{kind:12s} {n}")


def own(cat, pid, *pts, reason="test: packet types of this product"):
    """Packet types belong to ONE product: assign the owner of unowned test packet types, or - when another product
    already owns one - share it EXPLICITLY (recorded), exactly as an operator would have to. Returns the types."""
    out = []
    for pt in pts:
        ptid = pt["id"] if isinstance(pt, dict) else pt
        cur = cat.get_packet_type(ptid)
        if not cur.get("product_id"):
            cur = cat.assign_owner(ptid, pid, reason)
        elif cur["product_id"] != pid and pid not in (cur.get("shared_with") or []):
            cur = cat.share_packet_type(ptid, pid, reason)
        out.append(cur)
    return out
