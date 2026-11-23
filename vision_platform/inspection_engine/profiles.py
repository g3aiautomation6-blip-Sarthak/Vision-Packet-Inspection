"""Detection profiles: named (detector model + look-alike classifier) pairs a variant may run, chosen from a dropdown on
the inspection page (platform_config.yaml inspection_engine.profiles["product/variant"]).

Choosing a profile = Model Registry -> Deploy of its model to the variant (validated, audited, kept in the deployment
history) + its classifier as the variant's look-alike classifier. The choice is stored in
workspace/inspection_engine/active_profiles.json and survives restarts. A variant without profiles is unaffected.
"""
from __future__ import annotations

import json
from pathlib import Path

FILE = Path("inspection_engine") / "active_profiles.json"


def list_profiles(cfg, variant):
    return list((((cfg or {}).get("inspection_engine") or {}).get("profiles") or {}).get(variant) or [])


def _store(ws_root):
    f = Path(ws_root) / FILE
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def active(cfg, ws_root, variant, deployed_model_id=None):
    """The variant's chosen profile; with no stored choice, the first profile of the deployed model (or None)."""
    profs = list_profiles(cfg, variant)
    if not profs:
        return None
    pid = (_store(ws_root).get(variant) or {}).get("profile_id")
    p = next((x for x in profs if x["id"] == pid), None)
    if p is not None and (deployed_model_id is None or p["model_id"] == deployed_model_id):
        return p
    return next((x for x in profs if x["model_id"] == deployed_model_id), None)


def set_active(ws_root, variant, profile, by, at, reason=""):
    f = Path(ws_root) / FILE
    data = _store(ws_root)
    hist = data.get("_history") or []
    hist.append({"variant": variant, "profile_id": profile["id"], "model_id": profile["model_id"],
                 "classifier": profile.get("classifier"), "by": by, "at": at, "reason": reason})
    data[variant] = {"profile_id": profile["id"], "by": by, "at": at}
    data["_history"] = hist[-200:]
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(f)


def apply(ecfg, profile):
    """Engine config with the profile's look-alike classifier (checkpoint file or ONNX folder)."""
    if profile and profile.get("classifier"):
        ecfg["recognition"]["lookalike_classifier"]["checkpoint"] = profile["classifier"]
    return ecfg
