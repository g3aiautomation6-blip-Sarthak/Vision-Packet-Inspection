"""Inspection API: still image, live / test video (POC2 live engine), MJPEG stream, records (daily CSV)."""
import base64
import re
from pathlib import Path

import cv2
import numpy as np
from flask import Blueprint, Response, current_app, request, send_file

from ..inspection_engine.config import engine_for_variant
from ..services import inspection_report

from .util import ApiError, body, ok, req, safe_day, safe_id, upload_files

bp = Blueprint("api_inspect", __name__, url_prefix="/api")
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def P():
    return current_app.config["VP_PLATFORM"]


def L():
    return current_app.config["VP_LIVE"]


def T():
    return current_app.config["VP_TASKS"]


def _sel(src):
    """Engine selection of a request: engine (platform | poc2), model_id (platform engine), revision (number)."""
    eng = (src.get("engine") or "platform").strip()
    mid = src.get("model_id") or None
    rev = src.get("revision") or None
    if rev not in (None, "", "active"):
        try:
            rev = int(rev)
        except (TypeError, ValueError):
            raise ApiError("revision must be a number")
    return {"engine": eng, "model_id": safe_id(mid) if mid else None, "revision": rev}


def _status_view(p, st):
    from ..engine import live_detector_mode
    rev, model = st["revision"], st["model"]
    return {"product": st["product"], "variant": st["variant"], "expected": st["expected"],
            "revision": rev and {"revision": rev["revision"], "status": rev["status"], "rules": rev["rules"],
                                 "packets": rev["packets"], "verification": rev.get("verification")},
            "model": model and {k: model.get(k) for k in ("id", "name", "version", "md5", "status")},
            "specialist": st["specialist"] and {k: st["specialist"].get(k) for k in ("id", "name", "md5")},
            "engine": st["engine"], "selection": st["selection"], "class_map": st["class_map"],
            "engine_info": st["engine_info"], "demonstration": st["demonstration"],
            "demonstration_reasons": st["demonstration_reasons"],
            "blockers": st["blockers"], "warnings": st["warnings"], "image_ready": st["image_ready"],
            "live_blockers": st["live_blockers"], "live_ready": st["live_ready"],
            "live_detector_mode": ("POC2 detector - proven pipeline (its own Detector)" if st["engine"] == "poc2"
                                   else live_detector_mode(p.cfg, model) if model else None)}


@bp.get("/inspection/engines")
def inspection_engines():
    """The engines / models / recipe revisions that can be selected for a product variant, each with its
    compatibility - so the page never offers a silent substitute."""
    from .. import engines
    p = P()
    pid, vid = safe_id(request.args.get("product_id", "")), safe_id(request.args.get("variant_id", ""))
    revs = [r for r in p.catalog.list_revisions(pid, vid) if r["status"] not in ("draft", "superseded")]
    active = p.catalog.active_revision(pid, vid)
    ref = active or (revs[-1] if revs else None)
    info = engines.poc2_info(p.cfg)
    poc2 = {"engine": "poc2", "label": "Proven POC2 Pipeline (demonstration)", "available": info["available"],
            "error": info["error"], "detector": info.get("detector"), "specialist": info.get("specialist"),
            "tracking": info.get("tracking")}
    if ref is not None and info["available"]:
        probs, cm = engines.compatibility(p.cfg, p.catalog, ref, "poc2", engines.poc2_classes(p.cfg))
        poc2.update(compatible=not probs, problems=probs, class_map=cm, checked_revision=ref["revision"])
    deployed = p.models.deployed_ids()
    models = []
    for m in p.models.list_models():
        if m.get("task_type", "detection") != "detection":
            continue
        why = p.models.compatibility(m, p.catalog.required_classes(ref), "detection") if ref else []
        last = (m.get("evaluations") or [])[-1:] or [None]
        models.append({"id": m["id"], "name": m["name"], "version": m["version"], "status": m["status"],
                       "deployed": deployed.get("detection") == m["id"], "md5": m["md5"], "compatible": not why,
                       "problems": why, "last_evaluation": last[0]})
    return ok({"engines": [poc2, {"engine": "platform", "label": "Platform-Trained Candidate", "models": models,
                                  "deployed_model_id": deployed.get("detection")}],
               "revisions": [{"revision": r["revision"], "status": r["status"]} for r in revs],
               "active_revision": active and active["revision"]})


def _packets_view(p, st):
    rev = st and st["revision"]
    placement = (st or {}).get("placement") or {}
    packets = []
    for x in (rev or {}).get("packets", []):
        pt = p.catalog.packet_type_by_class(x["class_name"]) or {}
        packets.append({"slot": x["slot"], "name": pt.get("name") or x["class_name"], "class_name": x["class_name"],
                        "qty": x.get("expected_qty", 1), "optional": x.get("required") is False,
                        "hidden_after_placement": (placement.get(x["class_name"]) or {}).get("mode") ==
                        "hidden_after_placement"})
    return packets


def _resolved_view(p, pid, vid):
    """Operator view of the automatic configuration: plain status + packets; technical facts under `advanced`."""
    r = p.inspection.resolve(pid, vid)
    st = r["status"]
    prod, var = p.catalog.get_variant(pid, vid)
    rev = st and st["revision"]
    packets = _packets_view(p, st)
    adv = None
    if st is not None:
        model = st["model"] or {}
        adv = {"source": r["source"], "engine": st["engine"], "model": {k: model.get(k) for k in ("id", "name", "version", "md5", "status")},
               "revision": rev and {"revision": rev["revision"], "status": rev["status"]},
               "specialist": st["specialist"] and {k: st["specialist"].get(k) for k in ("name", "md5")},
               "demonstration_reasons": st["demonstration_reasons"], "warnings": st["warnings"],
               "class_map": st["class_map"], "assignment": var.get("inspection_assignment")}
    model_problems = ("the selected model is not compatible", "POC2 engine is not compatible", "the deployed model's weights",
                      "the recipe needs the POC2", "no approved", "POC2 detector weights", "POC2 engine unavailable")
    checks = {"configuration_valid": bool(rev) and rev["status"] not in ("draft", "superseded") and
              not any("revision" in x for x in r["problems"]),
              "model_compatible": bool(st and st["model"]) and not any(x.startswith(model_problems) for x in r["problems"]),
              "ready": r["ready"]}
    return {"product": {"id": prod["id"], "name": prod["name"]}, "variant": {"id": var["id"], "name": var["name"]},
            "ready": r["ready"], "message": r["message"], "problems": r["problems"], "checks": checks,
            "rules": rev and rev.get("rules"),
            "demonstration": bool(st and st["demonstration"]), "packets": packets, "selection": r["selection"],
            "engine_v2": engine_for_variant(P().cfg, pid, vid) == "v2",
            "advanced": adv}


@bp.get("/inspection/resolve")
def inspection_resolve():
    """The configuration the operator's inspection of a variant runs - resolved, never chosen by the operator."""
    return ok(_resolved_view(P(), safe_id(request.args.get("product_id", "")),
                             safe_id(request.args.get("variant_id", ""))))


def _profiles_view(p, pid, vid):
    from ..inspection_engine import profiles
    variant = f"{pid}/{vid}"
    dep, _ = p.inspection.deployed_for(pid, vid)
    act = profiles.active(p.cfg, p.ws.root, variant, dep and dep["id"])
    out = []
    for x in profiles.list_profiles(p.cfg, variant):
        try:
            m = p.models.get_model(x["model_id"])
            model = {"id": m["id"], "name": m["name"], "version": m["version"], "status": m["status"]}
        except Exception:
            model = {"id": x["model_id"], "missing": True}
        out.append({"id": x["id"], "label": x.get("label") or x["id"], "model": model,
                    "classifier": x.get("classifier"), "note": x.get("note", "")})
    return {"profiles": out, "active": act and act["id"], "deployed_model_id": dep and dep["id"]}


@bp.get("/inspection/profiles")
def inspection_profiles():
    """Detector + classifier pairs this variant may run (inspection page dropdown) and the active one."""
    return ok(_profiles_view(P(), safe_id(request.args.get("product_id", "")),
                             safe_id(request.args.get("variant_id", ""))))


@bp.post("/inspection/profiles/select")
def inspection_profile_select():
    """Choose a profile: deploys its model to the variant (validated + audited) and its classifier; closes an open
    live session so the next start loads the new pair. Refused while the camera / a cycle is running."""
    from ..inspection_engine import profiles
    from ..storage import current_user, now_iso
    d = body()
    pid, vid = safe_id(req(d, "product_id")), safe_id(req(d, "variant_id"))
    p = P()
    prof = next((x for x in profiles.list_profiles(p.cfg, f"{pid}/{vid}") if x["id"] == d.get("profile_id")), None)
    if prof is None:
        raise ApiError("unknown profile for this product")
    s = L().session
    if s is not None and getattr(s, "source_running", False):
        raise ApiError("stop the camera before switching the model", status=409, code="conflict")
    reason = f"inspection page: profile '{prof.get('label') or prof['id']}'"
    dep, _ = p.inspection.deployed_for(pid, vid)
    if not dep or dep["id"] != prof["model_id"]:
        p.inspection.deploy(prof["model_id"], pid, vid, reason)
    profiles.set_active(p.ws.root, f"{pid}/{vid}", prof, current_user(), now_iso(), reason)
    p.ws.audit("inspection.profile", prof["id"], product=f"{pid}/{vid}", model=prof["model_id"],
               classifier=prof.get("classifier"))
    if s is not None:
        L().close()
    return ok(_profiles_view(p, pid, vid))


@bp.get("/inspection/cycle-time")
def inspection_cycle_time():
    """The operator's cycle time limit for this variant (0 = none)."""
    from ..inspection_engine import cycle_time
    variant = f"{safe_id(request.args.get('product_id', ''))}/{safe_id(request.args.get('variant_id', ''))}"
    return ok({"seconds": cycle_time.get(P().ws.root, variant), "max": cycle_time.MAX_S})


@bp.post("/inspection/cycle-time")
def inspection_cycle_time_set():
    """Set the cycle time limit (seconds, 0 = none): all required packets must be confirmed within it, else FAIL.
    Applies from the next cycle (also in an open live session)."""
    from ..inspection_engine import cycle_time
    from ..storage import current_user, now_iso
    d = body()
    pid, vid = safe_id(req(d, "product_id")), safe_id(req(d, "variant_id"))
    p = P()
    try:
        s = cycle_time.set(p.ws.root, f"{pid}/{vid}", d.get("seconds"), current_user(), now_iso())
    except ValueError as e:
        raise ApiError(str(e))
    p.ws.audit("inspection.cycle_time", f"{pid}/{vid}", seconds=s)
    sess = L().session
    if sess is not None and hasattr(sess, "engine") and not getattr(sess, "candidate", False) and \
            (sess.st["product"]["id"], sess.st["variant"]["id"]) == (pid, vid):
        sess.engine.cycle_time_s = s
    return ok({"seconds": s, "max": cycle_time.MAX_S})


@bp.get("/inspection/variants")
def inspection_variants():
    """Every product variant with its inspection readiness (operator product list)."""
    p = P()
    out = []
    for prod, var in p.catalog.variants():
        try:
            r = _resolved_view(p, prod["id"], var["id"])
            out.append({k: r[k] for k in ("product", "variant", "ready", "message", "demonstration")} |
                       {"packets": len(r["packets"])})
        except Exception as e:                    # one broken variant never hides the others
            out.append({"product": {"id": prod["id"], "name": prod["name"]},
                        "variant": {"id": var["id"], "name": var["name"]}, "ready": False,
                        "message": f"configuration error: {e}", "demonstration": False, "packets": 0})
    return ok(out)


@bp.put("/products/<pid>/variants/<vid>/inspection-assignment")
def inspection_assignment(pid, vid):
    """Technical staff: assign (validated) or clear the variant's inspection configuration, with a reason."""
    d = body()
    reason = req(d, "reason")
    if d.get("clear"):
        P().inspection.assign_configuration(safe_id(pid), safe_id(vid), None, reason)
    else:
        sel = _sel(d)
        if sel["revision"] is None:
            raise ApiError("choose the recipe revision")
        P().inspection.assign_configuration(safe_id(pid), safe_id(vid), sel, reason)
    return ok(_resolved_view(P(), safe_id(pid), safe_id(vid)))


@bp.post("/engines/poc2/import-products")
def poc2_import_products():
    """Create / update product configurations from POC2's own product table (explicit, reasoned, idempotent)."""
    from .. import engines
    from ..services.inspection import InspectionUnavailable
    d = body()
    p = P()
    try:
        rep = engines.import_poc2_products(p, req(d, "reason"), d.get("products") or None)
    except engines.EngineError as e:
        raise ApiError(str(e))
    for r in rep:                                  # opt-in: the proven pipeline becomes the variant's configuration
        r["assigned"] = None
        if not d.get("assign"):
            continue
        _, var = p.catalog.get_variant(r["product_id"], r["variant_id"])
        if var.get("inspection_assignment"):
            r["assigned"] = "kept the existing assignment"
            continue
        try:
            p.inspection.assign_configuration(r["product_id"], r["variant_id"],
                                              {"engine": "poc2", "revision": r["revision"]}, d["reason"])
            r["assigned"] = f"POC2 pipeline with recipe r{r['revision']}"
        except InspectionUnavailable as e:
            r["assigned"] = f"not assigned: {e}"
    return ok(rep)


@bp.post("/engines/poc2/import-data")
def poc2_import_data():
    """Bring the legacy annotated detector dataset into the products' datasets (background task; dry_run = report)."""
    from .. import engines
    d = body()
    reason = req(d, "reason")
    p = P()
    t = T().start("import", "Import annotated product images", engines.import_poc2_dataset, p, reason,
                  dry_run=bool(d.get("dry_run")))
    return ok(t.to_dict(), 202)


@bp.get("/inspection/task-status")
def task_status():
    p = P()
    st = p.inspection.task_status(safe_id(request.args.get("product_id", "")),
                                  safe_id(request.args.get("variant_id", "")), _sel(request.args))
    return ok(_status_view(p, st))


@bp.post("/inspection/image")
def inspect_image():
    f = request.files.get("image")
    if f is None:
        raise ApiError("attach an image file")
    if Path(f.filename or "").suffix.lower() not in IMAGE_EXT:
        raise ApiError("unsupported image type (jpg, png, bmp)")
    data = np.frombuffer(f.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise ApiError("the file is empty or not a decodable image", status=422, code="unreadable")
    pid, vid = safe_id(request.form.get("product_id", "")), safe_id(request.form.get("variant_id", ""))
    if request.form.get("configuration") == "auto":
        r = P().inspection.resolve(pid, vid)
        if not r["ready"]:
            raise ApiError(r["message"], status=409, code="unavailable")
        sel = r["selection"]
    else:
        sel = _sel(request.form)
    res = P().inspection.inspect_image(pid, vid, img, re.sub(r"[^\w.\- ]", "_", f.filename or "image")[:120], sel=sel)
    ann = res.pop("annotated")
    h, w = ann.shape[:2]
    if w > 1600:
        ann = cv2.resize(ann, (1600, int(h * 1600 / w)), interpolation=cv2.INTER_AREA)
    okk, buf = cv2.imencode(".jpg", ann, [cv2.IMWRITE_JPEG_QUALITY, 85])
    res["annotated_jpeg"] = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
    res["image_size"] = [w, h]
    return ok(res)


# ==================================================================== live
@bp.get("/live/state")
def live_state():
    from .build import code_outdated
    return ok({**L().state(), "code_outdated": code_outdated()})


@bp.post("/live/open")
def live_open():
    d = body()
    pid, vid = safe_id(req(d, "product_id")), safe_id(req(d, "variant_id"))
    if d.get("mode") == "candidate_test":         # technical: an explicitly chosen candidate, test output only
        if d.get("configuration") == "auto":
            raise ApiError("a candidate test is never the resolved (production) configuration")
        sel = _candidate_sel(d)
    elif d.get("configuration") == "auto":          # operator: the resolved configuration, never a substitute
        r = P().inspection.resolve(pid, vid)
        if not r["ready"]:
            raise ApiError(r["message"], status=409, code="unavailable")
        sel = r["selection"]
    else:
        sel = _sel(d)
    s = L().session
    if s is not None:
        same = (s.st["product"]["id"], s.st["variant"]["id"]) == (pid, vid) and             {k: s.st["selection"].get(k) for k in ("engine", "model_id", "revision", "verification_calibration", "diagnostic_frames")} ==             {k: bool(sel.get(k)) if k == "diagnostic_frames" else sel.get(k) for k in ("engine", "model_id", "revision", "verification_calibration", "diagnostic_frames")} and             bool(s.st.get("candidate_test")) == (sel.get("source") == "candidate_test")
        # a running session is reused only while its configuration is unchanged (packets, rules, placement, model)
        if same and d.get("reuse") and getattr(s, "fingerprint", None) !=                 P().inspection.config_fingerprint(P().inspection.task_status(pid, vid, sel)):
            raise ApiError("the inspection configuration changed since the engine was loaded - reload it",
                           status=409, code="conflict")
        if same and d.get("reuse"):
            return ok({"reused": True, "state": L().state()})
        raise ApiError("a live session is already open - close it first", status=409, code="conflict")
    t = T().start("live_open", "Load live engine", L().open, pid, vid, sel, summarize=lambda s: {"open": s["open"]})
    return ok(t.to_dict(), 202)


def _candidate_sel(src):
    rev = src.get("revision")
    if rev not in (None, "", "active"):
        try:
            rev = int(rev)
        except (TypeError, ValueError):
            raise ApiError("revision must be a number")
    cal = src.get("verification_calibration") or None
    diag = src.get("diagnostic_frames")
    return {"engine": "platform", "model_id": safe_id(req(src, "model_id")), "revision": rev,
            "source": "candidate_test", "verification_calibration": safe_id(cal) if cal else None,
            "diagnostic_frames": diag is True or str(diag).lower() in ("1", "true", "yes", "on")}


@bp.get("/inspection/candidate-test")
def candidate_check():
    """Can model X be TESTED live on product variant Y (labelled test output, production untouched)? Same checks as
    any inspection: model / recipe compatibility, recipe status, model not rejected."""
    p = P()
    pid, vid = safe_id(request.args.get("product_id", "")), safe_id(request.args.get("variant_id", ""))
    st = p.inspection.task_status(pid, vid, _candidate_sel(request.args))
    m = st["model"] or {}
    msg = (f"CANDIDATE TEST — {m.get('name')} v{m.get('version')} ({m.get('status')}): test output only, never a "
           "production decision" if st["live_ready"] else "This candidate cannot be tested: " + "; ".join(st["live_blockers"]))
    return ok({"ready": st["live_ready"], "blockers": st["live_blockers"], "notes": st["demonstration_reasons"],
               "candidate": True, "demonstration": True, "message": msg, "problems": st["live_blockers"],
               "packets": _packets_view(p, st), "rules": st["revision"] and st["revision"].get("rules"),
               "advanced": {"source": "candidate_test", "engine": "platform",
                            "model": {k: m.get(k) for k in ("id", "name", "version", "md5", "status")},
                            "revision": st["revision"] and {"revision": st["revision"]["revision"],
                                                            "status": st["revision"]["status"]},
                            "specialist": None, "demonstration_reasons": st["demonstration_reasons"],
                            "warnings": st["warnings"], "class_map": st["class_map"], "assignment": None},
               "product": st["product"], "variant": st["variant"],
               "revision": st["revision"] and {"revision": st["revision"]["revision"], "status": st["revision"]["status"]},
               "model": {k: m.get(k) for k in ("id", "name", "version", "status")},
               "verification": st.get("pipeline") or (st.get("verification") or {}).get("mode", "YOLO only"),
               "verification_note": (st.get("verification") or {}).get("note")})


@bp.get("/inspection/candidate-test/verifiers")
def candidate_verifiers():
    """Calibrated classifiers of a product variant that can join a candidate test of detection model X (their
    calibration was made for X). Not approved / not active - test use only."""
    p = P()
    pid, vid, mid = (safe_id(request.args.get(k, "")) for k in ("product_id", "variant_id", "model_id"))
    out = []
    for f in sorted((p.verification.dir / "calibrations").glob("cal_*.json"), reverse=True):
        c = p.verification.get_calibration(f.stem)
        if not c or (c["product_id"], c["variant_id"]) != (pid, vid) or c["detection_model_id"] != mid:
            continue
        try:
            x = p.specialists.get(c["classifier_id"])
        except Exception:
            continue
        if x["status"] == "rejected":
            continue
        out.append({"calibration_id": c["id"], "classifier": x["name"], "status": x["status"], "at": c["created_at"],
                    "samples": c["samples"], "sufficient": c["sufficient"]})
    return ok(out)


@bp.get("/models/<mid>/test-targets")
def candidate_targets(mid):
    """Product variants a model could be tested on - compatibility is computed, never overridden."""
    p = P()
    m = p.models.get_model(safe_id(mid))
    out = []
    for prod in p.catalog.list_products():
        for v in prod["variants"]:
            why = p.models.compatibility(m, p.catalog.variant_classes(prod["id"], v["id"]), m.get("task_type"))
            out.append({"product_id": prod["id"], "variant_id": v["id"], "label": p.catalog.variant_label(prod["id"], v["id"]),
                        "compatible": not why, "reasons": why})
    return ok(out)


@bp.post("/live/source")
def live_source():
    d = body()
    kind = req(d, "type", choices={"camera", "recorded", "upload"})
    p = P()
    if kind == "camera":
        return ok(L().start_source(camera_index=req(d, "camera_index", int, False,
                                                    int(p.cfg["camera"]["default_index"]), lo=0, hi=9)))
    if kind == "recorded":
        v = p.datasets.get_video(safe_id(req(d, "video_id")))
        return ok(L().start_source(video_path=p.datasets.video_path(v["id"]), label=v["original_name"]))
    root, k, files = upload_files(req(d, "upload_id"))
    if k != "video" or len(files) != 1:
        raise ApiError("upload exactly one video file")
    return ok(L().start_source(video_path=files[0], label=files[0].name))


@bp.post("/live/stop-source")
def live_stop_source():
    return ok(L().stop_source())


def _live():
    s = L().session
    if s is None:
        raise ApiError("no live session - open the live engine first", status=409, code="conflict")
    return s


@bp.post("/live/record/start")
def live_record_start():
    """Record what the model receives (for a hand-held / placed validation set of the real camera path)."""
    from ..services.inspection import InspectionUnavailable
    d = body()
    try:
        return ok(_live().start_recording(d.get("condition") or "hand-held",
                                          req(d, "every_s", float, False, 0.33, lo=0.05, hi=10),
                                          req(d, "max_frames", int, False, 300, lo=1, hi=2000), str(d.get("note") or "")))
    except InspectionUnavailable as e:
        raise ApiError(str(e), status=409, code="conflict")


@bp.post("/live/record/stop")
def live_record_stop():
    from ..services.inspection import InspectionUnavailable
    try:
        return ok(_live().stop_recording(keep=bool(body().get("keep", True))))
    except InspectionUnavailable as e:
        raise ApiError(str(e), status=409, code="conflict")


@bp.post("/live/start")
def live_start():
    _live().start_inspection()
    return ok(L().state())


@bp.post("/live/finish")
def live_finish():
    _live().finish()
    return ok(L().state())


@bp.post("/live/next")
def live_next():
    _live().next_cycle()
    return ok(L().state())


@bp.get("/live/review")
def live_review():
    """The last finished cycle: tracks, automatic corrections, model result and the operator's review (if any)."""
    return ok(_live().review_state())


@bp.post("/live/review")
def live_review_apply():
    """The operator's decisions {track id: {action: confirm | correct | reject | review, class}} -> reviewed result,
    stored with the inspection records as a person's decision."""
    from ..services.inspection import InspectionUnavailable
    d = body()
    dec = d.get("decisions")
    if not isinstance(dec, dict):
        raise ApiError("decisions must be an object {track id: {action, class}}")
    try:
        return ok(_live().apply_review(dec))
    except InspectionUnavailable as e:
        raise ApiError(str(e))


@bp.post("/live/review/annotation")
def live_review_annotation():
    """Explicit: save the reviewed cycle frame with the reviewed boxes as a new image of this product's dataset."""
    from ..services.inspection import InspectionUnavailable
    try:
        return ok(_live().save_review_annotation())
    except InspectionUnavailable as e:
        raise ApiError(str(e))


@bp.get("/tracking-settings")
def tracking_settings():
    """Per-recipe detection / ByteTrack / IoU settings: unit, meaning, range and the engine default."""
    from .. import tracking_settings as TS
    from ..engine import _ensure_path
    p = P()
    eng = None
    try:
        _ensure_path(p.cfg)
        from packet_vision.config import load_config
        eng = load_config()
    except Exception:
        pass
    return ok(TS.schema(eng))


@bp.post("/live/close")
def live_close():
    L().close()
    return ok(L().state())


# ==================================================================== WebRTC transport (web/rtc.py)
@bp.post("/rtc/offer")
def rtc_offer():
    from .rtc import RtcError
    d = body()
    if not isinstance(d.get("sdp"), str) or d.get("type") != "offer":
        raise ApiError("expected {sdp, type: 'offer'}")
    try:
        return ok(L().rtc.offer(d["sdp"], "offer", req(d, "kind", choices={"camera", "video"}),
                                takeover=bool(d.get("takeover"))))
    except RtcError as e:
        raise ApiError(str(e), status=409, code="camera_busy" if "another window" in str(e) else "unavailable")


@bp.post("/rtc/close")
def rtc_close():
    L().rtc.close(str(body().get("reason") or "stopped")[:80])
    return ok(L().rtc.state())


@bp.get("/rtc/state")
def rtc_state():
    return ok(L().rtc.state())


@bp.get("/live/transport")
def live_transport():
    return ok(L().transport())


@bp.post("/live/browser-camera/start")
def live_browser_camera_start():
    from .live import CameraBusy
    try:
        return ok(L().browser_camera_start())
    except CameraBusy as e:
        raise ApiError(str(e), status=409, code="camera_busy")
    except RuntimeError as e:
        raise ApiError(str(e), status=409, code="conflict")


@bp.post("/live/frame")
def live_frame():
    """Body: one JPEG of the browser camera (local mode). 204 - the verdict comes from /api/live/state as always."""
    data = request.get_data(cache=False)
    if not data or len(data) > 20 * 2 ** 20:
        raise ApiError("expected one JPEG camera frame")
    try:
        L().browser_frame(data)
    except RuntimeError as e:
        raise ApiError(str(e), status=409, code="conflict")
    except ValueError as e:
        raise ApiError(str(e))
    return Response(status=204)


@bp.get("/live/stream")
def live_stream():
    if L().session is None:
        raise ApiError("no live session", status=409, code="conflict")
    return Response(L().stream(), mimetype="multipart/x-mixed-replace; boundary=frame",
                    headers={"Cache-Control": "no-store"})


# ==================================================================== inspection history + its reports
def _history_filters():
    a = request.args
    f = {"date_from": safe_day(a["from"]) if a.get("from") else None, "date_to": safe_day(a["to"]) if a.get("to") else None,
         "product_id": safe_id(a["product_id"]) if a.get("product_id") else None,
         "variant_id": safe_id(a["variant_id"]) if a.get("variant_id") else None,
         "result": req(a, "result", required=False, default=None, choices={"PASS", "FAIL", "OTHER"}) if a.get("result") else None}
    if f["date_from"] and f["date_to"] and f["date_from"] > f["date_to"]:
        raise ApiError("the start date is after the end date", code="invalid_field")
    return f


@bp.get("/history")
def history():
    """Every inspection of the period (all engines), newest first. summary and packets cover all of them."""
    rows = inspection_report.collect(P(), **_history_filters())
    lim = req(request.args, "limit", int, False, 500, lo=1, hi=5000)
    return ok({"summary": inspection_report.summary(rows), "total": len(rows), "packets": inspection_report.packet_names(rows),
               "rows": rows[::-1][:lim]})


@bp.get("/history/export")
def history_export():
    """The period's report, as shown on Logs & Reports: format=xlsx (formatted report) or csv (one plain table)."""
    fmt = req(request.args, "format", required=False, default="xlsx", choices={"xlsx", "csv"})
    f = _history_filters()
    rows = inspection_report.collect(P(), **f)
    product = P().catalog.get_product(f["product_id"])["name"] if f["product_id"] else None
    a, b = f["date_from"] or (rows[0]["date"] if rows else "all"), f["date_to"] or (rows[-1]["date"] if rows else "all")
    tag = "_".join(x for x in ("Inspection_Report", product, a if a == b else f"{a}_to_{b}", f["result"]) if x)
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", tag)
    if fmt == "csv":
        return Response(inspection_report.csv_bytes(rows), mimetype="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{name}.csv"'})
    return Response(inspection_report.xlsx_bytes(rows, f["date_from"], f["date_to"], product, f["result"]),
                    mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition": f'attachment; filename="{name}.xlsx"'})


# ==================================================================== records
@bp.get("/records")
def records():
    p = P()
    day = safe_day(request.args.get("day"))
    return ok({"day": day, "rows": p.inspection.read_records(day, limit=req(request.args, "limit", int, False, 500,
                                                                             lo=1, hi=5000))})


@bp.get("/records/days")
def record_days():
    d = P().inspection.records_dir
    days = sorted((x.name for x in d.iterdir() if x.is_dir() and re.fullmatch(r"\d{4}-\d{2}-\d{2}", x.name)),
                  reverse=True) if d.exists() else []
    return ok(days)


@bp.get("/records/export")
def records_export():
    """The day's CSV file exactly as written (platform records or the POC2 engine's own log)."""
    day = safe_day(request.args.get("day"))
    which = req(request.args, "file", required=False, default="inspection_records.csv",
                choices={"inspection_records.csv", "inspection_records_v2.csv", "inspection_log.csv", "track_log.csv"})
    f = P().inspection.records_dir / day / which
    if not f.exists():
        raise ApiError(f"no {which} for {day}", status=404, code="not_found")
    return send_file(f, mimetype="text/csv", as_attachment=True, download_name=f"{day}_{which}")
