"""Catalog API: products, variants, recipe revisions, packet types + appearance revisions, model classes."""
from flask import Blueprint, current_app

from ..services.catalog import CHANGE_TYPES
from ..services.evaluation import outcome_of
from .util import ApiError, body, ok, req, safe_id

bp = Blueprint("api_catalog", __name__, url_prefix="/api")


def P():
    return current_app.config["VP_PLATFORM"]


def _variant_view(p, prod, var, model):
    st = p.workflow.variant_status(prod, var, model)
    revs = p.catalog.list_revisions(prod["id"], var["id"])
    return {**var, "status": {k: st[k] for k in ("next_step", "level", "images", "model_supports_active")},
            "needs": st["needs"], "active_revision": st["active"] and st["active"]["revision"],
            "revisions": [{k: r[k] for k in ("revision", "status", "change_type", "note", "created_at")} |
                          {"created_by": r.get("created_by"), "verified_with": (r.get("verification") or {}).get("model_id")}
                          for r in reversed(revs)]}


@bp.get("/catalog/meta")
def meta():
    from ..services.catalog import AUTO_FINISH_CHOICES, CLASS_KINDS, DEFAULT_RULES
    return ok({"change_types": CHANGE_TYPES, "auto_finish_choices": AUTO_FINISH_CHOICES, "class_kinds": CLASS_KINDS,
               "default_rules": DEFAULT_RULES})


@bp.get("/products")
def products():
    p = P()
    model = p.models.deployed_model()
    return ok([{**prod, "variants": [_variant_view(p, prod, v, model) for v in prod["variants"]]}
               for prod in p.catalog.list_products()])


@bp.post("/products")
def product_add():
    d = body()
    return ok(P().catalog.add_product(req(d, "name"), req(d, "code", required=False, default=""),
                                      req(d, "description", required=False, default=""),
                                      req(d, "variant_name", required=False, default="Standard")), 201)


@bp.put("/products/<pid>")
def product_update(pid):
    d = body()
    return ok(P().catalog.update_product(safe_id(pid), req(d, "name", required=False), None,
                                         req(d, "description", required=False)))


@bp.post("/products/<pid>/variants")
def variant_add(pid):
    d = body()
    return ok(P().catalog.add_variant(safe_id(pid), req(d, "name"), req(d, "code", required=False, default=""),
                                      req(d, "description", required=False, default="")), 201)


@bp.put("/products/<pid>/variants/<vid>")
def variant_update(pid, vid):
    d = body()
    return ok(P().catalog.update_variant(safe_id(pid), safe_id(vid), req(d, "name", required=False), None,
                                         req(d, "description", required=False)))


# ==================================================================== recipes
def _revision_view(p, r):
    from ..tasktypes import task_of
    model = p.models.deployed_model(task_of(r))
    pts = {x["id"]: x for x in p.catalog.list_packet_types()}
    packets = []
    for x in r["packets"]:
        pt = pts.get(x["packet_type_id"], {})
        app = next((a for a in pt.get("appearance_revisions", []) if a["rev"] == pt.get("current_appearance")), {})
        packets.append({**x, "packet_code": pt.get("code"), "packet_name": pt.get("name"),
                        "appearance": {"rev": app.get("rev"), "status": app.get("status")},
                        "model_detects": None if model is None else x["class_name"] in model["classes"]})
    return {**r, "packets": packets, "needs": p.workflow.revision_needs(r),
            "evaluations": [{"id": e["id"], "at": e["finished_at"], "model_version": e["model_version"],
                             "status": outcome_of(e["acceptance"]), "passed": e["acceptance"]["passed"],
                             "summary": e["acceptance"]["summary"], "missing_evidence": e["acceptance"].get("missing_evidence", []),
                             "failures": e["acceptance"]["failures"]}
                            for e in p.evaluation.list_evaluations(scope_type="recipe")
                            if (e["scope"]["product_id"], e["scope"]["variant_id"], e["scope"]["revision"])
                            == (r["product_id"], r["variant_id"], r["revision"])],
            "deployed_model_id": model and model["id"]}


@bp.get("/products/<pid>/variants/<vid>/revisions/<int:rev>")
def revision(pid, vid, rev):
    p = P()
    return ok(_revision_view(p, p.catalog.get_revision(safe_id(pid), safe_id(vid), rev)))


def _packets(d):
    rows = req(d, "packets", list)
    out = []
    for x in rows:
        if isinstance(x, dict):
            row = {"packet_type_id": safe_id(str(x.get("packet_type_id")), "packet type"), "slot": x.get("slot") or None,
                   "expected_qty": x.get("expected_qty", 1)}
            if "outcome" in x:
                row["outcome"] = str(x.get("outcome") or "")
            if x.get("required") is False:                    # optional packet (recipe row property)
                row["required"] = False
            if x.get("placement"):
                row["placement"] = str(x["placement"])
            out.append(row)
    return out


@bp.post("/products/<pid>/variants/<vid>/revisions")
def revision_create(pid, vid):
    d = body()
    r = P().catalog.create_revision(safe_id(pid), safe_id(vid), _packets(d), req(d, "rules", dict, False, None),
                                    req(d, "change_type", required=False, default="other", choices=set(CHANGE_TYPES)),
                                    req(d, "note", required=False, default=""),
                                    task_type=req(d, "task_type", required=False))
    return ok(r, 201)


@bp.get("/products/<pid>/variants/<vid>/revisions/<int:rev>/impact")
def revision_impact(pid, vid, rev):
    """Change-impact assessment of a revision against the ACTIVE one (read-only)."""
    return ok(P().impact.assess_revision(safe_id(pid), safe_id(vid), rev))


@bp.post("/products/<pid>/variants/<vid>/impact")
def proposal_impact(pid, vid):
    """Impact of a PROPOSED change {packets, rules, task_type} before any revision is created (read-only)."""
    d = body()
    return ok(P().impact.assess_revision(safe_id(pid), safe_id(vid), proposal={
        "packets": _packets(d), "rules": req(d, "rules", dict, False, None),
        "task_type": req(d, "task_type", required=False)}))


@bp.get("/packet-types/<ptid>/impact")
def packet_type_impact(ptid):
    return ok(P().impact.assess_packet_type(safe_id(ptid)))


# ==================================================================== class / variant management
def _cls(d):
    name = req(d, "name")
    if name not in P().catalog.class_names():
        raise ApiError(f"unknown class {name}", status=404, code="not_found")
    return name


@bp.post("/classes/usage")
def class_usage():
    return ok(P().taxonomy.class_usage(_cls(body())))


@bp.post("/classes/rename")
def class_rename():
    d = body()
    return ok(P().taxonomy.rename_class(_cls(d), req(d, "new_name"), req(d, "reason")))


@bp.post("/classes/delete")
def class_delete():
    d = body()
    return ok(P().taxonomy.delete_class(_cls(d), req(d, "reason"), req(d, "mode", required=False,
                                                                       choices={"remap", "remove"}),
                                        req(d, "target", required=False)))


@bp.get("/products/<pid>/variants/<vid>/usage")
def variant_usage(pid, vid):
    return ok(P().taxonomy.variant_usage(safe_id(pid), safe_id(vid)))


@bp.delete("/products/<pid>/variants/<vid>")
def variant_delete(pid, vid):
    """Delete a variant and ONLY what it exclusively owns (preview: GET .../delete-preview); dependents (dataset
    versions, models, an ACTIVE recipe) need confirm_dependents. Files are moved to workspace/deleted/."""
    d = body()
    return ok(P().deletion.delete_variant(safe_id(pid), safe_id(vid), req(d, "reason"),
                                          confirm_dependents=bool(d.get("confirm_dependents"))))


@bp.get("/products/<pid>/variants/<vid>/packet-types")
def variant_packet_types(pid, vid):
    """The packet types configured for this exact variant (upload / bulk tagging offer only these)."""
    p = P()
    prod, var = p.catalog.get_variant(safe_id(pid), safe_id(vid))
    pts = p.catalog.variant_packet_types(prod["id"], var["id"])
    return ok({"product": {"id": prod["id"], "name": prod["name"]}, "variant": {"id": var["id"], "name": var["name"]},
               "label": p.catalog.variant_label(prod["id"], var["id"]), "configured": bool(pts),
               "packet_types": [{k: x.get(k) for k in ("id", "code", "name", "class_name")} for x in pts]})


@bp.get("/products/<pid>/variants/<vid>/progress")
def variant_progress(pid, vid):
    """Workflow status of one product variant, derived from persisted records."""
    from ..services.progress import variant_progress as vp
    return ok(vp(P(), safe_id(pid), safe_id(vid)))


@bp.put("/products/<pid>/variants/<vid>/classes")
def variant_classes_set(pid, vid):
    """Technical: declare the variant's class configuration (recipe classes are always part of it)."""
    d = body()
    P().catalog.set_variant_classes(safe_id(pid), safe_id(vid), [str(x) for x in req(d, "classes", list)],
                                    req(d, "reason"))
    return ok({"classes": P().datasets.variant_classes(safe_id(pid), safe_id(vid))})


@bp.get("/products/<pid>/variants/<vid>/delete-preview")
def variant_delete_preview(pid, vid):
    return ok(P().deletion.preview_variant(safe_id(pid), safe_id(vid)))


@bp.get("/cleanup/inventory")
def cleanup_inventory():
    """Unwanted-data candidates by recorded provenance (read-only)."""
    return ok(P().purge.inventory())


@bp.post("/cleanup/plan")
def cleanup_plan_():
    d = body()
    return ok(P().purge.plan(req(d, "groups", list), d.get("empty_product_ids") or ()))


@bp.post("/cleanup/apply")
def cleanup_apply_():
    d = body()
    return ok(P().purge.apply(safe_id(req(d, "plan_id")), req(d, "reason"),
                              confirm_dependents=bool(d.get("confirm_dependents"))))


@bp.get("/cleanup/integrity")
def cleanup_integrity():
    return ok(P().purge.integrity())


@bp.get("/products/<pid>/delete-preview")
def product_delete_preview(pid):
    return ok(P().deletion.preview_product(safe_id(pid)))


@bp.delete("/products/<pid>")
def product_delete(pid):
    """Delete a product with all its variants and their exclusively owned data (preview first)."""
    d = body()
    return ok(P().deletion.delete_product(safe_id(pid), req(d, "reason"),
                                          confirm_dependents=bool(d.get("confirm_dependents"))))


@bp.get("/requirements")
def requirement_sets():
    """Requirement sets (per product / variant / task) + the governed baseline they may only tighten."""
    p = P()
    return ok({"sets": [{**s, "classes": p.requirements.set_classes(s)} for s in p.catalog.list_requirement_sets()],
               "governed": p.requirements.summary()})


@bp.put("/requirements")
def requirement_set_save():
    p = P()
    d = body()
    data = req(d, "set", dict)
    return ok(p.catalog.save_requirement_set(data, req(d, "reason"), p.requirements.validate_set))


@bp.delete("/requirements/<sid>")
def requirement_set_delete(sid):
    p = P()
    p.catalog.delete_requirement_set(safe_id(sid), req(body(), "reason"))
    return ok({"deleted": sid})


@bp.get("/requirements/resolve")
def requirement_resolve():
    """Effective per-class requirements for a product / variant / task (what readiness and evaluation will use)."""
    from flask import request
    p = P()
    pid, vid = request.args.get("product_id"), request.args.get("variant_id") or None
    task = request.args.get("task_type") or "detection"
    revs = [r for r in p.catalog.list_revisions(safe_id(pid), safe_id(vid))] if vid else []
    classes = p.catalog.required_classes(revs[-1]) if revs else []
    scope = {"product_id": pid, "variant_id": vid}
    return ok({"task": p.requirements.for_task(task, scope),
               "classes": {c: p.requirements.for_class(c, task, scope) for c in classes}})


@bp.put("/packet-types/<ptid>/risk")
def packet_type_risk(ptid):
    p = P()
    d = body()
    return ok(p.catalog.set_packet_type_risk(safe_id(ptid), req(d, "risk", required=False), req(d, "reason"),
                                             p.requirements.profile_names()))


@bp.put("/packet-types/<ptid>/engine-class")
def packet_type_engine_class(ptid):
    d = body()
    return ok(P().catalog.set_packet_type_engine_class(safe_id(ptid), req(d, "engine"), d.get("engine_class") or None,
                                                       req(d, "reason")))


@bp.put("/packet-types/<ptid>/placement")
def packet_type_placement(ptid):
    d = body()
    mc, mf = d.get("min_conf"), d.get("min_frames")
    return ok(P().catalog.set_packet_type_placement(safe_id(ptid), req(d, "placement"), req(d, "reason"),
                                                    None if mc in (None, "") else float(mc),
                                                    None if mf in (None, "") else int(mf)))


@bp.put("/products/<pid>/variants/<vid>/revisions/<int:rev>")
def revision_update(pid, vid, rev):
    d = body()
    return ok(P().catalog.update_draft(safe_id(pid), safe_id(vid), rev, _packets(d) if "packets" in d else None,
                                      req(d, "rules", dict, False, None), req(d, "note", required=False),
                                      req(d, "change_type", required=False, choices=set(CHANGE_TYPES)),
                                      task_type=req(d, "task_type", required=False)))


@bp.delete("/products/<pid>/variants/<vid>/revisions/<int:rev>")
def revision_delete(pid, vid, rev):
    P().catalog.delete_draft(safe_id(pid), safe_id(vid), rev)
    return ok({"deleted": rev})


@bp.post("/products/<pid>/variants/<vid>/revisions/<int:rev>/submit")
def revision_submit(pid, vid, rev):
    return ok(P().catalog.submit(safe_id(pid), safe_id(vid), rev))


@bp.post("/products/<pid>/variants/<vid>/revisions/<int:rev>/verify")
def revision_verify(pid, vid, rev):
    p = P()
    ev = p.evaluation.get(safe_id(req(body(), "evaluation_id")))
    return ok(p.catalog.verify(safe_id(pid), safe_id(vid), rev, ev))


@bp.post("/products/<pid>/variants/<vid>/revisions/<int:rev>/release")
def revision_release(pid, vid, rev):
    from ..tasktypes import task_of
    p = P()
    task = task_of(p.catalog.get_revision(safe_id(pid), safe_id(vid), rev))
    # the model deployed for THIS product (Model Registry -> Deploy); an earlier global deployment otherwise
    dep = p.inspection.deployed_for(safe_id(pid), safe_id(vid), task)[0] or p.models.deployed_model(task)
    return ok(p.catalog.release(safe_id(pid), safe_id(vid), rev, dep and dep["id"]))


# ==================================================================== packet types / classes
@bp.get("/packet-types")
def packet_types():
    p = P()
    usage = p.catalog.packet_type_usage()
    model = p.models.deployed_model()
    return ok([{**pt, "used_in": usage.get(pt["id"], []),
                "model_detects": None if model is None else pt["class_name"] in model["classes"]}
               for pt in p.catalog.list_packet_types()])


@bp.get("/products/<pid>/packet-types")
def product_packet_types(pid):
    """Packet types this product's recipes may use: its own + those explicitly shared with it (never another
    product's by name, never an unowned or retired one)."""
    p = P()
    pid = safe_id(pid)
    p.catalog.get_product(pid)
    return ok([{k: pt.get(k) for k in ("id", "code", "name", "class_name", "product_id")}
               | {"shared": pt.get("product_id") != pid, "access": p.catalog.packet_type_access(pt, pid)[1]}
               for pt in p.catalog.packet_types_for(pid)])


@bp.post("/packet-types/<ptid>/share")
def packet_type_share(ptid):
    """Explicitly allow another product to use this packet type (the same physical packet) - recorded with a reason."""
    d = body()
    from ..services.catalog import CatalogError
    try:
        return ok(P().catalog.share_packet_type(safe_id(ptid), safe_id(req(d, "product_id")), req(d, "reason"),
                                                share=bool(d.get("share", True))))
    except CatalogError as e:
        raise ApiError(str(e))


@bp.post("/products/<pid>/packet-types")
def product_packet_type_add(pid):
    """Create a packet type of THIS product (it is not added to any recipe by itself)."""
    d = body()
    pt = P().catalog.create_product_packet_type(safe_id(pid), d.get("code"), d.get("name") or "")
    return ok({k: pt.get(k) for k in ("id", "code", "name", "class_name", "product_id")} | {"shared": False}, 201)



def _pt_usage(p, ptid):
    pt = p.catalog.get_packet_type(ptid)
    u = p.taxonomy.class_usage(pt["class_name"])
    return pt, {"packet": {"id": pt["id"], "code": pt["code"], "name": pt["name"]},
                "recipes": sorted({f"{r['product']} / {r['variant']}" for r in u["recipes"]}),
                "annotated_images": u["annotated_images"] + u["labelled_images"],
                "models": [m["name"] for m in u["models"]], "dataset_versions": u["dataset_versions"],
                "can_delete": not u["recipes"] and not u["annotated_images"] and not u["labelled_images"]}


@bp.get("/packet-types/<ptid>/usage")
def packet_type_usage(ptid):
    return ok(_pt_usage(P(), safe_id(ptid))[1])


@bp.delete("/packet-types/<ptid>")
def packet_type_delete(ptid):
    """Delete a packet type only when nothing depends on it: no recipe (history included) and no annotation.
    Models / frozen dataset versions that know the class keep it as history."""
    p = P()
    pt, u = _pt_usage(p, safe_id(ptid))
    if u["recipes"]:
        raise ApiError(f"This packet is used in {', '.join(u['recipes'])}. Remove it from those recipes first.")
    if u["annotated_images"]:
        raise ApiError(f"{u['annotated_images']} annotated image(s) use this packet. Relabel or remove those boxes "
                       "first - annotations are never removed silently.")
    p.taxonomy.delete_class(pt["class_name"], req(body(), "reason"))
    return ok({"deleted": pt["id"], "kept_history": {"models": u["models"], "dataset_versions": u["dataset_versions"]}})


@bp.post("/packet-types")
def packet_type_add():
    d = body()
    # a packet type always belongs to one product (no implicitly shared / global packet types)
    return ok(P().catalog.add_packet_type(req(d, "code"), req(d, "name"), req(d, "class_name"),
                                          req(d, "description", required=False, default=""),
                                          req(d, "colour", required=False, default=""),
                                          req(d, "shape", required=False, default=""),
                                          req(d, "packaging", required=False, default=""),
                                          product_id=safe_id(req(d, "product_id"))), 201)


@bp.put("/packet-types/<ptid>")
def packet_type_update(ptid):
    d = body()
    return ok(P().catalog.update_packet_type(safe_id(ptid), req(d, "code", required=False), req(d, "name", required=False),
                                             req(d, "description", required=False)))


@bp.post("/packet-types/<ptid>/specialist-check")
def packet_type_specialist_check(ptid):
    """Evidence before mapping: the deployed (unchanged) P2/P3 specialist alone on every annotated box of the class."""
    p = P()
    pt = p.catalog.get_packet_type(safe_id(ptid))
    t = current_app.config["VP_TASKS"].start("specialist_check", f"Specialist check on {pt['class_name']}",
                                             p.evaluation.specialist_class_check, pt["class_name"])
    return ok(t.to_dict(), 202)


@bp.put("/packet-types/<ptid>/specialist-alias")
def packet_type_specialist_alias(ptid):
    """Declare that the packet type is the physical packet the POC2 specialist knows as `poc2_class` (null clears)."""
    p = P()
    d = body()
    handle, rec = p.evaluation.specialist_handle("deployed")
    if handle is None or not handle.available:
        raise ApiError("no identity specialist is in use - deploy one first", status=409, code="conflict")
    return ok(p.catalog.set_specialist_alias(safe_id(ptid), req(d, "poc2_class", required=False), req(d, "reason"),
                                             set(handle.targets())))


@bp.get("/specialist/classes")
def specialist_classes():
    """[(binding target, label)] of the deployed identity specialist ([] when none is in use)."""
    p = P()
    handle, rec = p.evaluation.specialist_handle("deployed")
    if handle is None or not handle.available:
        return ok([])
    return ok(sorted((t, handle.family_of(t, {t: t}) or handle.family_of(t, {}) or t) for t in handle.targets()))


@bp.post("/packet-types/<ptid>/appearances")
def appearance_add(ptid):
    d = body()
    return ok(P().catalog.add_appearance_revision(safe_id(ptid), req(d, "description"),
                                                  req(d, "colour", required=False, default=""),
                                                  req(d, "shape", required=False, default=""),
                                                  req(d, "packaging", required=False, default="")), 201)


@bp.post("/packet-types/<ptid>/appearances/<int:rev>/status")
def appearance_status(ptid, rev):
    """verified needs a PASSING appearance evaluation of the DEPLOYED model; needs_retraining needs a reason."""
    from ..services.catalog import APP_RETRAIN, APP_VERIFIED, CatalogError
    p = P()
    d = body()
    status = req(d, "status", choices={APP_VERIFIED, APP_RETRAIN})
    reason = req(d, "reason")
    ev_id, model_id = None, None
    if status == APP_VERIFIED:
        ev = p.evaluation.get(safe_id(req(d, "evaluation_id")))
        dep = p.models.deployed_model()
        sc = ev["scope"]
        if sc["type"] != "appearance" or sc["packet_type_id"] != ptid or int(sc["rev"]) != rev:
            raise CatalogError("the evaluation was not run on this appearance revision")
        if not ev["acceptance"]["passed"] or dep is None or ev["model_id"] != dep["id"]:
            raise CatalogError("accepting a new appearance needs a PASSING evaluation of the DEPLOYED model")
        ev_id, model_id = ev["id"], ev["model_id"]
    return ok(p.catalog.set_appearance_status(safe_id(ptid), rev, status, reason, ev_id, model_id))


@bp.get("/ownership/audit")
def ownership_audit():
    """Read-only: packet types, recipes, annotations, dataset versions and models checked against packet ownership."""
    return ok(P().ownership.audit())


@bp.post("/ownership/apply")
def ownership_apply():
    """Back up, then fix what the evidence supports; annotations are relabelled only with confirm_relabel."""
    d = body()
    return ok(P().ownership.apply(confirm_relabel=bool(d.get("confirm_relabel")), reason=req(d, "reason")))


@bp.get("/classes")
def classes():
    """All classes, or - with product_id + variant_id, or image_id - ONLY the class configuration of that variant
    (what may be annotated on its images), in its recipe order."""
    from flask import request
    p = P()
    a = request.args
    if a.get("image_id"):
        m = p.datasets.get_meta(safe_id(a["image_id"]))
        allowed = p.datasets.allowed_classes(m)
        if allowed is None:          # an image of no product: no classes until it is assigned to one (never all classes)
            return ok([])
        o = p.datasets.owner_of(m)
        order = p.datasets.variant_classes(*o) if o else sorted(allowed)
        by = {c["name"]: c for c in p.catalog.list_classes()}
        return ok([{**by.get(n, {"name": n}), "boxes": None} for n in order if n in allowed])
    elif a.get("product_id") and a.get("variant_id"):
        pid, vid = safe_id(a["product_id"]), safe_id(a["variant_id"])
        p.catalog.get_variant(pid, vid)
        by = {c["name"]: c for c in p.catalog.list_classes()}
        return ok([{**by.get(n, {"name": n}), "boxes": None} for n in p.datasets.variant_classes(pid, vid)])
    stats = p.datasets.stats()["per_class"]
    return ok([{**c, "boxes": stats.get(c["name"], 0)} for c in p.catalog.list_classes()])


@bp.post("/classes")
def class_add():
    d = body()
    return ok(P().catalog.add_class(req(d, "name"), req(d, "kind", required=False, default="defect",
                                                         choices={"packet", "defect"}),
                                    req(d, "description", required=False, default="")), 201)
