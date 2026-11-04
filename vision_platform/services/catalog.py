"""Catalog: model classes, packet types (with appearance revisions), products, variants and recipe revisions.

Recipe revision lifecycle (one file per revision, never rewritten after it leaves DRAFT):

    DRAFT --submit--> PENDING_VERIFICATION --verify(passing evaluation)--> VERIFIED --release--> ACTIVE
                                                                                   previous ACTIVE -> SUPERSEDED
    DRAFT can be edited or deleted. A change to a submitted/active recipe always creates a NEW revision, so the
    currently ACTIVE revision keeps running inspections until its replacement is verified and released.

Appearance revisions of a packet type:  BASELINE | PENDING_VERIFICATION -> VERIFIED | NEEDS_RETRAINING
"""
import re

from .. import tasktypes
from ..storage import current_user, now_iso, read_json, read_json_lenient, slugify, write_json

DRAFT, PENDING, VERIFIED, ACTIVE, SUPERSEDED = "draft", "pending_verification", "verified", "active", "superseded"
REVISION_STATUSES = (DRAFT, PENDING, VERIFIED, ACTIVE, SUPERSEDED)

CHANGE_TYPES = {
    "new_product": "New product / variant",
    "new_packet": "Packet added",
    "packet_list": "Packet list changed",
    "quantity_rule": "Quantity / rule change",
    "appearance": "Packet appearance change",
    "task_type": "Inspection task type change",
    "other": "Other change",
}
OUTCOMES = ("pass", "fail")
PLACEMENTS = ("visible", "hidden_after_placement")

APP_BASELINE, APP_PENDING, APP_VERIFIED, APP_RETRAIN = "baseline", "pending_verification", "verified", "needs_retraining"
CLASS_KINDS = ("packet", "defect")

# auto_finish_s: inspection cycle duration (live AND recorded cycles: the cycle stops collecting this long after START,
# so it must cover the whole packing; 0 = the operator presses FINISH). Default = config cycle.default_auto_finish_s
# (set by the platform at start-up).
DEFAULT_RULES = {"min_confidence": 0.50, "fail_on_unexpected": False, "auto_finish_s": 0}
AUTO_FINISH_CHOICES = (0, 15, 30, 45, 60)


PT_ACTIVE, PT_RETIRED = "active", "retired"          # packet type status (retired = its product was deleted)


class CatalogError(ValueError):
    pass


def validate_cycle_rules(c):
    """Recipe rules["cycle"]: box_zone [x1, y1, x2, y2] as fractions of the frame (None = no box region), empty_frames
    (stable frames without a visible packet in the box region before a cycle counts placements), timeout_s (0 = none;
    an unfinished cycle is finalized NG / TIMEOUT), identity evidence (min_votes, ambiguous_share, evidence_window)."""
    from .cycle_state import CYCLE_DEFAULTS
    c = {**CYCLE_DEFAULTS, **(c or {})}
    z = c.get("box_zone")
    if z is not None:
        try:
            z = [float(v) for v in z]
        except (TypeError, ValueError):
            raise CatalogError("box zone must be [x1, y1, x2, y2] fractions of the frame")
        if len(z) != 4 or not (0 <= z[0] < z[2] <= 1 and 0 <= z[1] < z[3] <= 1):
            raise CatalogError("box zone must be [x1, y1, x2, y2] with 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1")
    out = {"box_zone": z, "empty_frames": int(c["empty_frames"]), "timeout_s": float(c["timeout_s"]),
           "min_votes": int(c["min_votes"]), "ambiguous_share": float(c["ambiguous_share"]),
           "evidence_window": int(c["evidence_window"]), "workflow": str(c.get("workflow") or "standard"),
           "hide_after_s": float(c["hide_after_s"]), "continuation_s": float(c["continuation_s"]),
           "max_presentation_s": float(c["max_presentation_s"])}
    from .cycle_state import WORKFLOWS
    if out["workflow"] not in WORKFLOWS:
        raise CatalogError(f"cycle workflow must be one of {', '.join(WORKFLOWS)}")
    if not (0.2 <= out["hide_after_s"] <= 10 and out["hide_after_s"] <= out["continuation_s"] <= 30 and
            3 <= out["max_presentation_s"] <= 300):
        raise CatalogError("hand presentation: 0.2 <= hide after <= continuation <= 30 s, 3 <= max presentation <= 300 s")
    if not 1 <= out["empty_frames"] <= 300:
        raise CatalogError("empty-box frames must be between 1 and 300")
    if not (out["timeout_s"] == 0 or 5 <= out["timeout_s"] <= 3600):
        raise CatalogError("cycle timeout must be 0 (none) or between 5 and 3600 s")
    if not (1 <= out["min_votes"] <= out["evidence_window"] <= 300 and 0.05 <= out["ambiguous_share"] <= 0.5):
        raise CatalogError("identity evidence: 1 <= min votes <= evidence window <= 300, "
                           "0.05 <= ambiguous share <= 0.5")
    return out


class CatalogService:
    def __init__(self, ws):
        self.ws = ws
        self.dir = ws / "catalog"

    # ================================================================ classes
    def list_classes(self):
        return read_json(self.dir / "classes.json", {"classes": []})["classes"]

    def class_names(self):
        return [c["name"] for c in self.list_classes()]

    def add_class(self, name, kind="packet", description="", packet_type_id=None):
        name = str(name).strip()
        if not name or any(ch.isspace() for ch in name):
            raise CatalogError("class name must be a non-empty single word (e.g. P9_NEW or DEFECT_TORN)")
        if kind not in CLASS_KINDS:
            raise CatalogError(f"class kind must be one of {CLASS_KINDS}")
        classes = self.list_classes()
        if any(c["name"] == name for c in classes):
            raise CatalogError(f"class {name} already exists")
        rec = {"name": name, "kind": kind, "description": description, "packet_type_id": packet_type_id,
               "created_at": now_iso()}
        classes.append(rec)
        write_json(self.dir / "classes.json", {"classes": classes})
        self.ws.audit("class.add", name, kind=kind)
        return rec

    # ================================================================ packet types
    def list_packet_types(self):
        return read_json(self.dir / "packet_types.json", {"packet_types": []})["packet_types"]

    def _save_packet_types(self, pts):
        write_json(self.dir / "packet_types.json", {"packet_types": pts})

    def get_packet_type(self, ptid):
        pt = next((p for p in self.list_packet_types() if p["id"] == ptid), None)
        if pt is None:
            raise CatalogError(f"unknown packet type {ptid}")
        return pt

    def packet_type_by_class(self, class_name):
        return next((p for p in self.list_packet_types() if p["class_name"] == class_name), None)

    def add_packet_type(self, code, name, class_name, description="", colour="", shape="", packaging="",
                        product_id=None, unowned_reason=None):
        """A packet type is one visual identity the detector must recognise; it owns exactly one model class.
        A new class is registered automatically when `class_name` is not known yet. product_id = the product that
        OWNS it (only its recipes may use it; other products only through an explicit share_packet_type).
        Without an owner it is created only for an internal reason (e.g. the POC2 detector's frozen classes) and is
        then offered to NO product - a missing owner never means "shared"."""
        code, name, class_name = str(code).strip(), str(name).strip(), str(class_name).strip()
        if not code or not name:
            raise CatalogError("packet type code and name are required")
        if product_id:
            self.get_product(product_id)
        elif not unowned_reason:
            raise CatalogError("a packet type belongs to one product - choose the product first")
        pts = self.list_packet_types()
        if any(p["class_name"] == class_name for p in pts):
            raise CatalogError(f"class {class_name} already belongs to another packet type")
        ptid = slugify(class_name)
        if any(p["id"] == ptid for p in pts):
            raise CatalogError(f"packet type id {ptid} already exists")
        if class_name not in self.class_names():
            self.add_class(class_name, "packet", f"packet type {code} {name}", packet_type_id=ptid)
        pt = {"id": ptid, "code": code, "name": name, "class_name": class_name, "description": description,
              "product_id": product_id or None, "shared_with": [], "status": PT_ACTIVE,
              **({"unowned_reason": str(unowned_reason)} if not product_id else {}),
              "created_at": now_iso(), "current_appearance": 1,
              "appearance_revisions": [{"rev": 1, "status": APP_BASELINE, "description": "initial appearance",
                                        "colour": colour, "shape": shape, "packaging": packaging,
                                        "created_at": now_iso(), "history": []}]}
        pts.append(pt)
        self._save_packet_types(pts)
        self.ws.audit("packet_type.add", ptid, code=code, class_name=class_name, product_id=product_id or None)
        return pt

    # ---------------------------------------------------------------- product-scoped packet types
    def packet_types_for(self, pid):
        """Packet types a product's recipes may use: the ones it OWNS + those another product explicitly shared with
        it (share_packet_type, recorded with a reason). Never an unowned or retired one, never another product's by
        name: identical codes (P1 ...) of two products are two independent packet types."""
        return [p for p in self.list_packet_types() if p.get("status", PT_ACTIVE) == PT_ACTIVE
                and (p.get("product_id") == pid or (p.get("product_id") and pid in (p.get("shared_with") or [])))]

    def packet_type_access(self, pt, pid):
        """Why product `pid` may or may not use packet type `pt`: (ok, reason)."""
        owner = pt.get("product_id")
        if pt.get("status", PT_ACTIVE) == PT_RETIRED:
            return False, (f"{pt['code']} ({pt['class_name']}) is retired - its product {owner} was deleted; it is "
                           "kept only as history of that product's datasets and models")
        if not owner:
            return False, (f"{pt['code']} ({pt['class_name']}) has no owning product - assign its owner first "
                           "(Products & Recipes); an unowned packet type is never shared implicitly")
        if owner == pid:
            return True, "owned by this product"
        if pid in (pt.get("shared_with") or []):
            return True, f"shared explicitly by {owner}"
        return False, f"{pt['code']} ({pt['class_name']}) belongs to product {owner}"

    def share_packet_type(self, ptid, pid, reason, share=True):
        """The ONLY way one product's packet type becomes usable by another product: an explicit, recorded decision
        that both are the same physical packet. Undone with share=False (recipes that use it keep their history)."""
        if not str(reason or "").strip():
            raise CatalogError("a reason is required (why is this the same physical packet?)")
        self.get_product(pid)
        pts = self.list_packet_types()
        pt = next((p for p in pts if p["id"] == ptid), None)
        if pt is None:
            raise CatalogError(f"unknown packet type {ptid}")
        if not pt.get("product_id") or pt.get("status", PT_ACTIVE) != PT_ACTIVE:
            raise CatalogError("only an active packet type with an owning product can be shared")
        if pt["product_id"] == pid:
            raise CatalogError("a product already owns its packet types")
        sw = [x for x in (pt.get("shared_with") or []) if x != pid] + ([pid] if share else [])
        pt["shared_with"] = sw
        pt.setdefault("share_history", []).append({"product_id": pid, "shared": bool(share), "reason": str(reason).strip(),
                                                   "by": current_user(), "at": now_iso()})
        self._save_packet_types(pts)
        self.ws.audit("packet_type.share" if share else "packet_type.unshare", ptid, product_id=pid, reason=reason)
        return pt

    def assign_owner(self, ptid, pid, reason):
        """A person decides which product an UNOWNED packet type belongs to (legacy data / POC2 detector classes) -
        recorded with the reason; an owned packet type is never re-assigned (use share_packet_type instead)."""
        if not str(reason or "").strip():
            raise CatalogError("a reason is required")
        self.get_product(pid)
        pts = self.list_packet_types()
        pt = next((p for p in pts if p["id"] == ptid), None)
        if pt is None:
            raise CatalogError(f"unknown packet type {ptid}")
        if pt.get("product_id"):
            raise CatalogError(f"{pt['code']} already belongs to product {pt['product_id']} - share it explicitly instead")
        pt["product_id"] = pid
        pt["status"] = PT_ACTIVE
        pt.pop("unowned_reason", None)
        pt.setdefault("ownership_history", []).append({"action": "assign_owner", "product_id": pid,
                                                       "reason": str(reason).strip(), "by": current_user(), "at": now_iso()})
        self._save_packet_types(pts)
        self.ws.audit("packet_type.assign_owner", ptid, product_id=pid, reason=reason)
        return pt

    def class_ownership(self, pid, classes):
        """The class map of product `pid` checked against packet-type OWNERSHIP (not names): [] = every class is a
        packet type the product owns or was explicitly given; else one issue per class."""
        by_class = {p["class_name"]: p for p in self.list_packet_types()}
        out = []
        for c in classes or []:
            pt = by_class.get(c)
            if pt is None:
                out.append({"class": c, "problem": "no packet type", "message": f"class {c} has no packet type"})
                continue
            ok, why = self.packet_type_access(pt, pid)
            if not ok:
                out.append({"class": c, "packet_type_id": pt["id"], "owner": pt.get("product_id"),
                            "status": pt.get("status", PT_ACTIVE), "problem": "not this product's", "message": why})
        return out

    def create_product_packet_type(self, pid, code, name=""):
        """A new packet type of ONE product (not added to any recipe). Its class name is derived from the code and
        the product code; the code must be new within what the product can use."""
        prod = self.get_product(pid)
        code = str(code or "").strip()
        if not code:
            raise CatalogError("Enter a packet name.")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _.\-]{0,39}", code):
            raise CatalogError("Use letters, digits, spaces, '.', '_' or '-' (max. 40 characters).")
        if any(p["code"].strip().lower() == code.lower() for p in self.packet_types_for(pid)):
            raise CatalogError("This packet already exists.")
        tag = lambda s: re.sub(r"[^A-Za-z0-9.]+", "_", s).strip("_")          # noqa: E731
        base = f"{tag(code).upper()}_{tag(prod.get('code') or pid)}"
        names, ids = set(self.class_names()), {p["id"] for p in self.list_packet_types()}
        tomb = read_json(self.dir / "deleted.json", {}) or {}
        gone = {c.get("name") for c in tomb.get("classes", []) if isinstance(c, dict)}
        cls, n = base, 1
        while cls in names or cls in gone or slugify(cls) in ids:             # never reuse an old class name
            n += 1
            cls = f"{base}_{n}"
        return self.add_packet_type(code, str(name or code).strip(), cls, product_id=pid)

    def variant_packet_types(self, pid, vid):
        """Packet types CONFIGURED for one variant: those of its product scope (own + shared) whose class is in the
        variant's class configuration (recipe + declared classes). Empty = the variant needs packet configuration."""
        classes = set(self.variant_classes(pid, vid))
        return [p for p in self.packet_types_for(pid) if p["class_name"] in classes]

    def ensure_packet_type_scopes(self):
        """One-time migration: packet types created before scoping get product_id = the one product whose recipes
        use them; used by several products, or by none, they stay shared (None). Idempotent."""
        pts = self.list_packet_types()
        todo = [p for p in pts if "product_id" not in p]
        if not todo:
            return []
        users = {}
        for prod in self.list_products():
            for v in prod["variants"]:
                for r in self.list_revisions(prod["id"], v["id"]):
                    for x in r["packets"]:
                        users.setdefault(x["packet_type_id"], set()).add(prod["id"])
        out = []
        for p in todo:
            u = users.get(p["id"], set())
            p["product_id"] = next(iter(u)) if len(u) == 1 else None
            if p["product_id"] is None:                      # several or no users: UNASSIGNED (never shared)
                p["unowned_reason"] = (f"used by {len(u)} products before ownership existed - assign the owner"
                                       if u else "not used by any recipe before ownership existed")
            out.append((p["id"], p["product_id"]))
        self._save_packet_types(pts)
        self.ws.audit("packet_type.scope_migration", "catalog", scoped=out)
        return out

    def set_packet_type_engine_class(self, ptid, engine, engine_class, reason):
        """Declare which output class of an inspection engine (e.g. 'poc2') is this packet type's physical packet -
        catalog data, recorded with a reason (None clears it). Used by vision_platform.engines."""
        if not str(reason or "").strip():
            raise CatalogError("a reason is required")
        engine = str(engine or "").strip()
        if not engine:
            raise CatalogError("an engine id is required")
        pts = self.list_packet_types()
        pt = next((p for p in pts if p["id"] == ptid), None)
        if pt is None:
            raise CatalogError(f"unknown packet type {ptid}")
        ec = dict(pt.get("engine_classes") or {})
        old = ec.get(engine)
        if engine_class:
            ec[engine] = str(engine_class).strip()
        else:
            ec.pop(engine, None)
        pt["engine_classes"] = ec
        pt.setdefault("engine_class_history", []).append({"engine": engine, "from": old, "to": ec.get(engine),
                                                          "reason": str(reason).strip(), "by": current_user(),
                                                          "at": now_iso()})
        self._save_packet_types(pts)
        self.ws.audit("packet_type.engine_class", ptid, engine=engine, to=ec.get(engine), reason=reason)
        return pt

    def set_packet_type_placement(self, ptid, placement, reason, min_conf=None, min_frames=None):
        """How a packet appears during an inspection cycle: "visible" (stays in view until the next cycle) or
        "hidden_after_placement" (placed inside the product, then out of view: counted once its placement is
        confirmed, kept for the cycle). Optional evidence override (confidence / frames). Recorded with a reason."""
        if not str(reason or "").strip():
            raise CatalogError("a reason is required")
        if placement not in PLACEMENTS:
            raise CatalogError(f"placement must be one of {', '.join(PLACEMENTS)}")
        if min_conf is not None and not 0 < float(min_conf) <= 1:
            raise CatalogError("placement confidence must be in (0, 1]")
        if min_frames is not None and not 1 <= int(min_frames) <= 100:
            raise CatalogError("placement frames must be between 1 and 100")
        pts = self.list_packet_types()
        pt = next((p for p in pts if p["id"] == ptid), None)
        if pt is None:
            raise CatalogError(f"unknown packet type {ptid}")
        new = {"placement": placement,
               "placement_min_conf": None if min_conf is None else float(min_conf),
               "placement_min_frames": None if min_frames is None else int(min_frames)}
        pt.setdefault("placement_history", []).append({"from": {k: pt.get(k) for k in new}, "to": new,
                                                       "reason": str(reason).strip(), "by": current_user(),
                                                       "at": now_iso()})
        pt.update(new)
        self._save_packet_types(pts)
        self.ws.audit("packet_type.placement", ptid, reason=reason, **new)
        return pt

    def placement_rules(self, revision, cfg):
        """{class: {mode, min_conf, min_frames}} of a detection recipe revision: recipe override > packet type >
        "visible". Evidence defaults from cfg.cycle (configuration, never product code)."""
        c = (cfg or {}).get("cycle") or {}
        out = {}
        for p in (revision or {}).get("packets", []):
            pt = self.packet_type_by_class(p["class_name"]) or {}
            mode = p.get("placement") or pt.get("placement") or "visible"
            out[p["class_name"]] = {
                "mode": mode,
                "min_conf": float(pt.get("placement_min_conf") or c.get("hidden_placement_min_conf", 0.6)),
                "min_frames": int(pt.get("placement_min_frames") or c.get("hidden_placement_min_frames", 2))}
        return out

    def set_packet_type_risk(self, ptid, risk, reason, profiles):
        """Requirement profile of the packet type's class (e.g. "high" for packets that are easily confused). It can
        make readiness / acceptance / evidence requirements stricter; recorded with reason, user and time."""
        if not str(reason or "").strip():
            raise CatalogError("a reason is required")
        if risk is not None and risk not in profiles:
            raise CatalogError(f"unknown requirement profile {risk!r} (configured: {', '.join(profiles)})")
        pts = self.list_packet_types()
        pt = next((p for p in pts if p["id"] == ptid), None)
        if pt is None:
            raise CatalogError(f"unknown packet type {ptid}")
        pt.setdefault("risk_history", []).append({"from": pt.get("risk"), "to": risk, "reason": str(reason).strip(),
                                                  "by": current_user(), "at": now_iso()})
        pt["risk"] = risk
        self._save_packet_types(pts)
        self.ws.audit("packet_type.risk", ptid, risk=risk, reason=reason)
        return pt

    # ================================================================ requirement sets (per product / variant / task)
    def list_requirement_sets(self):
        return read_json(self.dir / "requirement_sets.json", {"sets": []})["sets"]

    def get_requirement_set(self, sid):
        s = next((x for x in self.list_requirement_sets() if x["id"] == sid), None)
        if s is None:
            raise CatalogError(f"unknown requirement set {sid}")
        return s

    def save_requirement_set(self, data, reason, validate):
        """Create or replace the requirement set of (product, variant, task type). validate = the platform's
        Requirements.validate_set (refuses anything that weakens governed acceptance). History is kept."""
        if not str(reason or "").strip():
            raise CatalogError("a reason is required")
        try:
            s = validate(data)
        except ValueError as e:
            raise CatalogError(str(e))
        prod = self.get_product(s["product_id"])
        label = prod["name"]
        if s["variant_id"]:
            label += " / " + self.get_variant(s["product_id"], s["variant_id"])[1]["name"]
        sets = self.list_requirement_sets()
        key = (s["product_id"], s["variant_id"], s["task_type"])
        old = next((x for x in sets if (x["product_id"], x.get("variant_id"), x["task_type"]) == key), None)
        sid = old["id"] if old else slugify(f"req-{s['product_id']}-{s['variant_id'] or 'all'}-{s['task_type']}")
        rec = {**s, "id": sid, "label": f"{label} ({s['task_type']})", "updated_at": now_iso(),
               "updated_by": current_user(), "history": (old or {}).get("history", [])}
        if old:
            rec["history"].append({"at": now_iso(), "by": current_user(), "reason": str(reason).strip(),
                                   "previous": {k: old.get(k) for k in ("minimum", "minimum_mandatory", "recommended",
                                                                        "recommended_mandatory", "class_overrides",
                                                                        "sessions", "acceptance", "evidence")}})
        else:
            rec["history"].append({"at": now_iso(), "by": current_user(), "reason": str(reason).strip(),
                                   "previous": None})
        sets = [x for x in sets if x["id"] != sid] + [rec]
        write_json(self.dir / "requirement_sets.json", {"sets": sets})
        self.ws.audit("requirements.save", sid, reason=reason)
        return rec

    def delete_requirement_set(self, sid, reason):
        if not str(reason or "").strip():
            raise CatalogError("a reason is required")
        self.get_requirement_set(sid)
        write_json(self.dir / "requirement_sets.json",
                   {"sets": [x for x in self.list_requirement_sets() if x["id"] != sid]})
        self.ws.audit("requirements.delete", sid, reason=reason)

    def update_packet_type(self, ptid, code=None, name=None, description=None):
        """Edits display data only. The class name is fixed: annotations and models refer to it."""
        pts = self.list_packet_types()
        pt = next((p for p in pts if p["id"] == ptid), None)
        if pt is None:
            raise CatalogError(f"unknown packet type {ptid}")
        for k, v in (("code", code), ("name", name), ("description", description)):
            if v is not None:
                pt[k] = str(v).strip()
        self._save_packet_types(pts)
        self.ws.audit("packet_type.update", ptid)
        return pt

    def specialist_aliases(self):
        """{platform class: POC2 specialist class} - packet types explicitly declared to be the SAME physical packet
        as one of the POC2 P2/P3 specialist classes (the unchanged specialist is then applied to them)."""
        return {p["class_name"]: p["specialist_alias"] for p in self.list_packet_types() if p.get("specialist_alias")}

    def set_specialist_alias(self, ptid, poc2_class, reason, allowed):
        """Declare (or clear with poc2_class=None) that packet type `ptid` is the physical packet the POC2 P2/P3
        specialist knows as `poc2_class` (one of `allowed`). Recorded with reason / user / time; never automatic."""
        if not str(reason or "").strip():
            raise CatalogError("a reason is required (e.g. the evidence that both are the same packet)")
        pts = self.list_packet_types()
        pt = next((p for p in pts if p["id"] == ptid), None)
        if pt is None:
            raise CatalogError(f"unknown packet type {ptid}")
        if poc2_class is not None:
            if poc2_class not in allowed:
                raise CatalogError(f"{poc2_class} is not a P2/P3 specialist class ({', '.join(sorted(allowed))})")
            if poc2_class == pt["class_name"]:
                raise CatalogError("the class already is a specialist class - no mapping needed")
            other = next((p for p in pts if p.get("specialist_alias") == poc2_class and p["id"] != ptid), None)
            if other:
                raise CatalogError(f"{poc2_class} is already mapped to packet type {other['code']}")
        pt.setdefault("specialist_alias_history", []).append(
            {"from": pt.get("specialist_alias"), "to": poc2_class, "reason": str(reason).strip(),
             "by": current_user(), "at": now_iso()})
        pt["specialist_alias"] = poc2_class
        self._save_packet_types(pts)
        self.ws.audit("packet_type.specialist_alias", ptid, alias=poc2_class, reason=reason)
        return pt

    def add_appearance_revision(self, ptid, description, colour="", shape="", packaging=""):
        """Scenario 3: the packet looks different (colour / shape / packaging). The new appearance must be verified
        against the deployed model before it is trusted; earlier revisions stay recorded."""
        if not str(description).strip():
            raise CatalogError("describe the appearance change")
        pts = self.list_packet_types()
        pt = next((p for p in pts if p["id"] == ptid), None)
        if pt is None:
            raise CatalogError(f"unknown packet type {ptid}")
        rev = max(a["rev"] for a in pt["appearance_revisions"]) + 1
        pt["appearance_revisions"].append({"rev": rev, "status": APP_PENDING, "description": str(description).strip(),
                                           "colour": colour, "shape": shape, "packaging": packaging,
                                           "created_at": now_iso(), "history": []})
        pt["current_appearance"] = rev
        self._save_packet_types(pts)
        self.ws.audit("appearance.add", ptid, rev=rev, description=description)
        return pt

    def set_appearance_status(self, ptid, rev, status, reason, evaluation_id=None, model_id=None):
        if status not in (APP_VERIFIED, APP_RETRAIN, APP_PENDING):
            raise CatalogError(f"invalid appearance status {status}")
        if not str(reason).strip():
            raise CatalogError("a reason is required")
        pts = self.list_packet_types()
        pt = next((p for p in pts if p["id"] == ptid), None)
        app = next((a for a in (pt or {}).get("appearance_revisions", []) if a["rev"] == rev), None)
        if app is None:
            raise CatalogError(f"unknown appearance revision {ptid} r{rev}")
        app["history"].append({"at": now_iso(), "by": current_user(), "from": app["status"], "to": status, "reason": reason,
                               "evaluation_id": evaluation_id, "model_id": model_id})
        app["status"] = status
        if status == APP_VERIFIED:
            app["verified_with"] = {"evaluation_id": evaluation_id, "model_id": model_id, "at": now_iso()}
        self._save_packet_types(pts)
        self.ws.audit("appearance.status", ptid, rev=rev, status=status, reason=reason, evaluation_id=evaluation_id)
        return app

    # ================================================================ products / variants
    def list_products(self):
        out = [read_json_lenient(p) for p in sorted((self.dir / "products").glob("*.json"))]
        return sorted([p for p in out if p], key=lambda p: p["name"].lower())

    def get_product(self, pid):
        p = read_json(self.dir / "products" / f"{pid}.json")
        if p is None:
            raise CatalogError(f"unknown product {pid}")
        return p

    def _save_product(self, p):
        write_json(self.dir / "products" / f"{p['id']}.json", p)

    def add_product(self, name, code="", description="", variant_name="Standard"):
        """Creates the product with its first variant (a product is inspected per variant)."""
        name = str(name).strip()
        if not name:
            raise CatalogError("product name is required")
        pid = slugify(code or name)
        if (self.dir / "products" / f"{pid}.json").exists():
            raise CatalogError(f"a product with id {pid} already exists")
        p = {"id": pid, "name": name, "code": code.strip() or pid, "description": description,
             "created_at": now_iso(), "variants": []}
        self._save_product(p)
        self.ws.audit("product.add", pid, name=name)
        if variant_name:
            self.add_variant(pid, variant_name)
        return self.get_product(pid)

    def update_product(self, pid, name=None, code=None, description=None):
        p = self.get_product(pid)
        for k, v in (("name", name), ("code", code), ("description", description)):
            if v is not None:
                if k == "name" and not str(v).strip():
                    raise CatalogError("product name is required")
                p[k] = str(v).strip()
        self._save_product(p)
        self.ws.audit("product.update", pid)
        return p

    def add_variant(self, pid, name, code="", description=""):
        p = self.get_product(pid)
        name = str(name).strip()
        if not name:
            raise CatalogError("variant name is required")
        vid = slugify(code or name)
        if any(v["id"] == vid for v in p["variants"]):
            raise CatalogError(f"variant {vid} already exists in {p['name']}")
        p["variants"].append({"id": vid, "name": name, "code": code.strip() or vid, "description": description,
                              "created_at": now_iso()})
        self._save_product(p)
        self.ws.audit("variant.add", f"{pid}/{vid}", name=name)
        return p

    def update_variant(self, pid, vid, name=None, code=None, description=None):
        p = self.get_product(pid)
        v = next((x for x in p["variants"] if x["id"] == vid), None)
        if v is None:
            raise CatalogError(f"unknown variant {pid}/{vid}")
        for k, val in (("name", name), ("code", code), ("description", description)):
            if val is not None:
                v[k] = str(val).strip()
        self._save_product(p)
        self.ws.audit("variant.update", f"{pid}/{vid}")
        return p

    def set_inspection_assignment(self, pid, vid, assignment, reason, details=None):
        """The variant's APPROVED inspection configuration {engine, model_id, revision} (None = clear it, back to the
        production default: deployed model + ACTIVE recipe). Only this variant changes - never weights, datasets or
        another variant's recipe. The caller (InspectionService.assign_configuration) validates it first."""
        if not str(reason or "").strip():
            raise CatalogError("a reason is required")
        p = self.get_product(pid)
        v = next((x for x in p["variants"] if x["id"] == vid), None)
        if v is None:
            raise CatalogError(f"unknown variant {pid}/{vid}")
        prev = v.get("inspection_assignment")
        new = None if assignment is None else {
            "engine": assignment["engine"], "model_id": assignment.get("model_id"),
            "revision": int(assignment["revision"]) if assignment.get("revision") is not None else None,
            "assigned_by": current_user(), "assigned_at": now_iso(), "reason": str(reason).strip()}
        if new is not None and details:
            new["deployment"] = details               # Model Registry -> Deploy: version, weights, inference setup
        v["inspection_assignment"] = new
        v.setdefault("inspection_assignment_history", []).append(
            {"at": now_iso(), "by": current_user(), "from": prev and {k: prev.get(k) for k in ("engine", "model_id", "revision")},
             "to": new and {k: new[k] for k in ("engine", "model_id", "revision")}, "reason": str(reason).strip()})
        self._save_product(p)
        self.ws.audit("variant.inspection_assignment", f"{pid}/{vid}", reason=reason,
                      to=new and {k: new[k] for k in ("engine", "model_id", "revision")})
        return v

    def get_variant(self, pid, vid):
        p = self.get_product(pid)
        v = next((x for x in p["variants"] if x["id"] == vid), None)
        if v is None:
            raise CatalogError(f"unknown variant {pid}/{vid}")
        return p, v

    def variants(self):
        """[(product, variant)] for every variant of every product."""
        return [(p, v) for p in self.list_products() for v in p["variants"]]

    # ================================================================ recipe revisions
    def _rdir(self, pid, vid):
        return self.dir / "recipes" / pid / vid

    def list_revisions(self, pid, vid):
        revs = [read_json_lenient(f) for f in sorted(self._rdir(pid, vid).glob("rev_*.json"))]
        return sorted([r for r in revs if r], key=lambda r: r["revision"])

    def get_revision(self, pid, vid, rev):
        r = read_json(self._rdir(pid, vid) / f"rev_{int(rev):04d}.json")
        if r is None:
            raise CatalogError(f"unknown recipe revision {pid}/{vid} r{rev}")
        return r

    def active_revision(self, pid, vid):
        return next((r for r in reversed(self.list_revisions(pid, vid)) if r["status"] == ACTIVE), None)

    def latest_revision(self, pid, vid):
        revs = self.list_revisions(pid, vid)
        return revs[-1] if revs else None

    def _save_revision(self, r):
        write_json(self._rdir(r["product_id"], r["variant_id"]) / f"rev_{r['revision']:04d}.json", r)

    def _validate_packets(self, packets, task_type=None, product_id=None):
        """Recipe rows. detection: {packet_type_id, slot, expected_qty}; classification: {packet_type_id, slot,
        outcome: pass|fail} - the field each row declares comes from the task type."""
        try:
            tt = tasktypes.require_supported(task_type)
        except tasktypes.TaskTypeError as e:
            raise CatalogError(str(e))
        pts = {p["id"]: p for p in self.list_packet_types()}
        out, slots, seen = [], set(), set()
        for row in packets:
            ptid = row.get("packet_type_id")
            if ptid not in pts:
                raise CatalogError(f"unknown packet type {ptid!r}")
            if product_id:
                ok, why = self.packet_type_access(pts[ptid], product_id)
                if not ok:
                    raise CatalogError(f"Packet {pts[ptid]['code']} cannot be used in this product: {why}.")
            if ptid in seen:
                raise CatalogError(f"This packet is already in the recipe ({pts[ptid]['code']}) - change its quantity "
                                   "instead.")
            slot = str(row.get("slot") or pts[ptid]["code"]).strip()
            if slot in slots:
                raise CatalogError(f"slot label {slot} is used twice")
            if tt.recipe_field == "outcome":
                outcome = str(row.get("outcome") or "").lower()
                if outcome not in OUTCOMES:
                    raise CatalogError(f"{slot}: outcome must be 'pass' or 'fail' for a {tt.id} recipe")
                seen.add(ptid)
                slots.add(slot)
                out.append({"slot": slot, "packet_type_id": ptid, "class_name": pts[ptid]["class_name"],
                            "outcome": outcome})
                continue
            try:
                qty = int(row.get("expected_qty", 1))
            except (TypeError, ValueError):
                raise CatalogError(f"expected quantity of {slot} must be a whole number")
            if qty < 1 or qty > 99:
                raise CatalogError(f"expected quantity of {slot} must be between 1 and 99")
            seen.add(ptid)
            slots.add(slot)
            rec = {"slot": slot, "packet_type_id": ptid, "class_name": pts[ptid]["class_name"], "expected_qty": qty}
            if row.get("required") is False or str(row.get("required")).lower() == "false":
                rec["required"] = False                   # optional packet: 0..qty allowed, never MISSING
            pl = row.get("placement")
            if pl:                                       # optional per-recipe override of the packet type's placement
                if pl not in PLACEMENTS:
                    raise CatalogError(f"{slot}: placement must be one of {', '.join(PLACEMENTS)}")
                rec["placement"] = pl
            out.append(rec)
        if not out:
            raise CatalogError("a recipe needs at least one packet")
        if tt.recipe_field != "outcome" and all(x.get("required") is False for x in out):
            raise CatalogError("a recipe needs at least one required packet - otherwise an empty box would pass")
        if tt.recipe_field == "outcome" and not any(x["outcome"] == "pass" for x in out):
            raise CatalogError("a classification recipe needs at least one class with outcome 'pass'")
        return out

    @staticmethod
    def _optional_rules(r):
        """rules["optional"] = {class: max qty} of the rows marked not required (absent = every packet required)."""
        opt = {}
        for p in r.get("packets", []):
            if p.get("required") is False:
                opt[p["class_name"]] = opt.get(p["class_name"], 0) + int(p.get("expected_qty", 1))
        r["rules"].pop("optional", None)
        if opt:
            r["rules"]["optional"] = opt

    @staticmethod
    def _validate_rules(rules):
        r = {**DEFAULT_RULES, **(rules or {})}
        mc = float(r["min_confidence"])
        if not 0.05 <= mc <= 0.99:
            raise CatalogError("min confidence must be between 0.05 and 0.99")
        afs = int(r["auto_finish_s"])
        if afs not in AUTO_FINISH_CHOICES:
            raise CatalogError(f"auto-finish must be one of {AUTO_FINISH_CHOICES} s")
        out = {"min_confidence": round(mc, 3), "fail_on_unexpected": bool(r["fail_on_unexpected"]),
               "auto_finish_s": afs}
        if r.get("cycle"):                                  # box-level cycle rules (cycle_state.CYCLE_DEFAULTS)
            out["cycle"] = validate_cycle_rules(r["cycle"])
        from ..tracking_settings import SettingsError, validate
        try:
            tracking = validate(r.get("tracking"))         # per-recipe detection / ByteTrack / IoU overrides
        except SettingsError as e:
            raise CatalogError(str(e))
        if tracking:
            out["tracking"] = tracking
        return out

    def create_revision(self, pid, vid, packets, rules=None, change_type="other", note="", task_type=None):
        """New DRAFT revision. Only one open draft per variant (edit it instead of creating another)."""
        self.get_variant(pid, vid)
        if change_type not in CHANGE_TYPES:
            raise CatalogError(f"unknown change type {change_type}")
        revs = self.list_revisions(pid, vid)
        if any(r["status"] == DRAFT for r in revs):
            raise CatalogError("this variant already has a draft revision - edit, submit or delete it first")
        base = revs[-1]["revision"] if revs else None
        task_type = task_type or (tasktypes.task_of(revs[-1]) if revs else tasktypes.DEFAULT_TASK)
        r = {"product_id": pid, "variant_id": vid, "revision": (base or 0) + 1, "status": DRAFT,
             "change_type": change_type, "note": str(note).strip(), "based_on": base, "task_type": task_type,
             "packets": self._validate_packets(packets, task_type, pid), "rules": self._validate_rules(rules),
             "created_at": now_iso(), "created_by": current_user(),
             "history": [{"at": now_iso(), "to": DRAFT}], "verification": None}
        self._optional_rules(r)
        self._save_revision(r)
        self.ws.audit("recipe.create", f"{pid}/{vid}", revision=r["revision"], change_type=change_type)
        return r

    def update_draft(self, pid, vid, rev, packets=None, rules=None, note=None, change_type=None, task_type=None):
        r = self.get_revision(pid, vid, rev)
        if r["status"] != DRAFT:
            raise CatalogError(f"revision {rev} is {r['status']} and can no longer be edited - create a new revision")
        if task_type is not None and task_type != tasktypes.task_of(r):
            if packets is None:
                raise CatalogError("changing the task type needs the recipe rows for the new task type")
            try:
                r["task_type"] = tasktypes.require_supported(task_type).id
            except tasktypes.TaskTypeError as e:
                raise CatalogError(str(e))
        if packets is not None:
            r["packets"] = self._validate_packets(packets, tasktypes.task_of(r), pid)
        if rules is not None:
            r["rules"] = self._validate_rules(rules)
        self._optional_rules(r)
        if note is not None:
            r["note"] = str(note).strip()
        if change_type is not None:
            if change_type not in CHANGE_TYPES:
                raise CatalogError(f"unknown change type {change_type}")
            r["change_type"] = change_type
        r["updated_at"] = now_iso()
        self._save_revision(r)
        self.ws.audit("recipe.edit_draft", f"{pid}/{vid}", revision=rev)
        return r

    def delete_draft(self, pid, vid, rev):
        r = self.get_revision(pid, vid, rev)
        if r["status"] != DRAFT:
            raise CatalogError("only draft revisions can be deleted")
        (self._rdir(pid, vid) / f"rev_{int(rev):04d}.json").unlink()
        self.ws.audit("recipe.delete_draft", f"{pid}/{vid}", revision=rev)

    def _transition(self, r, to, **extra):
        r["history"].append({"at": now_iso(), "by": current_user(), "from": r["status"], "to": to, **extra})
        r["status"] = to

    def submit(self, pid, vid, rev):
        r = self.get_revision(pid, vid, rev)
        if r["status"] != DRAFT:
            raise CatalogError(f"revision {rev} is {r['status']}, not draft")
        self._transition(r, PENDING)
        self._save_revision(r)
        self.ws.audit("recipe.submit", f"{pid}/{vid}", revision=rev)
        return r

    def verify(self, pid, vid, rev, evaluation):
        """PENDING -> VERIFIED with a passing evaluation of THIS revision (the complete recipe workflow)."""
        r = self.get_revision(pid, vid, rev)
        if r["status"] not in (PENDING, VERIFIED):
            raise CatalogError(f"revision {rev} is {r['status']}; submit it for verification first")
        sc = evaluation.get("scope", {})
        if sc.get("type") != "recipe" or (sc.get("product_id"), sc.get("variant_id"), sc.get("revision")) != (pid, vid, rev):
            raise CatalogError("the evaluation was not run on this recipe revision")
        if not evaluation.get("acceptance", {}).get("passed"):
            raise CatalogError("the evaluation did not pass the acceptance criteria")
        r["verification"] = {"evaluation_id": evaluation["id"], "model_id": evaluation["model_id"],
                             "verified_at": now_iso(), "summary": evaluation["acceptance"].get("summary")}
        self._transition(r, VERIFIED, evaluation_id=evaluation["id"])
        self._save_revision(r)
        self.ws.audit("recipe.verify", f"{pid}/{vid}", revision=rev, evaluation_id=evaluation["id"],
                      model_id=evaluation["model_id"])
        return r

    def release(self, pid, vid, rev, deployed_model_id):
        """VERIFIED -> ACTIVE. It must have been verified with the model that is deployed now."""
        r = self.get_revision(pid, vid, rev)
        if r["status"] != VERIFIED:
            raise CatalogError(f"revision {rev} is {r['status']}; only verified revisions can be released")
        if not deployed_model_id or r["verification"]["model_id"] != deployed_model_id:
            raise CatalogError("the revision was verified with a different model than the one deployed now - "
                               "evaluate it again with the deployed model")
        for other in self.list_revisions(pid, vid):
            if other["status"] == ACTIVE:
                self._transition(other, SUPERSEDED, by_revision=rev)
                other["superseded_at"] = now_iso()
                self._save_revision(other)
        self._transition(r, ACTIVE)
        r["released_at"] = now_iso()
        self._save_revision(r)
        self.ws.audit("recipe.release", f"{pid}/{vid}", revision=rev, model_id=deployed_model_id)
        return r

    @staticmethod
    def expected_counts(revision):
        """{class_name: expected quantity} of a DETECTION recipe revision ({} for other task types)."""
        out = {}
        if tasktypes.task_of(revision) != "detection":
            return out
        for p in revision["packets"]:
            out[p["class_name"]] = out.get(p["class_name"], 0) + int(p["expected_qty"])
        return out

    @staticmethod
    def required_classes(revision):
        """Every class a model must be able to output for this revision (any task type)."""
        out = []
        for p in (revision or {}).get("packets", []):
            if p["class_name"] not in out:
                out.append(p["class_name"])
        return out

    @staticmethod
    def outcomes(revision):
        """{class_name: "pass"|"fail"} of a classification recipe revision."""
        return {p["class_name"]: p["outcome"] for p in revision["packets"] if "outcome" in p}

    def variant_exists(self, pid, vid):
        try:
            self.get_variant(pid, vid)
            return True
        except CatalogError:
            return False

    def variant_classes(self, pid, vid):
        """The CLASS CONFIGURATION of one variant: the classes of its own recipe revisions (newest current revision
        first, slot order; superseded revisions excluded), then classes declared for it explicitly (set_variant_
        classes - e.g. before its recipe exists), then the platform's defect classes. This - not a global name list -
        decides which classes may be annotated on, trained for and evaluated on the variant's images. Empty when
        nothing is configured yet."""
        out = []
        for r in reversed(self.list_revisions(pid, vid)):
            if r["status"] == SUPERSEDED:
                continue
            for x in r["packets"]:
                if x["class_name"] not in out:
                    out.append(x["class_name"])
        try:
            _, v = self.get_variant(pid, vid)
            out += [c for c in v.get("class_config") or [] if c not in out]
        except CatalogError:
            return []
        if out:
            out += [c["name"] for c in self.list_classes() if c.get("kind") == "defect" and c["name"] not in out]
        return out

    def set_variant_classes(self, pid, vid, classes, reason):
        """Declare a variant's class configuration explicitly (existing classes only; recipe classes are always part
        of it). Removing a class that annotations of the variant still use is refused by DatasetService callers."""
        if not str(reason or "").strip():
            raise CatalogError("a reason is required")
        known = set(self.class_names())
        bad = [c for c in classes if c not in known]
        if bad:
            raise CatalogError(f"unknown class(es): {', '.join(bad)}")
        p = self.get_product(pid)
        v = next((x for x in p["variants"] if x["id"] == vid), None)
        if v is None:
            raise CatalogError(f"unknown variant {pid}/{vid}")
        prev = list(v.get("class_config") or [])
        v["class_config"] = list(dict.fromkeys(classes))
        v.setdefault("class_config_history", []).append({"at": now_iso(), "by": current_user(), "from": prev,
                                                         "to": v["class_config"], "reason": str(reason).strip()})
        self._save_product(p)
        self.ws.audit("variant.class_config", f"{pid}/{vid}", classes=v["class_config"], reason=reason)
        return v

    def variant_label(self, pid, vid):
        try:
            p, v = self.get_variant(pid, vid)
            return p["name"] if len(p["variants"]) == 1 else f"{p['name']} / {v['name']}"
        except CatalogError:
            return f"{pid}/{vid} (deleted)"

    def recipe_classes_in_use(self):
        """Classes of every ACTIVE / VERIFIED / PENDING / DRAFT recipe (not superseded)."""
        out = []
        for p, v in self.variants():
            for r in self.list_revisions(p["id"], v["id"]):
                if r["status"] != SUPERSEDED:
                    out += [x["class_name"] for x in r["packets"] if x["class_name"] not in out]
        return out

    def packet_type_usage(self):
        """{packet type id: ["Product / Variant r2 (status)", ...]} over non-superseded revisions."""
        out = {}
        for p, v in self.variants():
            for r in self.list_revisions(p["id"], v["id"]):
                if r["status"] != SUPERSEDED:
                    for x in r["packets"]:
                        out.setdefault(x["packet_type_id"], []).append(
                            f"{p['name']} / {v['name']} r{r['revision']} ({r['status']})")
        return out

    def packet_types_in_revision(self, revision):
        pts = {p["id"]: p for p in self.list_packet_types()}
        return [pts[x["packet_type_id"]] for x in revision["packets"] if x["packet_type_id"] in pts]

