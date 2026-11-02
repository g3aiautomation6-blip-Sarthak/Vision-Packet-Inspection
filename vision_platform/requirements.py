"""Quality requirements: dataset readiness minimums, acceptance criteria and held-out evidence, resolved per TASK
TYPE and per CLASS (risk profile) - never hard-coded per product.

Resolution for one class of one task type:

    task type defaults (quality.task_types.<task>)  ->  the class's profile (quality.profiles.<name>, with `extends`)

The class's profile is the strictest of:
  * quality.class_profiles.<class>                 explicit, change-controlled (platform_config.yaml)
  * the packet type's `risk` field                 catalog data, set with a reason in Products
  * "high" when the class is bound to a specialist (identity confusion is the reason a specialist exists)
  * legacy evidence.high_risk_classes              still honoured
  * otherwise the task type's default profile

"Strictest" is by profile rank (quality.profile_rank); a mapping can make requirements stricter, never weaker.

On top of the profile, REQUIREMENT SETS (catalog data, editable per product / variant / task type in Products) add:
  minimum      {train, val, test} instances per class   - target (warning); blocking only if minimum_mandatory
  recommended  {train, val, test} instances per class   - guidance; blocking only if recommended_mandatory
  minimum_mandatory  false (default): `minimum` is a TARGET (a readiness warning); true: it blocks training

Instance / session minimums are TARGETS unless explicitly mandatory (readiness.enforce_minimums for the profile
values, minimum_mandatory / recommended_mandatory for a requirement set): falling short is reported as a warning
with the actual counts; it blocks training only when someone configured it to. Production approval is decided by
the evaluation gates (acceptance + evidence), never by dataset counts.
  class_overrides {class: {minimum, recommended}}
  sessions     {min_train, min_eval}                     - independent capture sessions per class
  acceptance / evidence                                  - may only be STRICTER than the governed configuration
A class gets the maximum of the profile and every set that covers it (a set covers the classes of its variant's
recipe of that task type, plus its class_overrides). Counts are readiness targets: they make a dataset eligible for
training, they never guarantee accuracy and never approve a model - only the evaluation gates do.

The legacy sections `readiness`, `acceptance`, `evidence` of platform_config.yaml remain the base values of the
"standard" / "high" profiles, so existing configurations keep exactly their thresholds.
"""
import copy

from . import acceptance_rules as AR
from . import tasktypes

READINESS_KEYS = {"min_train_instances": int, "min_val_instances": int, "min_test_instances": int,
                  "min_train_sessions": int, "min_eval_sessions": int}
ACCEPT_KEYS = {"min_precision": float, "min_recall": float, "min_eval_instances": int,
               # optional MANDATORY detector gates (unset = not a gate)
               "min_map50": float, "min_map50_95": float,
               # RECOMMENDED targets: below them an evaluation is PASS_WITH_WARNINGS, never FAIL
               "recommended_precision": float, "recommended_recall": float,
               "recommended_map50": float, "recommended_map50_95": float}
RECOMMENDED_KEYS = {"recommended_precision", "recommended_recall", "recommended_map50", "recommended_map50_95"}
EVIDENCE_KEYS = {"min_heldout_instances": int, "min_heldout_sessions": int}
TASK_ACCEPT_KEYS = {"iou": float, "conf": float, "min_verdict_accuracy": float, "max_false_pass": int}
TASK_EVIDENCE_KEYS = {"required_scenarios": list}
UNIT = {"min_precision", "min_recall", "iou", "conf", "min_verdict_accuracy", "min_map50", "min_map50_95",
        "recommended_precision", "recommended_recall", "recommended_map50", "recommended_map50_95"}


class QualityConfigError(ValueError):
    pass


def _legacy_base(cfg):
    r, a, e = cfg["readiness"], cfg["acceptance"], cfg["evidence"]
    standard = {
        "readiness": {"min_train_instances": r["min_train_instances_per_class"],
                      "min_val_instances": r["min_val_instances_per_class"], "min_test_instances": 0,
                      "min_train_sessions": 1, "min_eval_sessions": 1},
        "acceptance": {"min_precision": a["min_class_precision"], "min_recall": a["min_class_recall"],
                       "min_eval_instances": a["min_eval_instances_per_class"],
                       **{k: a[ck] for k, ck in (("recommended_precision", "recommended_class_precision"),
                                                 ("recommended_recall", "recommended_class_recall"))
                          if a.get(ck) is not None}},
        "evidence": {"min_heldout_instances": e["min_heldout_instances_per_class"], "min_heldout_sessions": 1},
    }
    high = {"extends": "standard",
            "evidence": {"min_heldout_instances": e.get("min_heldout_instances_high_risk",
                                                        e["min_heldout_instances_per_class"])}}
    scen = [s for s, flag in (("pass", "require_pass_case"), ("missing", "require_missing_case"),
                              ("duplicate", "require_duplicate_case")) if e.get(flag, True)]
    tasks = {
        "detection": {"profile": "standard",
                      "acceptance": {"iou": a["iou"], "conf": a["conf"],
                                     "min_verdict_accuracy": a["min_verdict_accuracy"],
                                     "max_false_pass": a["max_false_pass"]},
                      "evidence": {"required_scenarios": scen}},
        "classification": {"profile": "standard",
                           "acceptance": {"conf": 0.5, "min_verdict_accuracy": a["min_verdict_accuracy"],
                                          "max_false_pass": a["max_false_pass"]},
                           "evidence": {"required_scenarios": ["pass", "fail"]}},
    }
    return {"profiles": {"standard": standard, "high": high}, "task_types": tasks,
            "profile_rank": ["standard", "high"], "class_profiles": {}}


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def _check_section(where, sec, keys):
    if not isinstance(sec, dict):
        raise QualityConfigError(f"{where} must be a mapping")
    for k, v in sec.items():
        if k not in keys:
            raise QualityConfigError(f"{where}.{k}: unknown key (allowed: {', '.join(sorted(keys))})")
        t = keys[k]
        if t is list:
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                raise QualityConfigError(f"{where}.{k} must be a list of names")
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise QualityConfigError(f"{where}.{k} must be a number, got {v!r}")
        if t is int and float(v) != int(v):
            raise QualityConfigError(f"{where}.{k} must be a whole number")
        if v < 0:
            raise QualityConfigError(f"{where}.{k} must not be negative")
        if k in UNIT and not 0 <= float(v) <= 1:
            raise QualityConfigError(f"{where}.{k} must be between 0 and 1")


class Requirements:
    """Validated, resolved quality requirements of one configuration + catalog."""

    def __init__(self, cfg, catalog=None, specialist_bound=None):
        self.cfg, self.catalog = cfg, catalog
        self.specialist_bound = specialist_bound or (lambda: set())
        q = _merge(_legacy_base(cfg), cfg.get("quality") or {})
        self.q = q
        self._validate()

    # ------------------------------------------------------------------ validation
    def _validate(self):
        q = self.q
        profiles = q.get("profiles") or {}
        if "standard" not in profiles:
            raise QualityConfigError("quality.profiles.standard is required")
        for name, p in profiles.items():
            for k in p:
                if k not in ("extends", "readiness", "acceptance", "evidence", "description"):
                    raise QualityConfigError(f"quality.profiles.{name}.{k}: unknown key")
            if p.get("extends") and p["extends"] not in profiles:
                raise QualityConfigError(f"quality.profiles.{name}.extends: unknown profile {p['extends']}")
            _check_section(f"quality.profiles.{name}.readiness", p.get("readiness", {}), READINESS_KEYS)
            _check_section(f"quality.profiles.{name}.acceptance", p.get("acceptance", {}), ACCEPT_KEYS)
            _check_section(f"quality.profiles.{name}.evidence", p.get("evidence", {}), EVIDENCE_KEYS)
        for name in profiles:                                    # no cycles
            seen, cur = set(), name
            while cur:
                if cur in seen:
                    raise QualityConfigError(f"quality.profiles: 'extends' cycle at {cur}")
                seen.add(cur)
                cur = profiles[cur].get("extends")
        rank = q.get("profile_rank") or []
        for name in profiles:
            if name not in rank:
                raise QualityConfigError(f"quality.profile_rank must list every profile (missing {name})")
        for tid, t in (q.get("task_types") or {}).items():
            tt = tasktypes.get(tid) if tid in tasktypes.TASK_TYPES else None
            if tt is None:
                raise QualityConfigError(f"quality.task_types.{tid}: unknown task type")
            if t.get("profile") and t["profile"] not in profiles:
                raise QualityConfigError(f"quality.task_types.{tid}.profile: unknown profile {t['profile']}")
            _check_section(f"quality.task_types.{tid}.acceptance", t.get("acceptance", {}), TASK_ACCEPT_KEYS)
            _check_section(f"quality.task_types.{tid}.evidence", t.get("evidence", {}), TASK_EVIDENCE_KEYS)
            bad = set((t.get("evidence") or {}).get("required_scenarios", [])) - set(tt.scenarios)
            if bad:
                raise QualityConfigError(f"quality.task_types.{tid}.evidence.required_scenarios: {sorted(bad)} not "
                                         f"scenarios of {tid} ({', '.join(tt.scenarios)})")
        for c, p in (q.get("class_profiles") or {}).items():
            if p not in profiles:
                raise QualityConfigError(f"quality.class_profiles.{c}: unknown profile {p}")

    # ------------------------------------------------------------------ resolution
    def profile_names(self):
        return list(self.q["profile_rank"])

    def _profile(self, name):
        p = self.q["profiles"][name]
        base = self._profile(p["extends"]) if p.get("extends") else {"readiness": {}, "acceptance": {}, "evidence": {}}
        return {s: {**base[s], **(p.get(s) or {})} for s in ("readiness", "acceptance", "evidence")}

    def _stricter(self, a, b):
        rank = self.q["profile_rank"]
        return a if rank.index(a) >= rank.index(b) else b

    def profile_of(self, class_name, task_type=None):
        """(profile name, [reasons]) of a class."""
        t = (self.q["task_types"].get(tasktypes.task_of({"task_type": task_type})) or {})
        name, why = t.get("profile", "standard"), ["task-type default"]
        cands = []
        cp = (self.q.get("class_profiles") or {}).get(class_name)
        if cp:
            cands.append((cp, "platform_config quality.class_profiles"))
        if self.catalog is not None:
            pt = self.catalog.packet_type_by_class(class_name)
            if pt and pt.get("risk") and pt["risk"] in self.q["profiles"]:
                cands.append((pt["risk"], f"packet type risk ({pt['risk']})"))
        if class_name in set(self.cfg["evidence"].get("high_risk_classes") or []) and "high" in self.q["profiles"]:
            cands.append(("high", "legacy evidence.high_risk_classes"))
        if class_name in self.specialist_bound() and "high" in self.q["profiles"]:
            cands.append(("high", "bound to an identity specialist"))
        for p, reason in cands:
            if self._stricter(p, name) == p and p != name:
                name, why = p, [reason]
            elif p == name and reason not in why:
                why.append(reason)
        return name, why

    # ------------------------------------------------------------------ requirement sets (catalog data)
    SET_SPLITS = ("train", "val", "test")

    def validate_set(self, s):
        """Normalised requirement set, or QualityConfigError. Readiness targets are free (non-negative integers);
        acceptance / evidence may only be at least as strict as the governed configuration."""
        tid = tasktypes.task_of(s)
        tt = tasktypes.TASK_TYPES.get(tid)
        if tt is None or not tt.supported:
            raise QualityConfigError(f"task type {tid!r} is not supported")
        allowed = {"product_id", "variant_id", "task_type", "minimum", "recommended", "recommended_mandatory",
                   "minimum_mandatory",
                   "class_overrides", "sessions", "acceptance", "evidence", "note"}
        bad = set(s) - allowed - {"id", "updated_at", "updated_by", "history", "created_at"}
        if bad:
            raise QualityConfigError(f"requirement set: unknown field(s) {sorted(bad)}")

        def counts(where, d):
            d = d or {}
            if not isinstance(d, dict) or set(d) - set(self.SET_SPLITS):
                raise QualityConfigError(f"{where}: give train / val / test counts")
            out = {}
            for k, v in d.items():
                if isinstance(v, bool) or not isinstance(v, int) or v < 0 or v > 100000:
                    raise QualityConfigError(f"{where}.{k} must be a whole number between 0 and 100000")
                out[k] = v
            return out
        out = {"product_id": s.get("product_id"), "variant_id": s.get("variant_id") or None, "task_type": tid,
               "minimum": counts("minimum", s.get("minimum")), "recommended": counts("recommended", s.get("recommended")),
               "recommended_mandatory": bool(s.get("recommended_mandatory", False)),
               "minimum_mandatory": bool(s.get("minimum_mandatory", False)), "class_overrides": {},
               "sessions": {}, "acceptance": {}, "evidence": {}, "note": str(s.get("note") or "").strip()}
        if not out["product_id"]:
            raise QualityConfigError("a requirement set belongs to a product")
        for sp in self.SET_SPLITS:
            if sp in out["minimum"] and sp in out["recommended"] and out["recommended"][sp] < out["minimum"][sp]:
                raise QualityConfigError(f"recommended {sp} ({out['recommended'][sp]}) is below the minimum "
                                         f"({out['minimum'][sp]})")
        for c, o in (s.get("class_overrides") or {}).items():
            out["class_overrides"][str(c)] = {"minimum": counts(f"class_overrides.{c}.minimum", (o or {}).get("minimum")),
                                              "recommended": counts(f"class_overrides.{c}.recommended",
                                                                    (o or {}).get("recommended"))}
        ses = s.get("sessions") or {}
        if set(ses) - {"min_train", "min_eval"}:
            raise QualityConfigError("sessions: only min_train / min_eval")
        for k, v in ses.items():
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise QualityConfigError(f"sessions.{k} must be a non-negative whole number")
            out["sessions"][k] = v
        base_task = self.for_task(tid, include_sets=False)
        base_cls = self._profile(base_task["profile"])
        acc = s.get("acceptance") or {}
        _check_section("acceptance", acc, {**ACCEPT_KEYS, "min_verdict_accuracy": float, "max_false_pass": int})
        for k, v in acc.items():
            if k in RECOMMENDED_KEYS:
                out["acceptance"][k] = v
                continue
            gov = base_task["acceptance"].get(k, base_cls["acceptance"].get(k))
            if gov is not None and ((k == "max_false_pass" and v > gov) or (k != "max_false_pass" and v < gov)):
                raise QualityConfigError(f"acceptance.{k} = {v} would WEAKEN the governed criterion ({gov}); a "
                                         "product may only make acceptance stricter")
            out["acceptance"][k] = v
        ev = s.get("evidence") or {}
        _check_section("evidence", ev, {**EVIDENCE_KEYS, "required_scenarios": list})
        for k, v in ev.items():
            if k == "required_scenarios":
                miss = set(base_task["evidence"].get("required_scenarios", [])) - set(v)
                badsc = set(v) - set(tt.scenarios)
                if badsc:
                    raise QualityConfigError(f"evidence.required_scenarios: {sorted(badsc)} not scenarios of {tid}")
                if miss:
                    raise QualityConfigError(f"evidence.required_scenarios would drop governed scenario(s) {sorted(miss)}")
            else:
                gov = base_cls["evidence"].get(k)
                if gov is not None and v < gov:
                    raise QualityConfigError(f"evidence.{k} = {v} would WEAKEN the governed minimum ({gov})")
            out["evidence"][k] = v
        return out

    def set_classes(self, s):
        """Classes a requirement set covers: its variant(s)' recipe classes of its task type + class_overrides."""
        out = list((s.get("class_overrides") or {}).keys())
        if self.catalog is None:
            return out
        try:
            prod = self.catalog.get_product(s["product_id"])
        except Exception:
            return out
        for v in prod["variants"]:
            if s.get("variant_id") and v["id"] != s["variant_id"]:
                continue
            revs = [r for r in self.catalog.list_revisions(prod["id"], v["id"])
                    if r["status"] != "superseded" and tasktypes.task_of(r) == s["task_type"]]
            if revs:
                out += [c for c in self.catalog.required_classes(revs[-1]) if c not in out]
        return out

    def sets_for(self, class_name, task_type=None, scope=None):
        if self.catalog is None or not hasattr(self.catalog, "list_requirement_sets"):
            return []
        tid = tasktypes.task_of({"task_type": task_type})
        out = []
        for s in self.catalog.list_requirement_sets():
            if s["task_type"] != tid:
                continue
            if scope and (scope.get("product_id") != s["product_id"] or
                          (s.get("variant_id") and scope.get("variant_id") and s["variant_id"] != scope["variant_id"])):
                continue
            if class_name in self.set_classes(s):
                out.append(s)
        return out

    def for_class(self, class_name, task_type=None, scope=None):
        """Resolved per-class requirements {profile, reasons, readiness, acceptance, evidence, recommended,
        recommended_mandatory, sources}. scope {product_id, variant_id} limits the requirement sets considered
        (default: every set covering the class - the strictest applies)."""
        name, why = self.profile_of(class_name, task_type)
        p = self._profile(name)
        rd, ac, ev = dict(p["readiness"]), dict(p["acceptance"]), dict(p["evidence"])
        rec, mand, sources = {}, False, []
        # where each effective acceptance value comes from (shown with every evaluation gate)
        asrc = {k: f"profile '{name}' (platform_config.yaml acceptance / quality)" for k in ac}
        # which minimums BLOCK training (everything else is a target / warning)
        mandatory = dict(rd) if self.cfg["readiness"].get("enforce_minimums", False) else {}

        def need(k, v):
            mandatory[k] = max(mandatory.get(k, 0), v)
        for s in self.sets_for(class_name, task_type, scope):
            o = (s.get("class_overrides") or {}).get(class_name) or {}
            mn = {**s.get("minimum", {}), **(o.get("minimum") or {})}
            rc = {**s.get("recommended", {}), **(o.get("recommended") or {})}
            for sp in self.SET_SPLITS:
                k = f"min_{sp}_instances"
                if sp in mn:
                    rd[k] = max(rd.get(k, 0), mn[sp])
                    if s.get("minimum_mandatory"):
                        need(k, mn[sp])
                if sp in rc:
                    rec[sp] = max(rec.get(sp, 0), rc[sp])
                    if s.get("recommended_mandatory"):
                        need(k, rc[sp])
            ses = s.get("sessions") or {}
            if "min_train" in ses:
                rd["min_train_sessions"] = max(rd.get("min_train_sessions", 0), ses["min_train"])
                if s.get("minimum_mandatory"):
                    need("min_train_sessions", ses["min_train"])
            if "min_eval" in ses:
                rd["min_eval_sessions"] = max(rd.get("min_eval_sessions", 0), ses["min_eval"])
                if s.get("minimum_mandatory"):
                    need("min_eval_sessions", ses["min_eval"])
            for k, v in (s.get("acceptance") or {}).items():
                if k in RECOMMENDED_KEYS:                       # guidance of this product: applies as given
                    ac[k] = v
                    asrc[k] = f"requirement set {s.get('label') or s['id']}"
                elif k in ACCEPT_KEYS and v >= ac.get(k, v):   # mandatory: only ever stricter
                    ac[k] = v
                    asrc[k] = f"requirement set {s.get('label') or s['id']}"
            for k, v in (s.get("evidence") or {}).items():
                if k in EVIDENCE_KEYS:
                    ev[k] = max(ev.get(k, v), v)
            mand |= bool(s.get("recommended_mandatory"))
            sources.append({"id": s["id"], "label": s.get("label") or s["id"]})
        return {"class": class_name, "profile": name, "reasons": why, "readiness": rd, "acceptance": ac,
                "evidence": ev, "recommended": rec, "recommended_mandatory": mand, "sources": sources,
                "mandatory": mandatory, "acceptance_sources": asrc}

    def for_task(self, task_type=None, scope=None, include_sets=True):
        """Task-level criteria: {acceptance: {iou, conf, min_verdict_accuracy, max_false_pass}, evidence:
        {required_scenarios}} - requirement sets of the scope may add scenarios / tighten verdict criteria."""
        tid = tasktypes.task_of({"task_type": task_type})
        t = self.q["task_types"].get(tid) or {}
        out = {"task_type": tid, "profile": t.get("profile", "standard"),
               "acceptance": dict(t.get("acceptance") or {}), "evidence": dict(t.get("evidence") or {})}
        if include_sets and scope and self.catalog is not None and hasattr(self.catalog, "list_requirement_sets"):
            for s in self.catalog.list_requirement_sets():
                if s["task_type"] != tid or s["product_id"] != scope.get("product_id") or \
                        (s.get("variant_id") and s["variant_id"] != scope.get("variant_id")):
                    continue
                sc = (s.get("evidence") or {}).get("required_scenarios")
                if sc:
                    cur = out["evidence"].setdefault("required_scenarios", [])
                    out["evidence"]["required_scenarios"] = cur + [x for x in sc if x not in cur]
                a = s.get("acceptance") or {}
                if "min_verdict_accuracy" in a:
                    out["acceptance"]["min_verdict_accuracy"] = max(out["acceptance"].get("min_verdict_accuracy", 0),
                                                                    a["min_verdict_accuracy"])
                if "max_false_pass" in a:
                    out["acceptance"]["max_false_pass"] = min(out["acceptance"].get("max_false_pass", 0),
                                                              a["max_false_pass"])
        return out

    def summary(self):
        return {"profiles": {n: self._profile(n) for n in self.q["profile_rank"]},
                "profile_rank": list(self.q["profile_rank"]),
                "task_types": {k: self.for_task(k) for k in self.q["task_types"]},
                "class_profiles": dict(self.q.get("class_profiles") or {}),
                # detection classes are judged by this versioned rule - NOT by the profiles' min precision / recall
                "detection_rule": {"profile": AR.PROFILE, "max_difference_pp": float(
                    (self.cfg.get("acceptance") or {}).get("max_precision_recall_difference_pp", AR.MAX_DIFFERENCE_PP))}}
