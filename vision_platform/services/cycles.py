"""Cycle-level inspection evaluation (evaluation kind D) for any product / variant / recipe.

Ground truth = LABELLED CYCLES (workspace/cycles/labels/<id>.json), written by a person:
    product_id, variant_id, recipe_revision, source {type: video, video_id, sha256}
    expected {class: {present: n, placed: yes | no | unknown}}   what is physically in the product at the end;
                                                                 `placed` only for packets HIDDEN after placement
    events [{t, class, event: placed | removed}]                  optional timed ground-truth events
    final_result PASS | FAIL                                     the person's verdict (UNCERTAIN is not a truth)
    status draft | confirmed, provenance, labelled_by / at, notes
A label is validated against its recipe: a final result that contradicts the labelled counts under the recipe's own
rules is refused (ground truth is never inferred to make it fit). Drafts imported from recorded videos carry their
provenance and must be confirmed by a person.

Frozen CYCLE SETS (workspace/cycles/sets/<id>.json) list confirmed labels with content hashes, the recipe revision and
the placement rules snapshot -> an evaluation is reproducible from (cycle set, model checksum, configuration).

Evaluation runs the ACTUAL configured inspection engine on each recorded cycle (live_engine.run_video_cycle by
default) and compares, per cycle: final decision, per-packet counts, missing / duplicate detection, placement of
packets hidden after placement (only where the label says yes/no), and - informational - confirmed locks vs labelled
placement events (a lock is never counted as proof of placement). Nothing here is product-specific.

Acceptance: profile `cycle_decision_v1` (config cycle_acceptance), versioned independently of detector acceptance:
    FAIL when a false PASS exceeds max_false_pass or cycle accuracy < min_cycle_accuracy (on enough cycles)
    INSUFFICIENT_EVIDENCE when fewer than min_cycles confirmed cycles, NOT_EVALUATED when none.
"""
import hashlib
import json
from pathlib import Path

from ..storage import current_user, new_id, now_iso, read_json, write_json
from .rules import FAIL, PASS, UNCERTAIN, evaluate_counts

PROFILE = "cycle_decision_v1"
TRUTHS = (PASS, FAIL)
PLACED = ("yes", "no", "unknown")


class CycleError(ValueError):
    pass


def _hash(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode(), usedforsecurity=False).hexdigest()[:16]


class CycleService:
    def __init__(self, ws, cfg, catalog, datasets, models, model_cache=None, specialists=None, verification=None):
        self.ws, self.cfg, self.catalog, self.datasets = ws, cfg, catalog, datasets
        self.models, self.model_cache, self.specialists, self.verification = models, model_cache, specialists, verification
        self.dir = ws.root / "cycles"
        for d in ("labels", "sets", "reports"):
            (self.dir / d).mkdir(parents=True, exist_ok=True)

    @property
    def acc(self):
        return {"profile": PROFILE, "max_false_pass": 0, "min_cycle_accuracy": 0.95, "min_cycles": 5,
                "event_tolerance_s": 3.0, **(self.cfg.get("cycle_acceptance") or {})}

    # ---------------------------------------------------------------- labels
    def _rev(self, pid, vid, n):
        r = self.catalog.get_revision(pid, vid, int(n))
        if r["status"] == "draft":
            raise CycleError(f"recipe r{n} is a draft - label cycles against a submitted / active recipe")
        return r

    def validate(self, lab):
        """Problems of a label ([] = valid)."""
        out = []
        try:
            rev = self._rev(lab["product_id"], lab["variant_id"], lab["recipe_revision"])
        except Exception as e:
            return [f"recipe: {e}"]
        req = self.catalog.expected_counts(rev)
        placement = self.catalog.placement_rules(rev, self.cfg)
        known = set(req) | set(self.catalog.variant_classes(lab["product_id"], lab["variant_id"]))
        exp = lab.get("expected") or {}
        for c, e in exp.items():
            if c not in known:
                out.append(f"{c}: not a packet of this product")
                continue
            if not isinstance(e.get("present"), int) or e["present"] < 0:
                out.append(f"{c}: 'present' must be a whole number >= 0")
            pl = e.get("placed", "unknown")
            if pl not in PLACED:
                out.append(f"{c}: 'placed' must be yes / no / unknown")
            hidden = (placement.get(c) or {}).get("mode") == "hidden_after_placement"
            if pl != "unknown" and not hidden:
                out.append(f"{c}: placement can only be labelled for packets hidden after placement")
        miss = [c for c in req if c not in exp]
        if miss:
            out.append("every recipe packet needs a label: " + ", ".join(miss))
        if lab.get("final_result") not in TRUTHS:
            out.append("final_result must be PASS or FAIL (a person's verdict; UNCERTAIN is not ground truth)")
        elif not out:
            present = {c: e["present"] for c, e in exp.items()}
            implied = evaluate_counts(req, present, rev["rules"]["fail_on_unexpected"],
                                      optional=rev["rules"].get("optional"))["result"]
            if implied != lab["final_result"]:
                out.append(f"final result {lab['final_result']} contradicts the labelled packets under recipe "
                           f"r{rev['revision']} (they imply {implied}) - correct the counts or the result")
        for ev in lab.get("events") or []:
            if ev.get("class") not in known or ev.get("event") not in ("placed", "removed") or \
                    not isinstance(ev.get("t"), (int, float)) or ev["t"] < 0:
                out.append(f"invalid event {ev}")
        src = lab.get("source") or {}
        if src.get("type") == "video":
            try:
                v = self.datasets.get_video(src["video_id"])
                if src.get("sha256") and v.get("sha256") != src["sha256"]:
                    out.append("the source video changed since labelling (checksum differs)")
            except Exception:
                out.append(f"source video {src.get('video_id')} not found")
        else:
            out.append("a cycle needs a recorded source (video)")
        return out

    def save_label(self, lab, reason=""):
        lab = dict(lab)
        lab.setdefault("id", new_id("cyc"))
        lab.setdefault("events", [])
        lab["status"] = "draft"
        lab["labelled_by"], lab["labelled_at"] = current_user(), now_iso()
        old = read_json(self.dir / "labels" / f"{lab['id']}.json")
        if old and old.get("status") == "confirmed" and any(
                lab["id"] in s.get("label_hashes", {}) for s in self.list_sets()):
            raise CycleError("this label belongs to a frozen cycle set - create a new label instead of editing it")
        lab["history"] = (old or {}).get("history", []) + ([{"at": now_iso(), "by": current_user(), "reason": reason}]
                                                           if old else [])
        lab["problems"] = self.validate(lab)
        write_json(self.dir / "labels" / f"{lab['id']}.json", lab)
        self.ws.audit("cycles.label", lab["id"], product=lab["product_id"], variant=lab["variant_id"])
        return lab

    def confirm(self, label_id):
        lab = self.get_label(label_id)
        probs = self.validate(lab)
        if probs:
            raise CycleError("cannot confirm: " + "; ".join(probs))
        lab.update(status="confirmed", confirmed_by=current_user(), confirmed_at=now_iso(), problems=[])
        write_json(self.dir / "labels" / f"{label_id}.json", lab)
        self.ws.audit("cycles.confirm", label_id)
        return lab

    def get_label(self, label_id):
        x = read_json(self.dir / "labels" / f"{label_id}.json")
        if x is None:
            raise CycleError(f"unknown labelled cycle {label_id}")
        return x

    def list_labels(self, pid=None, vid=None):
        out = [read_json(f) for f in sorted((self.dir / "labels").glob("cyc_*.json"))]
        return [x for x in out if x and (pid is None or x["product_id"] == pid) and (vid is None or x["variant_id"] == vid)]

    def import_videos(self, pid, vid, revision=None):
        """DRAFT labels from the variant's recorded videos that carry person-labelled packet counts. The final
        result is derived from those counts under the recipe (provenance says so); placement of hidden packets is
        'unknown' until a person labels it; every draft needs confirmation."""
        rev = self._rev(pid, vid, revision) if revision else self.catalog.active_revision(pid, vid)
        if rev is None:
            subm = [r for r in self.catalog.list_revisions(pid, vid) if r["status"] not in ("draft", "superseded")]
            rev = subm[-1] if subm else None
        if rev is None:
            raise CycleError("the variant has no submitted / active recipe to label cycles against")
        req = self.catalog.expected_counts(rev)
        have = {(x.get("source") or {}).get("video_id") for x in self.list_labels(pid, vid)}
        made = []
        for v in self.datasets.list_videos(pid, vid):
            if v["id"] in have or not v.get("true_counts"):
                continue
            exp = {c: {"present": int(v["true_counts"].get(c, 0)), "placed": "unknown"} for c in req}
            implied = evaluate_counts(req, {c: e["present"] for c, e in exp.items()}, rev["rules"]["fail_on_unexpected"],
                                      optional=rev["rules"].get("optional"))["result"]
            made.append(self.save_label({
                "product_id": pid, "variant_id": vid, "recipe_revision": rev["revision"],
                "source": {"type": "video", "video_id": v["id"], "sha256": v.get("sha256"), "name": v["original_name"]},
                "expected": exp, "final_result": implied,
                "provenance": {"from": "recorded video with person-labelled packet counts",
                               "final_result": "derived from the labelled counts under the recipe - confirm it",
                               "placement": "unknown until labelled"}}))
        return made

    # ---------------------------------------------------------------- frozen sets
    def list_sets(self, pid=None, vid=None):
        out = [read_json(f) for f in sorted((self.dir / "sets").glob("cs_*.json"))]
        return [x for x in out if x and (pid is None or x["product_id"] == pid) and (vid is None or x["variant_id"] == vid)]

    def get_set(self, sid):
        x = read_json(self.dir / "sets" / f"{sid}.json")
        if x is None:
            raise CycleError(f"unknown cycle set {sid}")
        return x

    def freeze(self, pid, vid, label_ids=None, note=""):
        labs = [self.get_label(i) for i in label_ids] if label_ids else \
            [x for x in self.list_labels(pid, vid) if x["status"] == "confirmed"]
        if not labs:
            raise CycleError("no confirmed labelled cycle to freeze")
        bad = [x["id"] for x in labs if x["status"] != "confirmed" or (x["product_id"], x["variant_id"]) != (pid, vid)]
        if bad:
            raise CycleError("only confirmed cycles of this product variant can be frozen: " + ", ".join(bad))
        revs = sorted({x["recipe_revision"] for x in labs})
        if len(revs) > 1:
            raise CycleError(f"the cycles were labelled against different recipe revisions {revs} - freeze them "
                             "separately (two recipe versions are never mixed)")
        rev = self._rev(pid, vid, revs[0])
        sid = new_id("cs")
        s = {"id": sid, "product_id": pid, "variant_id": vid, "recipe_revision": revs[0],
             "recipe_packets": self.catalog.expected_counts(rev), "rules": rev["rules"],
             "placement": self.catalog.placement_rules(rev, self.cfg),
             "labels": [x["id"] for x in labs], "label_hashes": {x["id"]: _hash({k: x[k] for k in (
                 "expected", "events", "final_result", "source", "recipe_revision")}) for x in labs},
             "content": {x["id"]: {k: x[k] for k in ("expected", "events", "final_result", "source")} for x in labs},
             "note": note, "created_at": now_iso(), "created_by": current_user()}
        write_json(self.dir / "sets" / f"{sid}.json", s)
        self.ws.audit("cycles.freeze", sid, product=pid, variant=vid, cycles=len(labs))
        return s

    # ---------------------------------------------------------------- evaluation
    def status(self, pid, vid):
        labs = self.list_labels(pid, vid)
        return {"labels": len(labs), "confirmed": sum(1 for x in labs if x["status"] == "confirmed"),
                "drafts": sum(1 for x in labs if x["status"] == "draft"), "sets": len(self.list_sets(pid, vid)),
                "videos_with_counts": sum(1 for v in self.datasets.list_videos(pid, vid) if v.get("true_counts")),
                "evaluation": "NOT EVALUATED - no labelled inspection cycles" if not labs else None}

    def _engine_runner(self, model, cs, specialist_weights=None):
        from .live_engine import run_video_cycle
        loaded = self.model_cache.get(model["id"]) if self.model_cache else None
        labels = {}
        rev = self.catalog.get_revision(cs["product_id"], cs["variant_id"], cs["recipe_revision"])
        labels = {x["class_name"]: x["slot"] for x in rev["packets"]}

        def run(cid, content):
            v = self.datasets.get_video(content["source"]["video_id"])
            return run_video_cycle(self.cfg, model, self.models.weights_path(model["id"]), loaded,
                                   self.datasets.video_path(v["id"]), cs["recipe_packets"], cs["rules"], labels,
                                   specialist_weights, stride=int(self.cfg["evidence"]["video_ai_stride"]),
                                   aliases=self.catalog.specialist_aliases(), placement=cs["placement"])
        return run

    def evaluate(self, set_id, model_id, runner=None, progress=None):
        """Run every cycle of a frozen set through the inspection engine and compare with the ground truth."""
        cs = self.get_set(set_id)
        model = self.models.get_model(model_id)
        acc = self.acc
        missing_cls = [c for c in cs["recipe_packets"] if c not in (model.get("classes") or [])]
        if missing_cls:
            raise CycleError(f"the model cannot detect {', '.join(missing_cls)} - not compatible with this recipe")
        if runner is None:
            spec = self.specialists.deployed() if self.specialists else None
            runner = self._engine_runner(model, cs, self.specialists.weights_path(spec["id"]) if spec else None)
        hidden = {c for c, r in (cs.get("placement") or {}).items() if r.get("mode") == "hidden_after_placement"}
        req = cs["recipe_packets"]
        rows = []
        for i, cid in enumerate(cs["labels"]):
            if progress:
                progress(i, len(cs["labels"]), cid)
            truth = cs["content"][cid]
            try:
                pred = runner(cid, truth)
            except Exception as e:
                rows.append({"cycle": cid, "error": f"{type(e).__name__}: {e}", "outcome": "ERROR"})
                continue
            rows.append(self._compare(cid, truth, pred, req, hidden, acc))
        res = self._metrics(rows, req, hidden, acc)
        rid = new_id("cev")
        rep = {"id": rid, "kind": "cycle", "profile": acc["profile"], "cycle_set": set_id,
               "product_id": cs["product_id"], "variant_id": cs["variant_id"], "recipe_revision": cs["recipe_revision"],
               "manifest": {"model": {"id": model["id"], "md5": model.get("md5"), "classes": model.get("classes")},
                            "cycle_set": set_id, "label_hashes": cs["label_hashes"], "placement": cs["placement"],
                            "rules": cs["rules"], "profile": acc, "engine": "live_engine.run_video_cycle",
                            "stride": int(self.cfg["evidence"]["video_ai_stride"])},
               "cycles": rows, **res, "finished_at": now_iso(), "started_by": current_user()}
        rep["manifest"]["fingerprint"] = _hash({k: rep["manifest"][k] for k in ("model", "label_hashes", "placement",
                                                                               "rules", "profile", "stride")})
        write_json(self.dir / "reports" / f"{rid}.json", rep)
        self.ws.audit("cycles.evaluate", rid, model=model_id, cycle_set=set_id, status=res["acceptance"]["status"])
        return rep

    @staticmethod
    def _compare(cid, truth, pred, req, hidden, acc):
        exp = truth["expected"]
        present = {c: e["present"] for c, e in exp.items()}
        det = pred.get("detected") or pred.get("counts") or {}
        res = pred.get("result")
        tr = truth["final_result"]
        unver = pred.get("unverifiable") or {}
        if res == UNCERTAIN:
            outcome = "INCOMPLETE_EVIDENCE" if unver or pred.get("blocked") else "UNCERTAIN"
        elif res == tr:
            outcome = "CORRECT_PASS" if tr == PASS else "CORRECT_FAIL"
        else:
            outcome = "FALSE_PASS" if res == PASS else "FALSE_FAIL"
        per = {}
        why = []
        for c in req:
            t, p = present.get(c, 0), int(det.get(c, 0))
            k = "exact" if t == p else ("missed" if p < t else "extra")
            per[c] = {"truth": t, "predicted": p, "result": k}
            if k != "exact":
                why.append(f"{c}: labelled {t}, engine counted {p}" + (" (hidden after placement - not confirmed)"
                                                                      if c in hidden and c in unver else ""))
        miss_truth = {c for c, q in req.items() if present.get(c, 0) < q}
        dup_truth = {c for c, q in req.items() if present.get(c, 0) > q}
        caught_miss = {c for c in miss_truth if c in (pred.get("missing") or {})}
        caught_dup = {c for c in dup_truth if c in (pred.get("duplicates") or {})}
        placement = {}
        for c in hidden:
            pl = (exp.get(c) or {}).get("placed", "unknown")
            if pl == "unknown":
                continue
            confirmed = int(det.get(c, 0)) >= 1
            placement[c] = {"truth": pl, "engine": "confirmed" if confirmed else ("unverifiable" if c in unver else
                                                                                 "not seen"),
                            "correct": (pl == "yes") == confirmed}
            if not placement[c]["correct"]:
                why.append(f"{c}: placement labelled {pl}, engine {placement[c]['engine']}")
        ev = []
        locks = pred.get("lock_events") or []
        for e in truth.get("events") or []:
            if e["event"] != "placed":
                continue
            hit = any(x.get("class_name") == e["class"] and x.get("event") == "CONFIRMED" and
                      abs(float(x.get("t", -1e9)) - e["t"]) <= acc["event_tolerance_s"] for x in locks)
            ev.append({"class": e["class"], "t": e["t"], "confirmed_lock_within_tolerance": hit})
        if outcome in ("FALSE_PASS", "FALSE_FAIL", "UNCERTAIN", "INCOMPLETE_EVIDENCE") and not why:
            why.append("counts agree but the decision differs: " + "; ".join(pred.get("reasons") or []))
        return {"cycle": cid, "truth": tr, "predicted": res, "outcome": outcome, "reasons": pred.get("reasons") or [],
                "per_packet": per, "missing_truth": sorted(miss_truth), "missing_caught": sorted(caught_miss),
                "duplicate_truth": sorted(dup_truth), "duplicate_caught": sorted(caught_dup),
                "placement": placement, "events": ev, "explanation": why}

    @staticmethod
    def _metrics(rows, req, hidden, acc):
        ok = [r for r in rows if r["outcome"] != "ERROR"]
        n = len(ok)
        cnt = {k: sum(1 for r in ok if r["outcome"] == k) for k in
               ("CORRECT_PASS", "CORRECT_FAIL", "FALSE_PASS", "FALSE_FAIL", "UNCERTAIN", "INCOMPLETE_EVIDENCE")}
        truth_fail = sum(1 for r in ok if r["truth"] == FAIL)
        truth_pass = n - truth_fail
        rate = lambda a, b: (a / b) if b else None                                  # noqa: E731
        per = {c: {"cycles": n, "exact": sum(1 for r in ok if r["per_packet"][c]["result"] == "exact"),
                   "missed": sum(1 for r in ok if r["per_packet"][c]["result"] == "missed"),
                   "extra": sum(1 for r in ok if r["per_packet"][c]["result"] == "extra")} for c in req}
        mt = sum(len(r["missing_truth"]) for r in ok)
        dt = sum(len(r["duplicate_truth"]) for r in ok)
        pl = [v for r in ok for v in r["placement"].values()]
        evs = [e for r in ok for e in r["events"]]
        m = {"cycles": n, "errors": len(rows) - n, "outcomes": cnt,
             "cycle_accuracy": rate(cnt["CORRECT_PASS"] + cnt["CORRECT_FAIL"], n),
             "false_pass_rate": rate(cnt["FALSE_PASS"], truth_fail), "false_fail_rate": rate(cnt["FALSE_FAIL"], truth_pass),
             "uncertain_rate": rate(cnt["UNCERTAIN"], n), "incomplete_rate": rate(cnt["INCOMPLETE_EVIDENCE"], n),
             "per_packet": per,
             "missing_detection": {"labelled": mt, "caught": sum(len(r["missing_caught"]) for r in ok)},
             "duplicate_detection": {"labelled": dt, "caught": sum(len(r["duplicate_caught"]) for r in ok)},
             "hidden_placement": {"labelled": len(pl), "correct": sum(1 for v in pl if v["correct"]),
                                  "classes": sorted(hidden)},
             "events": {"labelled_placements": len(evs), "confirmed_lock_within_tolerance": sum(
                 1 for e in evs if e["confirmed_lock_within_tolerance"]),
                        "note": "informational: a confirmed lock is not proof of placement"}}
        if n == 0:
            status, reason = "NOT_EVALUATED", "no labelled cycle could be evaluated"
        elif cnt["FALSE_PASS"] > acc["max_false_pass"]:
            status, reason = "FAIL", f"{cnt['FALSE_PASS']} false PASS (max {acc['max_false_pass']})"
        elif n < acc["min_cycles"]:
            status, reason = "INSUFFICIENT_EVIDENCE", f"{n} cycle(s) < {acc['min_cycles']} required"
        elif m["cycle_accuracy"] < acc["min_cycle_accuracy"]:
            status, reason = "FAIL", f"cycle accuracy {m['cycle_accuracy']:.2f} < {acc['min_cycle_accuracy']}"
        else:
            status, reason = "PASS", f"{n} cycles, accuracy {m['cycle_accuracy']:.2f}, false PASS {cnt['FALSE_PASS']}"
        if status in ("PASS", "INSUFFICIENT_EVIDENCE") and (cnt["UNCERTAIN"] or cnt["INCOMPLETE_EVIDENCE"]):
            reason += f"; {cnt['UNCERTAIN']} uncertain, {cnt['INCOMPLETE_EVIDENCE']} with incomplete evidence"
        return {"metrics": m, "acceptance": {"profile": acc["profile"], "status": status, "reason": reason,
                                             "criteria": {k: acc[k] for k in ("max_false_pass", "min_cycle_accuracy",
                                                                              "min_cycles")}}}

    def list_reports(self, pid=None, vid=None):
        out = [read_json(f) for f in sorted((self.dir / "reports").glob("cev_*.json"), reverse=True)]
        return [x for x in out if x and (pid is None or x["product_id"] == pid) and (vid is None or x["variant_id"] == vid)]

    def get_report(self, rid):
        x = read_json(self.dir / "reports" / f"{rid}.json")
        if x is None:
            raise CycleError(f"unknown cycle evaluation {rid}")
        return x
