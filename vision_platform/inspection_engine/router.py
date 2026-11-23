"""RecognitionRouter: which observations may vote for which identity (rules = product configuration).

  * classes in `recognition.no_identity_in_hand` (3.6 kW: the two look-alike connectors): NO identity vote while
    held / moving - the box stays a packet candidate; they vote only when stable above the inverter.
  * every other recipe class votes in the hand and above the inverter.
  * `recognition.lookalike_classes` may be decided by a dedicated classifier, only when placed:
        disabled       - not called
        advisory       - called and logged, never changes the vote
        correct        - auto-correction: a CONFIDENT answer (passed its own tau / margin / quality gates) replaces the
                         detector's choice between the look-alikes (recorded as corrected_from); OTHER_UNKNOWN = no
                         vote; ABSTAIN / UNKNOWN = the detector's vote stands. Temporal consistency = identity window.
        authoritative  - its answer replaces the detector's choice between the look-alikes (UNKNOWN = no vote)
    Shape / colour (OpenCV) evidence is always advisory; a missing visible feature is never proof of a class.
  * below the identity confidence: no vote.
"""
from __future__ import annotations


class RecognitionRouter:
    def __init__(self, cfg, min_identity_conf=None, classifier=None, geometry=None):
        r = cfg["recognition"]
        self.min_conf = float(min_identity_conf if min_identity_conf is not None else cfg["identity"]["min_conf"])
        self.placed_only = set(r["no_identity_in_hand"])
        self.lookalike = set(r["lookalike_classes"])
        self.multi_piece = set(r.get("multi_piece_classes") or ())   # classifier asked too: evidence only (physical.py)
        self.other_class = r.get("lookalike_other_class")   # the look-alikes' sibling (one bag)
        self.clf_mode = r["lookalike_classifier"]["mode"] if classifier is not None else "disabled"
        self.classifier, self.geometry = classifier, geometry

    def vote(self, det, placed, t, crop_fn=None):
        """det: Det; placed: track is stable above the inverter; crop_fn(): BGR crop of the packet (lazy)."""
        v = {"t": t, "identity": det.class_name, "conf": round(det.conf, 4), "accepted": False, "source": "detector",
             "context": "above_inverter" if placed else "in_hand"}
        if det.class_name in self.multi_piece and placed and self.clf_mode != "disabled" and crop_fn is not None:
            # "is this really not a P2 / P3?" - evidence; asked also below the vote confidence: a bag with only some
            # pieces of P1 often stays under it (physical.py: low-confidence pieces)
            v["specialist"] = dict(self.classifier.classify(crop_fn(), yolo_class=det.class_name))
            r = v["specialist"]
            knows = det.class_name in (getattr(self.classifier, "map", {}) or {}).values()
            if (knows and self.clf_mode == "correct" and det.conf >= self.min_conf and r.get("identity") in self.lookalike):
                # a classifier that KNOWS P1 confidently says P2 / P3: the detector's P1 is corrected (real P2 read P1)
                return {**v, "identity": r["identity"], "accepted": True, "source": "specialist_correction",
                        "corrected_from": det.class_name,
                        "reason": f"auto-corrected {det.class_name} -> {r['identity']} ({r.get('reason')})"}
        if (det.class_name == self.other_class and det.class_name not in self.multi_piece
                and det.conf >= self.min_conf and self.clf_mode == "correct" and crop_fn is not None
                and det.class_name in (getattr(self.classifier, "map", {}) or {}).values()):
            # 2026-11-21: a P2 bag read P1 by the detector. A classifier that KNOWS that class and confidently says
            # P2 / P3 corrects the vote (placed) or withholds it (in the hand, where P2 / P3 never vote - so the
            # wrong P1 cannot lock in while it is carried); any other answer changes nothing (not even as evidence)
            r = self.classifier.classify(crop_fn(), yolo_class=det.class_name)
            if r.get("identity") in self.lookalike and not placed and r["identity"] in self.placed_only:
                return {**v, "specialist": dict(r), "identity": None, "source": "specialist",
                        "reason": f"classifier says {r['identity']} - not accepted in the hand ({r.get('reason')})"}
            if r.get("identity") in self.lookalike:
                return {**v, "specialist": dict(r), "identity": r["identity"], "accepted": True,
                        "source": "specialist_correction", "corrected_from": det.class_name,
                        "reason": f"auto-corrected {det.class_name} -> {r['identity']} ({r.get('reason')})"}
        if det.conf < self.min_conf:
            return {**v, "identity": None, "reason": f"conf {det.conf:.2f} < {self.min_conf}"}
        if det.class_name in self.placed_only and not placed:
            return {**v, "identity": None, "reason": "identity of this packet is not accepted in the hand"}
        if det.class_name in self.lookalike and placed:
            if self.clf_mode != "disabled" and crop_fn is not None:
                r = self.classifier.classify(crop_fn(), yolo_class=det.class_name)
                v["specialist"] = dict(r)                  # the specialist's own result, logged as evidence
                if self.clf_mode == "correct":
                    ident = r.get("identity")
                    if r.get("status") == "OTHER_UNKNOWN":    # not a look-alike at all: never forced into one
                        return {**v, "identity": None, "source": "specialist",
                                "reason": f"specialist OTHER_UNKNOWN: {r.get('reason')}"}
                    if ident and ident != det.class_name:
                        return {**v, "identity": ident, "accepted": True, "source": "specialist_correction",
                                "corrected_from": det.class_name,
                                "reason": f"auto-corrected {det.class_name} -> {ident} ({r.get('reason')})"}
                    if ident:
                        return {**v, "accepted": True, "source": "specialist",
                                "reason": f"detector and specialist agree ({r.get('reason')})"}
                    return {**v, "accepted": True, "reason": f"placed; specialist {r.get('status')} - detector vote"}
                if self.clf_mode == "authoritative":
                    ident = r.get("identity", r.get("predicted_class"))
                    if ident is None:                      # ABSTAIN / UNKNOWN / OTHER_UNKNOWN: no identity vote
                        return {**v, "identity": None, "source": "specialist",
                                "reason": f"specialist {r.get('status')}: {r.get('reason')}"}
                    if ident != det.class_name:            # detector and specialist disagree -> conflict evidence
                        return {**v, "identity": None, "conflict": True, "source": "specialist",
                                "reason": f"conflict: detector {det.class_name} vs specialist {ident}"}
                    return {**v, "identity": ident, "accepted": True, "source": "specialist",
                            "reason": f"detector and specialist agree ({r.get('reason')})"}
            if self.geometry is not None and crop_fn is not None:
                try:
                    v["geometry_advisory"] = self.geometry(crop_fn(), det.class_name)
                except Exception as e:  # noqa: BLE001 - advisory only, never blocks
                    v["geometry_advisory"] = {"error": repr(e)[:120]}
        return {**v, "accepted": True, "reason": "placed above the inverter" if placed else "accepted"}
