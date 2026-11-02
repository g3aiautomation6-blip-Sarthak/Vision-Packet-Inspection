"""Recipe rules: expected packet quantities vs counted packets -> PASS / FAIL / UNCERTAIN with operator reasons.
Pure functions, shared by image inspection, live inspection and evaluation (one rule set for all modes).

Same semantics as the POC2 cycle engine, generalised to quantities:
  MISSING    fewer than expected of a recipe packet
  DUPLICATE  more than expected of a recipe packet
  UNEXPECTED a class that is not in the recipe - reported, and a FAIL only when rules.fail_on_unexpected is set
  UNCERTAIN  never a PASS: the counts would PASS but there is unresolved evidence that could change them (a recipe
             packet detected just below the confidence threshold, a track that never became confirmed, or a
             blocking condition such as an unavailable model component). A FAIL stays FAIL; uncertainty is added
             to its reasons.
"""
PASS, FAIL, UNCERTAIN = "PASS", "FAIL", "UNCERTAIN"


def evaluate_counts(expected, detected, fail_on_unexpected=False, labels=None, uncertain=None, blockers=None,
                    unverifiable=None, optional=None):
    """expected: {class: qty}; detected: {class: count}; labels: {class: operator text (the recipe slot label)};
    uncertain: {class: n} unresolved detections of that class; blockers: [text] conditions that forbid a PASS;
    unverifiable: {class: n} recipe packets whose presence cannot be established either way (e.g. a packet hidden
    after placement whose placement was not confirmed) - not MISSING, but never a PASS.
    optional: {class: max qty} recipe packets that MAY be present (0..qty): never MISSING, more than qty = DUPLICATE
    (from the recipe rows marked not required; the recipe's rules carry them as rules["optional"])."""
    labels = labels or {}
    opt = set(optional or {})
    lab = lambda c: labels.get(c, c)
    unver = {c: n for c, n in (unverifiable or {}).items() if n > 0 and c in expected}
    unc = {c: n for c, n in (uncertain or {}).items() if n > 0 and c in expected}
    # MISSING only when DEFINITE: a shortfall covered by unconfirmed detections of that class is not established
    # either way (UNCERTAIN, never PASS); what remains beyond them is missing
    missing = {c: q - detected.get(c, 0) - unc.get(c, 0) for c, q in expected.items()
               if detected.get(c, 0) + unc.get(c, 0) < q and c not in unver and c not in opt}
    unver = {c: n for c, n in unver.items() if c not in opt}
    extra = {c: detected[c] - q for c, q in expected.items() if detected.get(c, 0) > q}
    unexpected = {c: n for c, n in detected.items() if c not in expected and n > 0}
    reasons = []
    if missing:
        reasons.append("MISSING: " + ", ".join(f"{lab(c)} x{n}" for c, n in missing.items()))
    if extra:
        reasons.append("DUPLICATE PACKET: " + ", ".join(f"{lab(c)} +{n}" for c, n in extra.items()))
    if unexpected and fail_on_unexpected:
        reasons.append("UNEXPECTED: " + ", ".join(f"{c} x{n}" for c, n in unexpected.items()))
    result = FAIL if reasons else PASS
    notes = []
    if unc:
        notes.append("UNCERTAIN: " + ", ".join(f"{lab(c)} ({n} unconfirmed detection(s))" for c, n in unc.items()))
    if unver:
        notes.append("UNVERIFIABLE: " + ", ".join(f"{lab(c)} x{n} (placement not confirmed / out of view)"
                                                  for c, n in unver.items()))
    for b in blockers or []:
        notes.append("BLOCKED: " + b)
    if result == PASS and notes:
        result = UNCERTAIN                                   # never a silent PASS
    return {"result": result, "reasons": reasons + notes, "missing": missing, "duplicates": extra,
            "unexpected": unexpected, "uncertain": unc, "unverifiable": unver, "blocked": list(blockers or []),
            "expected": dict(expected), "detected": dict(detected)}


def evaluate_label(outcomes, predictions, min_conf, labels=None, blockers=None, margin=0.0):
    """Classification recipe: outcomes {class: "pass"|"fail"}; predictions [{class_name, conf}] highest first.
    PASS only when the top label is a 'pass' class with confidence >= min_conf; a 'fail' class (or a class outside
    the recipe) above min_conf is FAIL; anything below min_conf is UNCERTAIN - never a silent PASS. Same verdict
    shape as evaluate_counts (records / UI are task-independent)."""
    labels = labels or {}
    top = predictions[0] if predictions else {"class_name": None, "conf": 0.0}
    c, conf = top["class_name"], float(top["conf"])
    reasons, unc = [], {}
    if c is None or conf < min_conf:
        result = UNCERTAIN
        reasons.append(f"UNCERTAIN: top label {labels.get(c, c) or '-'} at {conf:.2f} < minimum {min_conf}")
        if c is not None:
            unc = {c: 1}
    elif outcomes.get(c) == "pass":
        result = PASS
    elif c in outcomes:
        result = FAIL
        reasons.append(f"FAIL CLASS: {labels.get(c, c)} ({conf:.2f})")
    else:
        result = FAIL
        reasons.append(f"UNEXPECTED: {c} ({conf:.2f}) is not in the recipe")
    for b in blockers or []:
        reasons.append("BLOCKED: " + b)
        if result == PASS:
            result = UNCERTAIN
    detected = {c: 1} if c is not None and conf >= min_conf else {}
    return {"result": result, "reasons": reasons, "missing": {}, "duplicates": {},
            "unexpected": {c: 1} if result == FAIL and c not in outcomes and c is not None else {},
            "uncertain": unc, "expected": {k: 1 for k, v in outcomes.items() if v == "pass"}, "detected": detected,
            "label": c, "label_conf": round(conf, 4)}


def count_classes(detections, min_conf=0.0):
    out = {}
    for d in detections:
        if d["conf"] >= min_conf:
            out[d["class_name"]] = out.get(d["class_name"], 0) + 1
    return out


def uncertain_counts(detections, min_conf, margin):
    """Detections in [min_conf - margin, min_conf): seen, but not confident enough to count."""
    lo = max(0.0, min_conf - margin)
    out = {}
    for d in detections:
        if lo <= d["conf"] < min_conf:
            out[d["class_name"]] = out.get(d["class_name"], 0) + 1
    return out


def rule_scenarios(expected, fail_on_unexpected=False):
    """Rule-logic self-check of a recipe: from the exact expected counts, removing one of any packet must FAIL with
    MISSING, adding one must FAIL with DUPLICATE, and an unresolved detection must not PASS. Rules only."""
    checks = []
    base = evaluate_counts(expected, dict(expected), fail_on_unexpected)
    checks.append({"case": "all packets present", "expect": PASS, "got": base["result"]})
    for c in expected:
        less = dict(expected)
        less[c] -= 1
        checks.append({"case": f"one {c} missing", "expect": FAIL,
                       "got": evaluate_counts(expected, less, fail_on_unexpected)["result"]})
        more = dict(expected)
        more[c] += 1
        checks.append({"case": f"one extra {c} (duplicate)", "expect": FAIL,
                       "got": evaluate_counts(expected, more, fail_on_unexpected)["result"]})
    if expected:
        c0 = next(iter(expected))
        checks.append({"case": f"all present + unresolved {c0} detection", "expect": UNCERTAIN,
                       "got": evaluate_counts(expected, dict(expected), fail_on_unexpected,
                                              uncertain={c0: 1})["result"]})
    for ch in checks:
        ch["ok"] = ch["expect"] == ch["got"]
    return checks
