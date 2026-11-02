"""Integrity audit of a FROZEN dataset version - the evidence an evaluation actually rests on.

Works for any product / variant / class list (everything is read from the version, its scope and the product's class
configuration). Findings are BLOCKER (the data is wrong: an evaluation on it is invalid), WARNING (evidence weaker /
independence not established) or INFO, each with a count, examples and how to fix it.

Split independence verdict
    violated    the same source spans splits: identical images, a recording group, the frames of one video, or one
                capture burst (images taken seconds apart) are in train AND val / test
    unverified  no violation found, but images lack capture-session metadata, so independence cannot be shown
    verified    every image belongs to a recorded source group and no source spans splits
"""
import re
from collections import defaultdict

FRAME_RE = re.compile(r"^(.*?)[_\-]frame[_\-]?\d+", re.I)


def version_integrity(datasets, catalog, cfg, version_no, requirements=None):
    v = datasets.get_version(version_no)
    icfg = cfg.get("integrity") or {}
    scope = datasets.version_scope(v)
    items = list(v["images"])
    metas = {x["id"]: datasets.get_meta(x["id"]) for x in items}
    split = {x["id"]: x["split"] for x in items}
    find = []

    def add(level, check, msg, count=None, examples=(), fix=""):
        find.append({"level": level, "check": check, "message": msg, "count": count, "examples": list(examples)[:8],
                     "how_to_fix": fix})

    # ---- annotations (frozen revisions) + class map
    classes = list(v.get("classes") or [])
    cmap = v.get("class_map") or {}
    if cmap and [cmap[k] for k in sorted(cmap, key=int)] != classes:
        add("blocker", "class map", "the version's class map does not match its class list", fix="re-create the version")
    if scope.get("product_id") and scope.get("variant_id"):
        try:
            vc = set(catalog.variant_classes(scope["product_id"], scope["variant_id"]))
            extra = [c for c in classes if c not in vc]
            if extra:
                add("blocker", "class map", f"classes not configured for {scope.get('label')}: {', '.join(extra)}",
                    fix="fix the product's packets or the annotations, then create a new version")
            miss = sorted(vc - set(classes))
            if miss:
                add("warning", "class map", f"product classes absent from the version: {', '.join(miss)}",
                    fix="annotate them and create a new version (a model trained on it cannot detect them)")
        except Exception:
            pass
    counts = {sp: defaultdict(int) for sp in ("train", "val", "test")}
    bad, missing = [], []
    for x in items:
        a = datasets.version_annotation(x)
        if not a:
            missing.append(x["id"])
            continue
        errs = datasets.annotation_issues(metas[x["id"]], a, set(classes) | set(catalog.class_names()))
        if errs:
            bad.append(f"{metas[x['id']]['original_name']}: {errs[0]}")
        for b in a.get("boxes") or []:
            if x["split"] in counts:
                counts[x["split"]][b["class_name"]] += 1
    if missing:
        add("blocker", "annotations", f"{len(missing)} image(s) without their frozen annotation", len(missing), missing,
            "restore the annotation history from a backup")
    if bad:
        add("blocker", "annotations", f"{len(bad)} image(s) with invalid boxes (empty, inverted, outside the image or "
            "unknown class)", len(bad), bad, "correct them in Annotation, then create a new version")
    # ---- per-class counts, imbalance, evaluation instances
    tr = {c: counts["train"].get(c, 0) for c in classes}
    zero = [c for c, n in tr.items() if n == 0]
    if zero:
        add("blocker", "class coverage", f"no training example of {', '.join(zero)}", fix="annotate training images")
    nz = [n for n in tr.values() if n > 0]
    ratio = (max(nz) / min(nz)) if len(nz) > 1 else 1.0
    if ratio > float(icfg.get("imbalance_warn_ratio", 3.0)):
        lo = min((c for c in classes if tr[c] > 0), key=lambda c: tr[c])
        add("warning", "class imbalance", f"training boxes per class differ {ratio:.1f}x (fewest: {lo} with {tr[lo]})",
            fix=f"add training examples of {lo}")
    need = int(cfg["acceptance"].get("min_eval_instances_per_class", 5))
    for sp in ("val", "test"):
        low = [f"{c} {counts[sp].get(c, 0)}" for c in classes if counts[sp].get(c, 0) < need]
        if low:
            add("warning", f"{sp} evidence", f"fewer than {need} {sp} instances: {', '.join(low)} - per-class metrics "
                "on this split are weak evidence", len(low), fix=f"add {sp} images (from separate capture sessions)")
    # ---- duplicates across splits
    by_sha = defaultdict(set)
    for x in items:
        by_sha[x.get("sha1") or metas[x["id"]].get("sha1")].add(x["split"])
    exact = sum(1 for s in by_sha.values() if len(s) > 1)
    if exact:
        add("blocker", "identical images across splits", f"{exact} identical image(s) in more than one split", exact,
            fix="re-plan the split (Datasets -> Split)")
    imgs = [metas[x["id"]] for x in items]
    pairs = datasets._near_dup_pairs(imgs)
    cross = [(imgs[i], imgs[j]) for i, j in pairs if split[imgs[i]["id"]] != split[imgs[j]["id"]]]
    leak_kinds = []
    if cross:
        leak_kinds.append("near-duplicates")
        add("warning", "near-duplicates across splits", f"{len(cross)} near-identical image pair(s) in different splits "
            "(an evaluation excludes such images automatically, which reduces the held-out evidence)", len(cross),
            [f"{a['original_name']} ({split[a['id']]}) ~ {b['original_name']} ({split[b['id']]})" for a, b in cross],
            "group by capture time and re-plan the split")
    # ---- source groups: recording group, video frames, capture bursts
    def spans(groups, kind, fix):
        bad_ = {g: s for g, s in groups.items() if len(s) > 1}
        if bad_:
            leak_kinds.append(kind)
            add("warning", f"{kind} spanning splits", f"{len(bad_)} {kind}(s) have images in several splits",
                len(bad_), [f"{g}: {', '.join(sorted(s))}" for g, s in list(bad_.items())], fix)
        return bad_
    grp = defaultdict(set)
    for m in imgs:
        if m.get("group"):
            grp[m["group"]].add(split[m["id"]])
    spans(grp, "recording group", "re-plan the split - groups are kept whole by the planner")
    vid = defaultdict(set)
    for m in imgs:
        mt = FRAME_RE.match(m.get("original_name") or "")
        if mt and not m.get("group"):
            vid[mt.group(1)].add(split[m["id"]])
    spans(vid, "video", "import the video with 'video frames' (one group per video) or group the frames, then re-split")
    gap = float(icfg.get("burst_gap_s", 15))
    ung = sorted(((datasets.capture_time(m), m) for m in imgs if not m.get("group") and not FRAME_RE.match(
        m.get("original_name") or "")), key=lambda t: (t[0] is None, t[0] or 0))
    bursts, cur, prev = [], [], None
    for t, m in ung:
        if t is None:
            continue
        if prev is not None and t - prev > gap:
            bursts.append(cur)
            cur = []
        cur.append(m)
        prev = t
    if cur:
        bursts.append(cur)
    bmap = {f"burst {b[0]['original_name']} (+{len(b) - 1})": {split[m['id']] for m in b} for b in bursts if len(b) > 1}
    spans(bmap, "capture burst", "Datasets -> Split -> 'Group by capture time', then re-plan the split")
    no_session = [m for m in imgs if not m.get("group")]
    if no_session:
        add("warning" if not leak_kinds else "info", "capture-session metadata",
            f"{len(no_session)} of {len(imgs)} image(s) have no recorded capture session - independence of the splits "
            "cannot be verified for them", len(no_session),
            fix="Datasets -> Split -> 'Group by capture time' (or import videos as video frames)")
    derived = sum(1 for m in imgs if m.get("group_source") == "derived")
    if derived:
        add("info", "derived source groups", f"{derived} image(s) are grouped by a DERIVED source (video file name or "
            "capture time), recorded when the split was applied - not by a session recorded at capture time", derived,
            fix="record capture sessions at capture time where possible")
    independence = "violated" if leak_kinds or exact else ("unverified" if no_session else "verified")
    return {"version": v["version"], "scope": scope, "classes": classes,
            "counts": {sp: dict(counts[sp]) for sp in counts}, "imbalance_ratio": round(ratio, 2),
            "independence": independence, "leakage": sorted(set(leak_kinds + (["identical images"] if exact else []))),
            "blockers": sum(1 for f in find if f["level"] == "blocker"),
            "warnings": sum(1 for f in find if f["level"] == "warning"), "findings": find,
            "note": {"violated": "the same source appears in several splits - test results are optimistic",
                     "unverified": "no leakage found, but capture-session metadata is missing - independence is not "
                                   "established",
                     "verified": "every image has a source group (recorded or derived from video / capture time); no "
                                 "source spans splits"}[
                independence]}
