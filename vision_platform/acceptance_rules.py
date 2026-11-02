"""Detection acceptance rule - ONE place, versioned. Used by the evaluation (per required class) and shown in reports.

precision_recall_balance_v1
    For every required detection class with valid metrics:
        difference = |precision % - recall %|   (absolute, in PERCENTAGE POINTS, from the unrounded values)
        PASS  when difference <= max_difference_pp (10)      - exactly 10 passes
        FAIL  when difference >  max_difference_pp
    NOT EVALUATED when precision or recall cannot be calculated:
        * no ground-truth instance of the class in the evaluated data (recall undefined), or
        * no detection of the class at all (precision undefined: 0 / 0) - a missing metric is never treated as 0.
    Overall: any class FAIL -> FAIL; else any class NOT EVALUATED -> NOT EVALUATED; else PASS. A failing class is
    never hidden by an average over classes.

Scope: the rule measures whether precision and recall are BALANCED. It does not prove that the detector is accurate
or safe for production (10 % / 10 % passes it) - reports always show the actual values next to the result.
Historical reports keep the rule they were computed with (`profile` / `rules_version` stored in them).
"""
PROFILE = "precision_recall_balance_v1"
MAX_DIFFERENCE_PP = 10.0
_EPS_DIGITS = 9            # float noise only (e.g. 60.00000000000001 - 50): never changes a real decision


def balance(precision, recall, max_difference_pp=MAX_DIFFERENCE_PP):
    """(status, difference_pp) from raw precision / recall in [0, 1]; None input -> ('not_evaluated', None)."""
    if precision is None or recall is None:
        return "not_evaluated", None
    diff = abs(float(precision) * 100.0 - float(recall) * 100.0)
    return ("pass" if round(diff, _EPS_DIGITS) <= float(max_difference_pp) else "fail"), diff


def class_result(cls, gt, tp, fp, max_difference_pp=MAX_DIFFERENCE_PP):
    """The rule for one class from its detection counts (ground-truth boxes, true / false positives)."""
    gt, tp, fp = int(gt or 0), int(tp or 0), int(fp or 0)
    recall = tp / gt if gt > 0 else None
    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    status, diff = balance(precision, recall, max_difference_pp)
    if gt <= 0:
        reason = "no ground-truth instance of this class in the evaluated images - recall cannot be calculated"
    elif tp + fp == 0:
        reason = (f"the model made no detection of this class (precision 0/0 cannot be calculated); "
                  f"recall {tp}/{gt}")
    else:
        reason = (f"precision {precision * 100:.1f} % vs recall {recall * 100:.1f} %: {diff:.1f} points apart "
                  f"({'<=' if status == 'pass' else '>'} {max_difference_pp:g})")
    return {"class": cls, "profile": PROFILE, "precision": precision, "recall": recall, "difference_pp": diff,
            "max_difference_pp": float(max_difference_pp), "status": status, "gt": gt, "tp": tp, "fp": fp,
            "fn": max(gt - tp, 0), "reason": reason}


def overall(results):
    st = [r["status"] for r in results]
    if not st:
        return "NOT_EVALUATED"
    if "fail" in st:
        return "FAIL"
    if "not_evaluated" in st:
        return "NOT_EVALUATED"
    return "PASS"


def evaluate(per_class, classes, max_difference_pp=MAX_DIFFERENCE_PP):
    """{profile, max_difference_pp, classes: [class_result], status} for the REQUIRED classes."""
    res = [class_result(c, (per_class.get(c) or {}).get("gt"), (per_class.get(c) or {}).get("tp"),
                        (per_class.get(c) or {}).get("fp"), max_difference_pp) for c in classes]
    return {"profile": PROFILE, "max_difference_pp": float(max_difference_pp), "classes": res, "status": overall(res)}
