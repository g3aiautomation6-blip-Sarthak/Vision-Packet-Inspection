"""ValidationEngine: PASS / FAIL of a cycle from its CONFIRMED transfer events and the recipe - nothing else.

PASS only when: every required identity was counted exactly its required quantity, no duplicate, no unexpected
(wrong) identity when the recipe fails on unexpected packets, no unresolved (UNKNOWN) event, and the cycle is complete.
Detections, confidences and the number of boxes seen never decide. Every reason is recorded.
"""
from __future__ import annotations

from .config import prefix_of
from .contracts import FAIL, PASS


class ValidationEngine:
    @staticmethod
    def evaluate(cycle, recipe):
        """cycle: CycleManager.state dict; recipe: {"required": {class: qty}, "fail_on_unexpected": bool}."""
        req = recipe["required"]
        counts = cycle["counts"]
        reasons = []
        missing = {c: q - counts.get(c, 0) for c, q in req.items() if counts.get(c, 0) < q}
        duplicates = {}
        for d in cycle["duplicates"]:
            duplicates[d["identity"]] = duplicates.get(d["identity"], 0) + 1
        unexpected = {}
        for u in cycle["unexpected"]:
            unexpected[u["identity"]] = unexpected.get(u["identity"], 0) + 1
        unresolved = [u for u in cycle["unknown_events"] if not u.get("resolved")]
        for c, n in missing.items():
            reasons.append(f"missing {prefix_of(c)} (x{n})")
        for c, n in duplicates.items():
            reasons.append(f"duplicate {prefix_of(c)} (+{n})")
        if recipe.get("fail_on_unexpected", True):
            for c, n in unexpected.items():
                reasons.append(f"wrong / unexpected packet {prefix_of(c)} (x{n})")
        if unresolved:
            reasons.append(f"{len(unresolved)} unresolved packet identit{'y' if len(unresolved) == 1 else 'ies'} "
                           "(placed, identity not confirmed)")
        if cycle.get("recovered"):
            reasons.append("cycle recovered after a restart - packets placed while the engine was down are unknown")
        if str(cycle.get("closed_by") or "").startswith("reset"):
            reasons.append(f"cycle {cycle['closed_by']}")
        if not cycle.get("closed"):
            reasons.append("cycle not closed")
        result = FAIL if reasons else PASS
        inferred = [prefix_of(r["identity"]) for r in cycle.get("confirmed", []) if r.get("inferred")]
        ok = "all required packets confirmed exactly once" + (
            f" ({', '.join(inferred)} by hidden placement)" if inferred else "")
        return {"result": result, "inferred": inferred,
                "reason": "; ".join(reasons) if reasons else ok,
                "reasons": reasons, "missing": missing, "duplicates": duplicates, "unexpected": unexpected,
                "unresolved": len(unresolved), "counts": dict(counts)}
