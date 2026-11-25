"""ValidationEngine: PASS / FAIL of a cycle from its CONFIRMED transfer events and the recipe - nothing else.

PASS only when: every required identity was counted exactly its required quantity, no duplicate, no unexpected
(wrong) identity when the recipe fails on unexpected packets, no unresolved (UNKNOWN) event, and the cycle is complete.
An optional packet (recipe row not marked required) may be absent; when it is there every other check still applies.
Detections, confidences and the number of boxes seen never decide. Every reason is recorded.
"""
from __future__ import annotations

from .config import prefix_of
from .contracts import FAIL, PASS


def mandatory(recipe):
    """{class: qty} of the packets that must be there: recipe["required"] holds every row, recipe["optional"] the rows
    that may be absent."""
    opt = recipe.get("optional") or {}
    return {c: q for c, q in recipe["required"].items() if c not in opt}


class ValidationEngine:
    @staticmethod
    def evaluate(cycle, recipe):
        """cycle: CycleManager.state dict; recipe: {"required": {class: qty} of every row, "optional": {class: qty} of
        the rows that may be absent, "fail_on_unexpected": bool}."""
        req = mandatory(recipe)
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
        for c, r in (cycle.get("sizes") or {}).items():
            if r.get("ok") is False:
                reasons.append(f"wrong {r.get('label') or prefix_of(c)} ({prefix_of(c)}): length {r['length']:.3f} "
                               f"exceeds the limit {r['max']:.3f}")
            elif r.get("ok") is None:                     # never a PASS on a part whose check could not be done
                reasons.append(f"{r.get('label') or prefix_of(c)} ({prefix_of(c)}) length could not be measured")
        lim, last = cycle.get("time_limit_s"), cycle.get("last_count_s")
        if lim and str(cycle.get("closed_by") or "").startswith("time limit") and missing:
            reasons.insert(0, f"cycle time exceeded: not all packets within {lim:g} s")
        elif lim and last is not None and last > lim:
            reasons.insert(0, f"cycle time exceeded: last packet at {last:.1f} s (limit {lim:g} s)")
        if cycle.get("recovered"):
            reasons.append("cycle recovered after a restart - packets placed while the engine was down are unknown")
        if str(cycle.get("closed_by") or "").startswith("reset"):
            reasons.append(f"cycle {cycle['closed_by']}")
        if not cycle.get("closed"):
            reasons.append("cycle not closed")
        result = FAIL if reasons else PASS
        inferred = [prefix_of(r["identity"]) for r in cycle.get("confirmed", []) if r.get("inferred")]
        absent = [prefix_of(c) for c in recipe.get("optional") or {} if not counts.get(c)]
        pieces = {}
        for p in cycle.get("pieces") or []:
            pieces[p["identity"]] = pieces.get(p["identity"], 1) + 1
        ok = "all required packets confirmed exactly once" + "".join(
            f" ({prefix_of(c)} in {n} pieces)" for c, n in sorted(pieces.items())) + (
            f" ({', '.join(inferred)} by hidden placement)" if inferred else "") + (
            f" (optional {', '.join(absent)} not added)" if absent else "")
        return {"result": result, "inferred": inferred,
                "reason": "; ".join(reasons) if reasons else ok,
                "reasons": reasons, "missing": missing, "duplicates": duplicates, "unexpected": unexpected,
                "unresolved": len(unresolved), "counts": dict(counts), "pieces": pieces}
