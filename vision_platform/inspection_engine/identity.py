"""PacketIdentityService: identity evidence per track -> CONFIRMED identity, PENDING, CONFLICT or UNKNOWN.

An identity is confirmed only from ACCEPTED votes (recognition_router decides what may vote): at least `min_votes`
in the last `window` accepted votes and at least `min_share` of them. A confirmed identity is never changed silently:
later contrary evidence is recorded as a conflict (and keeps the packet unresolved if it is not yet counted).
"""
from __future__ import annotations

from collections import Counter

PENDING, CONFIRMED, CONFLICT, NO_EVIDENCE = "PENDING", "CONFIRMED", "CONFLICT", "NO_EVIDENCE"


class PacketIdentityService:
    def __init__(self, cfg):
        i = cfg["identity"]
        self.window, self.min_votes, self.min_share = i["window"], i["min_votes"], i["min_share"]

    @staticmethod
    def evidence(track):
        return track.meta.setdefault("identity", {"votes": [], "confirmed": None, "conflicts": 0, "advisory": []})

    def add_vote(self, track, vote):
        """vote = {"t", "identity" (or None), "accepted": bool, "conf", "source", "reason"}"""
        ev = self.evidence(track)
        ev["votes"].append(vote)
        if ev["confirmed"] and vote["accepted"] and vote["identity"] and vote["identity"] != ev["confirmed"]:
            ev["conflicts"] += 1

    def state(self, track):
        ev = self.evidence(track)
        if ev["confirmed"]:
            return CONFIRMED, ev["confirmed"]
        recent = ev["votes"][-self.window:]
        if any(v.get("conflict") for v in recent):        # detector vs specialist disagreement: never confirm
            return CONFLICT, next((v.get("identity") for v in reversed(recent) if v.get("identity")), None)
        acc = [v["identity"] for v in ev["votes"] if v["accepted"] and v["identity"]][-self.window:]
        if not acc:
            return NO_EVIDENCE, None
        ident, n = Counter(acc).most_common(1)[0]
        share = n / len(acc)
        if n >= self.min_votes and share >= self.min_share:
            ev["confirmed"] = ident
            return CONFIRMED, ident
        if len(acc) >= self.min_votes and share < self.min_share:
            return CONFLICT, ident
        return PENDING, ident

    def summary(self, track):
        ev = self.evidence(track)
        acc = Counter(v["identity"] for v in ev["votes"] if v["accepted"] and v["identity"])
        return {"confirmed": ev["confirmed"], "accepted_votes": dict(acc), "votes": len(ev["votes"]),
                "conflict_votes": sum(1 for v in ev["votes"] if v.get("conflict")),
                "corrected_votes": dict(Counter(f'{v["corrected_from"]}->{v["identity"]}' for v in ev["votes"]
                                                if v.get("corrected_from"))),
                "specialist_status": dict(Counter((v.get("specialist") or {}).get("status") for v in ev["votes"]
                                                  if v.get("specialist"))),
                "conflicts_after_confirmation": ev["conflicts"],
                "mean_conf": round(sum(v["conf"] for v in ev["votes"]) / max(1, len(ev["votes"])), 3)}
