"""Cycle results: one row per FINALIZED live inspection cycle, local CSV, written exactly once.

    records/<YYYY-MM-DD>/cycle_results.csv          (candidate tests: records/candidate_tests/<day>/...)

* append-only, flushed + fsync'd before the next cycle can start (the engine notifies its result listeners when the
  cycle is finished; the platform's listener writes here before returning)
* exactly once per cycle: the key is the engine's cycle label (day-station-number; cycle numbers continue across
  sessions and restarts), checked against the rows already in the file - a retry, a second listener call or a UI
  refresh never adds a second row; after a restart the keys are read back from the file
* a row cut by a crash (no line ending) is closed before the next append; a file with another header is never
  appended to (a new file is started) - columns never shift
* UTF-8 with BOM (Excel), CSV quoting by the csv module, fixed column names
Nothing here is uploaded anywhere: the records stay on this PC.
"""
import csv
import io
import logging
import os
import threading
from datetime import datetime
from pathlib import Path

from ..tabular import CYCLE_RESULT_SCHEMA, validate_row

COLUMNS = ["Cycle ID", "Started", "Completed", "Duration (s)", "Box / Track", "Product", "Variant", "Recipe Revision",
           "Expected", "Verified", "Missing", "Duplicates", "Unknown / Ambiguous", "Result", "Engine Result",
           "Reason Codes", "Reasons", "Detection Confidence (min / mean)", "Identity Verification",
           "Identity Corrected", "Corrections", "Confirmation Latency (s, mean / max)", "Inference (ms)",
           "Model ID", "Model MD5", "Model Lifecycle", "Dataset Version", "Classifier", "Source", "Session"]
_lock = threading.Lock()


def _fmt(d):
    return "; ".join(f"{k} x{v}" for k, v in (d or {}).items()) or "-"


class CycleResultLog:
    def __init__(self, records_dir):
        self.root = Path(records_dir)
        self._keys = {}                                   # file -> set of cycle ids already written
        self.rejected = []                                # rows refused by the column type check (tabular.py)

    def path(self, day, candidate=False):
        base = self.root / "candidate_tests" if candidate else self.root
        return base / day / "cycle_results.csv"

    def _known(self, path):
        if path not in self._keys:
            keys = set()
            if path.exists():
                with open(path, encoding="utf-8-sig", newline="") as fh:
                    for r in csv.DictReader(fh):
                        if r.get("Cycle ID"):
                            keys.add(r["Cycle ID"])
            self._keys[path] = keys
        return self._keys[path]

    @staticmethod
    def row(cycle_id, v, st, rec=None, source="", session=""):
        """The CSV row of one finalized cycle from the platform verdict `v`, the inspection status `st` (product,
        recipe, model, classifier) and the engine's finished-cycle record `rec`."""
        rec = rec or {}
        ws, wf = rec.get("wall_start"), rec.get("wall_finish")
        fmt = lambda x: datetime.fromtimestamp(x).strftime("%Y-%m-%d %H:%M:%S") if x else ""   # noqa: E731
        ps = v.get("packet_states") or {}
        verified = {c: x["count"] for c, x in ps.items() if x.get("status") == "VERIFIED"}
        unknown = dict(v.get("unexpected") or {})
        unknown.update({f"{c} (ambiguous)": 1 for c, x in ps.items() if "ambiguous" in (x.get("reason") or "")})
        unknown.update({f"{c} (unverified)": n for c, n in (v.get("uncertain") or {}).items()
                        if f"{c} (ambiguous)" not in unknown})
        cs, lat = v.get("confidence_summary") or {}, v.get("confirmation_latency_s") or {}
        ver = {}
        for x in ps.values():
            for k, n in (x.get("identity") or {}).items():
                ver[k] = ver.get(k, 0) + n
        corr = list(v.get("corrections") or []) + list(rec.get("identity_corrections") or [])
        model, rev, spec = st.get("model") or {}, st.get("revision") or {}, st.get("classifier") or st.get("specialist")
        tracks = sorted({t for x in ps.values() for t in (x.get("tracks") or [])})
        return {"Cycle ID": cycle_id, "Started": fmt(ws), "Completed": fmt(wf),
                "Duration (s)": rec.get("duration_s", ""), "Box / Track": (
                    f"box region {'confirmed empty' if (v.get('cycle_flags') or {}).get('ready') else 'NOT cleared'}"
                    if (v.get("cycle_flags") or {}).get("zone") else "no box region configured") +
                f"; tracks {','.join(str(t) for t in tracks) or '-'}",
                "Product": (st.get("product") or {}).get("name", ""), "Variant": (st.get("variant") or {}).get("name", ""),
                "Recipe Revision": rev.get("revision", ""), "Expected": _fmt(v.get("expected")),
                "Verified": _fmt(verified), "Missing": _fmt(v.get("missing")), "Duplicates": _fmt(v.get("duplicates")),
                "Unknown / Ambiguous": _fmt(unknown), "Result": v.get("result_code") or (
                    "OK" if v.get("result") == "PASS" else "NG"),
                "Engine Result": v.get("result", ""), "Reason Codes": " ".join(v.get("reason_codes") or []),
                "Reasons": " | ".join(v.get("reasons") or []) or "all expected packets verified",
                "Detection Confidence (min / mean)": f"{cs.get('min')} / {cs.get('mean')}" if cs.get("min") is not None
                else "-", "Identity Verification": _fmt(ver) if ver else "detector only",
                "Identity Corrected": "yes" if corr else "no", "Corrections": " | ".join(map(str, corr)) or "-",
                "Confirmation Latency (s, mean / max)": f"{lat.get('mean')} / {lat.get('max')}" if lat.get("n") else "-",
                "Inference (ms)": rec.get("avg_inference_ms", ""), "Model ID": model.get("id", ""),
                "Model MD5": model.get("md5", ""), "Model Lifecycle": (
                    "EXPERIMENTAL" if model.get("experimental") else model.get("status", "")),
                "Dataset Version": (model.get("source") or {}).get("dataset_version", "") or model.get("dataset_version")
                or "", "Classifier": (spec or {}).get("id", "") if isinstance(spec, dict) else "",
                "Source": source, "Session": session}

    def append(self, row, day=None, candidate=False):
        """Write one finalized cycle - exactly once per Cycle ID. Returns (row, written: bool). Raises OSError."""
        day = day or datetime.now().strftime("%Y-%m-%d")
        path = self.path(day, candidate)
        buf = io.StringIO()
        csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\r\n").writerow({k: row.get(k, "") for k in COLUMNS})
        with _lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            new = not path.exists() or path.stat().st_size == 0
            torn = False
            if not new:
                with open(path, encoding="utf-8-sig", newline="") as fh:
                    header = next(csv.reader(fh), [])
                if header != COLUMNS:                     # another schema: never append into it
                    path = path.with_name(path.stem + "_v2.csv")
                    new = not path.exists() or path.stat().st_size == 0
                if not new:
                    with open(path, "rb") as fh:
                        fh.seek(-1, os.SEEK_END)
                        torn = fh.read(1) != b"\n"
            if row["Cycle ID"] in self._known(path):
                return row, False                         # already recorded: retries / refreshes add nothing
            with open(path, "a", encoding="utf-8-sig" if new else "utf-8", newline="") as fh:
                if new:                                    # quoted by the csv module (names may contain commas)
                    csv.writer(fh, lineterminator="\r\n").writerow(COLUMNS)
                elif torn:
                    fh.write("\r\n")
                fh.write(buf.getvalue())
                fh.flush()
                os.fsync(fh.fileno())
            self._known(path).add(row["Cycle ID"])
        return row, True

    def read(self, day=None, candidate=False, limit=200):
        day = day or datetime.now().strftime("%Y-%m-%d")
        rows = []
        for p in (self.path(day, candidate), self.path(day, candidate).with_name("cycle_results_v2.csv")):
            if p.exists():
                with _lock, open(p, encoding="utf-8-sig", newline="") as fh:
                    for line, r in enumerate(csv.DictReader(fh), start=2):
                        _, errs = validate_row(r, CYCLE_RESULT_SCHEMA, line)
                        if errs:                         # typed columns: a row with a wrong data type (edited or
                            self.rejected.extend(f"{p.name} {e}" for e in errs)   # damaged file) is never counted
                            logging.getLogger(__name__).warning("cycle record refused (column type): %s %s",
                                                                p, "; ".join(errs))
                            continue
                        rows.append(r)
        return rows[::-1][:limit]

    def totals(self, day=None, candidate=False):
        rows = self.read(day, candidate, limit=10 ** 9)
        return {"OK": sum(r["Result"] == "OK" for r in rows), "NG": sum(r["Result"] == "NG" for r in rows),
                "day": day or datetime.now().strftime("%Y-%m-%d")}


def summary(row):
    """The previous cycle's result for the operator view (from the persisted row - what was actually recorded)."""
    return {k: row.get(k) for k in ("Cycle ID", "Completed", "Result", "Reason Codes", "Verified", "Missing",
                                    "Duplicates", "Unknown / Ambiguous", "Duration (s)")} | {
        "reason_codes": (row.get("Reason Codes") or "").split()}

