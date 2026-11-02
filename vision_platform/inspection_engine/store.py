"""Persistence in the platform's existing file workspace (no second database):

  <workspace>/inspection_engine/
      cycles/<YYYY-MM-DD>/<cycle_id>.json     finished cycles (state + validation + summary of evidence)
      events/<YYYY-MM-DD>.jsonl               every engine event (append-only, event_id unique)
      current/<product>__<variant>.json       checkpoint of the cycle in progress (restart recovery)

Writes are atomic (temp file + replace) for JSON; the event log is append-only. ReportService reads cycles only.
"""
from __future__ import annotations

import csv
import io
import json
import os
import time
from pathlib import Path


def _atomic_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    for i in range(5):                     # Windows: a scanner / indexer may hold the target for a moment
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.02 * (i + 1))
    path.write_text(text, encoding="utf-8")   # last resort: direct write (never lose the checkpoint)
    tmp.unlink(missing_ok=True)


class CycleStore:
    def __init__(self, root):
        self.root = Path(root)
        for d in ("cycles", "events", "current"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self._seen_events = {e["event_id"] for e in self.events()}     # dedupe also across a restart (today)

    # ---------------------------------------------------------------- events
    def append_event(self, ev):
        """Idempotent per event_id (a re-delivered event is ignored)."""
        if ev["event_id"] in self._seen_events:
            return False
        self._seen_events.add(ev["event_id"])
        day = time.strftime("%Y-%m-%d")
        with open(self.root / "events" / f"{day}.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(ev, default=str) + "\n")
        return True

    def events(self, day=None, cycle_id=None, limit=None):
        day = day or time.strftime("%Y-%m-%d")
        p = self.root / "events" / f"{day}.jsonl"
        if not p.exists():
            return []
        out = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        if cycle_id:
            out = [e for e in out if e.get("cycle_id") == cycle_id]
        return out[-limit:] if limit else out

    # ---------------------------------------------------------------- checkpoint / recovery
    def _cur(self, pid, vid):
        return self.root / "current" / f"{pid}__{vid}.json"

    def checkpoint(self, pid, vid, state):
        _atomic_write(self._cur(pid, vid), json.dumps(state, default=str))

    def load_checkpoint(self, pid, vid):
        p = self._cur(pid, vid)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def clear_checkpoint(self, pid, vid):
        p = self._cur(pid, vid)
        if p.exists():
            p.unlink()

    # ---------------------------------------------------------------- finished cycles
    def save_cycle(self, state):
        day = (state.get("completed_at") or state["started_at"])[:10]
        _atomic_write(self.root / "cycles" / day / f"{state['cycle_id']}.json", json.dumps(state, indent=1, default=str))

    def get_cycle(self, cycle_id):
        for p in (self.root / "cycles").glob(f"*/{cycle_id}.json"):
            return json.loads(p.read_text(encoding="utf-8"))
        return None

    def cycles(self, date_from=None, date_to=None, product_id=None, variant_id=None):
        out = []
        for d in sorted((self.root / "cycles").iterdir()) if (self.root / "cycles").exists() else []:
            if (date_from and d.name < date_from) or (date_to and d.name > date_to):
                continue
            for p in sorted(d.glob("*.json")):
                c = json.loads(p.read_text(encoding="utf-8"))
                if product_id and c.get("product_id") != product_id:
                    continue
                if variant_id and c.get("variant_id") != variant_id:
                    continue
                out.append(c)
        return sorted(out, key=lambda c: c.get("started_at") or "")


# ==================================================================== reporting
def _short(c):
    return str(c).split("_", 1)[0]


class ReportService:
    """Cycle-wise rows for CSV / Excel + PASS/FAIL statistics (daily, date range, product-wise)."""

    def __init__(self, store, catalog=None):
        self.store, self.catalog = store, catalog

    def rows(self, date_from=None, date_to=None, product_id=None, variant_id=None):
        rows = []
        for c in self.store.cycles(date_from, date_to, product_id, variant_id):
            v = c.get("validation") or {}
            req = c.get("required") or {}
            started = c.get("started_at") or ""
            row = {"Date": started[:10], "Time": started[11:19], "Cycle ID": c["cycle_id"],
                   "Product": self._product_name(c), "Recipe": f"rev {c.get('recipe_revision')}"}
            for k in req:                                     # one column per recipe packet, in recipe order
                row[_short(k)] = c.get("counts", {}).get(k, 0)
            row.update({"Duplicate Packets": ", ".join(f"{_short(k)} x{n}" for k, n in (v.get("duplicates") or {}).items()),
                        "Missing Packets": ", ".join(f"{_short(k)} x{n}" for k, n in (v.get("missing") or {}).items()),
                        "Unknown Events": v.get("unresolved", 0),
                        "Cycle Result": c.get("result") or "", "Failure Reason": "" if c.get("result") == "PASS" else v.get("reason", ""),
                        "Box Cleared": c.get("box_cleared_at") or "",
                        "Cycle Duration (s)": "" if c.get("recovered") else c.get("duration_s", "")})
            rows.append(row)
        return rows

    def _product_name(self, c):
        try:
            return self.catalog.variant_label(c["product_id"], c["variant_id"]) if self.catalog else f"{c['product_id']}/{c['variant_id']}"
        except Exception:
            return f"{c.get('product_id')}/{c.get('variant_id')}"

    def summary(self, rows):
        n = len(rows)
        p = sum(1 for r in rows if r["Cycle Result"] == "PASS")
        trial = sum(1 for r in rows if r["Cycle Result"] == "TRIAL_PASS")
        dup = sum(1 for r in rows if r["Duplicate Packets"])
        mis = sum(1 for r in rows if r["Missing Packets"])
        unk = sum(1 for r in rows if r["Unknown Events"])
        dur = [float(r["Cycle Duration (s)"]) for r in rows if r["Cycle Duration (s)"] not in ("", None)]
        return {"cycles": n, "pass": p, "trial_pass": trial, "fail": n - p - trial,
                "pass_rate": round(p / n, 4) if n else None,
                "cycles_with_duplicates": dup, "cycles_with_missing": mis, "cycles_with_unknown": unk,
                "mean_duration_s": round(sum(dur) / len(dur), 1) if dur else None}

    @staticmethod
    def columns(rows):
        """Union of the rows' columns (products with different recipes in one export), first-seen order."""
        fixed = ["Duplicate Packets", "Missing Packets", "Unknown Events", "Cycle Result", "Failure Reason",
                 "Cycle Duration (s)", "Box Cleared"]
        cols = []
        for r in rows:
            cols += [k for k in r if k not in cols and k not in fixed]
        return (cols or ["Date", "Time", "Cycle ID", "Product", "Recipe"]) + fixed

    def csv_bytes(self, rows):
        buf = io.StringIO()
        cols = self.columns(rows)
        w = csv.DictWriter(buf, fieldnames=cols, restval="", lineterminator="\r\n")
        w.writeheader()
        w.writerows(rows)
        return ("﻿" + buf.getvalue()).encode("utf-8")        # BOM: Excel opens UTF-8 correctly

    def xlsx_bytes(self, rows, title="Inspection cycles"):
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill
        wb = Workbook()
        ws = wb.active
        ws.title = "Cycles"
        cols = self.columns(rows)
        ws.append(cols)
        for c in ws[1]:
            c.font = Font(bold=True)
        for r in rows:
            ws.append([r.get(k, "") for k in cols])
            res = ws.cell(row=ws.max_row, column=cols.index("Cycle Result") + 1) if "Cycle Result" in cols else None
            if res is not None and res.value in ("PASS", "FAIL"):
                res.fill = PatternFill("solid", fgColor="C6EFCE" if res.value == "PASS" else "FFC7CE")
        for i, k in enumerate(cols, 1):
            ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = max(10, min(40, len(k) + 4))
        s = wb.create_sheet("Summary")
        for k, v in self.summary(rows).items():
            s.append([k, v])
        buf = io.BytesIO()
        wb.save(buf)
        return buf.getvalue()
