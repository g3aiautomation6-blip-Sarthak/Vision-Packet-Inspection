"""The inspection history and its reports: both record stores merged, filters, reasons in plain words, formula cells
stored with their values, and text that can never run as a formula.

Run:  python -m pytest tests/test_inspection_report.py -q
"""
import csv
import io
import json
from types import SimpleNamespace

from openpyxl import load_workbook

from vision_platform.services import inspection_report as R


def cycle(cid, started, result, counts, reasons=(), optional=None, duration=7.0, pid="p1", vid="std", **kw):
    req = {f"P{i}_any": 1 for i in range(1, 4)}
    return {"cycle_id": cid, "product_id": pid, "variant_id": vid, "recipe_revision": 6, "required": req, "optional": optional or {},
            "counts": counts, "status": "CYCLE_COMPLETED", "started_at": started, "result": result, "duration_s": duration,
            "validation": {"result": result, "reasons": list(reasons), "reason": "; ".join(reasons)}, **kw}


class Catalog:
    def get_variant(self, pid, vid):
        if pid != "p1":
            raise ValueError(pid)
        return {"name": "Renamed"}, {"name": "Standard"}

    def get_product(self, pid):
        return {"name": "Renamed"}

    def list_products(self):
        return [{"id": "p1", "name": "Renamed", "variants": [{"id": "std", "name": "Standard"}]}]

    def list_revisions(self, pid, vid):
        return [{"packets": [{"class_name": f"P{i}_any"} for i in range(1, 4)]}]


class Records:
    def __init__(self, root, rows):
        self.records_dir, self.rows = root, rows

    def read_records(self, day, limit=200):
        return self.rows.get(day, [])


def station(tmp_path, cycles=(), records=None):
    root = tmp_path / "ws"
    for c in cycles:
        d = root / "inspection_engine" / "cycles" / c["started_at"][:10]
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{c['cycle_id']}.json").write_text(json.dumps(c), encoding="utf-8")
    rec = root / "records"
    for day in records or {}:
        (rec / day).mkdir(parents=True)
    rec.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(ws=SimpleNamespace(root=root), cfg={}, catalog=Catalog(), inspection=Records(rec, records or {}))


OK = {"P1_any": 1, "P2_any": 1, "P3_any": 1}
RECORD = {"Timestamp": "2026-01-01 10:00:00", "Mode": "live DEMO [platform]", "Product": "Old name", "Variant": "packets", "Recipe Revision": "4 (pending)",
          "Model Version": "19", "Source": r"C:\videos\test-1.mp4", "Result": "FAIL", "Reasons": "MISSING: 3 x1",
          "Expected": "P1_any x1; P2_any x1; P3_any x1", "Detected": "P1_any x1; P2_any x2", "Missing": "P3_any x1", "Duplicates": "P2_any +1",
          "Unexpected": "-", "Uncertain": "-", "Engine Cycle ID": "L-1"}


def sample(tmp_path):
    return station(tmp_path, [
        cycle("a", "2026-01-02 09:00:00", "PASS", OK),
        cycle("b", "2026-01-02 09:30:00", "FAIL", {"P1_any": 1, "P2_any": 1}, ["missing P3 (x1)"], duration=10.0),
        cycle("c", "2026-01-02 11:00:00", "FAIL", {"P1_any": 1}, ["missing P2 (x1)", "missing P3 (x1)", "wrong stand (P1): length 0.530 exceeds the limit 0.500"], duration=None, recovered=True),
    ], {"2026-01-01": [RECORD]})


def test_both_stores_merged_oldest_first(tmp_path):
    rows = R.collect(sample(tmp_path))
    assert [r["cycle_id"] for r in rows] == ["L-1", "a", "b", "c"]
    old = rows[0]
    assert old["product"] == "Renamed" and old["product_id"] == "p1"           # found through its packets after a rename
    assert old["reason"] == "Missing P3; Duplicate P2"
    assert old["packets"] == {"P1": 1, "P2": 2, "P3": 0} and old["source"] == "test-1.mp4 (demo)" and old["model"] == "v19"
    assert R.summary(rows) == {"cycles": 4, "pass": 1, "fail": 3, "other": 0, "pass_rate": 0.25, "mean_duration_s": 8.5}


def test_filters(tmp_path):
    p = sample(tmp_path)
    assert [r["cycle_id"] for r in R.collect(p, "2026-01-02", "2026-01-02")] == ["a", "b", "c"]
    assert [r["cycle_id"] for r in R.collect(p, result="PASS")] == ["a"]
    assert [r["cycle_id"] for r in R.collect(p, result="FAIL", date_to="2026-01-01")] == ["L-1"]
    assert R.collect(p, product_id="other") == []
    assert len(R.collect(p, product_id="p1", variant_id="std")) == 4


def test_reasons_in_plain_words(tmp_path):
    rows = R.collect(sample(tmp_path))
    assert rows[3]["reason"] == "Missing P2; Missing P3; Wrong stand (P1): length 0.530, limit 0.500"
    assert R.top_issues(rows)[0] == ("Missing P3", 3)
    assert R._engine_issue("cycle reset by sam: bad; box")["text"] == "Cycle reset: by sam - bad, box"
    assert R._engine_issue("missing P4 (x2)")["text"] == "Missing P4: 2 short"


def test_csv_is_one_clean_table(tmp_path):
    p = station(tmp_path, [cycle("a", "2026-01-02 09:00:00", "PASS", {"P1_any": 1, "P2_any": 1}, optional={"P3_any": 1})])
    rows = list(csv.reader(io.StringIO(R.csv_bytes(R.collect(p)).decode("utf-8-sig"))))
    assert rows[0] == R.HEAD + ["P1", "P2", "P3"] + R.TAIL
    assert rows[1][:7] == ["2026-01-02", "09:00:00", "a", "Renamed", "Standard", "PASS", ""]
    assert rows[1][7:10] == ["1", "1", "-"] and rows[1][10] == "7.0"            # an optional packet not added is no zero


def test_workbook_numbers_are_formulas_with_stored_values(tmp_path):
    rows = R.collect(sample(tmp_path))
    data = R.xlsx_bytes(rows)
    wb, vals = load_workbook(io.BytesIO(data)), load_workbook(io.BytesIO(data), data_only=True)
    assert wb.sheetnames == ["Summary", "Inspection Log", "Daily Summary"]
    assert wb["Summary"]["B7"].value.startswith("=COUNTA(")
    assert [vals["Summary"][c].value for c in ("B7", "D7", "F7", "H7", "J7")] == [4, 1, 3, 0.25, 8.5]
    log = wb["Inspection Log"]
    assert log.max_row == 5 and log.freeze_panes == "D2" and "InspectionLog" in log.tables
    t = vals["Daily Summary"]
    assert [c.value for c in t[2]][1:4] == [1, 0, 1] and [c.value for c in t[3]][1:4] == [3, 1, 2]
    assert [c.value for c in t[4]][:4] == ["Total", 4, 1, 3]


def test_one_day_is_summarised_by_hour_and_empty_period_still_opens(tmp_path):
    day = R.collect(sample(tmp_path), "2026-01-02", "2026-01-02")
    wb = load_workbook(io.BytesIO(R.xlsx_bytes(day, "2026-01-02", "2026-01-02")), data_only=True)
    assert "Hourly Summary" in wb.sheetnames
    assert [r[1].value for r in wb["Hourly Summary"].iter_rows(min_row=2)] == [2, 1, 3]
    empty = load_workbook(io.BytesIO(R.xlsx_bytes([])), data_only=True)
    assert empty["Summary"]["B7"].value == 0 and R.csv_bytes([]).decode("utf-8-sig").startswith("Date,Time")


def test_text_never_runs_as_a_formula(tmp_path):
    evil = '=HYPERLINK("http://x","y")'
    p = station(tmp_path, [cycle("a", "2026-01-02 09:00:00", "FAIL", {}, [f"cycle reset by {evil}: {evil}"], pid="deleted", vid=evil)])
    rows = R.collect(p)
    wb = load_workbook(io.BytesIO(R.xlsx_bytes(rows)))
    assert wb["Inspection Log"]["E2"].value == evil and wb["Inspection Log"]["E2"].data_type == "s"
    assert list(csv.reader(io.StringIO(R.csv_bytes(rows).decode("utf-8-sig"))))[1][4] == "'" + evil


def test_damaged_cycle_file_is_skipped(tmp_path):
    p = sample(tmp_path)
    (p.ws.root / "inspection_engine" / "cycles" / "2026-01-02" / "bad.json").write_text("{torn", encoding="utf-8")
    assert len(R.collect(p)) == 4
