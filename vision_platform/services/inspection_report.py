"""The inspection history: one row per inspection, whichever engine recorded it (engine v2 cycles, platform records),
and its Excel / CSV reports. Product names, packets and reasons come from the records and the catalog.

The workbook's numbers are formulas over its Inspection Log, stored with their computed value: Excel's Protected View,
where downloaded files open, shows stored values without calculating.
"""
from __future__ import annotations

import csv
import io
import re
from datetime import datetime

from ..inspection_engine.config import engine_config, prefix_of
from ..inspection_engine.store import CycleStore

PASS, FAIL = "PASS", "FAIL"
RESULT_LABEL = {"TRIAL_PASS": "TRIAL PASS"}
HEAD = ["Date", "Time", "Cycle ID", "Product", "Variant", "Result", "Failure Reason"]
TAIL = ["Cycle Time (s)", "Recipe", "Model", "Source"]


# ==================================================================== reasons in plain words
def _issue(group, detail=None):
    group = group.replace(";", ",").strip()
    return {"group": group, "text": f"{group}: {str(detail).replace(';', ',')}" if detail else group}


def _engine_issue(reason):
    """A validation reason -> {"group": what went wrong (for counting), "text": the operator's sentence}."""
    r = str(reason).strip()
    m = re.fullmatch(r"missing (\S+) \(x(\d+)\)", r)
    if m:
        return _issue(f"Missing {m[1]}", f"{m[2]} short" if int(m[2]) > 1 else None)
    m = re.fullmatch(r"duplicate (\S+) \(\+(\d+)\)", r)
    if m:
        return _issue(f"Duplicate {m[1]}", f"{m[2]} extra" if int(m[2]) > 1 else None)
    m = re.fullmatch(r"wrong / unexpected packet (\S+) \(x(\d+)\)", r)
    if m:
        return _issue(f"Unexpected packet {m[1]}", m[2] if int(m[2]) > 1 else None)
    m = re.match(r"(\d+) unresolved packet identit", r)
    if m:
        return _issue("Packet not identified", m[1] if int(m[1]) > 1 else None)
    m = re.fullmatch(r"wrong (.+?) \((\S+)\): length (\S+) exceeds the limit (\S+)", r)
    if m:
        return _issue(f"Wrong {m[1]} ({m[2]})", f"length {m[3]}, limit {m[4]}")
    m = re.fullmatch(r"(.+?) \((\S+)\) length could not be measured", r)
    if m:
        return _issue(f"{m[1].capitalize()} ({m[2]}) not measured")
    if r.startswith("cycle recovered"):
        return _issue("Recovered after a restart")
    m = re.fullmatch(r"cycle reset by (.*?): (.*)", r)
    if m:
        return _issue("Cycle reset", f"by {m[1]} - {m[2]}")
    r = r[:1].upper() + r[1:]
    head, _, rest = r.partition(":")
    return _issue(head, rest.strip() or None)


def _record_issues(x):
    """A platform record's columns ("<class> x1; <class> +1", "-" when none) -> issues."""
    out = []
    for col, word in (("Missing", "Missing"), ("Duplicates", "Duplicate"), ("Unexpected", "Unexpected packet")):
        for c, n in re.findall(r"(\S+) [x+](\d+)", x.get(col) or ""):
            out.append(_issue(f"{word} {prefix_of(c)}", n if int(n) > 1 else None))
    if not out and x.get("Result") != PASS:
        out = [_engine_issue(p) for p in re.split(r" \| |; ", x.get("Reasons") or "") if p.strip()]
    return out


def _source_label(s):
    if not s:
        return ""
    return "Live camera" if "camera" in str(s).lower() else re.split(r"[\\/]", str(s))[-1]


def _sort_key(name):
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", str(name))]


# ==================================================================== one row per inspection
def _cycle_row(c, catalog):
    pid, vid = c.get("product_id"), c.get("variant_id")
    try:
        p, v = catalog.get_variant(pid, vid)
        product, variant = p["name"], v["name"]
    except Exception:  # noqa: BLE001 - a deleted product keeps its history
        product, variant = pid, vid
    val = c.get("validation") or {}
    reasons = val.get("reasons") if val.get("reasons") is not None else [x for x in str(val.get("reason") or "").split(";") if x.strip()]
    res = c.get("result") or ""
    started = c.get("started_at") or ""
    req = c.get("required") or {}
    return {"date": started[:10], "time": started[11:19], "cycle_id": c["cycle_id"], "product_id": pid, "variant_id": vid,
            "product": product, "variant": variant, "result": RESULT_LABEL.get(res, res),
            "issues": [] if res in (PASS, "TRIAL_PASS") else [_engine_issue(r) for r in reasons],
            "expected": {prefix_of(k): q for k, q in req.items()},
            "packets": {prefix_of(k): (c.get("counts") or {}).get(k, 0) for k in req},
            "optional": [prefix_of(k) for k in c.get("optional") or {}],
            "duration_s": None if c.get("recovered") else c.get("duration_s"),
            "recipe": f"Rev {c['recipe_revision']}" if c.get("recipe_revision") is not None else "",
            "model": c.get("model") or "", "source": _source_label(c.get("source"))}


class _Owners:
    """Platform records store product NAMES: a renamed product is found by the packets of its recipes."""

    def __init__(self, catalog):
        self.recipes = []
        for p in catalog.list_products():
            for v in p.get("variants", []):
                for r in catalog.list_revisions(p["id"], v["id"]):
                    self.recipes.append((p, v, {x["class_name"] for x in r.get("packets", [])}))

    def of(self, classes):
        return next(((p, v) for p, v, have in self.recipes if classes and classes <= have), (None, None))


def _record_row(x, owners):
    parse = lambda col: {c: int(n) for c, n in re.findall(r"(\S+) x(\d+)", x.get(col) or "")}
    expected, detected = parse("Expected"), parse("Detected")
    p, v = owners.of(set(expected))
    stamp = x["Timestamp"]
    demo = "DEMO" in (x.get("Mode") or "")
    src = _source_label(x.get("Source"))
    return {"date": stamp[:10], "time": stamp[11:19], "cycle_id": x.get("Engine Cycle ID") or "",
            "product_id": p and p["id"], "variant_id": v and v["id"],
            "product": p["name"] if p else x.get("Product", ""), "variant": v["name"] if v else x.get("Variant", ""),
            "result": x["Result"], "issues": _record_issues(x),
            "expected": {prefix_of(k): q for k, q in expected.items()},
            "packets": {prefix_of(k): detected.get(k, 0) for k in expected}, "optional": [], "duration_s": None,
            "recipe": f"Rev {str(x.get('Recipe Revision') or '').split(' ')[0]}" if x.get("Recipe Revision") else "",
            "model": f"v{x['Model Version']}" if x.get("Model Version") not in (None, "", "-") else "",
            "source": f"{src} (demo)" if demo and src else src}


def collect(platform, date_from=None, date_to=None, product_id=None, variant_id=None, result=None):
    """Oldest first. result: PASS | FAIL | OTHER (anything else, e.g. UNCERTAIN) | None."""
    store = CycleStore(platform.ws.root / engine_config(platform.cfg)["storage"]["dir"])
    rows = [_cycle_row(c, platform.catalog) for c in store.cycles(date_from, date_to, product_id, variant_id)]
    d = platform.inspection.records_dir
    owners = None
    for day in sorted(x.name for x in d.iterdir() if x.is_dir() and re.fullmatch(r"\d{4}-\d{2}-\d{2}", x.name)) if d.exists() else []:
        if (date_from and day < date_from) or (date_to and day > date_to):
            continue
        owners = owners or _Owners(platform.catalog)
        rows += [_record_row(x, owners) for x in platform.inspection.read_records(day, limit=1_000_000)]
    if product_id:
        rows = [r for r in rows if r["product_id"] == product_id and (not variant_id or r["variant_id"] == variant_id)]
    if result == "OTHER":
        rows = [r for r in rows if r["result"] not in (PASS, FAIL)]
    elif result:
        rows = [r for r in rows if r["result"] == result]
    for r in rows:
        r["reason"] = "; ".join(i["text"] for i in r["issues"])
    return sorted(rows, key=lambda r: (r["date"], r["time"]))


def packet_names(rows):
    return sorted({k for r in rows for k in r["expected"]}, key=_sort_key)


def summary(rows):
    n = len(rows)
    p = sum(r["result"] == PASS for r in rows)
    f = sum(r["result"] == FAIL for r in rows)
    dur = [r["duration_s"] for r in rows if r["duration_s"] is not None]
    return {"cycles": n, "pass": p, "fail": f, "other": n - p - f, "pass_rate": p / n if n else None,
            "mean_duration_s": sum(dur) / len(dur) if dur else None}


def top_issues(rows, limit=10):
    """[(what went wrong, inspections it stopped)], most frequent first."""
    count = {}
    for r in rows:
        for g in {i["group"] for i in r["issues"]}:
            count[g] = count.get(g, 0) + 1
    return sorted(count.items(), key=lambda x: (-x[1], _sort_key(x[0])))[:limit]


def _packet_cell(r, k):
    """(value, state) of one packet column; state: ok | short | over | absent (optional and not added) | none (not in
    this product's recipe)."""
    if k not in r["expected"]:
        return "", "none"
    n = r["packets"].get(k, 0)
    if n == 0 and k in r["optional"]:
        return "-", "absent"
    q = r["expected"][k]
    return n, "short" if n < q and k not in r["optional"] else "over" if n > q else "ok"


# ==================================================================== CSV: one clean table for any spreadsheet / system
def _csv_safe(v):
    s = str(v)
    return "'" + s if s[:1] in ("=", "+", "-", "@") and s != "-" else v     # a text cell is never run as a formula


def csv_bytes(rows):
    names = packet_names(rows)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\r\n")
    w.writerow(HEAD + names + TAIL)
    for r in rows:
        w.writerow([_csv_safe(x) for x in [r["date"], r["time"], r["cycle_id"], r["product"], r["variant"], r["result"], r["reason"]]]
                   + [_packet_cell(r, k)[0] for k in names]
                   + ["" if r["duration_s"] is None else round(r["duration_s"], 1)]
                   + [_csv_safe(r[k]) for k in ("recipe", "model", "source")])
    return ("﻿" + buf.getvalue()).encode("utf-8")           # BOM: Excel opens UTF-8 correctly


# ==================================================================== Excel report
NAVY, BLUE, INK, MUTED, LINE, PANEL = "#0F1E3C", "#2563EB", "#0F172A", "#64748B", "#E2E8F0", "#F8FAFC"
GOOD, GOOD_BG, BAD, BAD_BG, WARN, WARN_BG = "#15803D", "#DCFCE7", "#B91C1C", "#FEE2E2", "#B45309", "#FEF3C7"
BAR_PASS, BAR_FAIL = "#22A35A", "#D03B3B"
FONT = "Arial"


def _day(s):
    return datetime.strptime(s, "%Y-%m-%d")


def _fmt_day(s):
    return _day(s).strftime("%d %b %Y")


def period_text(rows, date_from=None, date_to=None):
    a, b = date_from or (rows[0]["date"] if rows else None), date_to or (rows[-1]["date"] if rows else None)
    if not a:
        return "No inspections"
    return _fmt_day(a) if a == b else f"{_fmt_day(a)} to {_fmt_day(b)}"


def scope_text(rows, product=None):
    if product:
        return product
    names = sorted({r["product"] for r in rows})
    return names[0] if len(names) == 1 else "All products"


def xlsx_bytes(rows, date_from=None, date_to=None, product=None, result=None):
    from xlsxwriter import Workbook
    buf = io.BytesIO()
    wb = Workbook(buf, {"in_memory": True, "strings_to_formulas": False, "strings_to_urls": False, "strings_to_numbers": False})
    wb.set_properties({"title": "Inspection Report", "subject": period_text(rows, date_from, date_to), "company": "Vision Platform"})
    wb.formats[0].set_font_name(FONT)
    fmt = lambda **k: wb.add_format({"font_name": FONT, "font_size": 10, "font_color": INK, "valign": "vcenter", **k})
    summary_ws, log, trend = wb.add_worksheet("Summary"), wb.add_worksheet("Inspection Log"), None
    names = packet_names(rows)
    r_log = _write_log(wb, log, rows, names, fmt)
    hourly = len({r["date"] for r in rows}) <= 1
    trend = wb.add_worksheet("Hourly Summary" if hourly else "Daily Summary")
    t_info = _write_trend(wb, trend, rows, r_log, hourly, fmt)
    _write_summary(wb, summary_ws, rows, r_log, t_info, trend.get_name(), hourly, date_from, date_to, product, result, fmt)
    summary_ws.activate()
    wb.close()
    return buf.getvalue()


def _write_log(wb, ws, rows, names, fmt):
    cols = HEAD + names + TAIL
    at = {c: i for i, c in enumerate(cols)}
    n = len(rows)
    ws.set_tab_color(BLUE)
    ws.hide_gridlines(2)
    base = {"bottom": 1, "bottom_color": LINE}
    f_text, f_wrap = fmt(**base), fmt(text_wrap=True, **base)
    f_date, f_time = fmt(num_format="dd mmm yyyy", align="left", **base), fmt(num_format="hh:mm:ss", align="left", **base)
    f_res = fmt(align="center", bold=True, **base)
    f_num = fmt(num_format="0.0", align="center", **base)
    f_id = fmt(font_color=MUTED, **base)
    pk = {"ok": fmt(align="center", **base), "short": fmt(align="center", bold=True, font_color=BAD, bg_color=BAD_BG, **base),
          "over": fmt(align="center", bold=True, font_color=WARN, bg_color=WARN_BG, **base),
          "absent": fmt(align="center", font_color=MUTED, **base), "none": fmt(align="center", **base)}
    for y, r in enumerate(rows, 1):
        ws.write_datetime(y, 0, _day(r["date"]), f_date)
        t = datetime.strptime(r["time"] or "00:00:00", "%H:%M:%S")
        ws.write_number(y, 1, (t.hour * 3600 + t.minute * 60 + t.second) / 86400, f_time)
        ws.write_string(y, 2, r["cycle_id"], f_id)
        ws.write_string(y, 3, str(r["product"]), f_text)
        ws.write_string(y, 4, str(r["variant"]), f_text)
        ws.write_string(y, 5, r["result"], f_res)
        ws.write_string(y, 6, r["reason"], f_wrap)
        for k in names:
            v, st = _packet_cell(r, k)
            (ws.write_number if isinstance(v, int) else ws.write_string)(y, at[k], v, pk[st])
        if r["duration_s"] is None:
            ws.write_blank(y, at["Cycle Time (s)"], None, f_num)
        else:
            ws.write_number(y, at["Cycle Time (s)"], round(r["duration_s"], 1), f_num)
        for c, k in (("Recipe", "recipe"), ("Model", "model"), ("Source", "source")):
            ws.write_string(y, at[c], str(r[k]), f_id)
    head = fmt(bold=True, font_color="#FFFFFF", bg_color=NAVY, align="center", text_wrap=True)
    head_l = fmt(bold=True, font_color="#FFFFFF", bg_color=NAVY, align="left", text_wrap=True)
    if n:
        centred = {"Result", *names, "Cycle Time (s)"}
        ws.add_table(0, 0, n, len(cols) - 1, {"name": "InspectionLog", "style": None, "columns": [
            {"header": c, "header_format": head if c in centred else head_l} for c in cols]})
        res = f"F2:F{n + 1}"
        ws.conditional_format(res, {"type": "cell", "criteria": "==", "value": f'"{PASS}"',
                                    "format": wb.add_format({"font_color": GOOD, "bg_color": GOOD_BG})})
        ws.conditional_format(res, {"type": "cell", "criteria": "==", "value": f'"{FAIL}"',
                                    "format": wb.add_format({"font_color": BAD, "bg_color": BAD_BG})})
        ws.conditional_format(res, {"type": "no_blanks", "format": wb.add_format({"font_color": WARN, "bg_color": WARN_BG})})
    else:
        for x, c in enumerate(cols):
            ws.write_string(0, x, c, head_l)
        ws.write_string(1, 0, "No inspections in this period.", fmt(font_color=MUTED))
    ws.set_row(0, 30)
    widths = {"Date": 13, "Time": 10, "Cycle ID": 19, "Product": 14, "Variant": 12, "Result": 11, "Failure Reason": 46,
              "Cycle Time (s)": 10, "Recipe": 9, "Model": 9, "Source": 20}
    for c, i in at.items():
        ws.set_column(i, i, widths.get(c, 6))
    ws.freeze_panes(1, 3)
    ws.set_landscape()
    ws.set_paper(9)
    ws.fit_to_pages(1, 0)
    ws.repeat_rows(0)
    ws.set_margins(0.4, 0.4, 0.6, 0.6)
    ws.set_header("&L&\"Arial,Bold\"Inspection Log&R&\"Arial,Regular\"&D")
    ws.set_footer("&L&\"Arial,Regular\"Vision Platform&R&\"Arial,Regular\"Page &P of &N")
    letter = lambda c: _col(at[c])
    rng = lambda c: f"'Inspection Log'!${letter(c)}$2:${letter(c)}${max(n, 1) + 1}"
    return {"date": rng("Date"), "time": rng("Time"), "result": rng("Result"), "reason": rng("Failure Reason"),
            "duration": rng("Cycle Time (s)"), "cycle": rng("Result")}


def _col(i):
    s = ""
    i += 1
    while i:
        i, m = divmod(i - 1, 26)
        s = chr(65 + m) + s
    return s


def _buckets(rows, hourly):
    out = {}
    for r in rows:
        k = int(r["time"][:2] or 0) if hourly else r["date"]
        out.setdefault(k, []).append(r)
    return sorted(out.items())


def _write_trend(wb, ws, rows, L, hourly, fmt):
    ws.set_tab_color(MUTED)
    ws.hide_gridlines(2)
    label = "Hour" if hourly else "Date"
    head = fmt(bold=True, font_color="#FFFFFF", bg_color=NAVY, align="center", text_wrap=True)
    for x, c in enumerate([label, "Inspections", "Pass", "Fail", "Other", "Pass Rate", "Avg Cycle (s)"]):
        ws.write_string(0, x, c, head)
    ws.set_row(0, 26)
    base = {"bottom": 1, "bottom_color": LINE, "align": "center"}
    f_key = fmt(num_format="hh:mm" if hourly else "dd mmm yyyy", bold=True, **base)
    f_n, f_pct, f_avg = fmt(num_format="#,##0", **base), fmt(num_format="0.0%", **base), fmt(num_format="0.0", **base)
    f_pass, f_fail = fmt(num_format="#,##0", font_color=GOOD, **base), fmt(num_format="#,##0", font_color=BAD, **base)
    data = _buckets(rows, hourly)
    for y, (k, rs) in enumerate(data, 1):
        e = y + 1
        s = summary(rs)
        if hourly:
            ws.write_number(y, 0, k / 24, f_key)
            when = f'{L["time"]},">="&$A{e},{L["time"]},"<"&($A{e}+1/24)'
        else:
            ws.write_datetime(y, 0, _day(k), f_key)
            when = f'{L["date"]},$A{e}'
        ws.write_formula(y, 1, f"=COUNTIFS({when})", f_n, s["cycles"])
        ws.write_formula(y, 2, f'=COUNTIFS({when},{L["result"]},"{PASS}")', f_pass, s["pass"])
        ws.write_formula(y, 3, f'=COUNTIFS({when},{L["result"]},"{FAIL}")', f_fail, s["fail"])
        ws.write_formula(y, 4, f"=B{e}-C{e}-D{e}", f_n, s["other"])
        ws.write_formula(y, 5, f"=IF(B{e}=0,0,C{e}/B{e})", f_pct, s["pass_rate"] or 0)
        avg = s["mean_duration_s"]
        ws.write_formula(y, 6, f'=IFERROR(AVERAGEIFS({L["duration"]},{when}),"-")', f_avg, "-" if avg is None else avg)
    n = len(data)
    if n:
        tot = {"top": 2, "top_color": NAVY, "bold": True, "align": "center", "bg_color": PANEL}
        y, e = n + 1, n + 2
        s = summary(rows)
        ws.write_string(y, 0, "Total", fmt(**tot))
        for x, key in ((1, "cycles"), (2, "pass"), (3, "fail"), (4, "other")):
            ws.write_formula(y, x, f"=SUM({_col(x)}2:{_col(x)}{n + 1})", fmt(num_format="#,##0", **tot), s[key])
        ws.write_formula(y, 5, f"=IF(B{e}=0,0,C{e}/B{e})", fmt(num_format="0.0%", **tot), s["pass_rate"] or 0)
        avg = s["mean_duration_s"]
        ws.write_formula(y, 6, f'=IFERROR(AVERAGE({L["duration"]}),"-")', fmt(num_format="0.0", **tot), "-" if avg is None else avg)
        ws.conditional_format(1, 5, n, 5, {"type": "data_bar", "bar_color": "#BBF7D0", "bar_solid": True, "min_type": "num",
                                           "min_value": 0, "max_type": "num", "max_value": 1})
    ws.set_column(0, 0, 15)
    ws.set_column(1, 6, 13)
    ws.freeze_panes(1, 1)
    ws.set_paper(9)
    ws.fit_to_pages(1, 0)
    ws.set_footer("&L&\"Arial,Regular\"Vision Platform&R&\"Arial,Regular\"Page &P of &N")
    return {"rows": n}


def _write_summary(wb, ws, rows, L, T, trend_name, hourly, date_from, date_to, product, result, fmt):
    ws.set_tab_color(NAVY)
    ws.hide_gridlines(2)
    ws.set_column(0, 0, 2)
    tile_cols = [1, 3, 5, 7, 9]
    for x in tile_cols:
        ws.set_column(x, x, 17)
    for x in (2, 4, 6, 8):
        ws.set_column(x, x, 1.5)
    ws.set_column(10, 10, 2)
    band = fmt(bg_color=NAVY)
    for y in range(0, 4):
        ws.set_row(y, {0: 8, 1: 32, 2: 18, 3: 8}[y], band)
    ws.merge_range(1, 1, 1, 9, "Inspection Report", fmt(bg_color=NAVY, font_color="#FFFFFF", bold=True, font_size=20))
    filt = {PASS: " · Pass only", FAIL: " · Fail only", "OTHER": " · Other results only"}.get(result, "")
    ws.merge_range(2, 1, 2, 9, f"{scope_text(rows, product)} · {period_text(rows, date_from, date_to)}{filt}"
                               f" · Generated {datetime.now().strftime('%d %b %Y, %H:%M')}",
                   fmt(bg_color=NAVY, font_color="#CBD5E1"))
    ws.set_row(4, 12)
    s = summary(rows)
    total = f"=COUNTA({L['result']})" if rows else "=0"
    p, f = f'=COUNTIF({L["result"]},"{PASS}")', f'=COUNTIF({L["result"]},"{FAIL}")'
    avg = s["mean_duration_s"]
    tiles = [("INSPECTIONS", total, s["cycles"], "#,##0", NAVY, INK), ("PASSED", p, s["pass"], "#,##0", GOOD, GOOD),
             ("FAILED", f, s["fail"], "#,##0", BAD, BAD),
             ("PASS RATE", "=IF(B7=0,0,D7/B7)", s["pass_rate"] or 0, "0.0%", BLUE, INK),
             ("AVG CYCLE (S)", f'=IFERROR(AVERAGE({L["duration"]}),"-")', "-" if avg is None else avg, "0.0", MUTED, INK)]
    ws.set_row(5, 22)
    ws.set_row(6, 38)
    ws.set_row(7, 8)
    for x, (label, formula, value, nf, accent, ink) in zip(tile_cols, tiles):
        ws.write_string(5, x, label, fmt(bg_color=PANEL, top=5, top_color=accent, font_color=MUTED, bold=True, font_size=8, indent=1, valign="bottom"))
        ws.write_formula(6, x, formula, fmt(bg_color=PANEL, font_size=24, bold=True, font_color=ink, num_format=nf, align="left", indent=1), value)
        ws.write_blank(7, x, None, fmt(bg_color=PANEL))
    y = 9
    if s["other"]:
        ws.merge_range(8, 1, 8, 9, f"{s['other']} inspection(s) ended with another result (uncertain or trial). They count in the total, not in pass or fail.",
                       fmt(font_color=MUTED, font_size=9, italic=True))
    section = fmt(bold=True, font_size=12, bottom=2, bottom_color=NAVY)
    ws.merge_range(y, 1, y, 9, "Pass and fail by hour" if hourly else "Pass and fail by day", section)
    if T["rows"]:
        ch = wb.add_chart({"type": "column", "subtype": "stacked"})
        last = T["rows"]
        q = f"'{trend_name}'"
        for col, name, color in ((2, "Pass", BAR_PASS), (3, "Fail", BAR_FAIL)):
            ch.add_series({"name": name, "categories": f"={q}!$A$2:$A${last + 1}", "values": f"={q}!${_col(col)}$2:${_col(col)}${last + 1}",
                           "fill": {"color": color}, "border": {"color": "#FFFFFF", "width": 1.5}, "gap": 70, "overlap": 100})
        font = {"name": FONT, "size": 9, "color": MUTED}
        ch.set_x_axis({"num_font": font, "num_format": "hh:mm" if hourly else "dd mmm", "text_axis": True,
                       "line": {"color": LINE}, "major_tick_mark": "none"})
        ch.set_y_axis({"num_font": font, "major_gridlines": {"visible": True, "line": {"color": "#EEF2F7", "width": 0.75}},
                       "line": {"none": True}, "min": 0, "num_format": "0"})
        ch.set_legend({"position": "top", "font": {"name": FONT, "size": 9, "color": INK}})
        ch.set_chartarea({"border": {"none": True}, "fill": {"none": True}})
        ch.set_plotarea({"fill": {"none": True}})
        ch.set_size({"width": 684, "height": 270})
        ws.insert_chart(y + 1, 1, ch, {"x_offset": 0, "y_offset": 6, "object_position": 2,
                                       "description": "Stacked columns of passed and failed inspections per period; the numbers are on the trend sheet"})
    else:
        ws.merge_range(y + 1, 1, y + 1, 9, "No inspections in this period.", fmt(font_color=MUTED))
    y += 15
    ws.merge_range(y, 1, y, 9, "Top failure reasons", section)
    y += 1
    head = dict(bold=True, font_color=MUTED, font_size=9, bottom=1, bottom_color=LINE)
    ws.merge_range(y, 1, y, 5, "Reason", fmt(**head))
    ws.merge_range(y, 6, y, 7, "Inspections", fmt(align="right", **head))
    ws.merge_range(y, 8, y, 9, "Share of failed", fmt(align="right", **head))
    issues = top_issues(rows)
    line = dict(bottom=1, bottom_color=LINE)
    first = y + 1
    n_failed = sum(bool(r["issues"]) for r in rows)
    for name, n in issues:
        y += 1
        e = name.replace('"', '""')
        hay = f'"; "&{L["reason"]}&";"'
        ws.merge_range(y, 1, y, 5, name, fmt(**line))
        ws.merge_range(y, 6, y, 7, "", fmt(align="right", num_format="#,##0", **line))
        ws.write_formula(y, 6, f'=SUMPRODUCT(--((ISNUMBER(FIND("; {e};",{hay}))+ISNUMBER(FIND("; {e}:",{hay})))>0))',
                         fmt(align="right", num_format="#,##0", **line), n)
        ws.merge_range(y, 8, y, 9, "", fmt(num_format="0%", align="right", **line))
        ws.write_formula(y, 8, f'=IF(COUNTIF({L["reason"]},"?*")=0,0,G{y + 1}/COUNTIF({L["reason"]},"?*"))',
                         fmt(num_format="0%", align="right", **line), n / n_failed if n_failed else 0)
    if issues:
        ws.conditional_format(first, 8, y, 8, {"type": "data_bar", "bar_color": "#FECACA", "bar_solid": True, "min_type": "num",
                                               "min_value": 0, "max_type": "num", "max_value": 1})
        y += 1
        ws.merge_range(y, 1, y, 9, "One inspection can fail for more than one reason, so shares can add up to more than 100%.",
                       fmt(font_color=MUTED, font_size=8, italic=True))
    else:
        y += 1
        ws.merge_range(y, 1, y, 9, "No failures in this period." if rows else "No inspections in this period.", fmt(font_color=MUTED))
    products = sorted({r["product"] for r in rows})
    if len(products) > 1:
        y += 2
        ws.merge_range(y, 1, y, 9, "By product", section)
        y += 1
        heads = ["Product", "Inspections", "Passed", "Failed", "Pass rate"]
        for x, h in zip(tile_cols, heads):
            ws.write_string(y, x, h, fmt(align="left" if x == 1 else "right", **head))
        for name in products:
            y += 1
            part = summary([r for r in rows if r["product"] == name])
            for x, v, nf in zip(tile_cols, [name, part["cycles"], part["pass"], part["fail"], part["pass_rate"] or 0],
                                ["@", "#,##0", "#,##0", "#,##0", "0.0%"]):
                c = fmt(num_format=nf, align="left" if x == 1 else "right", **line)
                (ws.write_string if x == 1 else ws.write_number)(y, x, v, c)
    ws.set_portrait()
    ws.set_paper(9)
    ws.fit_to_pages(1, 1)
    ws.print_area(0, 0, y + 1, 10)
    ws.set_footer("&L&\"Arial,Regular\"Vision Platform&R&\"Arial,Regular\"Page &P of &N")
