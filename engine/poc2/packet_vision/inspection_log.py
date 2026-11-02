"""Persistent inspection log: logs/<YYYY-MM-DD>/inspection_log.csv, one row per completed inspection.

* Append-only: rows are never rewritten; each row stores the configuration that was active for that cycle.
* One row = one csv-encoded line written with a single write() + flush + fsync (no partial rows).
* Excel-friendly: UTF-8 with BOM (written once, when the file is created), standard CSV quoting,
  list fields joined with "; " so they stay in one cell.
* Cycle IDs are unique across restarts AND across the two UIs writing the same file at the same time:
  "<YYYYMMDD>-<STATION>-<NNNN>" (STATION = ST for Streamlit, FL for Flask); numbering continues per station.
* Two processes may append concurrently: every append holds a cross-process lock file (msvcrt / fcntl).
* 12-class V2 schema (Product, Cycle No, Model, Identity Corrections columns). If today's file was started with an
  older header, rows go to the first of inspection_log_v2.csv, _v3.csv ... in the same day folder whose header
  matches (or that does not exist yet), so columns never shift in an existing file.
"""
import csv
import io
import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from .paths import ROOT
from .products import PRODUCT_LABELS, packet_label

LOG_ROOT = Path(os.environ.get("PACKET_LOG_DIR", ROOT / "logs"))
FILE_NAME = "inspection_log.csv"
FILE_NAME_V2 = "inspection_log_v2.csv"         # used for a day whose inspection_log.csv has an older header
COLUMNS = ["Date", "Start Time", "Finish Time", "Duration (s)", "Cycle ID", "Cycle No", "Station", "Product",
           "Result", "Finish Reason", "Required Packets", "Locked Packets", "Missing Packets", "Duplicate Packets",
           "Detected Not Required", "Identity Corrections", "Reason", "Auto-Finish (s)", "Model", "Detector Model", "Detector Weights",
           "P2/P3 Specialist", "Device", "AI FPS", "Avg Inference (ms)", "Frames Processed", "Packets Locked"]


def short(names):
    """'P3 (P3_36_54KW); P5 (P5_SHARED)' - packet number for the operator, class name for traceability."""
    if not names:
        return "-"
    return "; ".join(f"{packet_label(n)} ({n})" for n in names)


@contextmanager
def _process_lock(lock_path, timeout_s=10.0):
    """Exclusive lock shared by all processes (Streamlit + Flask) appending to the same day's CSV."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lock_path, "a+")
    deadline = time.monotonic() + timeout_s
    try:
        if os.name == "nt":
            import msvcrt
            while True:
                try:
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"could not lock {lock_path}")
                    time.sleep(0.02)
            try:
                yield
            finally:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    finally:
        fh.close()


class InspectionLog:
    def __init__(self, root=None, station="ST"):
        self.root = Path(root) if root else LOG_ROOT
        self.station = station
        self._lock = threading.Lock()

    def _day_files(self, day):
        return [self.root / day / FILE_NAME] + [self.root / day / f"inspection_log_v{i}.csv" for i in range(2, 10)]

    def path_for(self, day: str):
        """Today's CSV: the first file of the day whose header matches COLUMNS or that is still empty/missing.
        Files started with an older header are left untouched."""
        for p in self._day_files(day):
            if not p.exists() or p.stat().st_size == 0:
                return p
            with open(p, encoding="utf-8-sig", newline="") as fh:
                header = next(csv.reader(fh), [])
            if header == COLUMNS:
                return p
        raise RuntimeError(f"no usable inspection log file for {day}")

    @staticmethod
    def today():
        return datetime.now().strftime("%Y-%m-%d")

    def next_cycle_number(self, day=None):
        """1 + the highest cycle number this station already logged today (IDs stay unique after a restart)."""
        best = 0
        day = day or self.today()
        rows = []
        for f in self._day_files(day):                   # older-schema files of the same day too: IDs stay unique
            if f.exists():
                with self._lock, open(f, encoding="utf-8-sig", newline="") as fh:
                    rows += [r for r in csv.DictReader(fh) if r.get("Cycle ID")]
        for r in rows:
            if r.get("Station", self.station) != self.station:
                continue
            try:
                best = max(best, int(str(r["Cycle ID"]).split("-")[-1]))
            except (KeyError, ValueError):
                pass
        return best + 1

    def cycle_label(self, rec):
        day = datetime.fromtimestamp(rec["wall_start"] or time.time()).strftime("%Y%m%d")
        return f"{day}-{self.station}-{rec['cycle_number']:04d}"

    def to_row(self, rec):
        ws = datetime.fromtimestamp(rec["wall_start"]) if rec["wall_start"] else None
        wf = datetime.fromtimestamp(rec["wall_finish"]) if rec["wall_finish"] else None
        return {
            "Date": (ws or wf).strftime("%Y-%m-%d"),
            "Start Time": ws.strftime("%H:%M:%S") if ws else "",
            "Finish Time": wf.strftime("%H:%M:%S") if wf else "",
            "Duration (s)": f"{rec['duration_s']:.1f}",
            "Cycle ID": self.cycle_label(rec),
            "Cycle No": rec["cycle_number"],
            "Station": self.station,
            "Product": PRODUCT_LABELS.get(rec.get("product"), rec.get("product") or "custom"),
            "Result": rec["result"],
            "Finish Reason": rec["finish_reason"],
            "Required Packets": short(rec["required"]),
            "Locked Packets": short(rec["locked_required"]),
            "Missing Packets": short(rec["missing"]),
            "Duplicate Packets": short(rec["duplicates"]),
            "Detected Not Required": short(rec["detected_not_required"]),
            "Identity Corrections": "; ".join(rec.get("identity_corrections") or []) or "-",
            "Reason": " | ".join(rec["reasons"]) if rec["reasons"] else "All required packets detected",
            "Auto-Finish (s)": rec["auto_finish_s"] or "off",
            "Model": rec.get("model_name", "?"),
            "Detector Model": rec["detector"],
            "Detector Weights": rec["detector_weights"],
            "P2/P3 Specialist": rec.get("specialist", "-"),
            "Device": rec["device"],
            "AI FPS": rec["ai_fps"],
            "Avg Inference (ms)": rec["avg_inference_ms"],
            "Frames Processed": rec["frames_processed"],
            "Packets Locked": rec["packets_locked"],
        }

    def append(self, rec):
        row = self.to_row(rec)
        path = self.path_for(row["Date"])
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\r\n")
        with self._lock, _process_lock(path.with_suffix(".lock")):
            path.parent.mkdir(parents=True, exist_ok=True)
            new = not path.exists() or path.stat().st_size == 0
            if new:
                w.writeheader()
            w.writerow(row)
            data = buf.getvalue()
            with open(path, "a", encoding="utf-8-sig" if new else "utf-8", newline="") as fh:
                fh.write(data)                       # one write per row: never a partial record
                fh.flush()
                os.fsync(fh.fileno())
        return row

    TRACK_COLUMNS = ["Timestamp", "Cycle ID", "Cycle No", "Station", "Product", "Tracking", "Track ID", "YOLO Class",
                     "YOLO Conf", "Specialist Class", "Specialist Conf", "Final Class", "Final Conf", "State", "BBox",
                     "Correction", "Duplicate", "Frames", "Cycle Result"]

    def append_tracks(self, rec):
        """One row per physical track of a finished cycle -> logs/<date>/track_log.csv (same day folder and lock)."""
        tracks = rec.get("tracks") or []
        if not tracks:
            return 0
        wf = datetime.fromtimestamp(rec["wall_finish"] or time.time())
        path = self.root / wf.strftime("%Y-%m-%d") / "track_log.csv"
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=self.TRACK_COLUMNS, lineterminator="\r\n")
        for tr in tracks:
            w.writerow({"Timestamp": wf.strftime("%Y-%m-%d %H:%M:%S"), "Cycle ID": self.cycle_label(rec), "Cycle No": rec["cycle_number"],
                        "Station": self.station, "Product": PRODUCT_LABELS.get(rec.get("product"), rec.get("product") or "custom"),
                        "Tracking": rec.get("tracking_backend", "builtin"), "Track ID": tr["track_id"],
                        "YOLO Class": tr.get("yolo_raw_class") or tr.get("yolo_class") or "",
                        "YOLO Conf": tr.get("yolo_raw_conf") if tr.get("yolo_raw_conf") is not None else tr.get("yolo_conf"),
                        "Specialist Class": tr.get("spec_class") or "-", "Specialist Conf": tr.get("spec_conf") if tr.get("spec_conf") is not None else "-",
                        "Final Class": tr["final_class"], "Final Conf": tr["final_conf"], "State": tr["state"],
                        "BBox": " ".join(str(v) for v in tr["bbox"]), "Correction": "; ".join(tr["corrections"]) or "-",
                        "Duplicate": "DUPLICATE" if tr["duplicate"] else "-", "Frames": tr["frames"], "Cycle Result": rec["result"]})
        with self._lock, _process_lock(path.with_suffix(".lock")):
            path.parent.mkdir(parents=True, exist_ok=True)
            new = not path.exists() or path.stat().st_size == 0
            with open(path, "a", encoding="utf-8-sig" if new else "utf-8", newline="") as fh:
                if new:
                    fh.write(",".join(self.TRACK_COLUMNS) + "\r\n")
                fh.write(buf.getvalue()); fh.flush(); os.fsync(fh.fileno())
        return len(tracks)

    def read_day(self, day=None):
        path = self.path_for(day or self.today())
        if not path.exists():
            return []
        with self._lock, open(path, encoding="utf-8-sig", newline="") as fh:
            rows = [r for r in csv.DictReader(fh) if r.get("Cycle ID")]
        return rows[::-1]                            # most recent first

    @staticmethod
    def summary(rows):
        n = len(rows)
        n_pass = sum(r["Result"] == "PASS" for r in rows)
        count = lambda field: sum(len([x for x in r[field].split("; ") if x and x != "-"]) for r in rows)
        return {"inspections": n, "pass": n_pass, "fail": n - n_pass,
                "pass_rate": round(100.0 * n_pass / n, 1) if n else None,
                "packets_locked": sum(int(r["Packets Locked"] or 0) for r in rows),
                "missing": count("Missing Packets"), "duplicates": count("Duplicate Packets")}
