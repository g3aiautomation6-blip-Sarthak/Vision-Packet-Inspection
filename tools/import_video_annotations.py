"""Import reviewed production-video frames into a product's dataset THROUGH THE RUNNING PLATFORM'S API and save their
annotations (nothing is written behind the server's back):
  1. registers each original video unchanged as a recorded cycle (POST /api/datasets/videos, true packet list);
  2. uploads the accepted frames of each video as ONE group ("video:<name>:<sha8>") with that video's fixed split;
  3. PUT /api/annotations/<id>: accepted packet frames with their reviewed box (class from the manual ground truth),
     negatives (reviewed: no packet) with negative=true; every save is read back and compared.
Inputs: tools/prepare_video_frames.py output (proposals.json + frames/) and review_decisions.json.
  python tools/import_video_annotations.py --decisions review_decisions.json --prepared-dir <dir> --videos-dir
      workspace/acceptance_videos --pid kw --vid standard [--base http://127.0.0.1:7880] [--dry-run]"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import requests

H = {"X-VP-Request": "1"}


def api(method, base, path, **kw):
    r = requests.request(method, base + path, headers=H, timeout=600, **kw)
    if r.status_code >= 400:
        sys.exit(f"{method} {path}: {r.status_code} {r.text[:400]}")
    j = r.json()
    return j.get("data", j)


def wait(base, t):
    while True:
        s = api("GET", base, f"/api/tasks/{t['id']}")
        if s["status"] != "running":
            if s["status"] != "done":
                sys.exit(f"task {t['id']} {s['status']}: {s.get('error')}")
            return s.get("result")
        time.sleep(1)


def upload(base, kind, files):
    uid = api("POST", base, "/api/uploads", json={"kind": kind})["upload_id"]
    for i in range(0, len(files), 20):
        part = files[i:i + 20]
        mp = [("files", (f.name, open(f, "rb"))) for f in part]
        api("POST", base, f"/api/uploads/{uid}/files", files=mp, data={"paths": [f.name for f in part]})
    return uid


def main(argv=None):
    import cv2
    ap = argparse.ArgumentParser()
    ap.add_argument("--decisions", required=True)
    ap.add_argument("--prepared-dir", required=True)
    ap.add_argument("--videos-dir", required=True)
    ap.add_argument("--pid", required=True)
    ap.add_argument("--vid", required=True)
    ap.add_argument("--base", default="http://127.0.0.1:7880")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    dec = json.loads(Path(a.decisions).read_text(encoding="utf-8"))
    log = {"decisions": a.decisions, "videos": {}}
    for vname, d in dec.items():
        if not vname.endswith(".mp4"):
            continue
        prep = Path(a.prepared_dir) / Path(vname).stem.replace("-", "")
        rows = json.loads((prep / "proposals.json").read_text(encoding="utf-8"))
        video = Path(a.videos_dir) / vname
        sha8 = hashlib.sha256(video.read_bytes()).hexdigest()[:8]
        group = f"video:{vname}:{sha8}"
        # extra negatives (inverter before any placement) at given times, same naming as the prepared frames
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS)
        extra = []
        for t in d.get("extra_negative_times_s", []):
            i = int(round(t * fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, img = cap.read()
            name = f"{video.stem}_f{i:06d}_t{i / fps:06.2f}s.jpg"
            cv2.imwrite(str(prep / "frames" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            extra.append({"file": name, "frame": i, "t": round(i / fps, 3), "role": "background", "class": None,
                          "box": None})
        cap.release()
        items = [{**rows[k], "label": "packet"} for k in d["accept_packet"]] + \
                [{**rows[k], "label": "negative"} for k in d["negative"]] + [{**x, "label": "negative"} for x in extra]
        assert all(x["box"] and x["class"] for x in items if x["label"] == "packet"), "accepted frame without a box"
        assert all(x["role"] == "background" for x in items if x["label"] == "negative")
        files = [prep / "frames" / x["file"] for x in items]
        log["videos"][vname] = {"group": group, "split": d["split"], "frames": len(items),
                                "packets": sum(x["label"] == "packet" for x in items),
                                "negatives": sum(x["label"] == "negative" for x in items)}
        print(vname, log["videos"][vname])
        if a.dry_run:
            continue
        uid = upload(a.base, "video", [video])
        rec = api("POST", a.base, "/api/datasets/videos",
                  json={"upload_id": uid, "product_id": a.pid, "variant_id": a.vid, "group": group,
                        "true_counts": {f"P{k}_kw": 1 for k in range(1, 7)},
                        "notes": "production cycle 2026-10-30 (one session with the other kW test video); "
                                 "manual ground truth in workspace/reports/kw_video_diagnosis_20261030"})
        log["videos"][vname]["recorded_video"] = rec.get("id") if isinstance(rec, dict) else rec
        def existing():
            found = api("GET", a.base, f"/api/datasets/images?q={video.stem}_f&limit=1000&product_id={a.pid}"
                                       f"&variant_id={a.vid}")["items"]
            return {m["name"]: m for m in found}
        by_name = existing()
        if all(x["file"] in by_name for x in items):            # re-run: already imported, only (re)check labels
            log["videos"][vname]["import"] = "already imported"
        else:
            uid = upload(a.base, "images", files)
            res = wait(a.base, api("POST", a.base, "/api/datasets/import/images",
                                   json={"upload_id": uid, "split": d["split"],
                                         "tags": {"product_id": a.pid, "variant_id": a.vid, "group": group,
                                                  "note": f"{vname} frames (time in file name), reviewed"}}))
            log["videos"][vname]["import"] = res
            by_name = existing()
        saved = []
        for x in items:
            m = by_name.get(x["file"])
            if m is None:
                sys.exit(f"imported image not found: {x['file']}")
            if m.get("group") != group or m.get("split") != d["split"]:
                sys.exit(f"{x['file']}: group / split not as requested ({m.get('group')}, {m.get('split')})")
            if x["label"] == "packet":
                b = x["box"]
                body = {"boxes": [{"class_name": x["class"], "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]}]}
            else:
                body = {"boxes": [], "negative": True}
            exp = m.get("revision")
            r = api("PUT", a.base, f"/api/annotations/{m['id']}", json={**body, "expected_revision": exp})
            back = api("GET", a.base, f"/api/datasets/images/{m['id']}")
            ann = back.get("annotation") or {}
            ok = (ann.get("status") == ("annotated" if x["label"] == "packet" else "negative") and
                  [bb["class_name"] for bb in ann.get("boxes", [])] == [bb["class_name"] for bb in body["boxes"]])
            if not ok:
                sys.exit(f"read-back mismatch for {x['file']}: {ann}")
            saved.append({"id": m["id"], "file": x["file"], "t": x["t"], "label": x["label"], "class": x.get("class"),
                          "box": x.get("box"), "box_source": x.get("box_source"),
                          "revision": r["annotation"]["revision"]})
        log["videos"][vname]["saved"] = saved
        print(f"  saved + verified {len(saved)} annotations ({vname})")
    out = Path(a.prepared_dir) / ("import_log_dry.json" if a.dry_run else "import_log.json")
    out.write_text(json.dumps(log, indent=1), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
