"""Task details / inspection: active recipe + deployed model -> PASS / FAIL.
Image mode works for every recipe; live mode runs the POC2 engine when it supports the model and the recipe."""
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QLabel, QSpinBox, QSplitter, QTabWidget, QVBoxLayout,
                               QWidget)

from ...services.inference import read_image
from ..widgets import (Banner, BasePage, Card, ImageView, ProductVariantSelector, button, error, fill_table, info,
                       make_table, run_task)

VERDICT_STYLE = {"PASS": "background: #15803d; color: white;", "FAIL": "background: #b91c1c; color: white;",
                 "UNCERTAIN": "background: #b45309; color: white;",
                 None: "background: #e2e8f0; color: #475569;"}


class _FrameBridge(QObject):
    frame = Signal(object)
    ended = Signal(str)


class InspectionPage(BasePage):
    def __init__(self, ctx):
        super().__init__(ctx, "Inspection", "Inspect with the ACTIVE recipe revision and the DEPLOYED (approved) model")
        self.selector = ProductVariantSelector(ctx)
        self.header.add(self.selector)
        self.selector.changed.connect(lambda *_: self._task_changed())
        self.bridge = _FrameBridge()
        self.bridge.frame.connect(self._show_frame)
        self.bridge.ended.connect(lambda m: (self.live_msg.show_msg(m, "info"), self._live_buttons()))
        self._frame_pending, self._latest = False, None
        self.image = None
        self.last = None

        split = QSplitter()
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        self.view = ImageView("Load an image or start the live camera")
        ll.addWidget(self.view, 1)
        self.view_info = QLabel("")
        self.view_info.setObjectName("muted")
        ll.addWidget(self.view_info)
        split.addWidget(left)

        right = QWidget()
        right.setMinimumWidth(430)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        st = Card("Task")
        self.task_lbl = QLabel("-")
        self.task_lbl.setWordWrap(True)
        st.add(self.task_lbl)
        self.banner = Banner()
        st.add(self.banner)
        links = QHBoxLayout()
        links.addWidget(button("Dataset", lambda: ctx.navigate.emit("datasets", self._args())))
        links.addWidget(button("Evaluation", lambda: ctx.navigate.emit("evaluation", {**self._args(), "scope": "recipe"})))
        links.addWidget(button("Product", lambda: ctx.navigate.emit("products", self._args())))
        links.addStretch(1)
        st.lay.addLayout(links)
        rl.addWidget(st)

        res = Card("Result")
        self.verdict = QLabel("—")
        self.verdict.setObjectName("verdict")
        self.verdict.setAlignment(Qt.AlignCenter)
        self.verdict.setStyleSheet(VERDICT_STYLE[None])
        res.add(self.verdict)
        self.reasons = QLabel("")
        self.reasons.setWordWrap(True)
        res.add(self.reasons)
        self.pk = make_table(["Slot", "Packet", "Expected", "Detected", "Status"], stretch_col=1)
        res.add(self.pk, 1)
        rl.addWidget(res, 1)

        self.modes = QTabWidget()
        # image mode
        im = QWidget()
        il = QVBoxLayout(im)
        r = QHBoxLayout()
        r.addWidget(button("Load image…", self.load_image))
        self.inspect_btn = button("INSPECT", self.inspect, "primary")
        r.addWidget(self.inspect_btn)
        r.addStretch(1)
        il.addLayout(r)
        self.img_msg = QLabel("Works with any approved model and any expected quantities.")
        self.img_msg.setObjectName("muted")
        self.img_msg.setWordWrap(True)
        il.addWidget(self.img_msg)
        self.modes.addTab(im, "Image")
        # live mode
        lv = QWidget()
        lvl = QVBoxLayout(lv)
        self.live_msg = Banner()
        lvl.addWidget(self.live_msg)
        r1 = QHBoxLayout()
        self.open_btn = button("Open live engine", self.open_live, "primary")
        self.close_btn = button("Close engine", self.close_live)
        r1.addWidget(self.open_btn)
        r1.addWidget(self.close_btn)
        r1.addStretch(1)
        lvl.addLayout(r1)
        r2 = QHBoxLayout()
        r2.addWidget(QLabel("Camera"))
        self.cam = QSpinBox()
        self.cam.setRange(0, 9)
        self.cam.setValue(int(ctx.p.cfg["camera"]["default_index"]))
        r2.addWidget(self.cam)
        self.cam_btn = button("Start camera", self.start_camera)
        self.vid_btn = button("Test video…", self.start_video)
        self.stop_btn = button("Stop source", self.stop_source)
        for b in (self.cam_btn, self.vid_btn, self.stop_btn):
            r2.addWidget(b)
        r2.addStretch(1)
        lvl.addLayout(r2)
        r3 = QHBoxLayout()
        self.start_btn = button("START INSPECTION", self.live_start, "primary")
        self.finish_btn = button("FINISH", self.live_finish)
        self.next_btn = button("NEXT CYCLE", self.live_next)
        for b in (self.start_btn, self.finish_btn, self.next_btn):
            r3.addWidget(b)
        r3.addStretch(1)
        lvl.addLayout(r3)
        self.live_stats = QLabel("")
        self.live_stats.setObjectName("muted")
        lvl.addWidget(self.live_stats)
        self.modes.addTab(lv, "Live camera / video")
        # records
        rec = QWidget()
        rcl = QVBoxLayout(rec)
        self.records = make_table(["Time", "Mode", "Product", "Variant", "Rev", "Model", "Result", "Reasons"], 7)
        rcl.addWidget(self.records)
        self.modes.addTab(rec, "Today's records")
        self.modes.currentChanged.connect(lambda i: self._fill_records() if i == 2 else None)
        rl.addWidget(self.modes)
        split.addWidget(right)
        split.setSizes([900, 460])
        self.root.addWidget(split, 1)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll_live)
        self.status = None

    # ================================================================ task
    def _args(self):
        pid, vid = self.selector.value()
        return {"product_id": pid, "variant_id": vid}

    def refresh(self):
        self.selector.reload()
        self._task_changed()

    def open_with(self, product_id=None, variant_id=None, **_):
        if product_id:
            self.selector.select(product_id, variant_id)

    def _task_changed(self):
        pid, vid = self.selector.value()
        live = self.ctx.p.inspection.live
        if live is not None and (live.st["product"]["id"], live.st["variant"]["id"]) != (pid, vid):
            self.close_live()
        if not pid or not vid:
            self.status = None
            self.task_lbl.setText("No product variant - add a product in Product Management.")
            self.banner.show_msg("", None)
            self._buttons()
            return
        try:
            self.status = st = self.ctx.p.inspection.task_status(pid, vid)
        except Exception as e:
            self.status = None
            self.banner.show_msg(str(e), "error")
            return
        rev, model = st["revision"], st["model"]
        self.task_lbl.setText(
            f"<b>{st['product']['name']} / {st['variant']['name']}</b><br>"
            f"Recipe: {'r' + str(rev['revision']) + ' ACTIVE · ' + str(sum(st['expected'].values())) + ' packets' if rev else '<i>no active revision</i>'}<br>"
            f"Model: {model['name'] + ' v' + str(model['version']) + ' (approved, deployed)' if model else '<i>none deployed</i>'}"
            + (f"<br>Rules: min. confidence {rev['rules']['min_confidence']}, unexpected packets "
               f"{'FAIL' if rev['rules']['fail_on_unexpected'] else 'reported'}" if rev else ""))
        if st["blockers"]:
            self.banner.show_msg("Inspection unavailable: " + "; ".join(st["blockers"]), "error")
        elif st["warnings"]:
            self.banner.show_msg("; ".join(st["warnings"]), "warning")
        else:
            self.banner.show_msg("Ready", "ok")
        self._show_expected()
        self._buttons()

    def _show_expected(self, detected=None, states=None):
        st = self.status
        if not st or not st["revision"]:
            fill_table(self.pk, [])
            return
        rows = []
        for x in st["revision"]["packets"]:
            d = None if detected is None else detected.get(x["class_name"], 0)
            if states is not None:                            # live: engine state, quantity-checked
                q, es = x["expected_qty"], states.get(x["class_name"], "WAITING")
                s = ("DUPLICATE" if d > q else es if d == q and es != "WAITING" else
                     "OK" if d == q else (f"{d}/{q} counted" if d else es))
            elif d is None:
                s = ""
            else:
                s = "OK" if d == x["expected_qty"] else ("MISSING" if d < x["expected_qty"] else "DUPLICATE")
            rows.append([x["slot"], x["class_name"], x["expected_qty"], "" if d is None else d, s])
        role = {"OK": "ok", "CONFIRMED": "ok", "CORRECTED": "ok", "PROVISIONAL": "info", "MISSING": "error",
                "DUPLICATE": "error", "WAITING": "neutral"}
        fill_table(self.pk, rows, roles={4: lambda v, i: role.get(v)})

    def _set_verdict(self, result, reasons):
        self.verdict.setText(result or "—")
        self.verdict.setStyleSheet(VERDICT_STYLE.get(result, VERDICT_STYLE[None]))
        self.reasons.setText(" | ".join(reasons) if reasons else ("All expected packets present" if result == "PASS"
                                                                   else ""))

    def _buttons(self):
        st = self.status
        self.inspect_btn.setEnabled(bool(st and st["image_ready"] and self.image is not None))
        if st and not st["image_ready"]:
            self.img_msg.setText("Unavailable: " + "; ".join(st["blockers"]))
        elif self.image is None:
            self.img_msg.setText("Load an image (or a captured frame) to inspect it.")
        else:
            self.img_msg.setText("Ready to inspect.")
        self._live_buttons()

    # ================================================================ image mode
    def load_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Inspection image", "", "Images (*.jpg *.jpeg *.png *.bmp)")
        if not path:
            return
        try:
            self.image = read_image(path)
        except Exception as e:
            return error(self, "Cannot open image", e)
        self.image_name = path.replace("\\", "/").split("/")[-1]
        self.view.set_bgr(self.image)
        self.view_info.setText(f"{self.image_name} · {self.image.shape[1]}×{self.image.shape[0]}")
        self._set_verdict(None, [])
        self._show_expected()
        self._buttons()

    def inspect(self):
        pid, vid = self.selector.value()
        self.inspect_btn.setEnabled(False)
        self.img_msg.setText("Inspecting … (the first run loads the model)")

        def done(res):
            self.view.set_bgr(res["annotated"])
            self._set_verdict(res["result"], res["reasons"])
            self._show_expected(res["detected"])
            if res.get("record_error"):
                self.banner.show_msg("RESULT NOT SAVED: " + res["record_error"], "error")
            self.view_info.setText(f"{self.image_name} · {len(res['detections'])} detections · "
                                   f"{res['inference_ms']} ms · model v{res['model_version']} · recipe r{res['revision']} · "
                                   "recorded in today's CSV")
            self._buttons()

        def fail(m):
            self._buttons()
            error(self, "Inspection failed", m)
        run_task(self.ctx.p.inspection.inspect_image, pid, vid, self.image, self.image_name, on_done=done, on_error=fail)

    # ================================================================ live mode
    def _live_buttons(self):
        st = self.status
        live = self.ctx.p.inspection.live
        ok = bool(st and st["live_ready"])
        if not ok and st:
            self.live_msg.show_msg("Live inspection unavailable: " + "; ".join(st["live_blockers"]), "warning")
        elif live is None and ok:
            self.live_msg.show_msg("The POC2 live engine (tracking, P2/P3 specialist, cycle engine) supports this "
                                   "recipe and model.", "info")
        self.open_btn.setEnabled(ok and live is None)
        self.close_btn.setEnabled(live is not None)
        running = bool(live and live.source_running)
        for b in (self.cam_btn, self.vid_btn):
            b.setEnabled(live is not None and not running)
        self.stop_btn.setEnabled(running)
        for b in (self.start_btn, self.finish_btn, self.next_btn):
            b.setEnabled(live is not None)

    def open_live(self):
        job = self.ctx.p.training.running_job()
        if job:
            self.live_msg.show_msg("A training job is running at low priority; live AI frame rate may be lower.",
                                   "warning")
        pid, vid = self.selector.value()
        self.open_btn.setEnabled(False)
        self.live_msg.show_msg("Loading the POC2 engine (detector + specialist + tracker) …", "info")

        def done(live):
            live.on_frame = self._on_live_frame
            live.on_source_end = lambda m: self.bridge.ended.emit(m)
            self.live_msg.show_msg("Engine ready. Start the camera or a test video, then START INSPECTION.", "ok")
            self.timer.start(300)
            self._live_buttons()

        def fail(m):
            self.live_msg.show_msg("Cannot open the live engine: " + m, "error")
            self._live_buttons()
        run_task(self.ctx.p.inspection.open_live, pid, vid, on_done=done, on_error=fail)

    def close_live(self):
        self.timer.stop()
        self.ctx.p.inspection.close_live()
        self._live_buttons()

    def start_camera(self):
        try:
            self.ctx.p.inspection.live.start_source(camera_index=self.cam.value())
        except Exception as e:
            self.live_msg.show_msg(f"Camera unavailable: {e}", "error")
        self._live_buttons()

    def start_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "Test video", "", "Video (*.mp4 *.avi *.mov *.mkv *.m4v *.webm)")
        if not path:
            return
        try:
            self.ctx.p.inspection.live.start_source(video_path=path)
        except Exception as e:
            self.live_msg.show_msg(f"Cannot play video: {e}", "error")
        self._live_buttons()

    def stop_source(self):
        if self.ctx.p.inspection.live:
            self.ctx.p.inspection.live.stop_source()
        self._live_buttons()

    def _on_live_frame(self, f):
        """Source thread: keep only the newest frame; at most one repaint is queued at a time."""
        self._latest = f
        if not self._frame_pending:
            self._frame_pending = True
            self.bridge.frame.emit(None)

    def _show_frame(self, _):
        f, self._frame_pending = self._latest, False
        if f is not None:
            self.view.set_bgr(f)

    def live_start(self):
        self.ctx.p.inspection.live.start_inspection()
        self._poll_live()

    def live_finish(self):
        self.ctx.p.inspection.live.finish()
        self._poll_live()

    def live_next(self):
        self.ctx.p.inspection.live.next_cycle()
        self._set_verdict(None, [])
        self._poll_live()

    def _poll_live(self):
        live = self.ctx.p.inspection.live
        if live is None:
            self.timer.stop()
            return
        s = live.snapshot()
        states = {x["class_name"]: x["state"] for x in s["packets"]}
        pv = s["platform"]                                   # recipe verdict: quantities, UNCERTAIN, blockers
        self._show_expected(pv["detected"], states)
        if s["state"] in ("PASS", "FAIL"):
            self._set_verdict(pv["result"], pv["reasons"])
        else:
            self.verdict.setText(s["display_state"])
            self.verdict.setStyleSheet(VERDICT_STYLE[None])
            self.reasons.setText(f"cycle {s['cycle_id']} · {s['elapsed_s']} s")
        if s.get("last_error"):
            self.live_msg.show_msg(s["last_error"], "error")
        elif s.get("blockers"):
            self.live_msg.show_msg("No PASS possible: " + "; ".join(s["blockers"]), "warning")
        k = s["stats"]
        self.live_stats.setText(f"{live.source_name or 'no source'} · camera {k['camera_fps']} fps · AI {k['ai_fps']} fps · "
                                f"inference {k['inference_ms']} ms · tracking {s['tracking']['backend']} · "
                                f"{s.get('detector_mode', '')}"
                                + (f" · ERROR {s['tracking']['error']}" if s["tracking"]["error"] else ""))
        self._live_buttons()

    def _fill_records(self):
        rows = [[r["Timestamp"], r["Mode"], r["Product"], r["Variant"], r["Recipe Revision"], r["Model Version"],
                 r["Result"], r["Reasons"]] for r in self.ctx.p.inspection.read_records()]
        fill_table(self.records, rows, roles={6: lambda v, i: {"PASS": "pass", "FAIL": "fail"}.get(v, "warning")})
