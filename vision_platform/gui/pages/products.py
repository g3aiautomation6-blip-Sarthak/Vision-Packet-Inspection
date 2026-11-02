"""Product management: products, variants, recipe revisions (packets, quantities, rules) and packet types with their
appearance revisions. Every change goes through CatalogService; a submitted recipe is never edited in place."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QInputDialog, QLabel, QListWidget, QSplitter, QTabWidget,
                               QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from ...services.catalog import ACTIVE, APP_PENDING, APP_RETRAIN, APP_VERIFIED, CHANGE_TYPES, DRAFT, PENDING, VERIFIED
from ..dialogs import AppearanceDialog, PacketTypeDialog, ProductDialog, RecipeEditorDialog, VariantDialog
from ..theme import STATUS_ROLE
from ..widgets import (Badge, BasePage, Card, ReasonDialog, button, confirm, error, fill_checks, fill_table, info,
                       make_table, selected_data)


class ProductsPage(BasePage):
    def __init__(self, ctx):
        super().__init__(ctx, "Product Management",
                         "Products, variants and versioned recipes. Changes create new revisions; the ACTIVE revision "
                         "keeps running until its replacement is verified and released.")
        self.tabs = QTabWidget()
        self.root.addWidget(self.tabs, 1)
        self._build_products_tab()
        self._build_packets_tab()
        self.sel = (None, None)

    # ================================================================ products tab
    def _build_products_tab(self):
        w = QWidget()
        lay = QHBoxLayout(w)
        split = QSplitter()
        left = Card("Products")
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.currentItemChanged.connect(self._tree_changed)
        left.add(self.tree, 1)
        r1 = QHBoxLayout()
        r1.addWidget(button("+ Product", self.add_product, "primary"))
        r1.addWidget(button("Edit", self.edit_product))
        left.lay.addLayout(r1)
        r2 = QHBoxLayout()
        r2.addWidget(button("+ Variant", self.add_variant))
        r2.addWidget(button("Edit variant", self.edit_variant))
        left.lay.addLayout(r2)
        split.addWidget(left)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        head = Card()
        hrow = QHBoxLayout()
        self.v_title = QLabel("Select a product variant")
        self.v_title.setObjectName("cardTitle")
        self.v_badge = Badge()
        hrow.addWidget(self.v_title)
        hrow.addWidget(self.v_badge)
        hrow.addStretch(1)
        head.lay.addLayout(hrow)
        self.v_info = QLabel("")
        self.v_info.setObjectName("muted")
        self.v_info.setWordWrap(True)
        head.add(self.v_info)
        rl.addWidget(head)

        revs = Card("Recipe revisions")
        self.rev_table = make_table(["Rev", "Status", "Change", "Note", "Created", "Verified with"], stretch_col=3)
        self.rev_table.itemSelectionChanged.connect(self._show_revision)
        self.rev_table.setMaximumHeight(170)
        revs.add(self.rev_table)
        b = QHBoxLayout()
        self.b_new = b.addWidget(button("New revision…", self.new_revision, "primary",
                                        "Add a packet, change quantities/rules or the packet list"))
        b.addWidget(button("Edit draft…", self.edit_draft))
        b.addWidget(button("Delete draft", self.delete_draft, "danger"))
        b.addWidget(button("Submit for verification", self.submit))
        b.addWidget(button("Evaluate recipe", self.evaluate))
        b.addWidget(button("Verify…", self.verify))
        b.addWidget(button("Release to production", self.release))
        b.addStretch(1)
        revs.lay.addLayout(b)
        rl.addWidget(revs)

        det = Card("Selected revision")
        self.pk_table = make_table(["Slot", "Packet type", "Model class", "Expected qty", "Appearance",
                                    "Deployed model"], stretch_col=1)
        det.add(self.pk_table, 1)
        self.rules = QLabel("")
        self.rules.setObjectName("muted")
        det.add(self.rules)
        det.add(QLabel("What this revision still needs"))
        self.needs = QListWidget()
        self.needs.setMaximumHeight(110)
        det.add(self.needs)
        rl.addWidget(det, 1)
        split.addWidget(right)
        split.setSizes([280, 900])
        lay.addWidget(split)
        self.tabs.addTab(w, "Products && recipes")

    def refresh(self):
        cur = self.sel
        self.tree.blockSignals(True)
        self.tree.clear()
        select = None
        for p in self.ctx.p.catalog.list_products():
            pi = QTreeWidgetItem([p["name"]])
            pi.setData(0, Qt.UserRole, (p["id"], None))
            f = pi.font(0)
            f.setBold(True)
            pi.setFont(0, f)
            self.tree.addTopLevelItem(pi)
            for v in p["variants"]:
                act = self.ctx.p.catalog.active_revision(p["id"], v["id"])
                vi = QTreeWidgetItem([f"{v['name']}   {'· r' + str(act['revision']) + ' active' if act else '· not in production'}"])
                vi.setData(0, Qt.UserRole, (p["id"], v["id"]))
                pi.addChild(vi)
                if cur == (p["id"], v["id"]) or (select is None and cur[1] is None and cur[0] == p["id"]):
                    select = vi
            pi.setExpanded(True)
        self.tree.blockSignals(False)
        if select is None and self.tree.topLevelItemCount():
            top = self.tree.topLevelItem(0)
            select = top.child(0) if top.childCount() else top
        if select is not None:
            self.tree.setCurrentItem(select)
        self._show_variant()
        self._refresh_packets()

    def _tree_changed(self, cur, _prev):
        if cur is not None:
            self.sel = cur.data(0, Qt.UserRole)
            if self.sel[1] is None and cur.childCount():
                self.sel = cur.child(0).data(0, Qt.UserRole)
        self._show_variant()

    def _show_variant(self):
        pid, vid = self.sel
        if not pid or not vid:
            self.v_title.setText("Select a product variant")
            self.v_badge.set("")
            self.v_info.setText("")
            fill_table(self.rev_table, [])
            fill_table(self.pk_table, [])
            return
        cat = self.ctx.p.catalog
        p, v = cat.get_variant(pid, vid)
        st = self.ctx.p.workflow.variant_status(p, v)
        self.v_title.setText(f"{p['name']}  /  {v['name']}")
        self.v_badge.set({"ok": "in production", "info": "ready to release", "warning": "action needed",
                          "error": "blocked"}[st["level"]], st["level"])
        self.v_info.setText(f"Product code {p['code']} · variant code {v['code']} · {st['images']} dataset image(s)"
                            f"\nNext step: {st['next_step']}")
        revs = cat.list_revisions(pid, vid)
        rows = [[f"r{r['revision']}", r["status"].replace("_", " "), CHANGE_TYPES.get(r["change_type"], r["change_type"]), r["note"],
                 r["created_at"].replace("T", " "),
                 (r.get("verification") or {}).get("model_id", "")] for r in reversed(revs)]
        fill_table(self.rev_table, rows, [r["revision"] for r in reversed(revs)],
                   roles={1: lambda s, i: STATUS_ROLE.get(s.replace(" ", "_"))})
        if revs:
            self.rev_table.selectRow(0)
        else:
            fill_table(self.pk_table, [])
            self.rules.setText("No recipe yet - use 'New revision…' to define the expected packets.")
            fill_checks(self.needs, [])

    def _revision(self):
        pid, vid = self.sel
        rev = selected_data(self.rev_table)
        if not (pid and vid and rev):
            return None
        return self.ctx.p.catalog.get_revision(pid, vid, rev)

    def _show_revision(self):
        r = self._revision()
        if r is None:
            return
        cat = self.ctx.p.catalog
        model = self.ctx.p.models.deployed_model()
        pts = {p["id"]: p for p in cat.list_packet_types()}
        rows = []
        for x in r["packets"]:
            pt = pts.get(x["packet_type_id"], {})
            app = next((a for a in pt.get("appearance_revisions", []) if a["rev"] == pt.get("current_appearance")), {})
            sup = "-" if model is None else ("detects" if x["class_name"] in model["classes"] else "CANNOT DETECT")
            rows.append([x["slot"], f"{pt.get('code', '?')} {pt.get('name', '?')}", x["class_name"], x["expected_qty"],
                         f"r{app.get('rev', '?')} {app.get('status', '')}", sup])
        fill_table(self.pk_table, rows, roles={4: lambda v, i: "warning" if "pending" in v else "error" if "retrain" in v
                                               else None, 5: lambda v, i: "error" if v == "CANNOT DETECT" else None})
        ru = r["rules"]
        self.rules.setText(f"Rules: min. confidence {ru['min_confidence']} · unexpected packets "
                           f"{'FAIL' if ru['fail_on_unexpected'] else 'reported only'} · live auto-finish "
                           f"{ru['auto_finish_s'] or 'off'} · {sum(x['expected_qty'] for x in r['packets'])} packets "
                           f"expected · created by {r.get('created_by', '?')}")
        needs = self.ctx.p.workflow.revision_needs(r)
        fill_checks(self.needs, [{"level": "blocker" if n["kind"] in ("retrain", "model") else "warning",
                                  "message": n["message"]} for n in needs]
                    or [{"level": "ok", "message": "model support and packet appearances OK for the deployed model"}])

    # ---------------------------------------------------------------- product / variant actions
    def add_product(self):
        d = ProductDialog(self)
        if d.exec() != QDialog.Accepted:
            return
        try:
            p = self.ctx.p.catalog.add_product(**d.values())
        except Exception as e:
            return error(self, "Cannot add product", e)
        self.sel = (p["id"], p["variants"][0]["id"])
        self.ctx.changed.emit("catalog")
        if confirm(self, "Define recipe", f"Product '{p['name']}' created. Define its expected packets now?"):
            self.new_revision(change_type="new_product")

    def edit_product(self):
        pid = self.sel[0]
        if not pid:
            return
        d = ProductDialog(self, self.ctx.p.catalog.get_product(pid))
        if d.exec() == QDialog.Accepted:
            try:
                v = d.values()
                self.ctx.p.catalog.update_product(pid, v["name"], None, v["description"])
            except Exception as e:
                return error(self, "Cannot update product", e)
            self.ctx.changed.emit("catalog")

    def add_variant(self):
        pid = self.sel[0]
        if not pid:
            return info(self, "Select a product", "Select the product the variant belongs to.")
        d = VariantDialog(self)
        if d.exec() != QDialog.Accepted:
            return
        try:
            p = self.ctx.p.catalog.add_variant(pid, **d.values())
        except Exception as e:
            return error(self, "Cannot add variant", e)
        self.sel = (pid, p["variants"][-1]["id"])
        self.ctx.changed.emit("catalog")

    def edit_variant(self):
        pid, vid = self.sel
        if not vid:
            return
        _, v = self.ctx.p.catalog.get_variant(pid, vid)
        d = VariantDialog(self, v)
        if d.exec() == QDialog.Accepted:
            try:
                val = d.values()
                self.ctx.p.catalog.update_variant(pid, vid, val["name"], None, val["description"])
            except Exception as e:
                return error(self, "Cannot update variant", e)
            self.ctx.changed.emit("catalog")

    # ---------------------------------------------------------------- recipe actions
    def new_revision(self, change_type=None):
        pid, vid = self.sel
        if not vid:
            return info(self, "Select a variant", "Select a product variant first.")
        cat = self.ctx.p.catalog
        pts = cat.list_packet_types()
        if not pts:
            return info(self, "No packet types", "Create packet types first (tab 'Packet types').")
        latest = cat.latest_revision(pid, vid)
        ct = change_type if isinstance(change_type, str) else (None if latest else "new_product")
        d = RecipeEditorDialog(self, pts, latest, f"New recipe revision" + (f" (based on r{latest['revision']})"
                                                                             if latest else ""), ct)
        if latest:
            d.note.clear()
        if d.exec() != QDialog.Accepted:
            return
        try:
            v = d.values()
            cat.create_revision(pid, vid, v["packets"], v["rules"], v["change_type"], v["note"])
        except Exception as e:
            return error(self, "Cannot create revision", e)
        self.ctx.changed.emit("catalog")

    def edit_draft(self):
        r = self._revision()
        if r is None or r["status"] != DRAFT:
            return info(self, "Not a draft", "Only DRAFT revisions can be edited. Create a new revision instead.")
        d = RecipeEditorDialog(self, self.ctx.p.catalog.list_packet_types(), r, f"Edit draft r{r['revision']}")
        if d.exec() != QDialog.Accepted:
            return
        try:
            v = d.values()
            self.ctx.p.catalog.update_draft(r["product_id"], r["variant_id"], r["revision"], v["packets"], v["rules"],
                                            v["note"], v["change_type"])
        except Exception as e:
            return error(self, "Cannot save draft", e)
        self.ctx.changed.emit("catalog")

    def delete_draft(self):
        r = self._revision()
        if r is None or r["status"] != DRAFT:
            return info(self, "Not a draft", "Only DRAFT revisions can be deleted.")
        if confirm(self, "Delete draft", f"Delete draft revision r{r['revision']}? This cannot be undone.", True):
            try:
                self.ctx.p.catalog.delete_draft(r["product_id"], r["variant_id"], r["revision"])
            except Exception as e:
                return error(self, "Cannot delete", e)
            self.ctx.changed.emit("catalog")

    def submit(self):
        r = self._revision()
        if r is None:
            return
        if r["status"] != DRAFT:
            return info(self, "Not a draft", f"r{r['revision']} is already {r['status']}.")
        if confirm(self, "Submit for verification", f"Submit r{r['revision']}? It can no longer be edited; it becomes "
                   "ACTIVE only after a passing recipe evaluation and release."):
            try:
                self.ctx.p.catalog.submit(r["product_id"], r["variant_id"], r["revision"])
            except Exception as e:
                return error(self, "Cannot submit", e)
            self.ctx.changed.emit("catalog")

    def evaluate(self):
        r = self._revision()
        if r is None:
            return
        self.ctx.navigate.emit("evaluation", {"scope": "recipe", "product_id": r["product_id"],
                                              "variant_id": r["variant_id"], "revision": r["revision"]})

    def verify(self):
        r = self._revision()
        if r is None:
            return
        if r["status"] not in (PENDING, VERIFIED):
            return info(self, "Cannot verify", f"r{r['revision']} is {r['status']}; submit it first.")
        evs = [e for e in self.ctx.p.evaluation.list_evaluations(scope_type="recipe")
               if (e["scope"]["product_id"], e["scope"]["variant_id"], e["scope"]["revision"])
               == (r["product_id"], r["variant_id"], r["revision"]) and e["acceptance"]["passed"]]
        if not evs:
            return info(self, "No passing evaluation", "Run a recipe evaluation of this revision first (button "
                        "'Evaluate recipe'). Only a passing evaluation can verify a revision.")
        labels = [f"{e['finished_at'].replace('T', ' ')} · model v{e['model_version']} · {e['acceptance']['summary']}"
                  for e in evs]
        item, ok = QInputDialog.getItem(self, "Verify revision", "Passing evaluation:", labels, 0, False)
        if not ok:
            return
        try:
            self.ctx.p.catalog.verify(r["product_id"], r["variant_id"], r["revision"], evs[labels.index(item)])
        except Exception as e:
            return error(self, "Cannot verify", e)
        self.ctx.changed.emit("catalog")

    def release(self):
        r = self._revision()
        if r is None:
            return
        if r["status"] != VERIFIED:
            return info(self, "Cannot release", f"r{r['revision']} is {r['status']}; only VERIFIED revisions can be "
                        "released.")
        dep = self.ctx.p.models.deployed_model()
        act = self.ctx.p.catalog.active_revision(r["product_id"], r["variant_id"])
        msg = (f"Release r{r['revision']} to production?" + (f"\nr{act['revision']} (ACTIVE) will be SUPERSEDED."
                                                              if act else ""))
        if confirm(self, "Release to production", msg):
            try:
                self.ctx.p.catalog.release(r["product_id"], r["variant_id"], r["revision"], dep["id"] if dep else None)
            except Exception as e:
                return error(self, "Cannot release", e)
            self.ctx.changed.emit("catalog")

    # ================================================================ packet types tab
    def _build_packets_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        top = Card("Packet types")
        self.pt_table = make_table(["Code", "Name", "Model class", "Current appearance", "Status", "Used in recipes",
                                    "Deployed model"], stretch_col=1)
        self.pt_table.itemSelectionChanged.connect(self._show_appearance)
        top.add(self.pt_table, 1)
        row = QHBoxLayout()
        row.addWidget(button("+ Packet type", self.add_packet_type, "primary"))
        row.addWidget(button("Edit", self.edit_packet_type))
        row.addWidget(button("Record appearance change…", self.add_appearance))
        row.addStretch(1)
        top.lay.addLayout(row)
        lay.addWidget(top, 3)
        bot = Card("Appearance revisions")
        self.app_table = make_table(["Rev", "Status", "Change", "Colour", "Shape", "Packaging", "Created",
                                     "Last decision"], stretch_col=2)
        bot.add(self.app_table, 1)
        r2 = QHBoxLayout()
        r2.addWidget(button("Collect images…", self.collect_appearance_images))
        r2.addWidget(button("Test deployed model on it", self.test_appearance))
        r2.addWidget(button("Accept with deployed model…", self.accept_appearance))
        r2.addWidget(button("Mark: needs retraining…", self.retrain_appearance, "danger"))
        r2.addStretch(1)
        bot.lay.addLayout(r2)
        lay.addWidget(bot, 2)
        self.tabs.addTab(w, "Packet types && appearance")

    def _refresh_packets(self):
        cat = self.ctx.p.catalog
        model = self.ctx.p.models.deployed_model()
        cur = selected_data(self.pt_table)
        used = {}
        for p, v in cat.variants():
            for r in cat.list_revisions(p["id"], v["id"]):
                if r["status"] in (ACTIVE, PENDING, VERIFIED, DRAFT):
                    for x in r["packets"]:
                        used.setdefault(x["packet_type_id"], set()).add(f"{p['name']}/{v['name']}")
        pts = cat.list_packet_types()
        rows = []
        for pt in pts:
            a = next(a for a in pt["appearance_revisions"] if a["rev"] == pt["current_appearance"])
            rows.append([pt["code"], pt["name"], pt["class_name"], f"r{a['rev']}: {a['description']}", a["status"],
                         len(used.get(pt["id"], ())), "-" if model is None else
                         ("detects" if pt["class_name"] in model["classes"] else "CANNOT DETECT")])
        fill_table(self.pt_table, rows, [pt["id"] for pt in pts],
                   roles={4: lambda s, i: STATUS_ROLE.get(s), 6: lambda v, i: "error" if v == "CANNOT DETECT" else None})
        if cur:
            for i, pt in enumerate(pts):
                if pt["id"] == cur:
                    self.pt_table.selectRow(i)
        self._show_appearance()

    def _pt(self):
        ptid = selected_data(self.pt_table)
        return self.ctx.p.catalog.get_packet_type(ptid) if ptid else None

    def _show_appearance(self):
        pt = self._pt()
        if pt is None:
            fill_table(self.app_table, [])
            return
        rows = []
        for a in reversed(pt["appearance_revisions"]):
            last = a["history"][-1] if a["history"] else None
            rows.append([f"r{a['rev']}", a["status"], a["description"], a["colour"], a["shape"], a["packaging"],
                         a["created_at"].replace("T", " "),
                         f"{last['to']}: {last['reason']}" if last else ""])
        fill_table(self.app_table, rows, [a["rev"] for a in reversed(pt["appearance_revisions"])],
                   roles={1: lambda s, i: STATUS_ROLE.get(s)})
        self.app_table.selectRow(0)

    def _app(self):
        pt = self._pt()
        rev = selected_data(self.app_table)
        if pt is None or rev is None:
            info(self, "Select an appearance", "Select a packet type and one of its appearance revisions.")
            return None, None
        return pt, next(a for a in pt["appearance_revisions"] if a["rev"] == rev)

    def add_packet_type(self):
        d = PacketTypeDialog(self)
        if d.exec() != QDialog.Accepted:
            return
        try:
            self.ctx.p.catalog.add_packet_type(**d.values())
        except Exception as e:
            return error(self, "Cannot add packet type", e)
        self.ctx.changed.emit("catalog")

    def edit_packet_type(self):
        pt = self._pt()
        if pt is None:
            return
        d = PacketTypeDialog(self, pt)
        if d.exec() == QDialog.Accepted:
            v = d.values()
            try:
                self.ctx.p.catalog.update_packet_type(pt["id"], v["code"], v["name"], v["description"])
            except Exception as e:
                return error(self, "Cannot update", e)
            self.ctx.changed.emit("catalog")

    def add_appearance(self):
        pt = self._pt()
        if pt is None:
            return info(self, "Select a packet type", "Select the packet whose appearance changed.")
        d = AppearanceDialog(self, pt)
        if d.exec() != QDialog.Accepted:
            return
        try:
            self.ctx.p.catalog.add_appearance_revision(pt["id"], **d.values())
        except Exception as e:
            return error(self, "Cannot record change", e)
        self.ctx.changed.emit("catalog")
        if confirm(self, "Collect images", "Appearance revision recorded (PENDING VERIFICATION). Import images of the "
                   "new appearance now?"):
            self.collect_appearance_images()

    def collect_appearance_images(self):
        pt = self._pt()
        if pt is None:
            return
        self.ctx.navigate.emit("datasets", {"import_preset": {"packet_type_ids": [pt["id"]], "current_appearance": True}})

    def test_appearance(self):
        pt, a = self._app()
        if pt is None:
            return
        self.ctx.navigate.emit("evaluation", {"scope": "appearance", "packet_type_id": pt["id"], "rev": a["rev"]})

    def accept_appearance(self):
        pt, a = self._app()
        if pt is None:
            return
        if a["status"] not in (APP_PENDING, APP_RETRAIN):
            return info(self, "Nothing to accept", f"Appearance r{a['rev']} is {a['status']}.")
        dep = self.ctx.p.models.deployed_model()
        if dep is None:
            return info(self, "No deployed model", "Deploy an approved model first.")
        evs = [e for e in self.ctx.p.evaluation.list_evaluations(model_id=dep["id"], scope_type="appearance")
               if e["scope"]["packet_type_id"] == pt["id"] and int(e["scope"]["rev"]) == a["rev"]
               and e["acceptance"]["passed"]]
        if not evs:
            return info(self, "No passing evaluation", "Evaluate the deployed model on images of this appearance first "
                        "('Test deployed model on it'). It can only be accepted when that evaluation passes; "
                        "otherwise mark it as needing retraining.")
        reason = ReasonDialog.ask(self, "Accept appearance", f"Accept appearance r{a['rev']} of {pt['code']} with the "
                                  f"deployed model v{dep['version']} (evaluation {evs[0]['id']} passed)?", "Accept")
        if reason:
            try:
                self.ctx.p.catalog.set_appearance_status(pt["id"], a["rev"], APP_VERIFIED, reason, evs[0]["id"], dep["id"])
            except Exception as e:
                return error(self, "Cannot accept", e)
            self.ctx.changed.emit("catalog")

    def retrain_appearance(self):
        pt, a = self._app()
        if pt is None:
            return
        reason = ReasonDialog.ask(self, "Needs retraining", f"Mark appearance r{a['rev']} of {pt['code']} as needing "
                                  "retraining? Dataset readiness will then require train images of it.",
                                  "Mark needs retraining", True)
        if reason:
            try:
                self.ctx.p.catalog.set_appearance_status(pt["id"], a["rev"], APP_RETRAIN, reason)
            except Exception as e:
                return error(self, "Cannot update", e)
            self.ctx.changed.emit("catalog")

    # ================================================================ navigation
    def open_with(self, product_id=None, variant_id=None, packet_type_id=None, action=None, **_):
        if product_id:
            self.sel = (product_id, variant_id)
            self.tabs.setCurrentIndex(0)
            self.refresh()
        if packet_type_id:
            self.tabs.setCurrentIndex(1)
            self._refresh_packets()
            for i in range(self.pt_table.rowCount()):
                if self.pt_table.item(i, 0).data(Qt.UserRole) == packet_type_id:
                    self.pt_table.selectRow(i)
        if action == "add_product":
            self.tabs.setCurrentIndex(0)
            self.add_product()
