"""dataset_page.py — DFT dataset → database + MLFF-versus-DFT benchmark.

Parse a folder of DFT calculations into an ASE .db (+ optional LMDB), then pick
ONE or SEVERAL MLIP models and benchmark their energy & force accuracy —
including force magnitude AND direction — directly against the DFT reference.
A parity-plot dialog overlays every selected model and can plot energy-per-atom
OR force components.
"""
from __future__ import annotations

import os

from PySide6 import QtWidgets, QtCore

from .base_page import FeaturePage
from ..viz import StructureView, MplCanvas
from ..workers import DatasetParseWorker, MultiBenchmarkWorker, short_error

#: (code, combo text, tooltip)
PARSE_MODES = [
    ("all", "all frames", "every ionic step of every calculation"),
    ("geom_converged", "geometry-converged only",
     "only the final, geometry-converged frames (minima)"),
    ("scf_not_geom", "off-minimum frames only",
     "SCF-converged frames that are NOT geometry-converged (off-minimum structures)"),
]

#: distinct colors used for each model series in the parity plot / comparison
_MODEL_COLORS = ["#2f6fed", "#16a36a", "#e8833a", "#8b5cf6",
                 "#e5484d", "#0ea5e9", "#d9930a", "#db2777"]


class _HtmlPanel(QtWidgets.QTextBrowser):
    """Read-only rich-text panel with its own scroll bars, so a long benchmark
    comparison (+ literature table) can never squeeze the structure viewer.
    Keeps QLabel's ``setText`` / ``text`` API."""

    def __init__(self, text="", parent=None):
        super().__init__(parent)
        self.setOpenExternalLinks(True)
        self._html = ""
        self.setText(text)

    def setText(self, html):          # noqa: N802 (Qt-style name)
        self._html = str(html)
        self.setHtml(self._html)

    def text(self):
        return self._html


class _FitHtmlPanel(_HtmlPanel):
    """An ``_HtmlPanel`` as tall as its text up to ``max_h`` pixels; it scrolls
    beyond that (e.g. the parity statistics: long failure reasons must not
    squeeze the plot)."""

    def __init__(self, max_h=120, parent=None):
        self._max_h = int(max_h)
        super().__init__("", parent)
        self.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
        self.document().documentLayout().documentSizeChanged.connect(self._fit)
        self._fit()

    def _fit(self, *_):
        chrome = max(self.height() - self.viewport().height(), 0)
        h = int(self.document().size().height()) + chrome + 2
        self.setFixedHeight(max(30, min(h, self._max_h)))


class DatasetPage(FeaturePage):
    NAV_TITLE = "DFT Dataset"
    NAV_GLYPH = "≣"
    NAV_ICON = "dataset"
    NAV_DESC = "Build a database from DFT calcs and benchmark one or more models' energy & force accuracy."
    NAV_COLOR = "#8b5cf6"

    def __init__(self, settings, parent=None):
        super().__init__(settings, parent)
        self._records = []
        self._all_records = []        # unfiltered (before functional filter)
        self._bench = None            # {"models":[...], "results":{label: bench}}
        self._paths = {}
        self._models_initialized = False

        root = QtWidgets.QHBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12); root.setSpacing(0)
        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        left = self._build_params()
        splitter.addWidget(left)

        right = QtWidgets.QWidget(); rl = QtWidgets.QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0); rl.setSpacing(8)
        # results summary | 3-D viewer | per-structure table, each its own pane
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        split.setChildrenCollapsible(False)
        self.metrics = _HtmlPanel("Parse a DFT folder, then run a benchmark.")
        self.metrics.setMinimumHeight(60)
        split.addWidget(self.metrics)
        self.view = StructureView(self); split.addWidget(self.view)

        tbl_box = QtWidgets.QWidget(); tv = QtWidgets.QVBoxLayout(tbl_box)
        tv.setContentsMargins(0, 0, 0, 0); tv.setSpacing(6)
        msr = QtWidgets.QHBoxLayout()
        msr.addWidget(QtWidgets.QLabel("Show predictions for:"))
        self.model_sel = QtWidgets.QComboBox(); self.model_sel.setEnabled(False)
        self.model_sel.setMinimumWidth(180)
        self.model_sel.currentIndexChanged.connect(self._fill_table)
        msr.addWidget(self.model_sel); msr.addStretch(1)
        tv.addLayout(msr)
        self.table = QtWidgets.QTableWidget(0, 10)
        self.table.setHorizontalHeaderLabels(
            ["source", "frame", "#atoms", "fmax", "conv", "func",
             "E_ref/at", "E_pred/at", "ΔE/atom", "F·cos"])
        self.table.setToolTip("Energies shown as TOTAL energy per atom (eV/atom).")
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self._preview_sel)
        tv.addWidget(self.table, 1)
        split.addWidget(tbl_box); split.setSizes([230, 250, 330])
        rl.addWidget(split, 1)

        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0); splitter.setStretchFactor(1, 1)
        splitter.setSizes([self._params_need, 1000])
        self._splitter = splitter
        self._sized = False           # left pane given its full width once shown
        root.addWidget(splitter)

    def _build_params(self):
        panel = QtWidgets.QWidget()
        scroll = QtWidgets.QScrollArea(); scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        inner = QtWidgets.QWidget(); v = QtWidgets.QVBoxLayout(inner)
        v.setContentsMargins(0, 0, 6, 0); v.setSpacing(10)

        gb = QtWidgets.QGroupBox("1 · DFT folder → database")
        fl = QtWidgets.QFormLayout(gb)
        frow = QtWidgets.QHBoxLayout()
        self.folder = QtWidgets.QLineEdit(); self.folder.setPlaceholderText("folder of VASP calcs (OUTCAR/vasprun.xml)…")
        b_f = QtWidgets.QPushButton("Browse…"); b_f.clicked.connect(self._browse_folder)
        frow.addWidget(self.folder); frow.addWidget(b_f)
        fl.addRow("DFT folder:", frow)
        self.mode = QtWidgets.QComboBox()
        for i, (code, lab, tip) in enumerate(PARSE_MODES):
            self.mode.addItem(lab, code)
            self.mode.setItemData(i, tip, QtCore.Qt.ToolTipRole)
        self.mode.setToolTip("\n".join(f"{lab}: {tip}" for _c, lab, tip in PARSE_MODES))
        fl.addRow("keep:", self.mode)
        self.fmax = QtWidgets.QDoubleSpinBox(); self.fmax.setRange(0.001, 5.0); self.fmax.setDecimals(3)
        self.fmax.setValue(0.05); self.fmax.setSingleStep(0.01)
        fl.addRow("converged fmax (eV/Å):", self.fmax)
        self.maxper = QtWidgets.QSpinBox(); self.maxper.setRange(0, 100000); self.maxper.setValue(0)
        self.maxper.setSpecialValueText("all")
        fl.addRow("max frames/calc:", self.maxper)
        self.name = QtWidgets.QLineEdit("dataset")
        fl.addRow("DB name:", self.name)
        orow = QtWidgets.QHBoxLayout()
        self.outdir = QtWidgets.QLineEdit(); self.outdir.setPlaceholderText("output folder…")
        b_o = QtWidgets.QPushButton("Browse…"); b_o.clicked.connect(self._browse_out)
        orow.addWidget(self.outdir); orow.addWidget(b_o)
        fl.addRow("output:", orow)
        self.lmdb = QtWidgets.QCheckBox("also write LMDB (.aselmdb)")
        fl.addRow(self.lmdb)
        self.lmdb_gb = QtWidgets.QSpinBox(); self.lmdb_gb.setRange(1, 64); self.lmdb_gb.setValue(2)
        fl.addRow("LMDB size (GB, pre-alloc):", self.lmdb_gb)
        self.btn_parse = QtWidgets.QPushButton("Parse and build database")
        self.btn_parse.setObjectName("Primary"); self.btn_parse.clicked.connect(self._parse)
        fl.addRow(self.btn_parse)
        ffrow = QtWidgets.QHBoxLayout()
        self.func_filter = QtWidgets.QComboBox(); self.func_filter.addItem("(all)")
        self.func_filter.setEnabled(False)
        self.func_filter.setToolTip("Keep only structures with this XC functional "
                                    "(e.g. confirm everything is RPBE).")
        self.func_filter.currentIndexChanged.connect(self._apply_func_filter)
        self.btn_rewrite = QtWidgets.QPushButton("Rewrite DB"); self.btn_rewrite.setEnabled(False)
        self.btn_rewrite.setToolTip("Re-write the .db using only the filtered structures.")
        self.btn_rewrite.clicked.connect(self._rewrite_db)
        ffrow.addWidget(QtWidgets.QLabel("functional:")); ffrow.addWidget(self.func_filter, 1)
        ffrow.addWidget(self.btn_rewrite)
        fl.addRow(ffrow)
        v.addWidget(gb)

        gb2 = QtWidgets.QGroupBox("2 · Benchmark model(s)")
        bl = QtWidgets.QVBoxLayout(gb2)
        hint = QtWidgets.QLabel("Tick one or more models — each is benchmarked in turn "
                                "(models run sequentially, so VRAM is never shared).")
        hint.setObjectName("Hint"); hint.setWordWrap(True)
        bl.addWidget(hint)
        self.model_list = QtWidgets.QListWidget()
        self.model_list.setObjectName("ModelList")
        self.model_list.setMaximumHeight(160)
        self.model_list.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.model_list.setToolTip("Available backends/models. The Backend in Settings ⚙ is "
                                   "ticked by default; tick more to compare them.\n"
                                   "UMA models use the task set in Settings / on the "
                                   "Optimize tab (shown in their name).")
        bl.addWidget(self.model_list)
        selrow = QtWidgets.QHBoxLayout()
        b_all = QtWidgets.QPushButton("All")
        b_none = QtWidgets.QPushButton("None")
        b_all.clicked.connect(lambda: self._check_all(True))
        b_none.clicked.connect(lambda: self._check_all(False))
        selrow.addWidget(b_all); selrow.addWidget(b_none); selrow.addStretch(1)
        bl.addLayout(selrow)
        self._refresh_model_list()

        self.btn_bench = QtWidgets.QPushButton("Run benchmark")
        self.btn_bench.setObjectName("Primary"); self.btn_bench.clicked.connect(self._benchmark)
        self.btn_bench.setEnabled(False)
        self.btn_stop = QtWidgets.QPushButton("Stop"); self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop)
        bl.addWidget(self.btn_bench); bl.addWidget(self.btn_stop)
        self.btn_parity = QtWidgets.QPushButton("Parity plots (energy / force)…")
        self.btn_parity.clicked.connect(self._parity); self.btn_parity.setEnabled(False)
        bl.addWidget(self.btn_parity)
        ext = QtWidgets.QLabel("External backends (MACE / xTB / OCP) run one subprocess "
                               "per structure — slow for big sets.")
        ext.setObjectName("Hint"); ext.setWordWrap(True)
        bl.addWidget(ext)
        v.addWidget(gb2)
        v.addStretch(1)

        scroll.setWidget(inner)
        outer = QtWidgets.QVBoxLayout(panel); outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        self._params = (panel, scroll, inner)
        self._fit_params_width()
        return panel

    #: the parameter panel never forces the page wider than this (px): at small
    #: window sizes it scrolls horizontally instead of overlapping the results
    _PARAMS_MIN = 300

    def _fit_params_width(self):
        """Width the parameter panel needs to show every field, the browse
        buttons and 'Rewrite DB' without a horizontal scroll bar
        (``self._params_need``). Its minimum width stays small, so at small
        window sizes the panel scrolls instead of covering the results pane."""
        panel, scroll, inner = self._params
        self._params_need = max(self._PARAMS_MIN,
                                inner.minimumSizeHint().width()
                                + scroll.verticalScrollBar().sizeHint().width() + 4)
        panel.setMinimumWidth(self._PARAMS_MIN)

    def _give_params_room(self):
        """Give the parameter panel its full width when the window has room (the
        results pane keeps at least its own minimum width)."""
        spl = getattr(self, "_splitter", None)
        try:
            if spl is None or spl.count() < 2:
                return
            total = sum(spl.sizes())
            if total <= 0:
                return
            right_min = spl.widget(1).minimumSizeHint().width()
            left = max(self._PARAMS_MIN, min(self._params_need, total - right_min))
            if spl.sizes()[0] < left:
                spl.setSizes([left, max(total - left, 1)])
        except RuntimeError:          # the page was closed before the timer fired
            pass

    def showEvent(self, ev):
        # sizes are final once the theme style sheet has polished the widgets
        self._fit_params_width()
        super().showEvent(ev)
        self._sized = True
        QtCore.QTimer.singleShot(0, self._give_params_room)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if self._sized:          # a larger window: let the panel grow back
            QtCore.QTimer.singleShot(0, self._give_params_room)

    # ── model selection ──
    def _available_models(self):
        """Build the list of selectable model specs from current settings."""
        from ..settings import UMA_MODELS
        s = self.s
        # every UMA checkpoint offered by the app + whatever is configured now,
        # de-duplicated, so the active model is always selectable
        uma = list(dict.fromkeys(list(UMA_MODELS)
                                 + ([s.model_name] if s.model_name else [])))
        specs = []
        # the UMA task (current Settings / Optimize-tab task) is part of the label:
        # total energies depend on it, so results of two tasks must not look alike
        task = s.task_name
        for m in uma:
            specs.append({"label": f"UMA · {m} · {task}", "backend": "uma",
                          "overrides": {"model_name": m, "task_name": task}})
        specs.append({"label": "EMT", "backend": "emt", "overrides": {}})
        specs.append({"label": f"MACE · {getattr(s, 'mace_model', 'medium')}",
                      "backend": "mace",
                      "overrides": {"mace_model": getattr(s, "mace_model", "medium")}})
        specs.append({"label": f"xTB · {getattr(s, 'xtb_method', 'GFN2-xTB')}",
                      "backend": "xtb",
                      "overrides": {"xtb_method": getattr(s, "xtb_method", "GFN2-xTB")}})
        ck = (getattr(s, "ocp_checkpoint", "") or "").strip()
        if ck:
            name = ck.replace("\\", "/").rsplit("/", 1)[-1]
            specs.append({"label": f"OCP · {name}", "backend": "ocp",
                          "overrides": {"ocp_checkpoint": ck}})
        return specs

    @staticmethod
    def _spec_key(sp):
        """Stable identity for tick-preservation, independent of the display label.

        MACE/xTB/EMT/OCP have a single entry per backend, so a tick *follows* a
        settings value change (e.g. mace_model medium->large keeps MACE ticked).
        UMA is keyed by checkpoint so individual models stay distinct.
        """
        if sp["backend"] == "uma":
            return ("uma", sp["overrides"].get("model_name"))
        return (sp["backend"], None)

    def _refresh_model_list(self, preserve=True):
        """Rebuild the checkable model list from settings, keeping prior ticks."""
        checked = set()
        if preserve:
            for i in range(self.model_list.count()):
                it = self.model_list.item(i)
                if it.checkState() == QtCore.Qt.Checked:
                    sp = it.data(QtCore.Qt.UserRole)
                    if sp:
                        checked.add(self._spec_key(sp))
        specs = self._available_models()
        # default-tick the configured backend ONLY on the first build — never
        # resurrect a selection the user deliberately cleared with "None".
        if not self._models_initialized and not checked:
            b = getattr(self.s, "backend", "uma")
            for sp in specs:
                if sp["backend"] == b and (b != "uma"
                        or sp["overrides"].get("model_name") == self.s.model_name):
                    checked.add(self._spec_key(sp)); break
            if not checked and specs:
                checked.add(self._spec_key(specs[0]))
        self.model_list.blockSignals(True)
        self.model_list.clear()
        for sp in specs:
            it = QtWidgets.QListWidgetItem(sp["label"])
            it.setData(QtCore.Qt.UserRole, sp)
            it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Checked if self._spec_key(sp) in checked
                             else QtCore.Qt.Unchecked)
            self.model_list.addItem(it)
        self.model_list.blockSignals(False)
        self._models_initialized = True

    def _check_all(self, flag):
        st = QtCore.Qt.Checked if flag else QtCore.Qt.Unchecked
        for i in range(self.model_list.count()):
            self.model_list.item(i).setCheckState(st)

    def _checked_specs(self):
        specs = []
        for i in range(self.model_list.count()):
            it = self.model_list.item(i)
            if it.checkState() == QtCore.Qt.Checked:
                specs.append(it.data(QtCore.Qt.UserRole))
        return specs

    def on_activated(self):
        # settings (mace_model / xtb_method / ocp_checkpoint) may have changed
        try:
            self._refresh_model_list(preserve=True)
        except Exception:
            pass

    def sync_from_settings(self):
        self.on_activated()

    def on_theme_changed(self):
        # the matplotlib structure viewer keeps the old background until it is
        # re-rendered (a VTK viewer follows the theme by itself)
        from ..viz import MplStructureView
        if isinstance(self.view, MplStructureView):
            try:
                self.view.refresh()
            except Exception:
                pass

    # ── parse ──
    def _browse_folder(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "DFT calculations folder", self.s.last_dir)
        if d:
            self.folder.setText(d)
            if not self.outdir.text().strip():
                self.outdir.setText(d)

    def _browse_out(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Output folder", self.s.last_dir)
        if d:
            self.outdir.setText(d)

    def _parse(self):
        root = self.folder.text().strip()
        if not root or not os.path.isdir(root):
            return self._warn("Folder", "Choose a valid DFT calculations folder.")
        out = self.outdir.text().strip() or root
        self._set_busy(True)
        self.worker = DatasetParseWorker(
            root, fmax=self.fmax.value(), mode=self.mode.currentData(),
            max_per_calc=(self.maxper.value() or None), out_dir=out,
            name=self.name.text().strip() or "dataset",
            write_lmdb=self.lmdb.isChecked(), lmdb_gb=self.lmdb_gb.value())
        self.worker.progress.connect(lambda d, t, m: self.progressChanged.emit(d, t, m))
        self.worker.message.connect(self.statusMessage)
        self.worker.error.connect(lambda e: (self._set_busy(False), self._err("Parse error", e)))
        self.worker.done.connect(self._on_parsed)
        self.worker.finished.connect(lambda: self._set_busy(False))
        self.worker.start()

    def _reset_bench_view(self):
        self._bench = None
        self.btn_parity.setEnabled(False)
        self.model_sel.blockSignals(True)
        self.model_sel.clear(); self.model_sel.setEnabled(False)
        self.model_sel.blockSignals(False)

    def _on_parsed(self, records, summary):
        self._all_records = records
        self._records = records
        self._paths = summary.get("paths", {})
        self._reset_bench_view()
        if not records:
            self._fill_table()
            self.btn_bench.setEnabled(False)
            self.func_filter.setEnabled(False); self.btn_rewrite.setEnabled(False)
            self.metrics.setText("No DFT frames found. Check the folder (needs OUTCAR / vasprun.xml).")
            return
        # functional summary (lets the user confirm e.g. everything is RPBE)
        from collections import Counter
        counts = Counter(r.get("functional", "?") for r in records)
        self.func_filter.blockSignals(True)
        self.func_filter.clear(); self.func_filter.addItem("(all)")
        for fn in sorted(counts):
            self.func_filter.addItem(fn)
        self.func_filter.setEnabled(True); self.func_filter.blockSignals(False)
        self.btn_rewrite.setEnabled(True)
        self._func_counts = counts
        self._fill_table()
        self.btn_bench.setEnabled(True)
        mixed = " ⚠ MIXED functionals!" if len(counts) > 1 else ""
        func_txt = ", ".join(f"{k}×{v}" for k, v in sorted(counts.items()))
        paths = " · ".join(f"{k}: {os.path.basename(v)}" for k, v in self._paths.items())
        self.metrics.setText(
            f"{summary['n']} structures ({summary.get('n_converged', 0)} geom-converged). "
            f"Functionals: {func_txt}{mixed}<br>Wrote → {paths}. "
            f"Tick model(s) and Run benchmark.")
        self.statusMessage.emit(f"Dataset built: {summary['n']} structures · functionals: {func_txt}")

    def _apply_func_filter(self):
        sel = self.func_filter.currentText()
        if sel == "(all)" or not self._all_records:
            self._records = list(self._all_records)
        else:
            self._records = [r for r in self._all_records if r.get("functional", "?") == sel]
        self._reset_bench_view()
        self._fill_table()
        self.btn_bench.setEnabled(bool(self._records))
        self.statusMessage.emit(f"Filter '{sel}': {len(self._records)} structure(s) selected.")

    def _rewrite_db(self):
        if not self._records:
            return self._warn("Nothing to write", "No structures in the current filter.")
        out = self.outdir.text().strip() or self.folder.text().strip()
        if not out or not os.path.isdir(out):
            return self._warn("Output", "Choose a valid output folder.")
        try:
            from mlcat.core import dataset as DS
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            paths = DS.write_database(self._records, out,
                                      name=self.name.text().strip() or "dataset",
                                      write_lmdb=self.lmdb.isChecked(),
                                      lmdb_map_gb=self.lmdb_gb.value())
            self._paths = paths
        except Exception as e:
            return self._err("Rewrite failed", e)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        sel = self.func_filter.currentText()
        self.statusMessage.emit(f"Rewrote DB with {len(self._records)} structure(s) (filter: {sel}).")
        self.metrics.setText(f"Rewrote → {os.path.basename(paths.get('db',''))} "
                             f"with {len(self._records)} structure(s) (functional: {sel}).")

    # ── benchmark ──
    def _benchmark(self):
        if not self._records:
            return self._warn("No data", "Parse a DFT folder first.")
        specs = self._checked_specs()
        if not specs:
            return self._warn("No model", "Tick at least one model to benchmark.")
        # external backends spawn one subprocess (full model reload) PER structure,
        # so several of them over a large set can be very slow — confirm first.
        ext = [sp for sp in specs if sp["backend"] in ("mace", "xtb", "ocp")]
        if ext and len(self._records) > 25:
            n_launch = len(ext) * len(self._records)
            if QtWidgets.QMessageBox.question(
                    self, "Slow external backend(s)",
                    f"{len(ext)} external backend(s) (MACE/xTB/OCP) × {len(self._records)} "
                    f"structures ≈ {n_launch} subprocess launches, each reloading the "
                    f"model from disk. This can take a long time.\n\nProceed?",
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                    QtWidgets.QMessageBox.No) != QtWidgets.QMessageBox.Yes:
                return
        self._reset_bench_view()
        self._set_busy(True, running=True)
        self.worker = MultiBenchmarkWorker(self._records, self.s, specs)
        self.worker.progress.connect(lambda d, t, m: self.progressChanged.emit(d, t, m))
        self.worker.message.connect(self.statusMessage)
        self.worker.error.connect(lambda e: (self._set_busy(False), self._err("Benchmark error", e)))
        self.worker.modelDone.connect(self._on_model_done)
        self.worker.done.connect(self._on_bench)
        self.worker.finished.connect(lambda: self._set_busy(False, running=True))
        self.worker.start()

    def _on_model_done(self, label, res):
        """Progressively show each model's row + parity as soon as it finishes."""
        if not self._bench or "results" not in self._bench:
            self._bench = {"models": [], "results": {}, "specs": []}
        if label not in self._bench["models"]:
            self._bench["models"].append(label)
        self._bench["results"][label] = res
        self.model_sel.blockSignals(True)
        if self.model_sel.findText(label) < 0:
            self.model_sel.addItem(label)
        self.model_sel.setEnabled(True)
        self.model_sel.blockSignals(False)
        self.btn_parity.setEnabled(True)
        self._fill_table()
        self.metrics.setText(self._compare_html(self._bench))

    def _on_bench(self, res):
        self._bench = res
        models = res.get("models", [])
        self.model_sel.blockSignals(True)
        self.model_sel.clear()
        for m in models:
            self.model_sel.addItem(m)
        self.model_sel.setEnabled(bool(models))
        self.model_sel.blockSignals(False)
        self.btn_parity.setEnabled(bool(models))
        self._fill_table()
        self.metrics.setText(self._compare_html(res))
        any_partial = any(res["results"][m].get("stopped") for m in models)
        cancelled = bool(res.get("cancelled")) or any_partial
        n_sel = len(res.get("specs", [])) or len(models)
        # a model that evaluated ZERO structures is a backend failure, not a result
        def _agg(m):
            return res["results"][m].get("aggregate", {})
        failed = [m for m in models if _agg(m).get("n_eval", 0) == 0]
        # energies valid but every force frame rejected (force-only failure)
        force_failed = [m for m in models if _agg(m).get("n_eval", 0) > 0
                        and _agg(m).get("n_force_eval", 0) == 0
                        and _agg(m).get("n_force_error", 0) > 0]
        # some force frames valid, some skipped (partial force coverage)
        force_partial = [m for m in models if _agg(m).get("n_force_eval", 0) > 0
                         and _agg(m).get("n_force_error", 0) > 0]
        # some structures failed (energy) while others were evaluated
        some_failed = [m for m in models if _agg(m).get("n_eval", 0) > 0
                       and _agg(m).get("n_error", 0) > 0]
        _fnotes = []
        if some_failed:
            _fnotes.append(f"failed structures for {len(some_failed)}, see Problems")
        if force_failed:
            _fnotes.append(f"forces failed for {len(force_failed)}")
        if force_partial:
            _fnotes.append(f"partial forces for {len(force_partial)}")
        force_note = f" ({'; '.join(_fnotes)})" if _fnotes else ""
        if not models:
            msg = "Benchmark stopped — no results."
        elif failed and len(failed) == len(models):
            msg = "Benchmark failed — no valid predictions (check the backend/env)."
        elif cancelled:
            msg = f"Benchmark stopped — {len(models)}/{n_sel} model(s) done.{force_note}"
        elif failed:
            msg = (f"Benchmark complete — {len(models) - len(failed)}/{len(models)} "
                   f"model(s) OK, {len(failed)} failed.{force_note}")
        else:
            msg = f"Benchmark complete — {len(models)} model(s).{force_note}"
        self.statusMessage.emit(msg)

    def _compare_html(self, res):
        import html
        models = res.get("models", [])
        if not models:
            return "Benchmark produced no results."

        def f(v, suf=""):
            return f"{v:.4f}{suf}" if v is not None else "—"

        head = ("<tr><th align='left'>model</th><th>E&nbsp;MAE/atom</th>"
                "<th>E&nbsp;RMSE/atom</th><th>F&nbsp;MAE</th><th>F&nbsp;dir</th>"
                "<th>n</th></tr>")
        rows, problems = [], []
        for i, m in enumerate(models):
            r = res["results"][m]
            a = r.get("aggregate", {})
            col = _MODEL_COLORS[i % len(_MODEL_COLORS)]
            fdir = (f"{a['f_angle_mean_deg']:.1f}°"
                    if a.get("f_angle_mean_deg") is not None else "—")
            tag = " <span style='color:#d9930a'>(partial)</span>" if r.get("stopped") else ""
            nfe, nferr = a.get("n_force_eval", 0), a.get("n_force_error", 0)
            # the full reason goes into the 'Problems' list below the table
            es = short_error(a.get("error_sample"), 1200)
            if a.get("n_eval", 0) == 0:
                tag += "  <span style='color:#e5484d'>(no valid predictions)</span>"
                if es:
                    problems.append((m, col, f"no valid predictions — {es}"))
            elif a.get("n_error", 0) > 0:
                # some structures failed: say how many and why, so the 'n' column
                # is not misread as a complete benchmark
                n_err, n_tot = a["n_error"], a.get("n_total", 0)
                tag += (f"  <span style='color:#d9930a'>({n_err} of {n_tot} "
                        f"failed)</span>")
                problems.append((m, col, f"{n_err} of {n_tot} structure(s) failed"
                                 + (f" — first error: {es}" if es else "")))
            if a.get("n_eval", 0) and nferr > 0 and nfe == 0:
                # energies are valid but every force frame was rejected/missing
                fes = short_error(a.get("force_error_sample"), 200)
                tag += ("  <span style='color:#e5484d'>(forces failed"
                        + (f": {html.escape(fes)}" if fes else "") + ")</span>")
            elif a.get("n_eval", 0) and nferr > 0:
                # forces computed over only a subset — show coverage so F MAE is
                # not misread as covering every structure
                tag += (f"  <span style='color:#d9930a'>(forces: {nfe}/{nfe + nferr}, "
                        f"{nferr} skipped)</span>")
            rows.append(
                f"<tr><td><b style='color:{col}'>{html.escape(str(m))}</b>{tag}</td>"
                f"<td align='center'>{f(a.get('e_mae_per_atom'))}</td>"
                f"<td align='center'>{f(a.get('e_rmse_per_atom'))}</td>"
                f"<td align='center'>{f(a.get('f_mae'))}</td>"
                f"<td align='center'>{fdir}</td>"
                f"<td align='center'>{a.get('n_eval', 0)}/{a.get('n_total', 0)}</td></tr>")
        n_sel = len(res.get("specs", [])) or len(models)
        stopped = bool(res.get("cancelled")) or any(
            res["results"][m].get("stopped") for m in models)
        note = (f" &nbsp;<span style='color:#d9930a'>(stopped after "
                f"{len(models)}/{n_sel} model(s))</span>") if stopped else ""
        probs = ""
        if problems:
            items = "".join(f"<li><b style='color:{col}'>{html.escape(str(m))}</b>: "
                            f"{html.escape(txt)}</li>" for m, col, txt in problems)
            probs = f"<b>Problems</b><ul style='margin-top:2px'>{items}</ul>"
        return (f"<b>Benchmark comparison</b>{note} &nbsp;<span style='color:#8a93a6'>"
                "(total energy eV/atom · force eV/Å · F dir = mean angular error)</span>"
                f"<table cellspacing='7' cellpadding='1'>{head}{''.join(rows)}</table>"
                + probs + self._reference_html())

    def _reference_html(self):
        """Literature foundation-model accuracies (+ test-set sizes) for rough scale."""
        import html
        try:
            from mlcat.core.benchmark_refs import LITERATURE_REFERENCES as REFS
        except Exception:
            return ""
        if not REFS:
            return ""

        def cell(v, unit):
            return f"~{v:g} {html.escape(unit)}" if v is not None else "—"

        head = ("<tr><th align='left'>model</th><th>dataset</th><th>n(test)</th>"
                "<th>E&nbsp;MAE</th><th>F&nbsp;MAE</th><th>source</th></tr>")
        rows = []
        for r in REFS:
            rows.append(
                f"<tr><td><b>{html.escape(str(r.get('model','')))}</b></td>"
                f"<td>{html.escape(str(r.get('dataset','')))}</td>"
                f"<td align='center'>{html.escape(str(r.get('n_test','?')))}</td>"
                f"<td align='center'>{cell(r.get('e_mae'), r.get('e_unit',''))}</td>"
                f"<td align='center'>{cell(r.get('f_mae'), r.get('f_unit',''))}</td>"
                f"<td><span style='color:#8a93a6'>{html.escape(str(r.get('paper','')))}</span></td></tr>")
        return ("<br><b>Literature reference</b> <span style='color:#8a93a6'>(each paper's "
                "OWN held-out test set — a different distribution from your data; approximate, "
                "for rough scale only · units differ per row)</span>"
                f"<table cellspacing='7' cellpadding='1'>{head}{''.join(rows)}</table>")

    def _stop(self):
        if getattr(self, "worker", None) and hasattr(self.worker, "stop"):
            self.worker.stop()

    # ── table / preview ──
    def _selected_per_structure(self):
        if not self._bench or not self._bench.get("models"):
            return []
        sel = self.model_sel.currentText() or self._bench["models"][0]
        return self._bench["results"].get(sel, {}).get("per_structure", [])

    def _fill_table(self):
        recs = self._records
        per = self._selected_per_structure()
        # match predictions to records by a STABLE key (source, frame), not by
        # positional index, so the table can never misalign if the record set was
        # re-filtered relative to what the benchmark captured.
        bykey = {(p.get("source"), p.get("frame")): p for p in per}
        self.table.setRowCount(len(recs))
        for i, r in enumerate(recs):
            na = max(r["n_atoms"], 1)
            b = bykey.get((r["source"], r["frame"]), {})
            ep = b.get("e_pred"); epa = b.get("e_err_per_atom"); fc = b.get("f_cos")
            vals = [r["source"], str(r["frame"]), str(r["n_atoms"]),
                    f"{r['fmax']:.3f}", "✓" if r["converged"] else "",
                    r.get("functional", "?"),
                    f"{r['energy'] / na:.4f}",
                    f"{ep / na:.4f}" if ep is not None else "",
                    f"{epa:+.4f}" if epa is not None else "",
                    f"{fc:.3f}" if fc is not None else ""]
            for c, val in enumerate(vals):
                self.table.setItem(i, c, QtWidgets.QTableWidgetItem(val))

    def _preview_sel(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        i = rows[0].row()
        if i < len(self._records):
            r = self._records[i]
            self.view.show_atoms(r["atoms"], title=f"{r['source']} [frame {r['frame']}]")

    def _parity(self):
        if not self._bench or not self._bench.get("models"):
            return self._warn("No data", "Run a benchmark first.")
        dlg = ParityDialog(self._bench, self)
        dlg.exec()
        dlg.deleteLater()        # free the dialog and its figure (all scatter data)

    # ── helpers ──
    def _set_busy(self, flag, running=False):
        self.busyChanged.emit(flag)
        self.btn_parse.setEnabled(not flag)
        self.btn_bench.setEnabled(not flag and bool(self._records))
        self.btn_stop.setEnabled(flag and running)
        # lock inputs that mutate self._records / the model set while a job runs,
        # so a mid-run filter change can't desync the benchmark from the table
        self.model_list.setEnabled(not flag)
        self.func_filter.setEnabled(not flag and bool(self._all_records))
        self.btn_rewrite.setEnabled(not flag and bool(self._records))

    def _warn(self, t, m):
        QtWidgets.QMessageBox.warning(self, t, str(m))

    def _err(self, t, e):
        QtWidgets.QMessageBox.critical(self, t, str(e))


class ParityDialog(QtWidgets.QDialog):
    """Parity scatter for a multi-model benchmark result.

    Switch between energy-per-atom and per-component force; every selected model
    is drawn as its own colored series with MAE / RMSE / R² (vs the y=x line).
    """

    def __init__(self, bench, parent=None):
        super().__init__(parent)
        self.bench = bench or {}
        self.setWindowTitle("Parity — DFT vs model")
        self.resize(700, 640)
        lay = QtWidgets.QVBoxLayout(self)

        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Quantity:"))
        self.qsel = QtWidgets.QComboBox()
        self.qsel.addItem("Total energy / atom (eV)", "energy")
        self.qsel.addItem("Force component (eV/Å)", "force")
        self.qsel.currentIndexChanged.connect(self._draw)
        top.addWidget(self.qsel); top.addStretch(1)
        lay.addLayout(top)

        # per-model visibility — pick which model series to plot (e.g. only UMA)
        self.model_checks = {}
        models = self.bench.get("models", [])
        if len(models) > 1:
            mrow = QtWidgets.QHBoxLayout()
            mrow.addWidget(QtWidgets.QLabel("Show:"))
            for i, label in enumerate(models):
                cb = QtWidgets.QCheckBox(label); cb.setChecked(True)
                col = _MODEL_COLORS[i % len(_MODEL_COLORS)]
                cb.setStyleSheet(f"QCheckBox {{ color: {col}; font-weight: 600; }}")
                cb.toggled.connect(self._draw)
                self.model_checks[label] = cb
                mrow.addWidget(cb)
            mrow.addStretch(1)
            lay.addLayout(mrow)

        self.canvas = MplCanvas(self)
        lay.addWidget(self.canvas, 1)
        # at most ~5 lines; more (e.g. failure reasons of several models) scroll
        self.stats = _FitHtmlPanel(max_h=118, parent=self)
        lay.addWidget(self.stats)

        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        save = bb.addButton("Save image…", QtWidgets.QDialogButtonBox.ActionRole)
        save.clicked.connect(self._save)
        lay.addWidget(bb)
        self._draw()

    @staticmethod
    def _r2(x, y):
        ss_res = float(((y - x) ** 2).sum())
        ss_tot = float(((x - x.mean()) ** 2).sum())
        return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    def _series(self, kind, label):
        """(x, y) arrays for one model and the chosen quantity, or None."""
        import numpy as np
        res = self.bench.get("results", {}).get(label, {})
        if kind == "energy":
            per = [p for p in res.get("per_structure", [])
                   if p.get("e_pred") is not None and p.get("e_ref") is not None]
            if not per:
                return None
            x = np.array([p["e_ref"] / max(p["n_atoms"], 1) for p in per], float)
            y = np.array([p["e_pred"] / max(p["n_atoms"], 1) for p in per], float)
        else:
            fp = res.get("force_parity")
            if not fp:
                return None
            x = np.asarray(fp["ref"], float); y = np.asarray(fp["pred"], float)
        if x.size == 0:
            return None
        return x, y

    def _draw(self):
        import numpy as np, html
        kind = self.qsel.currentData()
        models = self.bench.get("models", [])
        ax = self.canvas.ax2d()
        allx, ally, lines = [], [], []
        subsampled = False

        def fmt(v):
            return f"{v:.4f}" if v is not None else "—"

        for i, label in enumerate(models):
            cb = self.model_checks.get(label)
            if cb is not None and not cb.isChecked():
                continue                       # user unticked this model
            res = self.bench.get("results", {}).get(label, {})
            elabel = html.escape(str(label))   # model labels can contain < > &
            partial = " (partial)" if res.get("stopped") else ""
            s = self._series(kind, label)
            if s is None:
                # short reasons here: the page's Problems list has them in full
                agg = res.get("aggregate", {})
                es = short_error(agg.get("error_sample"), 160)
                fes = short_error(agg.get("force_error_sample"), 160)
                if kind == "force" and fes:
                    reason = f"forces failed: {html.escape(fes)}"
                elif es and not agg.get("n_eval", 0):
                    reason = f"no valid predictions: {html.escape(es)}"
                else:
                    reason = "no force data" if kind == "force" else "no energy data"
                lines.append(f"<b style='color:#8a93a6'>{elabel}{partial}</b>: {reason}")
                continue
            x, y = s
            col = _MODEL_COLORS[i % len(_MODEL_COLORS)]
            ax.scatter(x, y, s=13, c=col, alpha=0.5, edgecolors="none", label=label)
            allx.append(x); ally.append(y)
            if kind == "energy":
                mae = float(np.abs(y - x).mean())
                rmse = float(np.sqrt(((y - x) ** 2).mean()))
                r2 = self._r2(x, y); n = x.size; unit = "eV/atom"
            else:
                # report FULL-data force metrics (matches the comparison table),
                # not a recomputation over the plotted subsample
                fp = res.get("force_parity", {})
                mae, rmse, r2 = fp.get("f_mae"), fp.get("f_rmse"), fp.get("f_r2")
                n = fp.get("n_components", x.size); unit = "eV/Å"
                if fp.get("n_plotted", n) < n:
                    subsampled = True
            cov = ""
            if kind == "force":
                a = res.get("aggregate", {})
                nferr = a.get("n_force_error", 0)
                if nferr:
                    nf = a.get("n_force_eval", 0)
                    cov = (f" <span style='color:#d9930a'>[{nf}/{nf + nferr} frames, "
                           f"{nferr} skipped]</span>")
            lines.append(f"<b style='color:{col}'>{elabel}{partial}</b>: "
                         f"MAE {fmt(mae)}, RMSE {fmt(rmse)}, R² {fmt(r2)} ({unit}, n={n}){cov}")
        if allx:
            A = np.concatenate(allx); B = np.concatenate(ally)
            lo = float(min(A.min(), B.min())); hi = float(max(A.max(), B.max()))
            pad = 0.04 * ((hi - lo) or 1.0)
            ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1, label="y = x")
            ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad)
            ax.set_aspect("equal", adjustable="box")
        if kind == "energy":
            ax.set_xlabel("DFT total energy / atom (eV)")
            ax.set_ylabel("model total energy / atom (eV)")
            ax.set_title("Total energy parity (per atom)")
        else:
            ax.set_xlabel("DFT force component (eV/Å)")
            ax.set_ylabel("model force component (eV/Å)")
            ax.set_title("Force parity (per component)")
        ax.grid(True, alpha=0.25)
        if allx:
            ax.legend(loc="upper left", fontsize=8, framealpha=0.85)
        self.canvas.draw()
        footer = ("<br><span style='color:#8a93a6'>metrics are over all force "
                  "components; the scatter shows a representative subsample</span>"
                  ) if subsampled else ""
        self.stats.setText(("<br>".join(lines) + footer) if lines
                           else "No predictions to plot.")

    def _save(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save parity plot", "", "PNG image (*.png)")
        if not path:
            return
        if not path.lower().endswith(".png"):
            path += ".png"
        try:
            self.canvas.fig.savefig(path, dpi=200,
                                    facecolor=self.canvas.fig.get_facecolor())
            if self.parent() and hasattr(self.parent(), "statusMessage"):
                self.parent().statusMessage.emit(f"Saved parity plot → {os.path.basename(path)}")
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Save failed", str(e))
