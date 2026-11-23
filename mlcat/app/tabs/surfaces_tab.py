"""Tab ② Surfaces — generate slab terminations from the bulk."""
from __future__ import annotations

from PySide6 import QtWidgets

from mlcat.core import surface_generator as SG
from ..workers import SlabWorker
from .base import BaseTab


class SurfacesTab(BaseTab):
    def __init__(self, state, settings, parent=None):
        super().__init__(state, settings, parent)
        root = QtWidgets.QVBoxLayout(self)

        # ── controls row ──
        ctrl = QtWidgets.QHBoxLayout()
        root.addLayout(ctrl)

        self.mode = QtWidgets.QComboBox()
        self.mode.addItems(["Auto-enumerate (max index)", "Manual Miller list"])
        self.mode.currentIndexChanged.connect(self._mode_changed)
        ctrl.addWidget(self.mode)

        self.max_index = QtWidgets.QSpinBox(); self.max_index.setRange(1, 4); self.max_index.setValue(1)
        ctrl.addWidget(QtWidgets.QLabel("max index:")); ctrl.addWidget(self.max_index)

        self.manual = QtWidgets.QLineEdit("1,0,0  1,1,1  1,1,0")
        self.manual.setVisible(False)
        ctrl.addWidget(self.manual, 1)
        ctrl.addStretch(1)

        # ── params row ──
        pr = QtWidgets.QHBoxLayout(); root.addLayout(pr)
        self.thick = self._dspin(15.0, 4, 60); pr.addWidget(QtWidgets.QLabel("slab Å")); pr.addWidget(self.thick)
        self.series_chk = QtWidgets.QCheckBox("series:")
        self.series_chk.setToolTip(
            "Generate each facet at SEVERAL thicknesses at once — this builds the\n"
            "thickness series that surface-energy Method 3 (direct linear fit) needs.")
        self.series = QtWidgets.QLineEdit("10, 14, 18, 22")
        self.series.setEnabled(False); self.series.setMaximumWidth(150)
        self.series.setToolTip("Comma-separated slab thicknesses in Å (≥2 distinct values).")
        self.series_chk.toggled.connect(self._series_toggled)
        pr.addWidget(self.series_chk); pr.addWidget(self.series)
        self.vac = self._dspin(15.0, 6, 60); pr.addWidget(QtWidgets.QLabel("vacuum Å")); pr.addWidget(self.vac)
        self.zcut = self._dspin(4.0, 0, 20); pr.addWidget(QtWidgets.QLabel("relax z Å")); pr.addWidget(self.zcut)
        self.zcut.setToolTip("Thickness (Å) at the top and at the bottom of the slab that is\n"
                             "free to relax; the slab interior is fixed. Measured along the\n"
                             "slab's c vector (the paper's rule) while 'relax z along c' is\n"
                             "ticked, otherwise along the surface normal.")
        pr.addStretch(1)
        # second row: options + actions (one row is too wide for small windows)
        pr2 = QtWidgets.QHBoxLayout(); root.addLayout(pr2)
        self.primitive = QtWidgets.QCheckBox("primitive"); self.primitive.setChecked(True); pr2.addWidget(self.primitive)
        self.center = QtWidgets.QCheckBox("center"); self.center.setChecked(True); pr2.addWidget(self.center)
        self.z_along_c = QtWidgets.QCheckBox("relax z along c (paper scripts)")
        self.z_along_c.setChecked(True)
        self.z_along_c.setToolTip(
            "Ticked (default): measure 'relax z' along the slab's c vector (as the\n"
            "fraction z/|c| of the cell), as the slab scripts used for the paper and\n"
            "the original mlcat did, so results reproduce the published ones.\n"
            "Untick to measure it along the surface normal instead. The two rules\n"
            "agree when c is perpendicular to the surface; for an oblique c (e.g.\n"
            "B2 (1 1 1)) the c rule frees a thinner layer (z·cos θ along the normal).")
        pr2.addWidget(self.z_along_c)
        pr2.addStretch(1)
        self.btn = QtWidgets.QPushButton("Generate slabs"); self.btn.clicked.connect(self._generate)
        pr2.addWidget(self.btn)
        self.btn_clear = QtWidgets.QPushButton("Clear"); self.btn_clear.clicked.connect(self._clear)
        self.btn_clear.setToolTip("Remove all slabs, their relaxations and the surface "
                                  "energies computed from them.")
        pr2.addWidget(self.btn_clear)

        # progress is shown in the shared bottom status bar (see AppState.progress)

        # ── table ──
        self.table = QtWidgets.QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Miller", "shift", "term", "sym", "top", "composition", "#atoms"])
        self.table.horizontalHeaderItem(4).setToolTip(
            "Element(s) of the outermost atomic layer along the surface normal\n"
            "(e.g. In+Pd for a mixed layer).")
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        root.addWidget(self.table, 1)

        self.state.sig.slabsChanged.connect(self._refresh_table)

    def _dspin(self, val, lo, hi):
        s = QtWidgets.QDoubleSpinBox(); s.setRange(lo, hi); s.setValue(val); s.setSingleStep(1.0)
        return s

    def _mode_changed(self, idx):
        self.manual.setVisible(idx == 1)
        self.max_index.setVisible(idx == 0)

    def _clear(self):
        """Clear the slabs. A slab generation or relaxation still running for them
        is stopped (its results are discarded), so ask first; relaxations and
        surface energies are expensive to redo, so ask before removing them too."""
        st = self.state
        jobs = st.running_jobs(slabs_only=True)
        if not st.slabs and not jobs:
            return
        n_rel = sum(1 for r in st.relaxed.values() if r.get("energy_ev") is not None)
        n_en = sum(len(v) for v in st.energies.values())
        if jobs or n_rel or n_en:
            what = [f"{len(st.slabs)} slab(s)"] if st.slabs else []
            if n_rel:
                what.append(f"{n_rel} relaxation(s)")
            if n_en:
                what.append(f"{n_en} surface-energy result(s)")
            lines = []
            if jobs:
                lines.append("Still running: " + "; ".join(jobs) + ". Clearing the slabs "
                             "stops it and discards its results.")
            if what:
                lines.append("This removes " + ", ".join(what) + ".")
            lines.append("Continue?")
            ans = QtWidgets.QMessageBox.question(
                self, "Clear slabs", "\n\n".join(lines),
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No)
            if ans != QtWidgets.QMessageBox.Yes:
                return
        st.clear_slabs()
        self.info("Slabs cleared." + (" The running calculation was stopped; its "
                                      "results are discarded." if jobs else ""))

    def _series_toggled(self, on):
        self.series.setEnabled(on)
        self.thick.setEnabled(not on)

    def _parse_series(self):
        vals = []
        for tok in self.series.text().replace(",", " ").split():
            try:
                v = float(tok)
            except ValueError:
                continue
            if v > 0:
                vals.append(v)
        return sorted(set(vals))

    def _generate(self):
        if self.state.bulk is None:
            self.warn(self, "No bulk", "Load a bulk structure first (Tab Load)."); return
        if self.mode.currentIndex() == 0:
            from pymatgen.core.surface import get_symmetrically_distinct_miller_indices
            millers = list(get_symmetrically_distinct_miller_indices(
                self.state.bulk, self.max_index.value()))
        else:
            millers = SG.parse_miller_string(self.manual.text())
        if not millers:
            self.warn(self, "No facets", "No valid Miller indices."); return

        thicks = None
        if self.series_chk.isChecked():
            thicks = self._parse_series()
            if len(thicks) < 2:
                self.warn(self, "Thickness series",
                          "Enter at least 2 distinct slab thicknesses (Å) for a Method 3 "
                          "series, e.g. 10, 14, 18, 22."); return

        params = dict(
            min_slab_size=self.thick.value(), min_vacuum_size=self.vac.value(),
            z_cutoff=self.zcut.value(), primitive=self.primitive.isChecked(),
            center_slab=self.center.isChecked(),
            z_along=SG.Z_ALONG_C if self.z_along_c.isChecked() else SG.Z_ALONG_NORMAL,
        )
        self.btn.setEnabled(False)
        self.state.busy(True)
        self.state.progress(0, len(millers) * (len(thicks) if thicks else 1),
                            "Generating slabs…")
        self.worker = SlabWorker(self.state.bulk, millers, params, thicknesses=thicks)
        # slabs cut from a bulk that has been replaced meanwhile (or generated
        # while the slab list was cleared) are dropped
        tok = self.state.track_job(self.worker, f"slab generation ({len(millers)} facet(s))",
                                   slabs=True)
        self.worker.progress.connect(
            lambda d, t, l: self.state.is_current(tok)
            and self.state.progress(d, t, f"Generating {l}…"))
        self.worker.message.connect(lambda m: self.state.is_current(tok) and self.info(m))
        self.worker.error.connect(lambda e: self.warn(self, "Slab error", e))
        self.worker.done.connect(lambda slabs: self._on_done(slabs, tok))
        self.worker.finished.connect(lambda: (self.state.busy(False), self.btn.setEnabled(True)))
        self.worker.start()

    def _on_done(self, slabs, token=None):
        if not self.state.is_current(token):
            self.info("Slab generation was stopped (another structure or project was "
                      "loaded, or the slabs were cleared); its slabs were discarded.")
            return
        ok = [s for s in slabs if s.get("slab") is not None]
        failed = [s for s in slabs if s.get("slab") is None]
        self.state.add_slabs(ok)
        msg = f"Added {len(ok)} termination(s)."
        if failed:
            msg += f" {len(failed)} Miller index/indices failed."
        self.info(msg)

    def _refresh_table(self):
        rows = self.state.slabs
        self.table.setRowCount(len(rows))
        for r, sd in enumerate(rows):
            h = sd["miller"]
            vals = [f"({h[0]} {h[1]} {h[2]})", f"{sd.get('shift',0):.4f}",
                    str(sd.get("index", 0)), "✓" if sd.get("symmetric") else "✗",
                    sd.get("top_element", ""), sd.get("composition", ""),
                    str(len(sd["atoms"]) if sd.get("atoms") is not None else "?")]
            for c, v in enumerate(vals):
                self.table.setItem(r, c, QtWidgets.QTableWidgetItem(v))
