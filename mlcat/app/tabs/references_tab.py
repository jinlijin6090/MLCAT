"""Tab ⑤ References — elemental reference energies μ° and bulk formation energy."""
from __future__ import annotations

from PySide6 import QtWidgets

from PySide6 import QtCore

from mlcat.core.surface_energy import calc_bulk_formation_energy_per_atom
from ..workers import BulkRefWorker, FormationEnergyWorker
from .base import (BaseTab, parse_stoich, stoich_text, stoich_mismatch,
                   mu_source, formation_source, UNRECORDED)

#: a μ° in table A equal to the stored value within the shown precision is the
#: stored value (unchanged): it keeps its full precision and its source
_SHOWN_PRECISION = 0.5e-4 + 1e-12
#: tolerance (eV per formula unit) for "the bulk energy field still holds the
#: stored bulk energy" (the field shows 4 decimals)
_BULK_TOL = 2e-4


class ReferencesTab(BaseTab):
    def __init__(self, state, settings, parent=None):
        super().__init__(state, settings, parent)
        root = QtWidgets.QVBoxLayout(self)

        hint = QtWidgets.QLabel(
            "Where μ° and the bulk energy come from matters most (paper §3.2): the most "
            "accurate route uses DFT values for them (type them in, then 'Save μ° to "
            "session' and 'Compute from value above') with UMA slab energies (task "
            "oc20). The buttons that relax references use the current backend, model "
            "and task. See TUTORIAL ⑤.")
        hint.setObjectName("Hint"); hint.setWordWrap(True)
        root.addWidget(hint)

        # ── Section A: elemental references ──
        gbA = QtWidgets.QGroupBox("A — Elemental references μ° (eV/atom)")
        la = QtWidgets.QVBoxLayout(gbA)
        self.tableA = QtWidgets.QTableWidget(0, 3)
        self.tableA.setHorizontalHeaderLabels(["element", "μ° (eV/atom)", "source"])
        self.tableA.horizontalHeader().setStretchLastSection(True)
        self.tableA.setColumnWidth(1, 140)
        self.tableA.horizontalHeaderItem(2).setToolTip(
            "Where the stored μ° comes from: 'typed' (entered here) or 'relaxed, <force "
            "field>' (Auto-compute via MP). Saved with the project and written to the CSV.")
        la.addWidget(self.tableA)
        rowA = QtWidgets.QHBoxLayout(); la.addLayout(rowA)
        b_detect = QtWidgets.QPushButton("Detect elements from bulk")
        b_detect.clicked.connect(self._detect)
        self.b_mp = QtWidgets.QPushButton("Auto-compute via MP")
        self.b_mp.clicked.connect(self._auto)
        b_save = QtWidgets.QPushButton("Save μ° to session")
        b_save.clicked.connect(self._save_refs)
        self.b_stop = QtWidgets.QPushButton("Stop"); self.b_stop.setEnabled(False)
        self.b_stop.clicked.connect(self._stop)
        rowA.addWidget(b_detect); rowA.addWidget(self.b_mp); rowA.addWidget(b_save)
        rowA.addWidget(self.b_stop); rowA.addStretch(1)
        self.cb_poly = QtWidgets.QCheckBox(
            "optimize ALL MP polymorphs per element, keep the lowest (slower, more robust)")
        self.cb_poly.setToolTip(
            "Off: relax MP's single most-stable structure per element.\n"
            "On: fetch every pure-element polymorph from MP, relax each with the\n"
            "current backend, and use the lowest relaxed energy as μ°.")
        la.addWidget(self.cb_poly)
        # progress is shown in the shared bottom status bar (see AppState.progress)
        root.addWidget(gbA)

        # ── Section B: bulk compound + formation energy ──
        # "&&" = a literal ampersand (a single "&" would become a keyboard mnemonic)
        gbB = QtWidgets.QGroupBox("B — Bulk compound energy && formation energy")
        lb = QtWidgets.QFormLayout(gbB)
        self.stoich = QtWidgets.QLineEdit()
        self.stoich.setPlaceholderText("auto from bulk, e.g. Pd=1, Zn=1")
        lb.addRow("Bulk stoichiometry:", self.stoich)
        self.e_comp = QtWidgets.QDoubleSpinBox(); self.e_comp.setRange(-1e5, 1e5); self.e_comp.setDecimals(4)
        lb.addRow("Bulk energy per f.u. (eV):", self.e_comp)
        brow = QtWidgets.QHBoxLayout()
        b_form = QtWidgets.QPushButton("Compute from value above")
        b_form.clicked.connect(self._compute_form)
        self.b_form_calc = QtWidgets.QPushButton("Relax bulk + compute (current backend)")
        self.b_form_calc.setToolTip(
            "Relax the loaded bulk compound with the backend in Settings, then\n"
            "compute E_form against μ° — same model as the elemental references.")
        self.b_form_calc.clicked.connect(self._compute_form_backend)
        brow.addWidget(b_form); brow.addWidget(self.b_form_calc)
        lb.addRow(brow)
        self.form_lbl = QtWidgets.QLabel("E_form = — eV/atom")
        self.form_lbl.setWordWrap(True)
        lb.addRow(self.form_lbl)
        root.addWidget(gbB)
        root.addStretch(1)

        self._seen_bulk = None     # the bulk object the inputs above were filled for
        self.state.sig.bulkChanged.connect(self._on_bulk_changed)
        self.state.sig.refsChanged.connect(self._refresh_from_state)

    # ── Section A ──
    def _elements_from_bulk(self):
        if self.state.bulk is None:
            return []
        return [str(e) for e in self.state.bulk.composition.elements]

    def _on_bulk_changed(self):
        """A NEW bulk (loaded structure, opened/new project) makes every input typed
        for the previous one stale: rewrite them from the new bulk and the session
        state. Re-emissions for the same bulk (e.g. a theme change) keep them."""
        bulk = self.state.bulk
        if bulk is self._seen_bulk:
            return
        self._seen_bulk = bulk
        self.stoich.setText(stoich_text(bulk) if bulk is not None else "")
        stoich = self._parse_stoich()
        rc = self.state.ref_compound_per_atom
        self.e_comp.setValue(rc * sum(stoich.values()) if (rc is not None and stoich) else 0.0)
        self.form_lbl.setText(self._form_text())
        self._detect()

    def _form_text(self) -> str:
        """E_form of the session with where it came from (also after reopening)."""
        ef = self.state.ref_formation_per_atom
        if ef is None:
            return "E_form = — eV/atom"
        return f"E_form = {ef:.4f} eV/atom  [{self.state.ref_formation_source or UNRECORDED}]"

    def _set_source_cell(self, row, el):
        """Read-only 'source' cell of table A for element ``el``."""
        src = ((self.state.ref_elemental_source.get(el) or UNRECORDED)
               if el in self.state.ref_elemental else "")
        it = QtWidgets.QTableWidgetItem(src)
        it.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
        it.setToolTip(src)
        self.tableA.setItem(row, 2, it)

    def _detect(self):
        els = self._elements_from_bulk()
        self.tableA.setRowCount(len(els))
        for r, el in enumerate(els):
            self.tableA.setItem(r, 0, QtWidgets.QTableWidgetItem(el))
            cur = self.state.ref_elemental.get(el, "")
            self.tableA.setItem(r, 1, QtWidgets.QTableWidgetItem(str(cur)))
            self._set_source_cell(r, el)
        # also auto-fill stoichiometry
        if self.state.bulk is not None and not self.stoich.text().strip():
            self.stoich.setText(stoich_text(self.state.bulk))

    def _stoich_ok(self, stoich) -> bool:
        """Warn (and return False) when the stoichiometry field does not describe
        the loaded bulk — e.g. typed for a previously loaded structure."""
        bad = stoich_mismatch(stoich, self.state.bulk)
        if bad:
            self.warn(self, "Stoichiometry",
                      f"The bulk stoichiometry '{self.stoich.text()}' does not match the "
                      f"loaded bulk {self.state.bulk_label}: {bad}.\n\n"
                      f"Use e.g. '{stoich_text(self.state.bulk)}'.")
            return False
        return True

    def _auto(self):
        els = self._elements_from_bulk()
        if not els:
            self.warn(self, "No bulk", "Load a bulk first."); return
        from ..settings import DEFAULT_UMA_MODEL
        self.s.model_name = self.s.model_name or DEFAULT_UMA_MODEL
        poly = self.cb_poly.isChecked()
        self.state.busy(True)
        self.b_mp.setEnabled(False); self.b_stop.setEnabled(True)
        self.state.progress(0, len(els), "Computing references…")
        # the worker uses a snapshot of the settings; μ° computed for a bulk that
        # has been replaced meanwhile (token no longer current) are dropped
        self.worker = BulkRefWorker(els, self.s, all_polymorphs=poly)
        tok = self.state.track_job(self.worker, f"elemental references ({self.worker.label})")
        self.worker.progress.connect(
            lambda d, t, l: self.state.is_current(tok)
            and self.state.progress(d, t, f"{l} ({d}/{t})"))
        self.worker.message.connect(lambda m: self.state.is_current(tok) and self.info(m))
        self.worker.error.connect(
            lambda e: self.state.is_current(tok) and self.warn(self, "Elemental references", e))
        self.worker.done.connect(lambda summary: self._auto_done(summary, tok))
        self.worker.finished.connect(self._auto_finished)
        self.worker.start()

    def _auto_finished(self):
        self.state.busy(False)
        self.b_mp.setEnabled(True); self.b_stop.setEnabled(False)

    def _stop(self):
        w = getattr(self, "worker", None)
        if w is not None and hasattr(w, "stop"):
            w.stop(); self.info("Stopping after the current relaxation…")

    def _auto_done(self, summary, token=None):
        if not self.state.is_current(token):
            self.info("Elemental references for the previous structure were discarded.")
            return
        refs = summary.get("refs", {}) or {}
        failed = list(summary.get("failed") or [])
        label = summary.get("label") or getattr(self.s, "backend", "uma")
        detail = summary.get("sources") or {}
        good = {k: v for k, v in refs.items() if v is not None}
        self.state.ref_elemental.update(good)
        for el in good:
            self.state.ref_elemental_source[el] = (
                f"relaxed, {label}" + (f" ({detail[el]})" if detail.get(el) else ""))
        self.state.sig.refsChanged.emit()
        self._detect()
        stopped = " (stopped)" if summary.get("stopped") else ""
        if good:
            self.info(f"Computed μ° ({label}) for: {', '.join(good)}{stopped}"
                      + (f"; failed: {', '.join(el for el, _ in failed)}" if failed else ""))
        else:
            self.info(f"No elemental μ° computed ({label}){stopped}.")
        if failed:
            lines = [f"No μ° for {len(failed)} element(s) with {label}:", ""]
            lines += [f"• {el}: {why}" for el, why in failed[:6]]
            lines += ["", "Type the missing values into the table and click "
                          "'Save μ° to session', or fix the cause and try again."]
            self.warn(self, "Elemental references", "\n".join(lines))

    def _save_refs(self):
        """Store table A's μ° in the session. A value that is still the stored one
        (as shown, i.e. within the shown precision) keeps its full precision and
        its source; any other value is recorded as typed."""
        refs, srcs = {}, {}
        old_refs = self.state.ref_elemental
        old_srcs = self.state.ref_elemental_source
        for r in range(self.tableA.rowCount()):
            it0, it1 = self.tableA.item(r, 0), self.tableA.item(r, 1)
            el = it0.text().strip() if it0 else ""
            v = it1.text().strip() if it1 else ""
            if not (el and v):
                continue
            try:
                val = float(v)
            except ValueError:
                continue
            old = old_refs.get(el)
            if old is not None and abs(val - old) <= _SHOWN_PRECISION:
                refs[el] = old
                if old_srcs.get(el):
                    srcs[el] = old_srcs[el]
            else:
                refs[el] = val
                srcs[el] = "typed"
        self.state.ref_elemental = refs
        self.state.ref_elemental_source = srcs
        self.state.sig.refsChanged.emit()
        self.info(f"Saved μ° for {len(refs)} element(s).")

    def _refresh_from_state(self):
        # keep table values (and their sources) in sync if changed elsewhere
        for r in range(self.tableA.rowCount()):
            it0 = self.tableA.item(r, 0)
            el = it0.text().strip() if it0 else ""
            if el in self.state.ref_elemental:
                self.tableA.setItem(r, 1, QtWidgets.QTableWidgetItem(
                    f"{self.state.ref_elemental[el]:.4f}"))
            self._set_source_cell(r, el)
        self.form_lbl.setText(self._form_text())

    # ── Section B ──
    def _parse_stoich(self):
        return parse_stoich(self.stoich.text())

    def _compute_form(self):
        self._save_refs()
        stoich = self._parse_stoich()
        if not stoich:
            self.warn(self, "Stoichiometry", "Enter bulk stoichiometry, e.g. Pd=1, Zn=1."); return
        if not self._stoich_ok(stoich):
            return
        missing = [el for el in stoich if el not in self.state.ref_elemental]
        if missing:
            self.warn(self, "Missing μ°", f"No reference for: {', '.join(missing)}"); return
        try:
            n_fu = sum(stoich.values())
            e_fu = self.e_comp.value()
            rc = self.state.ref_compound_per_atom
            if rc is not None and abs(e_fu - rc * n_fu) <= _BULK_TOL:
                # the field still shows the stored bulk energy (e.g. relaxed with
                # the current backend): keep its full precision and its source
                e_pa, bulk_src = rc, self.state.ref_compound_source
            else:
                e_pa, bulk_src = e_fu / n_fu, "typed"
            e_form = calc_bulk_formation_energy_per_atom(
                e_pa * n_fu, stoich, self.state.ref_elemental)
            self.state.ref_compound_per_atom = e_pa
            self.state.ref_compound_source = bulk_src
            self.state.ref_formation_per_atom = e_form
            self.state.ref_formation_source = formation_source(
                bulk_src, mu_source(self.state, stoich))
            self.state.sig.refsChanged.emit()
            self.form_lbl.setText(self._form_text())
            self.info(f"Formation energy = {e_form:.4f} eV/atom "
                      f"({self.state.ref_formation_source})")
        except Exception as e:
            self.warn(self, "Compute failed", str(e))

    def _compute_form_backend(self):
        """Relax the loaded bulk compound with the configured backend, then
        compute E_form against μ° (so compound + elements use the SAME model)."""
        if self.state.bulk is None:
            self.warn(self, "No bulk", "Load a bulk compound first (Tab Load)."); return
        self._save_refs()
        stoich = self._parse_stoich()
        if not stoich:
            comp = self.state.bulk.composition.reduced_composition
            stoich = {str(el): float(comp[el]) for el in comp}
        elif not self._stoich_ok(stoich):
            return
        missing = [el for el in stoich if el not in self.state.ref_elemental]
        if missing:
            self.warn(self, "Missing μ°",
                      f"No reference for: {', '.join(missing)}. Compute μ° first."); return
        self.state.busy(True)
        self.b_form_calc.setEnabled(False)
        self.fworker = FormationEnergyWorker(self.state.bulk, stoich,
                                             dict(self.state.ref_elemental), self.s)
        label = self.fworker.label
        self.state.progress(0, 1, f"Relaxing bulk compound ({label})…")
        # an E_form computed for a bulk that has been replaced meanwhile is dropped
        tok = self.state.track_job(self.fworker, f"bulk relaxation ({label})")
        self.fworker.progress.connect(
            lambda d, t, l: self.state.is_current(tok) and self.state.progress(d, t, l))
        self.fworker.message.connect(lambda m: self.state.is_current(tok) and self.info(m))
        self.fworker.error.connect(
            lambda e: self.state.is_current(tok) and self.warn(self, "Bulk relaxation", e))
        self.fworker.done.connect(lambda d: self._form_done(d, stoich, tok))
        self.fworker.finished.connect(self._form_finished)
        self.fworker.start()

    def _form_finished(self):
        self.state.busy(False)
        self.b_form_calc.setEnabled(True)

    def _form_done(self, d, stoich, token=None):
        if not self.state.is_current(token):
            self.info("The bulk relaxation for the previous structure was discarded.")
            return
        e_pa = d.get("energy_per_atom_ev")
        e_form = d.get("e_form_per_atom_ev")
        n_fu = sum(stoich.values()) or 1
        label = d.get("label") or getattr(self.s, "backend", "uma")
        conv = "" if d.get("converged") else " (not fully converged)"
        bulk_src = f"relaxed, {label}{conv}"
        if e_pa is not None:
            self.e_comp.setValue(e_pa * n_fu)
            self.state.ref_compound_per_atom = e_pa
            self.state.ref_compound_source = bulk_src
        self.state.ref_formation_per_atom = e_form
        self.state.ref_formation_source = formation_source(
            bulk_src, mu_source(self.state, stoich))
        self.state.sig.refsChanged.emit()
        self.form_lbl.setText(self._form_text())
        self.info(f"Relaxed bulk + formation energy = {e_form:.4f} eV/atom ({label}).")
