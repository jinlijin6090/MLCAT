"""Tab ④ Optimize — relax slabs with UMA / EMT / MACE / xTB / OCP, or generate VASP inputs."""
from __future__ import annotations

from collections import Counter

from PySide6 import QtWidgets, QtCore

from ..workers import RelaxWorker, short_error, backend_label
from ..settings import UMA_MODELS, TASKS
from .base import BaseTab, force_field_of, force_field_detail

#: Optimize-table columns (0 = tick box)
_COLS = ["✓", "Miller", "term/top", "#atoms", "converged", "E (eV)", "fmax", "steps",
         "force field", "note"]
_COL_CONV, _COL_FF, _COL_NOTE = 4, 8, 9

#: backends that are machine-learned force fields (EMT and xTB are not)
_MLFF_BACKENDS = ("uma", "mlff", "mace", "ocp")


def _is_mlff(res) -> bool:
    b = str(res.get("backend") or "").lower()
    if b:
        return b in _MLFF_BACKENDS
    return force_field_of(res).split(":", 1)[0].split("/", 1)[0] not in ("emt", "xtb")


def last_attempt_note(res) -> str:
    """Note for a relaxation kept after a later attempt failed or was cancelled
    (see ``AppState.set_relaxed``), else ""."""
    last = (res or {}).get("last_attempt")
    if not isinstance(last, dict) or (res or {}).get("energy_ev") is None:
        return ""
    what = "cancelled" if last.get("error") == "cancelled" else "failed"
    return f"last attempt ({last.get('force_field') or '?'}) {what}; earlier result kept"


def _geometry_note(res) -> str:
    """GEOMETRY.txt text for a slab written from its relaxed geometry ("MLFF"
    only for machine-learned force fields, not for EMT / xTB)."""
    src = force_field_of(res) or "?"
    mlff = _is_mlff(res)
    fmax = res.get("fmax_final")
    head = ("MLFF pre-optimised" if mlff else "Pre-optimised") + f" geometry ({src})."
    energy = (f"{'MLFF' if mlff else src} energy {res.get('energy_ev', float('nan')):.4f} eV"
              + (f", final fmax {fmax:.3f} eV/A" if fmax is not None else "")
              + ("." if res.get("converged") else
                 " - relaxation NOT converged (stopped at the step limit)."))
    return head + "\n" + energy


class OptimizeTab(BaseTab):
    def __init__(self, state, settings, parent=None):
        super().__init__(state, settings, parent)
        self._syncing = True            # no write-back to Settings while building
        root = QtWidgets.QVBoxLayout(self)

        # ── backend bar ──
        bar = QtWidgets.QHBoxLayout(); root.addLayout(bar)
        bar.addWidget(QtWidgets.QLabel("Backend:"))
        self.backend = QtWidgets.QComboBox()
        self.backend.addItems(["UMA (MLFF)", "EMT", "MACE", "xTB",
                               "OCP checkpoint", "DFT (VASP files)"])
        self._backend_codes = ["uma", "emt", "mace", "xtb", "ocp", "dft"]
        self.backend.currentIndexChanged.connect(self._backend_changed)
        bar.addWidget(self.backend)

        self.model = QtWidgets.QComboBox(); self.model.addItems(UMA_MODELS)
        if self.s.model_name and self.model.findText(self.s.model_name) < 0:
            self.model.addItem(self.s.model_name)    # persisted custom/local checkpoint
        self.model.setCurrentText(self.s.model_name)
        self.task = QtWidgets.QComboBox(); self.task.addItems(TASKS)
        self.task.setCurrentText(self.s.task_name)
        self._model_lbl = QtWidgets.QLabel("model:"); self._task_lbl = QtWidgets.QLabel("task:")
        bar.addWidget(self._model_lbl); bar.addWidget(self.model)
        bar.addWidget(self._task_lbl); bar.addWidget(self.task)

        self.ckpt = QtWidgets.QLineEdit(self.s.ocp_checkpoint)
        self.ckpt.setPlaceholderText("path to .pt checkpoint"); self.ckpt.setVisible(False)
        bar.addWidget(self.ckpt, 1)
        bar.addStretch(1)

        # ── selection buttons ──
        sel = QtWidgets.QHBoxLayout(); root.addLayout(sel)
        b_all = QtWidgets.QPushButton("Select all"); b_all.clicked.connect(lambda: self._check_all(True))
        b_none = QtWidgets.QPushButton("Select none"); b_none.clicked.connect(lambda: self._check_all(False))
        sel.addWidget(b_all); sel.addWidget(b_none); sel.addStretch(1)
        self.run_btn = QtWidgets.QPushButton("Relax selected"); self.run_btn.clicked.connect(self._run)
        sel.addWidget(self.run_btn)
        self.stop_btn = QtWidgets.QPushButton("Stop"); self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._stop)
        sel.addWidget(self.stop_btn)
        self.export_btn = QtWidgets.QPushButton("Export job…")
        self.export_btn.setToolTip("Package selected slabs + a run script + SLURM script for a server")
        self.export_btn.clicked.connect(self._export_job)
        sel.addWidget(self.export_btn)

        # progress is shown in the shared bottom status bar (see AppState.progress)

        # ── table ──
        self.table = QtWidgets.QTableWidget(0, len(_COLS))
        self.table.setHorizontalHeaderLabels(_COLS)
        self.table.horizontalHeaderItem(_COL_FF).setToolTip(
            "Force field the slab was relaxed with: backend, model and (UMA) task.\n"
            "Surface energies combine only slabs relaxed with the same force field.")
        self.table.horizontalHeader().setStretchLastSection(True)
        root.addWidget(self.table, 1)

        self.state.sig.slabsChanged.connect(self._refresh_table)
        self.state.sig.relaxedChanged.connect(self._refresh_table)

        # reflect the persisted backend choice (after run_btn exists)
        self._settings_backend = getattr(self.s, "backend", "uma")
        if self._settings_backend in self._backend_codes:
            self.backend.setCurrentIndex(self._backend_codes.index(self._settings_backend))
        self._backend_changed(self.backend.currentIndex())

        # the controls ARE the current backend/model/task: every change is written
        # to the shared Settings at once (header chip, References tab and the next
        # relaxation all use the same values)
        self.model.currentTextChanged.connect(self._controls_changed)
        self.task.currentTextChanged.connect(self._controls_changed)
        self.ckpt.editingFinished.connect(self._controls_changed)
        self._syncing = False

    def _backend_changed(self, idx):
        code = self._backend_codes[idx]
        for w in (self.model, self.task, self._model_lbl, self._task_lbl):
            w.setVisible(code == "uma")
        self.ckpt.setVisible(code == "ocp")
        self.run_btn.setText("Generate VASP files" if code == "dft" else "Relax selected")
        self._controls_changed()

    def _controls_changed(self, *_):
        """Write the backend/model/task controls into the shared Settings."""
        if self._syncing:
            return
        code = self._backend_codes[self.backend.currentIndex()]
        changed = False
        if code != "dft" and getattr(self.s, "backend", "uma") != code:
            self.s.backend = code; changed = True
        if code != "dft":
            self._settings_backend = code
        for attr, val in (("model_name", self.model.currentText()),
                          ("task_name", self.task.currentText()),
                          ("ocp_checkpoint", self.ckpt.text().strip())):
            if (val or attr == "ocp_checkpoint") and getattr(self.s, attr) != val:
                setattr(self.s, attr, val); changed = True
        if changed:
            self.state.sig.settingsChanged.emit()

    def sync_from_settings(self):
        """Mirror the shared Settings (after the Settings dialog) in the controls."""
        self._syncing = True
        try:
            b = getattr(self.s, "backend", "uma")
            cur = self._backend_codes[self.backend.currentIndex()]
            # keep a 'DFT (VASP files)' selection unless the backend itself changed
            if b in self._backend_codes and not (cur == "dft" and b == self._settings_backend):
                self.backend.setCurrentIndex(self._backend_codes.index(b))
            self._settings_backend = b
            if self.s.model_name and self.model.findText(self.s.model_name) < 0:
                self.model.addItem(self.s.model_name)
            self.model.setCurrentText(self.s.model_name)
            self.task.setCurrentText(self.s.task_name)
            self.ckpt.setText(self.s.ocp_checkpoint)
            self._backend_changed(self.backend.currentIndex())
        finally:
            self._syncing = False

    def _check_all(self, val):
        for r in range(self.table.rowCount()):
            it = self.table.item(r, 0)
            if it:
                it.setCheckState(QtCore.Qt.Checked if val else QtCore.Qt.Unchecked)

    def _selected_uids(self):
        uids = []
        for r in range(self.table.rowCount()):
            it = self.table.item(r, 0)
            if it and it.checkState() == QtCore.Qt.Checked:
                uids.append(it.data(QtCore.Qt.UserRole))
        return uids

    def _run(self):
        uids = self._selected_uids()
        if not uids:
            self.warn(self, "Nothing selected", "Tick at least one slab."); return
        slab_by_uid = {s["uid"]: s for s in self.state.slabs}
        jobs = [(u, slab_by_uid[u]) for u in uids if u in slab_by_uid]

        code = self._backend_codes[self.backend.currentIndex()]
        if code == "dft":  # DFT file generation
            self._gen_vasp(jobs); return

        # sync settings from controls (normally already done on every change)
        self._controls_changed()
        if code == "ocp" and not self.s.ocp_checkpoint:
            self.warn(self, "No checkpoint", "Enter a .pt checkpoint path."); return
        if not self._confirm_replace_other_ff(jobs, backend_label(self.s)):
            self.info("Relaxation not started.")
            return

        # the worker relaxes the whole batch with a SNAPSHOT of the settings; the
        # force-field controls stay locked until it has finished
        self.worker = RelaxWorker(jobs, self.s)
        label = self.worker.label
        tok = self.state.track_job(self.worker,
                                   f"relaxation of {len(jobs)} slab(s) with {label}",
                                   slabs=True)
        self._set_running(True)
        self.state.busy(True)
        self.state.progress(0, len(jobs), f"Relaxing ({label})…")
        kept = []        # slabs whose earlier relaxation survived a failed attempt
        # results / messages of a batch whose structure, project or slabs have
        # been replaced meanwhile (token no longer current) are dropped
        self.worker.progress.connect(
            lambda d, t, l: self.state.is_current(tok)
            and self.state.progress(d, t, f"Relaxing {' '.join(str(l).split())} ({label})"))
        self.worker.item_done.connect(
            lambda uid, res: self._store_result(uid, res, tok, kept))
        self.worker.message.connect(
            lambda m: self.state.is_current(tok) and self.info(m))
        self.worker.error.connect(lambda e: self.warn(self, "Relax error", e))
        self.worker.done.connect(lambda summary: self._on_done(summary, tok, kept))
        self.worker.finished.connect(lambda: (self.state.busy(False),
                                              self._set_running(False)))
        self.worker.start()

    def _store_result(self, uid, res, token, kept):
        """Store one slab's result; note when a failed / cancelled attempt left the
        slab's earlier relaxation in place (``AppState.set_relaxed``)."""
        had = (self.state.relaxed.get(uid) or {}).get("energy_ev") is not None
        if (self.state.set_relaxed(uid, res, token=token) and had
                and (res or {}).get("energy_ev") is None):
            kept.append(uid)

    def _confirm_replace_other_ff(self, jobs, label) -> bool:
        """Ask before relaxing slabs that already hold a relaxation from another
        force field: a successful new relaxation replaces it (a failed one never
        does)."""
        others = Counter()
        for uid, _sd in jobs:
            r = self.state.relaxed.get(uid) or {}
            if r.get("energy_ev") is not None and force_field_of(r) != label:
                others[force_field_of(r)] += 1
        if not others:
            return True
        n = sum(others.values())
        ans = QtWidgets.QMessageBox.question(
            self, "Replace earlier relaxations?",
            f"{n} of the {len(jobs)} selected slab(s) already have a relaxation with "
            f"another force field ({', '.join(sorted(others))}).\n\n"
            f"Relaxing them with {label} replaces those results; a slab whose new "
            f"relaxation fails or is stopped keeps its earlier one. Continue?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No)
        return ans != QtWidgets.QMessageBox.No

    def _set_running(self, on: bool):
        """Lock the force-field controls (and the run / export buttons) while a
        batch runs, so what is shown is what the batch uses."""
        self.run_btn.setEnabled(not on)
        self.stop_btn.setEnabled(on)
        for w in (self.backend, self.model, self.task, self.ckpt, self.export_btn):
            w.setEnabled(not on)

    def _stop(self):
        if getattr(self, "worker", None):
            self.worker.stop()

    def _export_job(self):
        uids = self._selected_uids()
        if not uids:
            self.warn(self, "Nothing selected", "Tick slabs to include in the server job."); return
        slab_by_uid = {s["uid"]: s for s in self.state.slabs}
        structs = []
        for u in uids:
            sd = slab_by_uid.get(u)
            if not sd:
                continue
            atoms = sd.get("atoms")
            if atoms is None and sd.get("slab") is not None:
                from pymatgen.io.ase import AseAtomsAdaptor
                atoms = AseAtomsAdaptor().get_atoms(sd["slab"])
            if atoms is not None:
                structs.append((sd.get("label", u), atoms))
        if not structs:
            self.warn(self, "No structures", "Selected slabs have no atoms."); return
        code = self._backend_codes[self.backend.currentIndex()]
        if code == "dft":
            self.warn(self, "Backend", "Pick an MLIP backend (not DFT files) for a server job."); return
        self._controls_changed()
        if code == "ocp" and not self.s.ocp_checkpoint:
            self.warn(self, "No checkpoint",
                      "Enter a .pt checkpoint path for the OCP server job."); return
        from ..batch_dialog import SlurmDialog
        opts = SlurmDialog.get(self.s, len(structs), self)
        if opts is None:
            return
        out = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose an (empty) folder for the job package", self.s.last_dir)
        if not out:
            return
        try:
            from mlcat.core import batch
            batch.write_job_package(
                out, structs, backend=self.s.backend, model=self.s.model_name,
                task=self.s.task_name, fmax=self.s.fmax, steps=self.s.max_steps,
                models_dir=self.s.resolved_models_dir(),
                mace_model=getattr(self.s, "mace_model", "medium"),
                mace_device=getattr(self.s, "mace_device", "cpu"),
                xtb_method=getattr(self.s, "xtb_method", "GFN2-xTB"),
                ocp_checkpoint=getattr(self.s, "ocp_checkpoint", ""), slurm=opts)
            QtWidgets.QMessageBox.information(
                self, "Job package ready",
                f"Wrote {len(structs)} structures + mlcat_job.py + submit.slurm to:\n{out}\n\n"
                "Copy the folder to your server and run:  sbatch submit.slurm")
            self.info(f"Job package written to {out}")
        except Exception as e:
            self.warn(self, "Export failed", str(e))

    def _on_done(self, summary=None, token=None, kept=None):
        """Report the batch outcome: status line + (if any failed) one message box
        listing the reasons, so a missing model / environment is never silent.
        ``kept``: slabs whose earlier relaxation was kept after a failed or
        cancelled attempt."""
        if not self.state.is_current(token):
            self.info("A relaxation batch was stopped (another structure or project was "
                      "loaded, or its slabs were cleared); its results were discarded.")
            return
        s = summary or {}
        n_total, n_ok = s.get("n_total", 0), s.get("n_ok", 0)
        failed = list(s.get("failed") or [])
        n_unconv = len(s.get("unconverged") or [])
        n_kept = len(kept or [])
        if s.get("stopped"):
            msg = f"Relaxation stopped by user — {n_ok} of {n_total} slab(s) relaxed"
            msg += f", {len(failed)} failed." if failed else "."
        elif failed:
            msg = (f"Relaxation finished — {n_ok} of {n_total} slab(s) relaxed, "
                   f"{len(failed)} failed (reasons in the 'note' column).")
        else:
            msg = f"Relaxation complete — {n_ok} slab(s) relaxed."
        if n_kept:
            msg += (f" {n_kept} slab(s) keep their earlier relaxation (the new attempt "
                    f"failed or was stopped; see the 'note' column).")
        if n_unconv:
            msg += (f" {n_unconv} of them did not reach fmax within the step limit "
                    f"(✗ in 'converged'; raise Max steps in Settings) — their surface "
                    f"energies are flagged and left out of the Wulff shape.")
        self.info(msg)
        if failed:
            text = self._failure_text(failed, n_total)
            if n_kept:
                text += (f"\n\nSlabs that already had a relaxation keep it ({n_kept} "
                         f"slab(s)): a failed attempt overwrites nothing.")
            self.warn(self, "Relaxation failed" if n_ok == 0 else "Some relaxations failed",
                      text)

    @staticmethod
    def _failure_text(failed, n_total) -> str:
        groups = {}
        for label, reason in failed:
            groups.setdefault(reason, []).append(label)
        lines = [f"{len(failed)} of {n_total} slab(s) could not be relaxed.", ""]
        for reason, labels in list(groups.items())[:4]:
            shown = "; ".join(" ".join(str(l).split()) for l in labels[:3])
            more = f" (+{len(labels) - 3} more)" if len(labels) > 3 else ""
            lines += [f"• {reason}", f"   slabs: {shown}{more}", ""]
        if len(groups) > 4:
            lines.append(f"… and {len(groups) - 4} other reason(s) — see the 'note' column.")
        return "\n".join(lines).rstrip()

    def _ask_vasp_geometry(self, n_relaxed: int, n_total: int):
        """'relaxed' | 'generated' | None (cancel): which geometry to write for the
        selected slabs that have a relaxed geometry (from the Optimize tab)."""
        box = QtWidgets.QMessageBox(self)
        box.setIcon(QtWidgets.QMessageBox.Question)
        box.setWindowTitle("Geometry for the VASP inputs")
        box.setText(f"{n_relaxed} of {n_total} selected slab(s) have a relaxed geometry "
                    f"(see the 'force field' column).")
        box.setInformativeText(
            "Write the relaxed geometries as DFT starting points (MLFF "
            "pre-optimisation: usually fewer DFT ionic steps), or the slabs as "
            "generated? Slabs without a relaxed geometry are written as generated; "
            "each slab folder gets a GEOMETRY.txt saying which geometry it holds.")
        b_rel = box.addButton("Relaxed", QtWidgets.QMessageBox.AcceptRole)
        b_gen = box.addButton("As generated", QtWidgets.QMessageBox.ActionRole)
        box.addButton(QtWidgets.QMessageBox.Cancel)
        box.setDefaultButton(b_rel)
        box.exec()
        clicked = box.clickedButton()
        box.deleteLater()
        if clicked is b_rel:
            return "relaxed"
        if clicked is b_gen:
            return "generated"
        return None

    def _gen_vasp(self, jobs):
        """Write VASP inputs for ``jobs`` [(uid, slab dict)] into a zip: the slabs
        as generated, or (on request) their relaxed geometries."""
        from mlcat.core.optimizer import generate_vasp_inputs
        relaxed = {}
        for uid, _sd in jobs:
            r = self.state.relaxed.get(uid) or {}
            if r.get("energy_ev") is not None and r.get("atoms") is not None:
                relaxed[uid] = r
        use_relaxed = False
        if relaxed:
            choice = self._ask_vasp_geometry(len(relaxed), len(jobs))
            if choice is None:
                return
            use_relaxed = (choice == "relaxed")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save VASP inputs ZIP", self.s.last_dir, "ZIP (*.zip)")
        if not path:
            return
        if not path.lower().endswith(".zip"):
            path += ".zip"
        entries, n_rel = [], 0
        for uid, sd in jobs:
            e = dict(sd)
            r = relaxed.get(uid) if use_relaxed else None
            if r is not None:
                e["atoms"] = r["atoms"]
                e["geometry_note"] = _geometry_note(r)
                n_rel += 1
            else:
                e["geometry_note"] = "Slab as generated (not relaxed)."
            entries.append(e)
        try:
            data = generate_vasp_inputs(entries)
            with open(path, "wb") as f:
                f.write(data)
            how = (f" ({n_rel} pre-optimised, {len(entries) - n_rel} as generated)"
                   if n_rel else "")
            self.info(f"Wrote VASP inputs for {len(entries)} slab(s) to {path}{how}")
        except Exception as e:
            self.warn(self, "VASP gen failed", str(e))

    def _refresh_table(self):
        # keep the user's ticks while the data stays the same (the table is rebuilt
        # after every relaxed slab); a new bulk / project starts unticked
        same = getattr(self, "_ticks_generation", None) == self.state.generation
        ticked = set(self._selected_uids()) if same else set()
        self._ticks_generation = self.state.generation
        rows = self.state.slabs
        self.table.setRowCount(len(rows))
        for r, sd in enumerate(rows):
            uid = sd["uid"]; h = sd["miller"]
            chk = QtWidgets.QTableWidgetItem()
            chk.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled)
            chk.setCheckState(QtCore.Qt.Checked if uid in ticked else QtCore.Qt.Unchecked)
            chk.setData(QtCore.Qt.UserRole, uid)
            self.table.setItem(r, 0, chk)
            res = self.state.relaxed.get(uid, {})
            e = res.get("energy_ev")
            err = res.get("error")
            cancelled = (err == "cancelled")
            if cancelled:
                conv, note = "—", "cancelled"
            elif res:
                conv = "✓" if res.get("converged") else "✗"
                if e is None:
                    note = short_error(err, 200) or "failed"
                elif not res.get("converged"):
                    note = "not converged (step limit)"
                else:
                    note = ""
            else:
                conv, note = "", ""
            kept_note = last_attempt_note(res)
            if kept_note:
                note = f"{note}; {kept_note}" if note else kept_note
            vals = [f"({h[0]} {h[1]} {h[2]})",
                    f"t{sd.get('index',0)}/{sd.get('top_element','')}",
                    str(len(sd["atoms"]) if sd.get("atoms") is not None else "?"),
                    conv,
                    (f"{e:.3f}" if e is not None else ""),
                    (f"{res.get('fmax_final'):.3f}" if res.get("fmax_final") is not None else ""),
                    (str(res.get("steps_taken")) if res.get("steps_taken") is not None else ""),
                    force_field_of(res),
                    note]
            for c, v in enumerate(vals, start=1):
                it = QtWidgets.QTableWidgetItem(v)
                if err and not cancelled and c in (_COL_CONV, _COL_NOTE):
                    it.setToolTip(str(err)[:2000])       # the full error text
                elif kept_note and c == _COL_NOTE:
                    last = res["last_attempt"]
                    it.setToolTip(f"Last attempt with {last.get('force_field') or '?'}: "
                                  f"{str(last.get('error') or '')[:2000]}\n"
                                  f"The result shown is the earlier relaxation "
                                  f"({force_field_of(res)}).")
                elif c == _COL_FF and res:
                    it.setToolTip(force_field_detail(res))
                self.table.setItem(r, c, it)
        # narrow columns fit their content, so the force field stays readable
        for c in range(_COL_NOTE):
            self.table.resizeColumnToContents(c)
