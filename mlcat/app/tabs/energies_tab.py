"""Tab ⑥ Energies — surface energy via Method 1 / 2 / 3."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from PySide6 import QtWidgets, QtCore

from mlcat.core import surface_energy as SE
from ..formulas import surface_energy_html, LiveFormulaWindow
from .base import (BaseTab, parse_stoich, stoich_text, stoich_mismatch,
                   force_field_of, force_field_detail, task_of,
                   mu_text, mu_source, UNRECORDED)

#: Energies-table columns
_COLS = ["method", "Miller", "force field", "γ (J/m²)", "γ (eV/Å²)", "note"]
#: tolerance (eV per formula unit) for "the bulk energy field holds the stored
#: bulk energy of the References tab" (the field shows 4 decimals)
_BULK_TOL = 2e-4


def _slab_identity(sd, res=None) -> dict:
    """Termination identity of a slab, stored in a result's metadata so rows of
    the same facet (different terminations / thicknesses) can be told apart."""
    return {"termination": str(sd.get("top_element") or ""),
            "composition": str(sd.get("composition") or ""),
            "shift": round(float(sd.get("shift", 0.0)), 4),
            "term_index": int(sd.get("index", 0)),
            "n_atoms": (res or {}).get("n_atoms"),
            "thickness": sd.get("thickness"),
            "force_field": force_field_of(res),
            "task": task_of(res),
            "model": str((res or {}).get("model") or ""),
            # False: no symmetric termination exists for this facet; γ = ΔE/2A is
            # then the mean of its two (different) surfaces
            "symmetric": sd.get("symmetric")}


def _positive(g) -> bool:
    try:
        return math.isfinite(float(g)) and float(g) > 0
    except (TypeError, ValueError):
        return False


def _asym_note(results) -> str:
    """Status text for results from asymmetric slabs (a facet without symmetric
    terminations): ΔE/2A is the mean of the slab's two different surfaces."""
    bad = [r for r in results if (r.metadata or {}).get("symmetric") is False]
    if not bad:
        return ""
    facets = ", ".join(sorted({_mil(r.miller) for r in bad}))
    return (f" {len(bad)} result(s) from asymmetric slabs ({facets}: no symmetric "
            f"termination): γ is the mean of their two surfaces (flagged in the note column).")


def _nonpositive_note(results, hint) -> str:
    """Status text for results with γ ≤ 0 (or not finite): the Wulff construction
    cannot use them, and for Methods 1/2 they mean the references do not fit the
    slab energies."""
    bad = [r for r in results if not _positive(r.energy_j_m2)]
    if not bad:
        return ""
    facets = ", ".join(sorted({_mil(r.miller) for r in bad}))
    return (f" {len(bad)} result(s) with γ ≤ 0 ({facets}; flagged in the note column, "
            f"left out of the Wulff shape): {hint}")


def _flag_relaxation(r, converged_flags) -> None:
    """Fold the convergence of the slab relaxation(s) behind a surface-energy
    result into it: ``metadata["relax_converged"]`` and ``converged`` (a result
    from a relaxation stopped at the step limit is not converged, so the Wulff
    construction leaves it out)."""
    flags = [bool(c) for c in converged_flags]
    ok = all(flags)
    r.metadata["relax_converged"] = ok
    if not ok:
        r.metadata["n_relax_unconverged"] = sum(1 for c in flags if not c)
    r.converged = bool(r.converged) and ok


def _unconverged_note(results) -> str:
    n = sum(1 for r in results if (r.metadata or {}).get("relax_converged") is False)
    return (f" {n} of them from slab relaxations that hit the step limit (flagged in "
            f"the note column; the Wulff shape leaves them out)." if n else "")


def _mil(h) -> str:
    return f"({h[0]} {h[1]} {h[2]})"


def termination_note(r) -> str:
    """Short description of a SurfaceEnergyResult: fit quality (Method 3),
    top layer, slab composition and atom count(s), plus why it is not converged."""
    md = r.metadata or {}
    parts = []
    if "r2" in md:
        parts.append(f"R²={md['r2']:.3f}")
    if md.get("termination"):
        parts.append(f"top={md['termination']}")
    if md.get("composition"):
        parts.append(str(md["composition"]))
    if md.get("n_atoms"):
        parts.append(f"N={md['n_atoms']}")
    elif md.get("n_atoms_list"):
        ns = [int(n) for n in md["n_atoms_list"]]
        parts.append(f"N={min(ns)}–{max(ns)}")
    if md.get("normalizing_element"):                   # Method 1: λ = a_n / x_n
        parts.append(f"n={md['normalizing_element']}")
    note = " · ".join(parts)
    if md.get("relax_converged") is False:
        n_bad = md.get("n_relax_unconverged")
        note += (f" (not converged: {n_bad} slab relaxation(s) hit the step limit)"
                 if n_bad and "n_atoms_list" in md
                 else " (not converged: slab relaxation hit the step limit)")
    elif not r.converged:
        note += " (not converged: R² below the minimum)" if "r2" in md else " (not converged)"
    if not _positive(r.energy_j_m2):
        note += (" (γ ≤ 0: not used for Wulff)" if "r2" in md else
                 " (γ ≤ 0: check the references; not used for Wulff)")
    if md.get("symmetric") is False:
        note += " (asymmetric slab: γ is the mean of its two surfaces)"
    return note


class EnergiesTab(BaseTab):
    def __init__(self, state, settings, parent=None):
        super().__init__(state, settings, parent)
        root = QtWidgets.QVBoxLayout(self)

        # ── shared inputs ──
        form = QtWidgets.QFormLayout(); root.addLayout(form)
        self.ff = QtWidgets.QComboBox()
        self.ff.setToolTip(
            "Surface energies combine only slabs relaxed with ONE force field\n"
            "(backend, model and UMA task). When slabs were relaxed with several\n"
            "(e.g. task oc20 and omat, or EMT and UMA), choose which ones to use;\n"
            "the others are left out.")
        form.addRow("Slabs relaxed with:", self.ff)
        self.stoich = QtWidgets.QLineEdit(); self.stoich.setPlaceholderText("Pd=1, Zn=1")
        self.stoich.setToolTip(
            "Composition of the bulk formula unit. Method 1 normalises by the LAST\n"
            "element listed (n: λ = a_n / x_n formula units; the other elements'\n"
            "excess is referenced to their μ°). For a non-stoichiometric slab γ\n"
            "depends on that choice: reorder the list (e.g. 'Pd=1, In=1' instead of\n"
            "'In=1, Pd=1') to normalise by the other element. The note column shows n.")
        form.addRow("Bulk stoichiometry:", self.stoich)
        self.e_comp = QtWidgets.QDoubleSpinBox(); self.e_comp.setRange(-1e5, 1e5); self.e_comp.setDecimals(4)
        form.addRow("Bulk energy per f.u. (eV):", self.e_comp)
        self.refs_lbl = QtWidgets.QLabel("μ°: —    E_form: —")
        self.refs_lbl.setWordWrap(True)
        form.addRow("References:", self.refs_lbl)
        self.minr2 = QtWidgets.QDoubleSpinBox(); self.minr2.setRange(0, 1); self.minr2.setValue(0.90); self.minr2.setSingleStep(0.01)
        form.addRow("Method 3 min R²:", self.minr2)

        # ── buttons ──
        br = QtWidgets.QHBoxLayout(); root.addLayout(br)
        b1 = QtWidgets.QPushButton("Compute Method 1"); b1.clicked.connect(self._m1)
        b2 = QtWidgets.QPushButton("Compute Method 2"); b2.clicked.connect(self._m2)
        b3 = QtWidgets.QPushButton("Compute Method 3 (direct)"); b3.clicked.connect(self._m3)
        bf = QtWidgets.QPushButton("📐 Formulas"); bf.clicked.connect(self._formulas)
        br.addWidget(b1); br.addWidget(b2); br.addWidget(b3); br.addStretch(1); br.addWidget(bf)

        # ── results table ──
        self.table = QtWidgets.QTableWidget(0, len(_COLS))
        self.table.setHorizontalHeaderLabels(_COLS)
        self.table.horizontalHeader().setStretchLastSection(True)
        root.addWidget(self.table, 1)

        self._seen_bulk = None          # bulk the inputs above were filled for
        self._last_ref_comp = None      # last state.ref_compound_per_atom copied into e_comp
        self.state.sig.bulkChanged.connect(self._on_bulk_changed)
        self.state.sig.refsChanged.connect(self._sync_refs)
        self.state.sig.energiesChanged.connect(self._refresh_table)
        self.state.sig.relaxedChanged.connect(self._refresh_ff)
        self.state.sig.slabsChanged.connect(self._refresh_ff)
        self._refresh_ff()

    # ── helpers ──
    def _on_bulk_changed(self):
        """A NEW bulk makes the stoichiometry / bulk energy typed for the previous
        one stale: rewrite them from the new bulk and the session state."""
        bulk = self.state.bulk
        if bulk is not self._seen_bulk:
            self._seen_bulk = bulk
            self.stoich.setText(stoich_text(bulk) if bulk is not None else "")
            stoich = self._parse_stoich()
            rc = self.state.ref_compound_per_atom
            self.e_comp.setValue(rc * sum(stoich.values()) if (rc is not None and stoich) else 0.0)
            self._last_ref_comp = rc
        self._sync_refs()

    def _sync_refs(self):
        if self.state.bulk is not None and not self.stoich.text().strip():
            self.stoich.setText(stoich_text(self.state.bulk))
        # follow the bulk energy from the References tab whenever it CHANGES there
        # (e.g. recomputed with another backend); a value typed here stays until then
        rc = self.state.ref_compound_per_atom
        if rc is not None and rc != self._last_ref_comp:
            stoich = self._parse_stoich()
            if stoich:
                self.e_comp.setValue(rc * sum(stoich.values()))
        self._last_ref_comp = rc
        st = self.state
        mu = ", ".join(f"{k}={v:.3f}" for k, v in st.ref_elemental.items()) or "—"
        mu_src = mu_source(st)
        if st.ref_formation_per_atom is not None:
            ef = f"{st.ref_formation_per_atom:.4f}"
            ef_src = st.ref_formation_source or UNRECORDED
        else:
            ef, ef_src = "—", ""
        self.refs_lbl.setText(f"μ°: {mu}" + (f" [{mu_src}]" if mu_src else "")
                              + f"    E_form: {ef}" + (f" [{ef_src}]" if ef_src else ""))
        bulk = ("—" if st.ref_compound_per_atom is None else
                f"{st.ref_compound_per_atom:.4f} eV/atom [{st.ref_compound_source or UNRECORDED}]")
        self.refs_lbl.setToolTip(
            "Where the references come from (⑤ References; saved with the project and "
            "written to the CSV):\n"
            f"μ°: {mu_text(st) or '—'} eV/atom [{mu_src or '—'}]\n"
            f"bulk energy: {bulk}\n"
            f"E_form: {ef} eV/atom" + (f" [{ef_src}]" if ef_src else ""))

    def _bulk_source(self, stoich) -> str:
        """Source of the bulk energy per f.u. in this tab's field: the References
        tab's stored value (with its source) unless another value was typed here."""
        rc = self.state.ref_compound_per_atom
        n = sum(stoich.values())
        if rc is not None and n and abs(self.e_comp.value() - rc * n) <= _BULK_TOL:
            return self.state.ref_compound_source or UNRECORDED
        return "typed"

    def _parse_stoich(self):
        return parse_stoich(self.stoich.text())

    def _relaxed_items(self):
        """Yield (slab_dict, result) for relaxed slabs with valid energy."""
        by_uid = {s["uid"]: s for s in self.state.slabs}
        for uid, res in self.state.relaxed.items():
            if res.get("energy_ev") is None or uid not in by_uid:
                continue
            sd = by_uid[uid]
            if sd.get("slab") is None:
                continue
            yield sd, res

    # ── force field of the slabs used ──
    def _ff_counts(self) -> Counter:
        return Counter(force_field_of(res) for _sd, res in self._relaxed_items())

    def _refresh_ff(self):
        """List the force fields the relaxed slabs come from; keep the choice while
        it is still available, else take the one with the most slabs."""
        counts = self._ff_counts()
        details = {}
        for _sd, res in self._relaxed_items():
            details.setdefault(force_field_of(res), force_field_detail(res))
        cur = self.ff.currentData()
        self.ff.blockSignals(True)
        self.ff.clear()
        if not counts:
            self.ff.addItem("(no relaxed slabs yet)", None)
            self.ff.setEnabled(False)
        else:
            for name, n in counts.most_common():
                self.ff.addItem(f"{name}  ({n} slab{'s' if n != 1 else ''})", name)
                self.ff.setItemData(self.ff.count() - 1, details.get(name, name),
                                    QtCore.Qt.ToolTipRole)
            idx = self.ff.findData(cur) if cur in counts else 0
            self.ff.setCurrentIndex(max(idx, 0))
            self.ff.setEnabled(len(counts) > 1)
        self.ff.blockSignals(False)

    def selected_force_field(self):
        return self.ff.currentData()

    def _items_for_ff(self):
        """(items of the chosen force field, its name, {other force field: n slabs})."""
        self._refresh_ff()
        ff = self.selected_force_field()
        items, others = [], Counter()
        for sd, res in self._relaxed_items():
            name = force_field_of(res)
            if name == ff:
                items.append((sd, res))
            else:
                others[name] += 1
        return items, ff, others

    @staticmethod
    def _ff_note(ff, others) -> str:
        if not ff:
            return ""
        note = f" Slabs relaxed with {ff}."
        if others:
            n = sum(others.values())
            note += (f" {n} slab(s) relaxed with another force field "
                     f"({', '.join(sorted(others))}) were not used — choose it under "
                     f"'Slabs relaxed with' to compute those.")
        return note

    def _formulas(self):
        if getattr(self, "_fwin", None) is None:
            self._fwin = LiveFormulaWindow(
                self, "Surface-energy methods — live",
                lambda: surface_energy_html(self.state),
                signals=(self.state.sig.energiesChanged,
                         self.state.sig.refsChanged,
                         self.state.sig.relaxedChanged,
                         self.state.sig.bulkChanged))
        self._fwin.refresh()
        self._fwin.show()
        self._fwin.raise_()
        self._fwin.activateWindow()

    # ── methods ──
    def _m1(self):
        stoich = self._parse_stoich()
        refs = self.state.ref_elemental
        if not stoich or not refs:
            self.warn(self, "Inputs", "Need stoichiometry and elemental μ° (Tab References)."); return
        bad = stoich_mismatch(stoich, self.state.bulk)
        if bad:
            self.warn(self, "Stoichiometry",
                      f"The bulk stoichiometry '{self.stoich.text()}' does not match the "
                      f"loaded bulk {self.state.bulk_label}: {bad}.\n\n"
                      f"Use e.g. '{stoich_text(self.state.bulk)}' (and the bulk energy per "
                      f"that formula unit)."); return
        items, ff, others = self._items_for_ff()
        e_fu = self.e_comp.value()
        # the references used, with where they came from (metadata -> formula
        # window, project file, CSV 'references' column)
        ref_txt = (f"μ° {mu_text(self.state, stoich)} eV/atom "
                   f"[{mu_source(self.state, stoich) or UNRECORDED}]; "
                   f"E_bulk {e_fu:.4f} eV/f.u. [{self._bulk_source(stoich)}]")
        out = []
        for sd, res in items:
            try:
                r = SE.calc_surface_energy_method1(
                    sd["slab"], res["energy_ev"], e_fu, stoich, refs,
                    area_ang2=res.get("area_ang2"), miller=sd["miller"])
                r.metadata.update(_slab_identity(sd, res))
                r.metadata["references"] = ref_txt
                _flag_relaxation(r, [res.get("converged")])
                out.append(r)
            except Exception as e:
                self.info(f"M1 {sd['miller']} skipped: {e}")
        self.state.set_energies("method1", out)
        self.info(f"Method 1: {len(out)} slab result(s)." + _unconverged_note(out)
                  + _nonpositive_note(out, "check that the references (⑤) match the slab "
                                           "force field and the bulk energy field.")
                  + _asym_note(out) + self._ff_note(ff, others))

    def _m2(self):
        refs = self.state.ref_elemental
        ef = self.state.ref_formation_per_atom
        if not refs or ef is None:
            self.warn(self, "Inputs", "Need μ° and E_form (Tab References)."); return
        items, ff, others = self._items_for_ff()
        els = ([str(e) for e in self.state.bulk.composition.elements]
               if self.state.bulk is not None else None)
        ref_txt = (f"μ° {mu_text(self.state, els)} eV/atom "
                   f"[{mu_source(self.state, els) or UNRECORDED}]; "
                   f"E_form {ef:.4f} eV/atom [{self.state.ref_formation_source or UNRECORDED}]")
        out = []
        for sd, res in items:
            try:
                r = SE.calc_surface_energy_method2(
                    sd["slab"], res["energy_ev"], refs, ef,
                    area_ang2=res.get("area_ang2"), miller=sd["miller"])
                r.metadata.update(_slab_identity(sd, res))
                r.metadata["references"] = ref_txt
                _flag_relaxation(r, [res.get("converged")])
                out.append(r)
            except Exception as e:
                self.info(f"M2 {sd['miller']} skipped: {e}")
        self.state.set_energies("method2", out)
        self.info(f"Method 2: {len(out)} slab result(s)." + _unconverged_note(out)
                  + _nonpositive_note(out, "check that the references (⑤) match the slab "
                                           "force field.")
                  + _asym_note(out) + self._ff_note(ff, others))

    def _m3(self):
        # group by a STABLE termination identity (miller, shift, index, top, comp)
        # and the force field, so a thickness series for the SAME facet +
        # termination is fit together and two distinct terminations of one facet
        # (or two force fields) are NEVER mixed into one line.
        items, ff, others = self._items_for_ff()
        groups = defaultdict(list)   # key -> list of (N, E, area, relax converged)
        models = {}                  # key -> model (OCP: checkpoint path) of the series
        symm = {}                    # key -> slab symmetry of the series
        for sd, res in items:
            n = res.get("n_atoms"); e = res.get("energy_ev"); a = res.get("area_ang2")
            if n and a:
                hkl = tuple(int(x) for x in sd["miller"])
                key = (hkl, round(float(sd.get("shift", 0.0)), 3),
                       int(sd.get("index", 0)), str(sd.get("top_element", "")),
                       str(sd.get("composition", "")), force_field_of(res),
                       task_of(res))
                groups[key].append((n, e, a, bool(res.get("converged"))))
                models.setdefault(key, str(res.get("model") or ""))
                symm.setdefault(key, sd.get("symmetric"))
        # Symmetric but NON-stoichiometric terminations change their reduced
        # composition with thickness, so each thickness lands in its own group.
        # The reference-free fit E = a·N + b assumes a fixed composition and cannot
        # be applied to them: say so instead of asking for more thicknesses.
        comps_by_term = defaultdict(set)
        for key in groups:
            comps_by_term[_term(key)].add(key[4])
        out = []
        skipped = {}     # termination -> (reason code, detail)
        for key, pts in groups.items():
            hkl, shift, idx, top, comp, g_ff, g_task = key
            ns = [p[0] for p in pts]; es = [p[1] for p in pts]
            if len(set(ns)) < 2:
                comps = comps_by_term[_term(key)]
                if len(comps) > 1:
                    skipped[_term(key)] = ("composition", ", ".join(sorted(comps)))
                else:
                    skipped.setdefault(_term(key), ("series", len(set(ns))))
                continue
            area = pts[0][2]
            try:
                r = SE.calc_surface_energy_method3_direct(
                    ns, es, area, miller=hkl, min_r2=self.minr2.value())
                if top:
                    r.metadata["termination"] = top
                if comp:
                    r.metadata["composition"] = comp
                r.metadata["shift"] = shift
                r.metadata["term_index"] = idx
                r.metadata["force_field"] = g_ff
                r.metadata["task"] = g_task
                r.metadata["model"] = models.get(key, "")
                r.metadata["symmetric"] = symm.get(key)
                r.metadata["references"] = "reference-free (linear fit)"
                _flag_relaxation(r, [p[3] for p in pts])
                out.append(r)
            except Exception as e:
                skipped[_term(key)] = ("error", str(e))
        self.state.set_energies("method3", out)
        if not groups:
            self.warn(self, "Method 3 — no relaxed slabs",
                      "Relax some slabs first (Optimize tab), then run Method 3.")
            return
        # one summary (status line + one box) instead of a message per termination
        n_comp = sum(1 for v in skipped.values() if v[0] == "composition")
        n_series = sum(1 for v in skipped.values() if v[0] == "series")
        n_err = sum(1 for v in skipped.values() if v[0] == "error")
        msg = f"Method 3: {len(out)} facet/termination result(s)"
        extra = []
        if n_comp:
            extra.append(f"{n_comp} termination(s) not applicable (composition changes "
                         f"with thickness — use Method 1 or 2)")
        if n_series:
            extra.append(f"{n_series} termination(s) need ≥2 relaxed thicknesses")
        if n_err:
            extra.append(f"{n_err} fit(s) failed")
        msg += ("; " + "; ".join(extra) if extra else "") + "."
        self.info(msg + _unconverged_note(out)
                  + _nonpositive_note(out, "check the thickness series of these "
                                           "terminations (relaxed energies, fit).")
                  + _asym_note(out) + self._ff_note(ff, others))
        if skipped:
            self._report_m3_skipped(skipped, n_results=len(out))

    def _report_m3_skipped(self, skipped, n_results):
        """One box listing every termination Method 3 could not fit, with why."""
        lines = []
        for term, (why, detail) in sorted(skipped.items(), key=lambda kv: kv[0]):
            hkl, shift, idx, top, _ff = term
            name = f"{_mil(hkl)} top={top or '?'} (shift {shift:.3f})"
            if why == "composition":
                lines.append(f"• {name}: slab composition changes with thickness "
                             f"({detail}) — use Method 1 or 2.")
            elif why == "series":
                lines.append(f"• {name}: only {detail} relaxed thickness — needs ≥2.")
            else:
                lines.append(f"• {name}: fit failed ({detail}).")
        shown = lines[:12] + ([f"… and {len(lines) - 12} more."] if len(lines) > 12 else [])
        kinds = {v[0] for v in skipped.values()}
        advice = []
        if "composition" in kinds:
            advice.append("The reference-free fit E = a·N + b needs slabs of fixed "
                          "composition. Symmetric non-stoichiometric terminations change "
                          "composition with thickness: use Method 1 or Method 2 (with the "
                          "references of the References tab) for them.")
        if "series" in kinds:
            advice.append("For a termination with one thickness: on the Surfaces tab tick "
                          "'series:', enter e.g. 10, 14, 18, 22 (Å), Generate, relax them "
                          "(Optimize tab), then run Method 3 again.")
        head = (f"Method 3 gave {n_results} result(s); {len(skipped)} termination(s) "
                f"were not fitted:" if n_results else
                f"Method 3 could not fit any of the {len(skipped)} termination(s):")
        text = head + "\n\n" + "\n".join(shown) + "\n\n" + "\n\n".join(advice)
        if n_results:
            QtWidgets.QMessageBox.information(self, "Method 3 — terminations not fitted",
                                              text)
        elif kinds == {"composition"}:
            self.warn(self, "Method 3 not applicable to these terminations", text)
        elif kinds == {"series"}:
            self.warn(self, "Method 3 needs a thickness series", text)
        else:
            self.warn(self, "Method 3 — no result", text)

    def _refresh_table(self):
        rows = []
        names = {"method1": "M1", "method2": "M2", "method3": "M3"}
        for mk, label in names.items():
            for r in self.state.energies.get(mk, []):
                md = r.metadata or {}
                rows.append((label, r.miller, md.get("force_field", ""),
                             r.energy_j_m2, r.energy_ev_ang2, termination_note(r), md))
        self.table.setRowCount(len(rows))
        last = len(_COLS) - 1
        for i, (m, h, ff, gj, gev, note, md) in enumerate(rows):
            vals = [m, _mil(h), ff, f"{gj:.3f}", f"{gev:.4f}", note]
            for c, v in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(v)
                if c == 2 and md.get("model") and str(ff).startswith("ocp:"):
                    it.setToolTip(f"{ff}\ncheckpoint: {md['model']}")
                elif c == last and md.get("references"):
                    it.setToolTip(f"{note}\nreferences: {md['references']}")
                self.table.setItem(i, c, it)
        for c in range(len(_COLS) - 1):          # the note column stretches
            self.table.resizeColumnToContents(c)


def _term(key):
    """Termination of a Method 3 group key: (hkl, shift, index, top, force field)."""
    hkl, shift, idx, top, _comp, ff, _task = key
    return (hkl, shift, idx, top, ff)
