"""surface_page.py — the Surface-energy feature page.

The 7-step workflow (Load → Surfaces → Preview → Optimize → References →
Energies → Wulff) as tabs of one feature page. Owns its own AppState and
re-emits status/progress/busy to the main window. Project save/load and CSV
export live here.
"""
from __future__ import annotations

import csv

from PySide6 import QtWidgets

from .base_page import FeaturePage
from ..state import AppState
from ..tabs.load_tab import LoadTab
from ..tabs.surfaces_tab import SurfacesTab
from ..tabs.preview_tab import PreviewTab
from ..tabs.optimize_tab import OptimizeTab
from ..tabs.references_tab import ReferencesTab
from ..tabs.energies_tab import EnergiesTab, termination_note
from ..tabs.wulff_tab import WulffTab
from ..tabs.optimize_tab import last_attempt_note
from ..tabs.base import force_field_of, task_of, UNRECORDED
from ..workers import short_error

#: results CSV columns ('model': UMA checkpoint name / OCP checkpoint path /
#: backend; 'references': the μ° / bulk energy / E_form used, with their sources)
CSV_COLUMNS = ["section", "miller", "label/top", "N_atoms", "energy_eV", "converged",
               "method", "force_field", "task", "gamma_J_m2", "gamma_eV_A2", "note",
               "model", "references"]


def _relax_note(r) -> str:
    """CSV note of a relaxation: why it failed / that it hit the step limit, and
    whether a later attempt failed while this (earlier) result was kept."""
    if r.get("energy_ev") is None:
        err = r.get("error")
        return "cancelled" if err == "cancelled" else (short_error(err, 300) or "failed")
    note = "" if r.get("converged") else "not converged (step limit)"
    kept = last_attempt_note(r)
    if kept:
        last = r.get("last_attempt") or {}
        if last.get("error") and last.get("error") != "cancelled":
            kept += f" ({short_error(last.get('error'), 200)})"
        note = f"{note}; {kept}" if note else kept
    return note


class SurfacePage(FeaturePage):
    NAV_TITLE = "Surface Energy"
    NAV_GLYPH = "▤"
    NAV_ICON = "surface"
    NAV_DESC = "Slab generation, MLFF relaxation, surface energy (3 methods) & Wulff construction."
    NAV_COLOR = "#2f6fed"

    def __init__(self, settings, parent=None):
        super().__init__(settings, parent)
        self.state = AppState()

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(8)

        self.tabs = QtWidgets.QTabWidget()
        self.tab_load = LoadTab(self.state, self.s)
        self.tab_surf = SurfacesTab(self.state, self.s)
        self.tab_prev = PreviewTab(self.state, self.s)
        self.tab_opt = OptimizeTab(self.state, self.s)
        self.tab_ref = ReferencesTab(self.state, self.s)
        self.tab_en = EnergiesTab(self.state, self.s)
        self.tab_wulff = WulffTab(self.state, self.s)
        for w, name in [
            (self.tab_load, "① Load"), (self.tab_surf, "② Surfaces"),
            (self.tab_prev, "③ Preview"), (self.tab_opt, "④ Optimize"),
            (self.tab_ref, "⑤ References"), (self.tab_en, "⑥ Energies"),
            (self.tab_wulff, "⑦ Wulff"),
        ]:
            self.tabs.addTab(w, name)
        root.addWidget(self.tabs)

        # bridge state signals -> shell
        self.state.sig.status.connect(self.statusMessage)
        self.state.sig.progress.connect(self.progressChanged)
        self.state.sig.busy.connect(self.busyChanged)
        self.state.sig.settingsChanged.connect(self.settingsChanged)

    def sync_from_settings(self):
        self.tab_opt.sync_from_settings()

    def running_jobs(self) -> list:
        return self.state.running_jobs()

    def on_theme_changed(self):
        # every tab re-renders its plots from the state (inputs typed for the same
        # bulk are kept: the tabs only reset them for a NEW bulk)
        st = self.state
        for sig in (st.sig.bulkChanged, st.sig.slabsChanged, st.sig.relaxedChanged,
                    st.sig.refsChanged, st.sig.energiesChanged):
            try:
                sig.emit()
            except Exception:
                pass

    # ── project hooks ──
    def supports_project(self) -> bool:
        return True

    def new_project(self):
        self.state.load_dict({})
        self.statusMessage.emit("New surface-energy project.")

    def open_project(self, path: str):
        self.state.open_project(path)
        self.statusMessage.emit(f"Opened {path}")

    def prepare_save(self) -> bool:
        """Before File → Save: the project stores what the Wulff tab's manual-energy
        editor shows. When the editor holds lines that cannot be read, list them
        and ask; 'No' cancels the save (fix the lines first), 'Yes' saves the
        manual energies last applied instead of the editor's text."""
        bad = self.tab_wulff.unreadable_manual_lines()
        if not bad:
            return True
        n = len(self.state.manual_energies)
        shown = "\n  ".join(bad[:8]) + ("\n  …" if len(bad) > 8 else "")
        ans = QtWidgets.QMessageBox.question(
            self, "Manual surface energies",
            "The manual surface energies on ⑦ Wulff contain line(s) that cannot be "
            f"read:\n  {shown}\n\nUse one facet per line: h k l γ (γ in J/m², positive, "
            "with a decimal point), e.g.  1 1 1  1.25\n\n"
            f"Save anyway, without the editor's changes? The project then keeps the "
            f"{n} manual value(s) applied last (No: cancel and fix the lines).",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No)
        return ans == QtWidgets.QMessageBox.Yes

    def save_project(self, path: str):
        # what the Wulff tab's manual-energy editor shows is what gets saved (when
        # it cannot be read, File → Save asked first: see prepare_save)
        synced = self.tab_wulff.sync_manual_energies()
        self.state.save_project(path)
        self.statusMessage.emit(
            f"Saved {path}" + ("" if synced else
                               " (without the unreadable changes of the manual "
                               "surface-energy editor)"))

    def export_csv(self, path: str):
        st = self.state
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(CSV_COLUMNS)
            # the references of the session with where they came from (Methods
            # 1/2 rows also name the references they were computed with)
            for el, v in st.ref_elemental.items():
                w.writerow(["reference", "", f"μ°({el}) eV/atom", "", v, "", "", "",
                            "", "", "", st.ref_elemental_source.get(el) or UNRECORDED,
                            "", ""])
            if st.ref_compound_per_atom is not None:
                w.writerow(["reference", "", "E_bulk eV/atom", "", st.ref_compound_per_atom,
                            "", "", "", "", "", "", st.ref_compound_source or UNRECORDED,
                            "", ""])
            if st.ref_formation_per_atom is not None:
                w.writerow(["reference", "", "E_form eV/atom", "", st.ref_formation_per_atom,
                            "", "", "", "", "", "", st.ref_formation_source or UNRECORDED,
                            "", ""])
            by_uid = {s["uid"]: s for s in st.slabs}
            for uid, r in st.relaxed.items():
                sd = by_uid.get(uid, {})
                h = r.get("miller", (0, 0, 0))
                w.writerow(["relaxed", f"({h[0]} {h[1]} {h[2]})",
                            sd.get("top_element", ""), r.get("n_atoms", ""),
                            r.get("energy_ev", ""), r.get("converged", ""),
                            "", force_field_of(r), task_of(r), "", "",
                            _relax_note(r), r.get("model", "") or "", ""])
            for mk, results in st.energies.items():
                for r in results:
                    h = r.miller
                    md = r.metadata or {}
                    w.writerow(["energy", f"({h[0]} {h[1]} {h[2]})",
                                md.get("termination", ""), md.get("n_atoms") or "",
                                md.get("slab_energy_ev", ""),
                                r.converged, r.method, md.get("force_field", ""),
                                md.get("task", ""), f"{r.energy_j_m2:.5f}",
                                f"{r.energy_ev_ang2:.6f}", termination_note(r),
                                md.get("model", "") or "", md.get("references", "") or ""])
        self.statusMessage.emit(f"Exported {path}")
