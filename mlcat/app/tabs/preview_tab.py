"""Tab ③ Preview — 3D viewer for bulk and generated slabs."""
from __future__ import annotations

from PySide6 import QtWidgets

from ..viz import StructureView
from .base import BaseTab


class PreviewTab(BaseTab):
    def __init__(self, state, settings, parent=None):
        super().__init__(state, settings, parent)
        root = QtWidgets.QVBoxLayout(self)

        top = QtWidgets.QHBoxLayout(); root.addLayout(top)
        top.addWidget(QtWidgets.QLabel("Structure:"))
        self.combo = QtWidgets.QComboBox()
        self.combo.currentIndexChanged.connect(self._render)
        top.addWidget(self.combo, 1)
        btn = QtWidgets.QPushButton("Export interactive HTML…")
        btn.clicked.connect(self._export_html)
        top.addWidget(btn)

        self.view = StructureView(self)
        root.addWidget(self.view, 1)

        self.state.sig.bulkChanged.connect(self._refill)
        self.state.sig.slabsChanged.connect(self._refill)
        self.state.sig.relaxedChanged.connect(self._refill)

    def _refill(self):
        cur = self.combo.currentData()
        self.combo.blockSignals(True)
        self.combo.clear()
        if self.state.bulk is not None:
            self.combo.addItem(f"Bulk: {self.state.bulk_label}", ("bulk", None))
        for sd in self.state.slabs:
            uid = sd["uid"]
            tag = " (relaxed)" if self._relaxed_atoms(uid) is not None else ""
            self.combo.addItem(sd["label"] + tag, ("slab", uid))
        self.combo.blockSignals(False)
        # restore selection if possible
        idx = 0
        for i in range(self.combo.count()):
            if self.combo.itemData(i) == cur:
                idx = i; break
        self.combo.setCurrentIndex(idx)
        self._render()

    def _render(self):
        data = self.combo.currentData()
        if not data:
            self.view.clear(); return
        kind, uid = data
        if kind == "bulk":
            if self.state.bulk is None:
                return
            from pymatgen.io.ase import AseAtomsAdaptor
            self.view.show_atoms(AseAtomsAdaptor().get_atoms(self.state.bulk),
                                 title=self.state.bulk_label)
            return
        sd = next((s for s in self.state.slabs if s["uid"] == uid), None)
        if sd is None:
            return
        atoms = self._relaxed_atoms(uid)
        if atoms is None:
            atoms = sd.get("atoms")
        self.view.show_atoms(atoms, title=sd["label"])

    def _relaxed_atoms(self, uid):
        """Relaxed geometry of a slab, or None when its relaxation failed or was
        cancelled (a partially moved geometry is not a relaxed one)."""
        r = self.state.relaxed.get(uid) or {}
        if r.get("energy_ev") is None:
            return None
        return r.get("atoms")

    def _export_html(self):
        """Export an interactive plotly view of the current slab (power users)."""
        data = self.combo.currentData()
        if not data or data[0] != "slab":
            self.warn(self, "Export", "Select a slab to export."); return
        sd = next((s for s in self.state.slabs if s["uid"] == data[1]), None)
        if sd is None or sd.get("slab") is None:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export interactive HTML", self.s.last_dir, "HTML (*.html)")
        if not path:
            return
        if not path.lower().endswith((".html", ".htm")):
            path += ".html"
        try:
            import plotly.graph_objects as go
            from mlcat.core.surface_generator import slab_to_plotly_traces
            fig = go.Figure(data=slab_to_plotly_traces(sd))
            fig.write_html(path)
            self.info(f"Exported {path}")
        except Exception as e:
            self.warn(self, "Export failed", str(e))
