"""Tab ⑦ Wulff — equilibrium crystal shape from surface energies."""
from __future__ import annotations

import math
import re

from PySide6 import QtWidgets, QtCore

from mlcat.core import wulff as W
from mlcat.core.wulff import build_color_map, WULFF_COLOR_SCHEMES
from ..viz import MplCanvas, render_bar, make_wulff_view
from .base import BaseTab

_SOURCES = ["Method 1", "Method 2", "Method 3", "Manual"]
_NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_UNIT = re.compile(r"J\s*/\s*m\s*(?:\^\s*2|²|2)", re.IGNORECASE)


def _mil(h) -> str:
    return f"({h[0]} {h[1]} {h[2]})"


def parse_manual_energies(text: str):
    """Parse manual surface energies, one facet per line: ``h k l  γ`` (γ in J/m²).

    Accepted line forms: ``1 1 1 1.25``, ``(1 1 1) 1.25``, ``1,1,1, 1.25`` and the
    compact ``111 1.25``; ``#`` starts a comment. Returns ``(entries, bad_lines)``
    with entries ``[((h, k, l), gamma_J_m2), ...]``.
    """
    out, bad = [], []
    for raw in str(text).splitlines():
        line = raw.split("#", 1)[0].strip()
        line = _UNIT.sub(" ", line).strip()            # tolerate a typed "J/m²"
        if not line:
            continue
        nums = _NUM.findall(line)
        if len(nums) == 2 and re.fullmatch(r"\d{3}", nums[0]):
            nums = list(nums[0]) + [nums[1]]          # "111 1.25"
        try:
            if len(nums) != 4:
                raise ValueError
            hkl_f = [float(x) for x in nums[:3]]
            if any(x != int(x) for x in hkl_f):
                raise ValueError
            hkl = tuple(int(x) for x in hkl_f)
            g = float(nums[3])
            if hkl == (0, 0, 0) or not math.isfinite(g) or g <= 0:
                raise ValueError
        except ValueError:
            bad.append(raw.strip())
            continue
        out.append((hkl, g))
    return out, bad


class WulffTab(BaseTab):
    def __init__(self, state, settings, parent=None):
        super().__init__(state, settings, parent)
        root = QtWidgets.QHBoxLayout(self); root.setContentsMargins(8, 8, 8, 8); root.setSpacing(0)
        self._split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self._split.setChildrenCollapsible(False)
        root.addWidget(self._split)

        # ── left controls + metrics ──
        left_w = QtWidgets.QWidget(); left_w.setMinimumWidth(280)
        left = QtWidgets.QVBoxLayout(left_w); self._split.addWidget(left_w)
        row = QtWidgets.QHBoxLayout(); left.addLayout(row)
        row.addWidget(QtWidgets.QLabel("Energy source:"))
        self.source = QtWidgets.QComboBox()
        self.source.addItems(_SOURCES)
        self.source.currentIndexChanged.connect(self._source_changed)
        row.addWidget(self.source, 1)
        self.unit = QtWidgets.QComboBox(); self.unit.addItems(["J/m^2", "eV/A^2"])
        self.unit.currentIndexChanged.connect(self._rebuild)
        row.addWidget(self.unit)

        # manual surface energies (shown only for the 'Manual' source), e.g. DFT
        # values from the literature, to compare a Wulff shape with the MLFF one
        self.manual_box = QtWidgets.QGroupBox("Manual surface energies")
        mb = QtWidgets.QVBoxLayout(self.manual_box)
        mhint = QtWidgets.QLabel("One facet per line:  h k l  γ (J/m²)")
        mhint.setObjectName("Hint"); mhint.setWordWrap(True)
        mb.addWidget(mhint)
        self.manual_edit = QtWidgets.QPlainTextEdit()
        self.manual_edit.setPlaceholderText("1 1 1  1.25\n1 0 0  1.40\n1 1 0  1.52")
        self.manual_edit.setMinimumHeight(64); self.manual_edit.setMaximumHeight(96)
        self._manual_dirty = False   # text typed but not yet applied to the session
        self.manual_edit.textChanged.connect(self._manual_edited)
        mb.addWidget(self.manual_edit)
        self.manual_box.setVisible(False)
        left.addWidget(self.manual_box)

        crow = QtWidgets.QHBoxLayout(); left.addLayout(crow)
        crow.addWidget(QtWidgets.QLabel("Color scheme:"))
        self.scheme = QtWidgets.QComboBox()
        self.scheme.addItems(list(WULFF_COLOR_SCHEMES.keys()))
        self.scheme.currentIndexChanged.connect(self._rebuild)
        crow.addWidget(self.scheme, 1)

        b = QtWidgets.QPushButton("Build / Refresh"); b.clicked.connect(self._build_clicked)
        left.addWidget(b)

        erow = QtWidgets.QHBoxLayout(); left.addLayout(erow)
        b_png = QtWidgets.QPushButton("Export image…"); b_png.clicked.connect(self._export_png)
        b_obj = QtWidgets.QPushButton("Export 3-D shape…"); b_obj.clicked.connect(self._export_obj)
        erow.addWidget(b_png); erow.addWidget(b_obj)

        self.metrics = QtWidgets.QTableWidget(0, 2)
        self.metrics.setHorizontalHeaderLabels(["metric", "value"])
        self.metrics.horizontalHeader().setStretchLastSection(True)
        self.metrics.horizontalHeader().setSectionResizeMode(
            0, QtWidgets.QHeaderView.ResizeToContents)
        self.metrics.verticalHeader().setVisible(False)
        self.metrics.setToolTip(
            "The Wulff polyhedron is built with the surface energies as plane distances, "
            "so its absolute size is arbitrary: surface area and volume are in arbitrary "
            "units, the shape factor A/V^(2/3) is dimensionless.")
        self.metrics.setMinimumHeight(80)

        self.bar = MplCanvas(self)
        self.bar.setMinimumHeight(190)
        # metrics | bar chart in a resizable split (the bar chart keeps a usable
        # height also while the manual-energy editor is shown)
        msplit = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        msplit.setChildrenCollapsible(False)
        msplit.addWidget(self.metrics); msplit.addWidget(self.bar)
        msplit.setStretchFactor(0, 1); msplit.setStretchFactor(1, 1)
        msplit.setSizes([220, 300])
        left.addWidget(msplit, 1)

        # ── right 3D (GPU VTK viewer, matplotlib fallback) ──
        self.canvas = make_wulff_view(self)
        self._split.addWidget(self.canvas)
        self._split.setStretchFactor(1, 1); self._split.setSizes([360, 660])

        self._wshape = None        # last built WulffShape (for export)
        self._seen_bulk = None     # bulk the manual-energy text was filled for
        self._pending_msg = None   # status of a rebuild done while the tab was hidden

        self.state.sig.energiesChanged.connect(self._rebuild)
        self.state.sig.bulkChanged.connect(self._on_bulk_changed)

    # ── status: only when the user is looking at this tab (or clicked Build) ──
    def _say(self, msg: str, announce: bool):
        """Post ``msg`` to the shared status bar when this tab is shown or the user
        asked for it; a rebuild triggered while another tab is shown keeps its
        message until this tab is opened (it must not overwrite that tab's own
        status message)."""
        if announce or self.isVisible():
            self._pending_msg = None
            self.info(msg)
        else:
            self._pending_msg = msg

    def showEvent(self, ev):
        super().showEvent(ev)
        if self._pending_msg:
            msg, self._pending_msg = self._pending_msg, None
            self.info(msg)

    # ── manual energies ──
    def _is_manual(self) -> bool:
        return self.source.currentIndex() == _SOURCES.index("Manual")

    def _source_changed(self, _idx=None):
        manual = self._is_manual()
        self.manual_box.setVisible(manual)
        if manual and not self.manual_edit.toPlainText().strip():
            self._load_manual_text()
        self._rebuild()

    def _manual_edited(self):
        self._manual_dirty = True

    def _load_manual_text(self):
        self.manual_edit.setPlainText("\n".join(
            f"{h[0]} {h[1]} {h[2]}  {g:.4f}" for h, g in self.state.manual_energies))
        self._manual_dirty = False

    def _apply_manual_text(self) -> bool:
        parsed, bad = parse_manual_energies(self.manual_edit.toPlainText())
        if bad:
            self.warn(self, "Manual surface energies",
                      "Could not read these line(s):\n  " + "\n  ".join(bad[:8])
                      + "\n\nUse one facet per line: h k l γ (γ in J/m², positive), "
                        "e.g.  1 1 1  1.25")
            return False
        self.state.manual_energies = parsed
        self._manual_dirty = False
        return True

    def sync_manual_energies(self) -> bool:
        """Store edited manual energies in the session without building (used before
        a project is saved, so the file holds what the editor shows). Text that
        cannot be read is left alone (File → Save asks first, see
        ``unreadable_manual_lines``; Build / Refresh reports it). Returns True
        when the session holds the editor's values."""
        if not self._manual_dirty:
            return True
        parsed, bad = parse_manual_energies(self.manual_edit.toPlainText())
        if bad:
            return False
        self.state.manual_energies = parsed
        self._manual_dirty = False
        return True

    def unreadable_manual_lines(self) -> list:
        """Lines of the manual-energy editor that cannot be read while it holds
        changes not yet stored in the session (else ``[]``)."""
        if not self._manual_dirty:
            return []
        return parse_manual_energies(self.manual_edit.toPlainText())[1]

    def _on_bulk_changed(self):
        # a NEW bulk (structure / project) brings its own manual energies (or none)
        if self.state.bulk is not self._seen_bulk:
            self._seen_bulk = self.state.bulk
            self._load_manual_text()
        self._rebuild()

    def _build_clicked(self):
        if self._is_manual() and not self._apply_manual_text():
            return
        self._rebuild(announce=True)

    # ── Wulff ──
    def _source_results(self):
        idx = self.source.currentIndex()
        if idx == 0:
            return self.state.energies.get("method1", [])
        if idx == 1:
            return self.state.energies.get("method2", [])
        if idx == 2:
            return self.state.energies.get("method3", [])
        # manual (stored in J/m²)
        from mlcat.core.surface_energy import SurfaceEnergyResult
        return [SurfaceEnergyResult.from_ev_ang2(h, e / 16.0218, True, "manual")
                for h, e in self.state.manual_energies]

    @staticmethod
    def _dedup_lowest(results):
        best = {}
        for r in results:
            h = tuple(r.miller)
            if h == (0, 0, 0):
                continue
            if not math.isfinite(r.energy_j_m2) or r.energy_j_m2 <= 0:
                continue
            if h not in best or r.energy_j_m2 < best[h].energy_j_m2:
                best[h] = r
        return list(best.values())

    def _nonpositive_text(self, src, used) -> str:
        """Status text naming the facets whose γ ≤ 0 (or not finite) was left out
        of the shape (``src``: the converged results, ``used``: the ones built)."""
        bad = [r for r in src if tuple(r.miller) != (0, 0, 0)
               and not (math.isfinite(r.energy_j_m2) and r.energy_j_m2 > 0)]
        if not bad:
            return ""
        built = {tuple(r.miller) for r in used}
        facets = sorted({tuple(r.miller) for r in bad})
        missing = [h for h in facets if h not in built]
        partial = [h for h in facets if h in built]
        parts = []
        if missing:
            parts.append(", ".join(_mil(h) for h in missing) + " missing from the shape")
        if partial:
            parts.append(", ".join(_mil(h) for h in partial)
                         + ": its lowest positive γ is used")
        hint = ("check the thickness series on ⑥ Energies" if self.source.currentIndex() == 2
                else "check that the references (⑤) match the slab force field")
        return (f" {len(bad)} result(s) with γ ≤ 0 left out ({'; '.join(parts)}) — "
                f"{hint}.")

    def _clear_outputs(self):
        """Clear the 3D viewer, bar chart, and metrics table so stale results don't linger."""
        self.canvas.clear()
        self.bar.clear(); self.bar.draw()
        self.metrics.setRowCount(0)
        self._wshape = None

    def _rebuild(self, *_, announce=False):
        """Rebuild the Wulff shape from the chosen source. Status / error messages
        go to the user when this tab is shown or ``announce`` (Build / Refresh)."""
        if self.state.bulk is None:
            self._clear_outputs()
            self._pending_msg = None
            return
        # Only converged surface energies may enter the Wulff construction (a
        # result is not converged when its slab relaxation hit the step limit, or
        # for Method 3 when the fit R² is below the minimum).
        all_src = list(self._source_results())
        src = [r for r in all_src if r.converged is True]
        n_skipped = len(all_src) - len(src)
        skipped = (f" {n_skipped} not-converged result(s) left out (see the Energies tab)."
                   if n_skipped else "")
        results = self._dedup_lowest(src)
        skipped += self._nonpositive_text(src, results)
        # facets the construction treats as one family (lattice symmetry): one γ
        results, merged = W.merge_lattice_equivalent(self.state.bulk, results)
        if merged:
            skipped += (" " + "; ".join(f"{_mil(a)} merged into {_mil(b)}" for a, b in merged)
                        + " — the Wulff construction applies the lattice symmetry, under "
                          "which they are one facet family; the lower γ is used.")
        asym = sorted({tuple(r.miller) for r in results
                       if (r.metadata or {}).get("symmetric") is False})
        if asym:
            skipped += (f" {', '.join(_mil(h) for h in asym)}: from asymmetric slabs "
                        f"(γ = mean of the two different surfaces).")
        if len(results) < 1:
            hint = (" Enter h k l γ lines and click Build / Refresh." if self._is_manual()
                    else "")
            self._say("No valid surface energies for Wulff (need a converged, positive γ "
                      "for ≥1 facet)." + skipped + hint, announce)
            self._clear_outputs()
            return
        try:
            wshape, fracs = W.compute_wulff_from_results(self.state.bulk, results)
        except Exception as e:
            self._clear_outputs()
            if announce or self.isVisible():
                self._pending_msg = None
                self.warn(self, "Wulff failed", str(e))
            else:
                self._pending_msg = f"Wulff construction failed: {e}"
            return
        self._wshape = wshape

        scheme = WULFF_COLOR_SCHEMES.get(self.scheme.currentText(), "hue")
        cmap = build_color_map([r.miller for r in results],
                               exposed_millers=set(fracs.keys()), scheme=scheme)
        self.canvas.show_wulff(wshape, cmap, fracs)
        render_bar(self.bar, sorted(results, key=lambda r: r.energy_j_m2),
                   unit=self.unit.currentText(), color_map=cmap, area_fractions=fracs)

        # metrics — the polyhedron uses γ as plane distances, so its absolute size
        # (area, volume) is in arbitrary units; the shape factor is dimensionless
        area, vol = float(wshape.surface_area), float(wshape.volume)
        shape_factor = area / vol ** (2.0 / 3.0) if vol > 0 else float("nan")
        m = [
            ("Exposed facets", str(sum(1 for v in fracs.values() if v > 1e-6))),
            ("Weighted γ (J/m²)", f"{wshape.weighted_surface_energy:.4f}"),
            ("Anisotropy", f"{wshape.anisotropy:.4f}"),
            ("Shape factor A/V^(2/3)", f"{shape_factor:.4f}"),
            ("Surface area (arb. units)", f"{area:.4g}"),
            ("Volume (arb. units)", f"{vol:.4g}"),
        ]
        self.metrics.setRowCount(len(m))
        for i, (k, v) in enumerate(m):
            self.metrics.setItem(i, 0, QtWidgets.QTableWidgetItem(k))
            self.metrics.setItem(i, 1, QtWidgets.QTableWidgetItem(v))
        ffs = sorted({(r.metadata or {}).get("force_field") for r in results} - {None, ""})
        src_txt = f" ({', '.join(ffs)})" if ffs else ""
        self._say(f"Wulff built from {len(results)} facet(s){src_txt}." + skipped, announce)

    # ── export ──
    def _export_png(self):
        if self._wshape is None:
            self.warn(self, "Nothing to export", "Build the Wulff shape first."); return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export Wulff image", self.s.last_dir, "PNG image (*.png)")
        if not path:
            return
        if not path.lower().endswith(".png"):
            path += ".png"
        try:
            self.canvas.export_image(path)
            self.info(f"Saved Wulff image → {path}")
        except Exception as e:
            self.warn(self, "Export failed", str(e))

    def _export_obj(self):
        if self._wshape is None:
            self.warn(self, "Nothing to export", "Build the Wulff shape first."); return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export Wulff 3-D shape", self.s.last_dir, "Wavefront OBJ (*.obj)")
        if not path:
            return
        if not path.lower().endswith(".obj"):
            path += ".obj"
        try:
            from pathlib import Path
            Path(path).write_text(W.wulff_to_obj(self._wshape), encoding="utf-8")
            self.info(f"Saved Wulff mesh → {path}")
        except Exception as e:
            self.warn(self, "Export failed", str(e))
