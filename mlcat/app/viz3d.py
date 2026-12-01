"""
viz3d.py — GPU-accelerated molecular / crystal viewer (VTK via PyVista).

A Materials-Studio-class 3-D structure viewer embedded in Qt:
  * true shaded spheres (Phong, specular highlights) + two-tone cylinder bonds
  * rendering modes: ball-and-stick, space-filling (VdW/CPK), wireframe
  * anti-aliasing + screen-space ambient occlusion + depth peeling
  * unit cell box, display supercell, orientation triad, atom labels
  * parallel/perspective projection, view-down-axis buttons, reset, hi-res export
  * fixed (constrained) atoms get a translucent red shell
  * measure mode: click 2 atoms for a distance, 3 for an angle (drag = rotate)

Exposes the SAME public API as the matplotlib StructureView so it is a drop-in
replacement: show_atoms / clear.
"""
from __future__ import annotations

import os
import weakref

os.environ.setdefault("QT_API", "pyside6")   # tell qtpy which binding to use

import numpy as np
from PySide6 import QtCore, QtWidgets

import pyvista as pv
from pyvistaqt import QtInteractor

from mlcat.core.surface_generator import _element_color


# ── element radii (Å) ────────────────────────────────────────────────────────
_COV = {
    "H": 0.31, "He": 0.28, "Li": 1.28, "Be": 0.96, "B": 0.84, "C": 0.76,
    "N": 0.71, "O": 0.66, "F": 0.57, "Ne": 0.58, "Na": 1.66, "Mg": 1.41,
    "Al": 1.21, "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Ar": 1.06,
    "K": 2.03, "Ca": 1.76, "Sc": 1.70, "Ti": 1.60, "V": 1.53, "Cr": 1.39,
    "Mn": 1.50, "Fe": 1.42, "Co": 1.38, "Ni": 1.24, "Cu": 1.32, "Zn": 1.22,
    "Ga": 1.22, "Ge": 1.20, "As": 1.19, "Se": 1.20, "Br": 1.20, "Mo": 1.54,
    "Ru": 1.46, "Rh": 1.42, "Pd": 1.39, "Ag": 1.45, "Sn": 1.39, "Sb": 1.39,
    "W": 1.62, "Ir": 1.41, "Pt": 1.36, "Au": 1.36, "Pb": 1.46,
}
_VDW = {
    "H": 1.10, "He": 1.40, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47,
    "Ne": 1.54, "Na": 2.27, "Mg": 1.73, "Al": 1.84, "Si": 2.10, "P": 1.80,
    "S": 1.80, "Cl": 1.75, "Ar": 1.88, "K": 2.75, "Ca": 2.31, "Ti": 2.15,
    "Fe": 2.05, "Ni": 1.97, "Cu": 1.96, "Zn": 2.01, "Ga": 1.87, "Ge": 2.11,
    "As": 1.85, "Se": 1.90, "Br": 1.85, "Pd": 2.10, "Ag": 2.11, "Sn": 2.17,
    "Sb": 2.06, "Pt": 2.13, "Au": 2.14, "Pb": 2.02,
}


def _cov(el):
    return _COV.get(el, 1.30)


def _vdw(el):
    return _VDW.get(el, 1.80)


# ── user-customisable per-element appearance (color + radius scale) ───────────
_COLOR_OVERRIDE: dict = {}
_RADIUS_SCALE: dict = {}
_PERSIST = None        # optional callback(colors, scales) to save to settings


def set_persist_callback(fn):
    global _PERSIST
    _PERSIST = fn


def element_color(el):
    return _COLOR_OVERRIDE.get(el) or _element_color(el)


def _rscale(el):
    return float(_RADIUS_SCALE.get(el, 1.0))


def _refresh_all():
    for v in list(_INSTANCES):
        try:
            v.refresh()
        except Exception:
            pass


def set_element_style(color_override=None, radius_scale=None, persist=True):
    """Override per-element colors / radius multipliers and re-render live views."""
    if color_override:
        _COLOR_OVERRIDE.update(color_override)
    if radius_scale:
        _RADIUS_SCALE.update(radius_scale)
    if persist and _PERSIST is not None:
        try:
            _PERSIST(dict(_COLOR_OVERRIDE), dict(_RADIUS_SCALE))
        except Exception:
            pass
    _refresh_all()


def reset_element_style():
    _COLOR_OVERRIDE.clear()
    _RADIUS_SCALE.clear()
    if _PERSIST is not None:
        try:
            _PERSIST({}, {})
        except Exception:
            pass
    _refresh_all()


# ── theme / live-instance registry ───────────────────────────────────────────
_DARK = False
_INSTANCES: "weakref.WeakSet" = weakref.WeakSet()

_BG_LIGHT = ("#eef3fb", "#ffffff")   # (bottom, top) gradient
_BG_DARK = ("#0e1014", "#23272f")


def _make_interactor(parent):
    """QtInteractor with the periodic auto-render timer OFF.

    With auto_update on (the default 5 s timer), hidden interactors (in inactive
    pages/tabs) keep trying to render on a non-current GL context, flooding
    'wglMakeCurrent failed ... handle is invalid' and freezing the UI. We render
    explicitly after every change, so the timer is unnecessary.
    """
    try:
        return QtInteractor(parent, auto_update=False)
    except TypeError:
        return QtInteractor(parent)


def set_dark(flag: bool):
    """Switch all live 3-D viewers to match the app light/dark theme."""
    global _DARK
    _DARK = bool(flag)
    for view in list(_INSTANCES):
        try:
            view.refresh()
        except Exception:
            pass


def close_all():
    """Finalise every live VTK render window — call before the app tears down so
    VTK doesn't try to clean up dead window handles (wglMakeCurrent spam)."""
    for view in list(_INSTANCES):
        try:
            view.plotter.close()
        except Exception:
            pass


def _fixed_mask(atoms):
    mask = np.zeros(len(atoms), dtype=bool)
    for c in getattr(atoms, "constraints", []) or []:
        idx = getattr(c, "index", None)
        if idx is not None:
            mask[np.asarray(idx, dtype=int)] = True
    return mask


COLOR_MODES = ["Element", "Charge", "Force |F|", "Height z"]
_COLOR_KEY = {"Element": "element", "Charge": "charge", "Force |F|": "force", "Height z": "height"}


def _atom_scalars(atoms, mode):
    """Return (values[N], label, cmap) for a scalar color mode, or (None, label, _)
    when the data isn't available (caller falls back to per-element coloring).
    Never triggers an MLIP recompute — only cached/stored data is used."""
    pos = np.asarray(atoms.get_positions(), float)
    if mode == "height":
        return pos[:, 2], "z (Å)", "viridis"
    if mode == "charge":
        q = None
        try:
            q = np.asarray(atoms.get_initial_charges(), float)
        except Exception:
            q = None
        if q is None or not np.any(np.abs(q) > 1e-9):
            arr = getattr(atoms, "arrays", {}).get("charges")
            q = np.asarray(arr, float) if arr is not None else None
        if q is None or not np.any(np.abs(q) > 1e-9):
            return None, "charge (none)", "coolwarm"
        return q, "charge (e)", "coolwarm"
    if mode == "force":
        f = None
        calc = getattr(atoms, "calc", None)
        res = getattr(calc, "results", None) if calc is not None else None
        if res and "forces" in res:
            f = np.asarray(res["forces"], float)
        elif "forces" in getattr(atoms, "arrays", {}):
            f = np.asarray(atoms.arrays["forces"], float)
        if f is None:
            return None, "|F| (none)", "viridis"
        return np.linalg.norm(f, axis=1), "|F| (eV/Å)", "viridis"
    return None, None, None


def populate_plotter(p, atoms, *, style="ballstick",
                     show_cell=True, show_labels=False, dark=False, max_bonds=4000,
                     color_by="element", measure=None, volume=None, iso_level=None,
                     iso_color="#f5d020", iso_pairs=None, slice_plane=None,
                     slice_cmap="turbo"):
    """Build the whole scene onto a pv.Plotter (used by the widget and exporters)."""
    bg = _BG_DARK if dark else _BG_LIGHT
    try:
        p.set_background(bg[0], top=bg[1])
    except Exception:
        p.set_background(bg[1])

    # volumetric isosurfaces (charge / spin density) drawn first, below the atoms
    if volume is not None:
        pairs = iso_pairs
        if pairs is None and iso_level is not None:
            pairs = [(iso_level, iso_color)]
        for lvl, col in (pairs or []):
            try:
                iso = volume.contour([float(lvl)], scalars="rho")
                if iso.n_points:
                    p.add_mesh(iso, color=col, opacity=0.55, smooth_shading=True,
                               specular=0.3, specular_power=15)
            except Exception:
                pass
        # density slice (heatmap) through the volume
        if slice_plane is not None:
            try:
                normal, origin = slice_plane
                sl = volume.slice(normal=normal, origin=origin)
                if sl.n_points:
                    p.add_mesh(sl, scalars="rho", cmap=slice_cmap, opacity=1.0,
                               scalar_bar_args={"title": "ρ slice", "n_labels": 4,
                                                "color": "#e6e9f0" if dark else "#1b2330"})
            except Exception:
                pass

    if atoms is None or len(atoms) == 0:
        if volume is None:
            p.add_text("No structure", position="upper_edge", font_size=11,
                       color="#cccccc" if dark else "#555555")
        return

    pos = np.asarray(atoms.get_positions(), float)
    syms = np.asarray(atoms.get_chemical_symbols())
    fixed = _fixed_mask(atoms)

    if style == "spacefill":
        rad = lambda el: _vdw(el) * _rscale(el)
        bonds = False
        bond_r = 0.0
    elif style == "wireframe":
        rad = lambda el: 0.16 * _rscale(el)
        bonds = True
        bond_r = 0.09
    else:  # ballstick
        rad = lambda el: max(0.30, 0.42 * _cov(el)) * _rscale(el)
        bonds = True
        bond_r = 0.14

    # bonds first (so spheres draw on top) ------------------------------------
    if bonds:
        _add_bonds(p, atoms, pos, syms, bond_r, max_bonds)

    # atoms: per-element colors, OR a scalar colormap (charge/force/height) -----
    vals = label = cmap = None
    if color_by and color_by != "element":
        vals, label, cmap = _atom_scalars(atoms, color_by)
    if vals is not None:
        radii = np.array([rad(s) for s in syms], float)
        cloud = pv.PolyData(pos)
        cloud["radius"] = radii
        cloud["value"] = np.asarray(vals, float)
        glyph = cloud.glyph(geom=pv.Sphere(theta_resolution=20, phi_resolution=20, radius=1.0),
                            scale="radius", orient=False, factor=1.0)
        p.add_mesh(glyph, scalars="value", cmap=cmap, smooth_shading=True,
                   specular=0.5, specular_power=25,
                   scalar_bar_args={"title": label, "n_labels": 4,
                                    "color": "#e6e9f0" if dark else "#1b2330"})
    else:
        if color_by and color_by != "element" and label:
            try:
                p.add_text(f"({label})", position="lower_right", font_size=8,
                           color="#9aa4b6")
            except Exception:
                pass
        for el in sorted(set(syms.tolist())):
            sel = np.where(syms == el)[0]
            if sel.size == 0:
                continue
            cloud = pv.PolyData(pos[sel])
            sphere = pv.Sphere(radius=rad(el), theta_resolution=22, phi_resolution=22)
            glyph = cloud.glyph(geom=sphere, scale=False, orient=False)
            p.add_mesh(glyph, color=element_color(el), smooth_shading=True,
                       specular=0.55, specular_power=28, ambient=0.28, diffuse=0.72)

    # translucent red shell on fixed atoms ------------------------------------
    if fixed.any():
        for el in sorted(set(syms[fixed].tolist())):
            sel = np.where((syms == el) & fixed)[0]
            if sel.size == 0:
                continue
            cloud = pv.PolyData(pos[sel])
            shell = pv.Sphere(radius=rad(el) * 1.22, theta_resolution=18, phi_resolution=18)
            glyph = cloud.glyph(geom=shell, scale=False, orient=False)
            p.add_mesh(glyph, color="#d61f1f", opacity=0.30, smooth_shading=True)

    if show_cell:
        try:
            _add_cell(p, atoms.get_cell(), dark)
        except Exception:
            pass

    if show_labels and len(atoms) <= 400:
        try:
            p.add_point_labels(pos, [f"{s}{i}" for i, s in enumerate(syms)],
                               font_size=11, text_color="#e6e9f0" if dark else "#1b2330",
                               shape=None, show_points=False, always_visible=True)
        except Exception:
            pass

    if measure:
        _add_measurement(p, pos, measure, dark)


def _add_bonds(p, atoms, pos, syms, radius, max_bonds):
    try:
        from ase.neighborlist import neighbor_list, natural_cutoffs
        ii, jj, DD = neighbor_list("ijD", atoms, natural_cutoffs(atoms, mult=1.2))
    except Exception:
        return
    from collections import defaultdict
    segs = defaultdict(list)            # element -> list of (p0, p1) half-bonds
    n = 0
    for i, d in zip(ii, DD):
        p0 = pos[i]
        p1 = p0 + d * 0.5              # half-way to the neighbour image
        segs[syms[i]].append((p0, p1))
        n += 1
        if n >= max_bonds * 2:
            break
    for el, lst in segs.items():
        if not lst:
            continue
        pts = np.empty((2 * len(lst), 3), float)
        lines = np.empty(3 * len(lst), int)
        for k, (a, b) in enumerate(lst):
            pts[2 * k] = a
            pts[2 * k + 1] = b
            lines[3 * k] = 2
            lines[3 * k + 1] = 2 * k
            lines[3 * k + 2] = 2 * k + 1
        poly = pv.PolyData(pts, lines=lines)
        try:
            tube = poly.tube(radius=radius, n_sides=12, capping=True)
        except Exception:
            continue
        p.add_mesh(tube, color=element_color(el), smooth_shading=True,
                   specular=0.35, specular_power=18)


def _add_cell(p, cell, dark):
    cell = np.asarray(cell, float)
    o = np.zeros(3); a, b, c = cell[0], cell[1], cell[2]
    pts = [o, a, b, c, a + b, a + c, b + c, a + b + c]
    edges = [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5), (2, 4),
             (2, 6), (3, 5), (3, 6), (4, 7), (5, 7), (6, 7)]
    P = np.empty((2 * len(edges), 3), float)
    L = np.empty(3 * len(edges), int)
    for k, (i, j) in enumerate(edges):
        P[2 * k] = pts[i]; P[2 * k + 1] = pts[j]
        L[3 * k] = 2; L[3 * k + 1] = 2 * k; L[3 * k + 2] = 2 * k + 1
    poly = pv.PolyData(P, lines=L)
    p.add_mesh(poly, color="#9aa4b6" if dark else "#6b7280",
               line_width=2, render_lines_as_tubes=True)


def measurement_text(pos, idxs):
    """Human-readable distance/angle for the picked atom indices."""
    idxs = [i for i in idxs if 0 <= i < len(pos)]
    if len(idxs) == 2:
        d = float(np.linalg.norm(pos[idxs[0]] - pos[idxs[1]]))
        return f"d({idxs[0]}–{idxs[1]}) = {d:.3f} Å"
    if len(idxs) >= 3:
        a, b, c = pos[idxs[0]], pos[idxs[1]], pos[idxs[2]]
        v1, v2 = a - b, c - b
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-9 or n2 < 1e-9:
            return ""
        ang = float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1))))
        return f"∠({idxs[0]}–{idxs[1]}–{idxs[2]}) = {ang:.1f}°"
    return ""


def _add_measurement(p, pos, idxs, dark):
    idxs = [i for i in idxs if 0 <= i < len(pos)]
    if not idxs:
        return
    pts = pos[idxs]
    # highlight the picked atoms
    p.add_mesh(pv.PolyData(pts).glyph(geom=pv.Sphere(radius=0.5), scale=False, orient=False),
               color="#e5484d", style="wireframe", line_width=2)
    if len(idxs) >= 2:
        try:
            p.add_mesh(pv.lines_from_points(pts), color="#e5484d", line_width=4,
                       render_lines_as_tubes=True)
        except Exception:
            pass
    txt = measurement_text(pos, idxs)
    if txt:
        anchor = pts.mean(axis=0) if len(idxs) == 2 else pts[1]
        try:
            p.add_point_labels([anchor], [txt], font_size=13,
                               text_color="#ffffff", shape="rounded_rect",
                               shape_color="#e5484d", show_points=False, always_visible=True)
        except Exception:
            pass


def build_volume_grid(data, cell):
    """pv.StructuredGrid of volumetric data mapped onto a (possibly non-orthogonal)
    cell. Point scalar 'rho' is laid out to match the grid point order."""
    data = np.asarray(data, float)
    nx, ny, nz = data.shape
    cell = np.asarray(cell, float)
    fx = np.arange(nx) / nx
    fy = np.arange(ny) / ny
    fz = np.arange(nz) / nz
    FX, FY, FZ = np.meshgrid(fx, fy, fz, indexing="ij")
    X = FX * cell[0, 0] + FY * cell[1, 0] + FZ * cell[2, 0]
    Y = FX * cell[0, 1] + FY * cell[1, 1] + FZ * cell[2, 1]
    Z = FX * cell[0, 2] + FY * cell[1, 2] + FZ * cell[2, 2]
    grid = pv.StructuredGrid(X, Y, Z)
    grid["rho"] = data.ravel(order="F")
    return grid


class ElementStyleDialog(QtWidgets.QDialog):
    """Per-element color + radius-scale editor (applies to all live 3-D views)."""

    def __init__(self, elements, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Atom colors & sizes")
        self._rows = {}
        lay = QtWidgets.QVBoxLayout(self)
        grid = QtWidgets.QGridLayout(); lay.addLayout(grid)
        for c, h in enumerate(("Element", "Color", "Size ×")):
            grid.addWidget(QtWidgets.QLabel(f"<b>{h}</b>"), 0, c)
        for r, el in enumerate(elements, start=1):
            grid.addWidget(QtWidgets.QLabel(el), r, 0)
            btn = QtWidgets.QPushButton(); btn._color = element_color(el)
            btn.setStyleSheet(f"background:{btn._color}; min-width:54px;")
            btn.clicked.connect(lambda _=False, e=el: self._pick(e))
            grid.addWidget(btn, r, 1)
            sp = QtWidgets.QDoubleSpinBox(); sp.setRange(0.2, 3.0); sp.setSingleStep(0.05)
            sp.setValue(_rscale(el)); grid.addWidget(sp, r, 2)
            self._rows[el] = (btn, sp)
        bb = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        rb = bb.addButton("Reset all", QtWidgets.QDialogButtonBox.ResetRole)
        rb.clicked.connect(self._reset)
        bb.accepted.connect(self._apply); bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def _pick(self, el):
        from PySide6 import QtGui
        btn = self._rows[el][0]
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(btn._color), self, f"Color for {el}")
        if c.isValid():
            btn._color = c.name(); btn.setStyleSheet(f"background:{c.name()}; min-width:54px;")

    def _apply(self):
        colors = {el: b._color for el, (b, s) in self._rows.items()}
        scales = {el: s.value() for el, (b, s) in self._rows.items()}
        set_element_style(colors, scales)
        self.accept()

    def _reset(self):
        reset_element_style()
        self.reject()


class MoleculeView(QtWidgets.QWidget):
    """GPU 3-D structure viewer (drop-in replacement for the mpl StructureView)."""

    measured = QtCore.Signal(str)

    def __init__(self, parent=None, show_supercell=True):
        super().__init__(parent)
        self._atoms = None
        self._title = ""
        self._show_supercell = show_supercell
        self._last_atoms_id = None
        self._press = (0, 0)
        self._color_by = "element"
        self._measure_mode = False
        self._measure_atoms = []
        self._volume = None
        self._iso_level = None
        self._iso_visible = False
        self._iso_color = "#f5d020"
        self._iso_color2 = "#3a86ff"
        self._iso_two = False
        self._vol_channels = {}
        self._vol_cell = None
        self._vol_channel = None
        self._slice_on = False
        self._slice_axis = "c"
        self._slice_frac = 0.5

        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0); v.setSpacing(4)
        v.addLayout(self._build_bar(show_supercell))

        self.plotter = _make_interactor(self)
        v.addWidget(self.plotter.interactor, 1)

        self.readout = QtWidgets.QLabel("")
        self.readout.setStyleSheet("color:#7a8699; padding:1px 6px; font-size:8pt;")
        v.addWidget(self.readout)

        try:
            self.plotter.enable_anti_aliasing("msaa", multi_samples=8)
        except Exception:
            try:
                self.plotter.enable_anti_aliasing()
            except Exception:
                pass
        # 3-point "studio" lighting — without this the Qt interactor uses a single
        # headlight and every sphere looks like a flat disc.
        self._apply_lighting()
        try:
            self.plotter.enable_depth_peeling()
        except Exception:
            pass
        try:
            self.plotter.add_axes(interactive=False)
        except Exception:
            pass

        # drag = rotate, click (no drag) = pick an atom in measure mode
        try:
            self.plotter.iren.add_observer("LeftButtonPressEvent", self._on_press)
            self.plotter.iren.add_observer("LeftButtonReleaseEvent", self._on_release)
        except Exception:
            pass

        _INSTANCES.add(self)
        self.refresh()

    # ── control bar (two compact rows) ──
    def _build_bar(self, show_supercell):
        outer = QtWidgets.QVBoxLayout(); outer.setSpacing(2)
        r1 = QtWidgets.QHBoxLayout(); r1.setSpacing(8); outer.addLayout(r1)
        r2 = QtWidgets.QHBoxLayout(); r2.setSpacing(8); outer.addLayout(r2)

        r1.addWidget(QtWidgets.QLabel("style:"))
        self.style = QtWidgets.QComboBox()
        self.style.addItems(["Ball & stick", "Space-filling", "Wireframe"])
        self.style.currentIndexChanged.connect(self.refresh)
        r1.addWidget(self.style)
        r1.addWidget(QtWidgets.QLabel("color:"))
        self.color_by = QtWidgets.QComboBox(); self.color_by.addItems(COLOR_MODES)
        self.color_by.setToolTip("Color atoms by element, by charge, by force "
                                 "magnitude |F|, or by height z.")
        self.color_by.currentIndexChanged.connect(self._color_changed)
        r1.addWidget(self.color_by)
        self.cb_cell = QtWidgets.QCheckBox("cell"); self.cb_cell.setChecked(True)
        self.cb_cell.toggled.connect(self.refresh); r1.addWidget(self.cb_cell)
        self.cb_axes = QtWidgets.QCheckBox("axes"); self.cb_axes.setChecked(True)
        self.cb_axes.toggled.connect(self._toggle_axes); r1.addWidget(self.cb_axes)
        self.cb_labels = QtWidgets.QCheckBox("labels")
        self.cb_labels.toggled.connect(self.refresh); r1.addWidget(self.cb_labels)
        self.cb_persp = QtWidgets.QCheckBox("persp."); self.cb_persp.setChecked(True)
        self.cb_persp.toggled.connect(self._toggle_persp); r1.addWidget(self.cb_persp)
        b_elem = QtWidgets.QToolButton(); b_elem.setText("🎨")
        b_elem.setToolTip("Customise per-element colors & sizes")
        b_elem.clicked.connect(self._element_style); r1.addWidget(b_elem)
        b_vol = QtWidgets.QToolButton(); b_vol.setText("📦")
        b_vol.setToolTip("Load a CHGCAR / .cube volumetric file and show its isosurface")
        b_vol.clicked.connect(self._load_volume); r1.addWidget(b_vol)
        r1.addStretch(1)

        self.btn_measure = QtWidgets.QToolButton(); self.btn_measure.setText("📏 measure")
        self.btn_measure.setCheckable(True)
        self.btn_measure.setToolTip("Measure mode: click 2 atoms for a distance, "
                                    "3 for an angle (drag still rotates).")
        self.btn_measure.toggled.connect(self._toggle_measure)
        r2.addWidget(self.btn_measure)
        if show_supercell:
            r2.addWidget(QtWidgets.QLabel("cell:"))
            self.nx, self.ny, self.nz = self._spin(), self._spin(), self._spin()
            r2.addWidget(self.nx); r2.addWidget(QtWidgets.QLabel("×"))
            r2.addWidget(self.ny); r2.addWidget(QtWidgets.QLabel("×")); r2.addWidget(self.nz)
        else:
            self.nx = self.ny = self.nz = None
        r2.addStretch(1)
        for lab, fn in (("a", lambda: self._view_axis("yz")),
                        ("b", lambda: self._view_axis("xz")),
                        ("c", lambda: self._view_axis("xy")),
                        ("iso", self._view_iso)):
            b = QtWidgets.QToolButton(); b.setText(lab); b.setToolTip(f"View along {lab}")
            b.clicked.connect(fn); r2.addWidget(b)
        b_reset = QtWidgets.QToolButton(); b_reset.setText("⟲"); b_reset.setToolTip("Reset view")
        b_reset.clicked.connect(self._reset_view); r2.addWidget(b_reset)
        b_shot = QtWidgets.QToolButton(); b_shot.setText("📷"); b_shot.setToolTip("Export image (PNG)")
        b_shot.clicked.connect(self._screenshot); r2.addWidget(b_shot)

        # isosurface controls — hidden until a volumetric file is loaded
        self.iso_bar = QtWidgets.QWidget()
        ih = QtWidgets.QHBoxLayout(self.iso_bar); ih.setContentsMargins(0, 0, 0, 0); ih.setSpacing(6)
        self.cb_iso = QtWidgets.QCheckBox("iso"); self.cb_iso.setChecked(True)
        self.cb_iso.toggled.connect(self._iso_toggled); ih.addWidget(self.cb_iso)
        self.vol_channel = QtWidgets.QComboBox()
        self.vol_channel.setToolTip("Which volumetric channel to show (total / spin).")
        self.vol_channel.currentIndexChanged.connect(self._channel_changed)
        ih.addWidget(self.vol_channel)
        ih.addWidget(QtWidgets.QLabel("level:"))
        self.iso_spin = QtWidgets.QDoubleSpinBox(); self.iso_spin.setDecimals(4)
        self.iso_spin.valueChanged.connect(self._iso_level_changed); ih.addWidget(self.iso_spin)
        self.iso_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.iso_slider.setRange(1, 99); self.iso_slider.setValue(20)
        self.iso_slider.valueChanged.connect(self._iso_slider_changed); ih.addWidget(self.iso_slider, 1)
        b_isocol = QtWidgets.QToolButton(); b_isocol.setText("＋clr"); b_isocol.setToolTip("Positive isosurface color")
        b_isocol.clicked.connect(self._iso_pick_color); ih.addWidget(b_isocol)
        self.cb_two = QtWidgets.QCheckBox("±"); self.cb_two.setToolTip("Also draw the −level surface (spin / sign-changing data).")
        self.cb_two.toggled.connect(self._two_toggled); ih.addWidget(self.cb_two)
        b_isocol2 = QtWidgets.QToolButton(); b_isocol2.setText("−clr"); b_isocol2.setToolTip("Negative isosurface color")
        b_isocol2.clicked.connect(self._iso_pick_color2); ih.addWidget(b_isocol2)
        self.cb_slice = QtWidgets.QCheckBox("slice"); self.cb_slice.setToolTip("Show a density heatmap on a cut plane.")
        self.cb_slice.toggled.connect(self._slice_toggled); ih.addWidget(self.cb_slice)
        self.slice_axis = QtWidgets.QComboBox(); self.slice_axis.addItems(["a", "b", "c"])
        self.slice_axis.setCurrentText("c")
        self.slice_axis.currentTextChanged.connect(self._slice_axis_changed); ih.addWidget(self.slice_axis)
        self.slice_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slice_slider.setRange(0, 100); self.slice_slider.setValue(50)
        self.slice_slider.valueChanged.connect(self._slice_pos_changed); ih.addWidget(self.slice_slider, 1)
        b_isoclr = QtWidgets.QToolButton(); b_isoclr.setText("✕")
        b_isoclr.setToolTip("Remove the volumetric data")
        b_isoclr.clicked.connect(self._iso_clear); ih.addWidget(b_isoclr)
        self.iso_bar.setVisible(False)
        outer.addWidget(self.iso_bar)
        self._iso_min = 0.0; self._iso_max = 1.0
        return outer

    def _color_changed(self, _i):
        self._color_by = _COLOR_KEY.get(self.color_by.currentText(), "element")
        self.refresh()

    def _element_style(self):
        a = self._atoms
        els = (sorted(set(a.get_chemical_symbols())) if a is not None
               else ["H", "C", "N", "O", "Cu", "Pd"])
        ElementStyleDialog(els, self).exec()

    # ── volumetric isosurface / slice (CHGCAR / cube) ──
    def _clear_volume(self):
        """Drop any loaded volumetric data and reset isosurface/slice state.

        Called when a new structure is shown so a previously loaded
        CHGCAR/cube isosurface or density slice does not leak onto an
        unrelated structure. Does NOT call refresh() — the caller renders."""
        self._volume = None
        self._iso_visible = False
        self._slice_on = False
        self._vol_channels = {}
        self._vol_cell = None
        self._vol_channel = None
        self._iso_level = None
        self._iso_pairs = None
        # hide the isosurface control bar (it is only shown once data is loaded)
        bar = getattr(self, "iso_bar", None)
        if bar is not None:
            try:
                bar.setVisible(False)
            except Exception:
                pass

    def _load_volume(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load volumetric file", "",
            "Volumetric (CHGCAR* CHG* *.cube *.cub);;All files (*)")
        if not path:
            return
        try:
            from mlcat.core.volumetric import read_volumetric
            atoms, channels, cell = read_volumetric(path)
            if not channels:
                raise ValueError("no volumetric data found in file")
            self._vol_channels = channels
            self._vol_cell = np.asarray(cell, float)
            if atoms is not None and len(atoms):
                self._atoms = atoms
                self._title = os.path.basename(path)
                self._measure_atoms = []
            self.vol_channel.blockSignals(True)
            self.vol_channel.clear(); self.vol_channel.addItems(list(channels.keys()))
            self.vol_channel.setVisible(len(channels) > 1)
            self.vol_channel.blockSignals(False)
            self._iso_visible = True
            self.cb_iso.blockSignals(True); self.cb_iso.setChecked(True); self.cb_iso.blockSignals(False)
            self.iso_bar.setVisible(True)
            self._last_atoms_id = None       # force camera reset to fit the volume
            self._set_channel(list(channels.keys())[0])
            self.readout.setText(f"volume: {os.path.basename(path)}  "
                                 f"channel(s): {', '.join(channels.keys())}")
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Load volume failed", str(e))

    def _set_channel(self, name):
        data = self._vol_channels.get(name)
        if data is None:
            return
        self._vol_channel = name
        self._volume = build_volume_grid(data, self._vol_cell)
        self._iso_min, self._iso_max = float(np.min(data)), float(np.max(data))
        # default level: 20% up the range; for signed (spin) data prefer a positive value
        if self._iso_max > 0:
            lvl = 0.30 * self._iso_max
        else:
            lvl = self._iso_min + 0.20 * (self._iso_max - self._iso_min)
        self._iso_level = lvl
        # spin/sign-changing data → default to ± two-color
        self._iso_two = self._iso_min < -1e-9 and self._iso_max > 1e-9
        self.cb_two.blockSignals(True); self.cb_two.setChecked(self._iso_two); self.cb_two.blockSignals(False)
        self.iso_spin.blockSignals(True)
        self.iso_spin.setRange(self._iso_min, self._iso_max)
        self.iso_spin.setSingleStep(max((self._iso_max - self._iso_min) / 200, 1e-9))
        self.iso_spin.setValue(lvl); self.iso_spin.blockSignals(False)
        rng = (self._iso_max - self._iso_min) or 1.0
        self.iso_slider.blockSignals(True)
        self.iso_slider.setValue(int(min(99, max(1, round(100 * (lvl - self._iso_min) / rng)))))
        self.iso_slider.blockSignals(False)
        self.refresh()

    def _channel_changed(self, _i):
        name = self.vol_channel.currentText()
        if name:
            self._set_channel(name)

    def _two_toggled(self, on):
        self._iso_two = bool(on); self.refresh()

    def _iso_pick_color2(self):
        from PySide6 import QtGui
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(self._iso_color2), self,
                                            "Negative isosurface color")
        if c.isValid():
            self._iso_color2 = c.name(); self.refresh()

    def _slice_toggled(self, on):
        self._slice_on = bool(on); self.refresh()

    def _slice_axis_changed(self, ax):
        self._slice_axis = ax; self.refresh()

    def _slice_pos_changed(self, val):
        self._slice_frac = val / 100.0; self.refresh()

    def _iso_toggled(self, on):
        self._iso_visible = bool(on); self.refresh()

    def _iso_level_changed(self, val):
        self._iso_level = float(val)
        rng = (self._iso_max - self._iso_min) or 1.0
        frac = int(round(100 * (val - self._iso_min) / rng))
        self.iso_slider.blockSignals(True)
        self.iso_slider.setValue(min(99, max(1, frac)))
        self.iso_slider.blockSignals(False)
        self.refresh()

    def _iso_slider_changed(self, frac):
        lvl = self._iso_min + (frac / 100.0) * (self._iso_max - self._iso_min)
        self.iso_spin.blockSignals(True); self.iso_spin.setValue(lvl); self.iso_spin.blockSignals(False)
        self._iso_level = lvl; self.refresh()

    def _iso_pick_color(self):
        from PySide6 import QtGui
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(self._iso_color), self, "Isosurface color")
        if c.isValid():
            self._iso_color = c.name(); self.refresh()

    def _iso_clear(self):
        self._volume = None; self._iso_visible = False
        self._vol_channels = {}; self._vol_cell = None; self._slice_on = False
        self.cb_slice.blockSignals(True); self.cb_slice.setChecked(False); self.cb_slice.blockSignals(False)
        self.iso_bar.setVisible(False); self.readout.setText(""); self.refresh()

    def _slice_plane(self):
        """(normal, origin) for the current slice axis/position, or None."""
        if self._vol_cell is None:
            return None
        cell = np.asarray(self._vol_cell, float)
        ax = {"a": 0, "b": 1, "c": 2}[self._slice_axis]
        others = [i for i in (0, 1, 2) if i != ax]
        normal = np.cross(cell[others[0]], cell[others[1]])
        nn = np.linalg.norm(normal)
        normal = normal / nn if nn > 1e-9 else np.array([0.0, 0.0, 1.0])
        origin = (0.5 * cell[others[0]] + 0.5 * cell[others[1]]
                  + self._slice_frac * cell[ax])
        return (normal, origin)

    def _toggle_measure(self, on):
        self._measure_mode = bool(on)
        self._measure_atoms = []
        if on:
            self.readout.setText("measure: click 2 atoms for a distance, 3 for an angle "
                                 "(drag still rotates).")
        else:
            self.measured.emit(""); self.readout.setText("")
        self.refresh()

    def _spin(self):
        s = QtWidgets.QSpinBox(); s.setRange(1, 8); s.setValue(1); s.setFixedWidth(46)
        s.valueChanged.connect(self.refresh)
        return s

    # ── public API (matches StructureView) ──
    def show_atoms(self, atoms, title=""):
        self._atoms = atoms; self._title = title
        self._measure_atoms = []
        self._clear_volume()
        self.refresh()

    def clear(self):
        self._atoms = None
        self._clear_volume()
        try:
            self.plotter.clear()
            self.plotter.render()
        except Exception:
            pass

    # ── rendering ──
    def _display_atoms(self):
        a = self._atoms
        if a is None:
            return None
        if self.nx is not None:
            r = (self.nx.value(), self.ny.value(), self.nz.value())
            if r != (1, 1, 1):
                try:
                    a = a.repeat(r)
                except Exception:
                    pass
        return a

    def _apply_lighting(self):
        """3-point light kit (replaces the flat single headlight)."""
        try:
            self.plotter.remove_all_lights()
            self.plotter.enable_lightkit()
        except Exception:
            pass

    def refresh(self):
        try:
            self.plotter.clear()
        except Exception:
            return
        self._apply_lighting()                # clear() can drop the lights → re-add
        disp = self._display_atoms()
        style = {0: "ballstick", 1: "spacefill", 2: "wireframe"}[self.style.currentIndex()]
        measure = self._measure_atoms if self._measure_mode else None
        vol = self._volume if (self._iso_visible or self._slice_on) else None
        iso_pairs = []
        if self._iso_visible and self._iso_level is not None:
            iso_pairs.append((self._iso_level, self._iso_color))
            if self._iso_two:
                iso_pairs.append((-abs(self._iso_level), self._iso_color2))
        slice_plane = self._slice_plane() if (self._slice_on and vol is not None) else None
        populate_plotter(self.plotter, disp, style=style,
                         show_cell=self.cb_cell.isChecked(),
                         show_labels=self.cb_labels.isChecked(), dark=_DARK,
                         color_by=self._color_by, measure=measure,
                         volume=vol, iso_pairs=iso_pairs, slice_plane=slice_plane,
                         iso_color=self._iso_color)
        if self._title:
            try:
                self.plotter.add_text(self._title, position="upper_left", font_size=9,
                                      color="#e6e9f0" if _DARK else "#1b2330")
            except Exception:
                pass
        try:
            self.plotter.show_axes() if self.cb_axes.isChecked() else self.plotter.hide_axes()
        except Exception:
            pass
        new_id = id(self._atoms)
        if new_id != self._last_atoms_id:
            self._last_atoms_id = new_id
            try:
                self.plotter.reset_camera()
            except Exception:
                pass
        try:
            self.plotter.render()
        except Exception:
            pass

    # ── view controls ──
    def _toggle_axes(self, on):
        try:
            self.plotter.show_axes() if on else self.plotter.hide_axes()
            self.plotter.render()
        except Exception:
            pass

    def _toggle_persp(self, on):
        try:
            if on:
                self.plotter.disable_parallel_projection()
            else:
                self.plotter.enable_parallel_projection()
            self.plotter.render()
        except Exception:
            pass

    def _view_axis(self, plane):
        try:
            {"xy": self.plotter.view_xy, "xz": self.plotter.view_xz,
             "yz": self.plotter.view_yz}[plane]()
            self.plotter.render()
        except Exception:
            pass

    def _view_iso(self):
        try:
            self.plotter.view_isometric(); self.plotter.render()
        except Exception:
            pass

    def _reset_view(self):
        try:
            self.plotter.reset_camera(); self.plotter.render()
        except Exception:
            pass

    def _screenshot(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export 3-D image", "", "PNG image (*.png)")
        if not path:
            return
        if not path.lower().endswith(".png"):
            path += ".png"
        try:
            self.plotter.screenshot(path, scale=3)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Export failed", str(e))

    # ── click-to-pick an atom in measure mode (drag still rotates) ──
    def _on_press(self, obj, _evt):
        try:
            self._press = obj.GetEventPosition()
        except Exception:
            self._press = (0, 0)

    def _on_release(self, obj, _evt):
        if not self._measure_mode:
            return
        try:
            x, y = obj.GetEventPosition()
        except Exception:
            return
        x0, y0 = self._press
        if (x - x0) ** 2 + (y - y0) ** 2 > 25:     # it was a drag → rotate, not a pick
            return
        self._pick_atom_for_measure(x, y)

    def _nearest(self, x, y, world_points, max_px2=256):
        """Index of the world point whose screen projection is nearest (x, y)."""
        ren = self.plotter.renderer
        best = None
        for i, wp in enumerate(world_points):
            ren.SetWorldPoint(float(wp[0]), float(wp[1]), float(wp[2]), 1.0)
            ren.WorldToDisplay()
            dx, dy, _dz = ren.GetDisplayPoint()
            d2 = (dx - x) ** 2 + (dy - y) ** 2
            if d2 < max_px2 and (best is None or d2 < best[1]):
                best = (i, d2)
        return None if best is None else best[0]

    def _pick_atom_for_measure(self, x, y):
        disp = self._display_atoms()
        if disp is None or len(disp) == 0:
            return
        pos = np.asarray(disp.get_positions(), float)
        idx = self._nearest(x, y, pos, max_px2=256)
        if idx is None:
            return
        if len(self._measure_atoms) >= 3:
            self._measure_atoms = []
        self._measure_atoms.append(int(idx))
        txt = measurement_text(pos, self._measure_atoms)
        self.measured.emit(txt)
        self.readout.setText(txt or f"picked atoms: {', '.join(map(str, self._measure_atoms))}")
        self.refresh()

    def closeEvent(self, ev):
        try:
            self.plotter.close()
        except Exception:
            pass
        super().closeEvent(ev)


# ── Wulff construction (GPU) ──────────────────────────────────────────────────
def _facet_polydata(tris):
    verts = []; vmap = {}; faces = []
    def vid(pt):
        key = (round(float(pt[0]), 5), round(float(pt[1]), 5), round(float(pt[2]), 5))
        if key not in vmap:
            vmap[key] = len(verts); verts.append([float(pt[0]), float(pt[1]), float(pt[2])])
        return vmap[key]
    for t in tris:
        t = np.asarray(t, float)
        if t.shape != (3, 3):
            continue
        faces += [3, vid(t[0]), vid(t[1]), vid(t[2])]
    if not faces:
        return None
    return pv.PolyData(np.asarray(verts, float), np.asarray(faces, int))


def populate_wulff(p, wshape, color_map=None, dark=False):
    bg = _BG_DARK if dark else _BG_LIGHT
    try:
        p.set_background(bg[0], top=bg[1])
    except Exception:
        p.set_background(bg[1])
    if wshape is None:
        p.add_text("No Wulff shape", position="upper_edge", font_size=11,
                   color="#cccccc" if dark else "#555555")
        return
    legend = []
    for facet in wshape.facets:
        tris = getattr(facet, "points", None)
        if not tris:
            continue
        mesh = _facet_polydata(tris)
        if mesh is None:
            continue
        hkl = tuple(int(x) for x in facet.miller)
        color = (color_map or {}).get(hkl, "#cccccc")
        p.add_mesh(mesh, color=color, show_edges=True,
                   edge_color="#dddddd" if dark else "#222222", line_width=1,
                   smooth_shading=False, specular=0.25, specular_power=12, ambient=0.30)
        lbl = f"({hkl[0]} {hkl[1]} {hkl[2]})"
        if lbl not in [e[0] for e in legend]:
            legend.append([lbl, color])
    if legend:
        try:
            maxlen = max(len(l[0]) for l in legend)
            w = min(0.42, 0.024 * maxlen + 0.10)
            h = min(0.6, 0.055 * len(legend) + 0.04)
            p.add_legend(legend, bcolor=("#23272f" if dark else "#ffffff"),
                         border=True, size=(w, h), loc="upper left", face="rectangle")
        except Exception:
            pass


class WulffView(QtWidgets.QWidget):
    """GPU Wulff-shape viewer (per-facet colored mesh, lit, with a legend)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._wshape = None
        self._cmap = None
        v = QtWidgets.QVBoxLayout(self); v.setContentsMargins(0, 0, 0, 0); v.setSpacing(4)
        bar = QtWidgets.QHBoxLayout(); bar.addStretch(1); v.addLayout(bar)
        for lab, fn in (("iso", self._iso), ("⟲", self._reset)):
            b = QtWidgets.QToolButton(); b.setText(lab); b.clicked.connect(fn); bar.addWidget(b)
        b_shot = QtWidgets.QToolButton(); b_shot.setText("📷")
        b_shot.setToolTip("Export image (PNG)"); b_shot.clicked.connect(self._screenshot)
        bar.addWidget(b_shot)

        self.plotter = _make_interactor(self)
        v.addWidget(self.plotter.interactor, 1)
        try:
            self.plotter.enable_anti_aliasing("msaa", multi_samples=8)
        except Exception:
            pass
        for fn in ("enable_depth_peeling",):
            try:
                getattr(self.plotter, fn)()
            except Exception:
                pass
        self._apply_lighting()
        try:
            self.plotter.add_axes(interactive=False)
        except Exception:
            pass
        _INSTANCES.add(self)

    def _apply_lighting(self):
        try:
            self.plotter.remove_all_lights()
            self.plotter.enable_lightkit()
        except Exception:
            pass

    def show_wulff(self, wshape, color_map=None, area_fractions=None):
        self._wshape = wshape; self._cmap = color_map
        try:
            self.plotter.clear()
        except Exception:
            return
        self._apply_lighting()
        populate_wulff(self.plotter, wshape, color_map, _DARK)
        try:
            self.plotter.reset_camera(); self.plotter.render()
        except Exception:
            pass

    def refresh(self):                       # for theme propagation
        if self._wshape is not None:
            self.show_wulff(self._wshape, self._cmap)

    def export_image(self, path):
        self.plotter.screenshot(path, scale=3)

    def clear(self):
        self._wshape = None
        try:
            self.plotter.clear(); self.plotter.render()
        except Exception:
            pass

    def _iso(self):
        try:
            self.plotter.view_isometric(); self.plotter.render()
        except Exception:
            pass

    def _reset(self):
        try:
            self.plotter.reset_camera(); self.plotter.render()
        except Exception:
            pass

    def _screenshot(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export Wulff image", "", "PNG image (*.png)")
        if not path:
            return
        if not path.lower().endswith(".png"):
            path += ".png"
        try:
            self.plotter.screenshot(path, scale=3)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Export failed", str(e))

    def closeEvent(self, ev):
        try:
            self.plotter.close()
        except Exception:
            pass
        super().closeEvent(ev)
