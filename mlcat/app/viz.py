"""
viz.py
Matplotlib rendering embedded in Qt (no QtWebEngine/Chromium → easy to package).
All renderers draw onto a provided Figure so they can live inside MplCanvas.
"""

from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PySide6 import QtWidgets

from mlcat.core.surface_generator import _element_color
from mlcat.core.wulff import build_color_map


# ── theme-aware plotting ─────────────────────────────────────────────────────
_DARK = False


def set_dark(flag: bool):
    """Switch matplotlib rcParams to match the app's light/dark theme.

    rcParams are read when artists are created, so each subsequent render (which
    clears the figure and rebuilds axes) picks up the new colours automatically.
    """
    global _DARK
    _DARK = bool(flag)
    try:
        from . import viz3d
        viz3d.set_dark(_DARK)
    except Exception:
        pass
    import matplotlib as mpl
    if _DARK:
        mpl.rcParams.update({
            "figure.facecolor": "#1e2128", "axes.facecolor": "#1e2128",
            "savefig.facecolor": "#1e2128", "text.color": "#e6e9f0",
            "axes.labelcolor": "#e6e9f0", "axes.edgecolor": "#3a4150",
            "axes.titlecolor": "#e6e9f0", "xtick.color": "#9aa4b6",
            "ytick.color": "#9aa4b6", "grid.color": "#2e333e",
            "legend.facecolor": "#252932", "legend.edgecolor": "#3a4150",
            "legend.labelcolor": "#e6e9f0",
        })
    else:
        mpl.rcParams.update({
            "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff",
            "savefig.facecolor": "#ffffff", "text.color": "#1b2330",
            "axes.labelcolor": "#1b2330", "axes.edgecolor": "#c9d0db",
            "axes.titlecolor": "#1b2330", "xtick.color": "#445566",
            "ytick.color": "#445566", "grid.color": "#dfe4ec",
            "legend.facecolor": "#ffffff", "legend.edgecolor": "#dddddd",
            "legend.labelcolor": "#1b2330",
        })


def _fig_bg() -> str:
    return "#1e2128" if _DARK else "#ffffff"


def _style_panes(ax):
    """Theme the mplot3d background panes to the current mode."""
    face = "#23262e" if _DARK else "#ffffff"
    edge = "#3a4150" if _DARK else "#e2e7ef"
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        try:
            axis.pane.set_facecolor(face)
            axis.pane.set_edgecolor(edge)
            axis.pane.set_alpha(1.0)
        except Exception:
            pass


# ── covalent-ish radii for marker sizing (Å); fallback 1.2 ───────────────────
_RADII = {
    "H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57, "S": 1.05,
    "Cl": 1.02, "Cu": 1.32, "Pd": 1.39, "Zn": 1.22, "Pt": 1.36, "Au": 1.36,
    "Fe": 1.32, "Ni": 1.24, "Ag": 1.45, "Ti": 1.60, "Al": 1.21, "Mg": 1.41,
    "Sb": 1.39,
}


class MplCanvas(QtWidgets.QWidget):
    """A matplotlib figure + navigation toolbar as a single widget."""

    def __init__(self, parent=None, projection=None):
        super().__init__(parent)
        # fixed 100 dpi: an on-screen canvas is laid out in screen pixels, so a
        # user's matplotlibrc `figure.dpi` (often 150-300 for notebooks/papers)
        # must not scale its text and squeeze the layout; HiDPI screens are
        # handled by Qt's device pixel ratio, image exports pass their own dpi
        self.fig = Figure(figsize=(5, 4), dpi=100, tight_layout=True)
        self.fig.set_facecolor(_fig_bg())
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.toolbar)
        lay.addWidget(self.canvas)
        self._projection = projection
        # layout fix-up of the current plot that depends on the canvas size in
        # pixels (e.g. the bar-label headroom); re-run after every resize
        self.after_resize = None
        self.canvas.mpl_connect("resize_event", self._on_resize)

    def _on_resize(self, _event=None):
        fn = self.after_resize
        if fn is not None:
            try:
                fn()
            except Exception:
                pass

    def clear(self):
        self.after_resize = None
        self.fig.clear()
        self.fig.set_facecolor(_fig_bg())      # an empty canvas follows the theme too

    def draw(self):
        self.canvas.draw_idle()

    def ax3d(self):
        self.after_resize = None
        self.fig.clear()
        self.fig.set_facecolor(_fig_bg())
        ax = self.fig.add_subplot(111, projection="3d")
        _style_panes(ax)
        return ax

    def ax2d(self):
        self.after_resize = None
        self.fig.clear()
        self.fig.set_facecolor(_fig_bg())
        return self.fig.add_subplot(111)


# ── 3D atoms ─────────────────────────────────────────────────────────────────
def _fixed_mask(atoms):
    mask = [False] * len(atoms)
    for c in getattr(atoms, "constraints", []) or []:
        idx = getattr(c, "index", None)
        if idx is not None:
            for i in idx:
                mask[i] = True
    return mask


_FIXED_EDGE = "#d61f1f"   # red outline marks fixed atoms


def render_atoms(canvas: MplCanvas, atoms, title="", *, show_axes=True,
                 style="cpk", repeat=(1, 1, 1), show_cell=True):
    """Render an ASE Atoms in 3D.

    style    : 'cpk' (filled spheres) or 'ballstick' (smaller spheres + bonds)
    repeat   : (nx,ny,nz) display supercell
    show_axes: hide the xyz axes/grid when False
    Fixed (constrained) atoms get a red outline + a legend entry.
    Performance: atoms are scattered in ONE call per element (not per atom).
    """
    ax = canvas.ax3d()
    if atoms is None or len(atoms) == 0:
        ax.set_title("No structure")
        if not show_axes:
            ax.set_axis_off()
        canvas.draw(); return

    rx, ry, rz = (max(1, int(repeat[0])), max(1, int(repeat[1])), max(1, int(repeat[2])))
    disp = atoms
    if (rx, ry, rz) != (1, 1, 1):
        try:
            disp = atoms.repeat((rx, ry, rz))
        except Exception:
            disp = atoms
    pos = disp.get_positions()
    syms = np.asarray(disp.get_chemical_symbols())
    mask = np.asarray(_fixed_mask(disp), dtype=bool)
    ball = (style == "ballstick")
    scale = 95.0 if ball else 230.0

    for el in sorted(set(syms.tolist())):
        col = _element_color(el)
        size = scale * (_RADII.get(el, 1.2) ** 2)
        free = (syms == el) & (~mask)
        fix = (syms == el) & mask
        if free.any():
            P = pos[free]
            ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=size, c=col,
                       edgecolors="k", linewidths=0.6, depthshade=True)
        if fix.any():
            P = pos[fix]
            ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=size * (0.7 if ball else 0.6),
                       c=col, edgecolors=_FIXED_EDGE, linewidths=1.4,
                       alpha=0.9, depthshade=True)
    if ball:
        _draw_bonds(ax, disp)
    if show_cell:
        try:
            _draw_cell(ax, disp.get_cell())
        except Exception:
            pass

    ttl = title or f"{disp.get_chemical_formula()}  ({len(disp)} atoms)"
    if (rx, ry, rz) != (1, 1, 1):
        ttl += f"   [{rx}×{ry}×{rz}]"
    ax.set_title(ttl)
    _equal_3d(ax, pos)
    _legend_elements(ax, syms.tolist(), bool(mask.any()))
    if not show_axes:
        ax.set_axis_off()
    canvas.draw()


def _draw_bonds(ax, atoms, max_bonds=6000):
    """Draw bonds (ball-and-stick) as a single Line3DCollection (fast)."""
    try:
        from ase.neighborlist import neighbor_list, natural_cutoffs
        from mpl_toolkits.mplot3d.art3d import Line3DCollection
        ii, jj, DD = neighbor_list("ijD", atoms, natural_cutoffs(atoms, mult=1.2))
    except Exception:
        return
    pos = atoms.get_positions()
    segs = []
    for a, b, d in zip(ii, jj, DD):
        if a < b:
            segs.append([pos[a], pos[a] + d])
            if len(segs) >= max_bonds:
                break
    if segs:
        col = "#9aa4b6" if _DARK else "#6b7280"
        ax.add_collection3d(Line3DCollection(segs, colors=col, linewidths=2.0))


def _draw_cell(ax, cell):
    cell = np.asarray(cell)
    origin = np.zeros(3)
    pts = [origin, cell[0], cell[1], cell[2],
           cell[0] + cell[1], cell[0] + cell[2], cell[1] + cell[2],
           cell[0] + cell[1] + cell[2]]
    edges = [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5), (2, 4), (2, 6),
             (3, 5), (3, 6), (4, 7), (5, 7), (6, 7)]
    for a, b in edges:
        xs = [pts[a][0], pts[b][0]]; ys = [pts[a][1], pts[b][1]]; zs = [pts[a][2], pts[b][2]]
        ax.plot(xs, ys, zs, c="0.6", lw=0.6)


def _equal_3d(ax, pos):
    pos = np.asarray(pos)
    if len(pos) == 0:
        return
    mins = pos.min(0); maxs = pos.max(0)
    centers = (mins + maxs) / 2
    r = (maxs - mins).max() / 2 + 1.0
    ax.set_xlim(centers[0] - r, centers[0] + r)
    ax.set_ylim(centers[1] - r, centers[1] + r)
    ax.set_zlim(centers[2] - r, centers[2] + r)
    ax.set_xlabel("x (Å)"); ax.set_ylabel("y (Å)"); ax.set_zlabel("z (Å)")


def _legend_elements(ax, syms, has_fixed=False):
    from matplotlib.lines import Line2D
    seen = []
    handles = []
    for s in syms:
        if s in seen:
            continue
        seen.append(s)
        handles.append(Line2D([0], [0], marker="o", color="w",
                              markerfacecolor=_element_color(s), markeredgecolor="k",
                              markersize=8, label=s))
    if has_fixed:
        handles.append(Line2D([0], [0], marker="o", color="w",
                              markerfacecolor="#cccccc", markeredgecolor=_FIXED_EDGE,
                              markeredgewidth=1.6, markersize=8, label="fixed"))
    if handles:
        ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.7)


# ── Wulff 3D ─────────────────────────────────────────────────────────────────
def render_wulff(canvas: MplCanvas, wulff_shape, color_map=None):
    ax = canvas.ax3d()
    cmap = color_map or build_color_map([f.miller for f in wulff_shape.facets])
    drawn = {}
    allpts = []
    for facet in wulff_shape.facets:
        tris = facet.points          # list of triangles, each a list of 3 xyz points
        if not tris:
            continue
        polys = [np.asarray(t, dtype=float) for t in tris if len(t) >= 3]
        if not polys:
            continue
        hkl = tuple(facet.miller)
        color = cmap.get(hkl, "#888888")
        poly = Poly3DCollection(polys, alpha=0.9)
        poly.set_facecolor(color)
        poly.set_edgecolor("k")
        poly.set_linewidth(0.2)
        ax.add_collection3d(poly)
        drawn[hkl] = color
        for t in polys:
            allpts.extend(t.tolist())
    if allpts:
        # equal, tight limits (relative padding: the shape's size is arbitrary,
        # an absolute 1 Å margin as for atoms would shrink it to a dot)
        P = np.asarray(allpts)
        c = (P.min(0) + P.max(0)) / 2
        r = float((P.max(0) - P.min(0)).max()) / 2 * 1.05 or 1.0
        ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r)
        ax.set_zlim(c[2] - r, c[2] + r)
        try:
            ax.set_box_aspect((1, 1, 1))
        except Exception:
            pass
    # the polyhedron uses the surface energies as plane distances: its size is in
    # arbitrary units, so no (Å) axes (as in pymatgen's own Wulff plots)
    ax.set_axis_off()
    ax.set_title("Wulff construction")
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=c, edgecolor="k", label=f"({h[0]} {h[1]} {h[2]})")
               for h, c in drawn.items()]
    ax.legend(handles=handles, loc="upper left", fontsize=8, framealpha=0.7)
    canvas.draw()


# ── bar chart ────────────────────────────────────────────────────────────────
def render_bar(canvas: MplCanvas, results, unit="J/m^2", color_map=None,
               area_fractions=None):
    ax = canvas.ax2d()
    if not results:
        ax.set_title("No surface energies"); canvas.draw(); return
    millers = [r.miller for r in results]
    cmap = color_map or build_color_map(millers)
    labels = [f"({h[0]} {h[1]} {h[2]})" for h in millers]
    if unit == "eV/A^2":
        vals = [r.energy_ev_ang2 for r in results]; ylab = "γ (eV/Å²)"
    else:
        vals = [r.energy_j_m2 for r in results]; ylab = "γ (J/m²)"
    colors = [cmap.get(h, "#888888") for h in millers]
    bars = ax.bar(labels, vals, color=colors, edgecolor="k", linewidth=0.6)
    ax.set_ylabel(ylab)
    ax.set_title("Surface energy per facet")
    texts = []
    for b, h in zip(bars, millers):
        txt = f"{b.get_height():.3f}"
        if area_fractions and h in area_fractions:
            txt += f"\n{area_fractions[h]*100:.0f}%"
        texts.append(ax.text(b.get_x() + b.get_width() / 2, b.get_height(), txt,
                             ha="center", va="bottom", fontsize=8))
    ax.tick_params(axis="x", rotation=30)
    # headroom above the bars for their labels, sized from the labels' rendered
    # height so they never run into the axes title, also on a short canvas;
    # refitted whenever the canvas is resized
    top = max([v for v in vals if v == v] + [0.0])
    if top > 0:
        ax.set_ylim(0, top * 1.2)

        def refit():
            _fit_bar_labels(ax, texts, top)
            canvas.draw()
        refit()
        canvas.after_resize = refit
    else:
        canvas.draw()


def _fit_bar_labels(ax, texts, top, pad_px=4.0):
    """Set the y limit so every label above its bar ends inside the axes (below
    the title), measured in pixels for the current canvas size."""
    fig = ax.figure
    try:
        fig.canvas.draw()            # applies the layout; extents need a renderer
        renderer = fig.canvas.get_renderer()
    except Exception:
        return
    y1 = top * 1.05
    for _ in range(4):               # the layout (tick labels) may move a little
        height = ax.get_window_extent(renderer).height
        if height <= 1:
            return
        need = y1
        for t in texts:
            frac = min((t.get_window_extent(renderer).height + pad_px) / height, 0.8)
            v = float(t.get_position()[1])
            if v == v and v > 0:
                need = max(need, v / (1.0 - frac))
        cur = ax.get_ylim()[1]
        if abs(need - cur) <= 1e-3 * max(abs(cur), 1e-12):
            return
        ax.set_ylim(0, need)
        y1 = need
        fig.canvas.draw()


# ── interactive structure viewer (controls: axes / style / supercell) ─────────
class MplStructureView(QtWidgets.QWidget):
    """Matplotlib 3-D structure viewer (fallback when VTK/PyVista is unavailable).

    Controls: show/hide axes, CPK ↔ ball-and-stick, and a display supercell
    (nx,ny,nz). Zoom/pan/rotate come from the embedded matplotlib toolbar.
    Use ``show_atoms(atoms, title)`` to display; settings re-render the cached
    structure without the caller re-supplying it.
    """

    def __init__(self, parent=None, show_supercell=True):
        super().__init__(parent)
        self._atoms = None
        self._title = ""
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0); v.setSpacing(4)

        bar = QtWidgets.QHBoxLayout(); bar.setSpacing(8)
        self.cb_axes = QtWidgets.QCheckBox("axes"); self.cb_axes.setChecked(True)
        self.cb_axes.toggled.connect(self.refresh)
        bar.addWidget(self.cb_axes)
        bar.addWidget(QtWidgets.QLabel("style:"))
        self.style = QtWidgets.QComboBox(); self.style.addItems(["CPK", "Ball & stick"])
        self.style.currentIndexChanged.connect(self.refresh)
        bar.addWidget(self.style)
        if show_supercell:
            bar.addWidget(QtWidgets.QLabel("cell:"))
            self.nx, self.ny, self.nz = self._spin(), self._spin(), self._spin()
            bar.addWidget(self.nx); bar.addWidget(QtWidgets.QLabel("×")); bar.addWidget(self.ny)
            bar.addWidget(QtWidgets.QLabel("×")); bar.addWidget(self.nz)
        else:
            self.nx = self.ny = self.nz = None
        bar.addStretch(1)
        v.addLayout(bar)

        self.canvas = MplCanvas(self)
        v.addWidget(self.canvas, 1)

    def _spin(self):
        s = QtWidgets.QSpinBox(); s.setRange(1, 8); s.setValue(1); s.setFixedWidth(48)
        s.valueChanged.connect(self.refresh)
        return s

    def show_atoms(self, atoms, title=""):
        self._atoms = atoms
        self._title = title
        self.refresh()

    def clear(self):
        self._atoms = None
        self.canvas.clear(); self.canvas.draw()

    def refresh(self):
        rep = ((self.nx.value(), self.ny.value(), self.nz.value())
               if self.nx is not None else (1, 1, 1))
        style = "ballstick" if self.style.currentIndex() == 1 else "cpk"
        render_atoms(self.canvas, self._atoms, title=self._title,
                     show_axes=self.cb_axes.isChecked(), style=style, repeat=rep)


# ── pick the best available structure viewer ─────────────────────────────────
# Prefer the GPU (VTK/PyVista) viewer for Materials-Studio-class rendering; fall
# back to the matplotlib viewer if VTK is missing, fails to import, or cannot get
# an OpenGL context at runtime (e.g. headless / RDP without a GPU driver).
try:
    from .viz3d import MoleculeView as _MoleculeView
except Exception:
    _MoleculeView = None


def _gl_available() -> bool:
    """True if a real GPU/GL context is likely usable.

    VTK's Win32/X11 OpenGL render window hard-aborts (not a catchable Python
    exception) when there is no GL context — e.g. under Qt's 'offscreen'/'minimal'
    platform (headless tests, some CI). Detect those and avoid VTK there. A user
    can also force the matplotlib viewer with MLCAT_NO_VTK=1.
    """
    import os
    if os.environ.get("MLCAT_NO_VTK"):
        return False
    try:
        app = QtWidgets.QApplication.instance()
        pn = (app.platformName() if app else "").lower()
    except Exception:
        pn = ""
    return not (("offscreen" in pn) or ("minimal" in pn) or pn == "")


def StructureView(parent=None, show_supercell=True):
    """Construct the best available 3-D structure viewer (VTK → matplotlib)."""
    if _MoleculeView is not None and _gl_available():
        try:
            return _MoleculeView(parent, show_supercell=show_supercell)
        except Exception:
            import traceback
            traceback.print_exc()
    return MplStructureView(parent, show_supercell=show_supercell)


class MplWulffView(QtWidgets.QWidget):
    """Matplotlib Wulff viewer (fallback) with the WulffView API."""

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0)
        self.canvas = MplCanvas(self); lay.addWidget(self.canvas)
        self._wshape = None

    def show_wulff(self, wshape, color_map=None, area_fractions=None):
        self._wshape = wshape
        render_wulff(self.canvas, wshape, color_map)

    def export_image(self, path):
        self.canvas.fig.savefig(path, dpi=200, bbox_inches="tight")

    def clear(self):
        self._wshape = None
        self.canvas.clear(); self.canvas.draw()


def make_wulff_view(parent=None):
    """Construct the best available Wulff viewer (VTK → matplotlib)."""
    if _gl_available():
        try:
            from .viz3d import WulffView
            return WulffView(parent)
        except Exception:
            import traceback
            traceback.print_exc()
    return MplWulffView(parent)


def close_3d_views():
    """Finalise all VTK render windows before app teardown (avoids GL handle spam)."""
    if _MoleculeView is None:
        return
    try:
        from . import viz3d
        viz3d.close_all()
    except Exception:
        pass


def load_element_styles(settings):
    """Apply persisted per-element colors/radii to the 3-D viewer and register a
    callback so future edits in the 🎨 dialog are saved back to settings."""
    if _MoleculeView is None:
        return
    try:
        from . import viz3d
        viz3d.set_element_style(getattr(settings, "element_colors", {}) or {},
                               getattr(settings, "element_radius", {}) or {},
                               persist=False)

        def _persist(colors, scales):
            settings.element_colors = dict(colors)
            settings.element_radius = dict(scales)
            settings.save()
        viz3d.set_persist_callback(_persist)
    except Exception:
        pass
