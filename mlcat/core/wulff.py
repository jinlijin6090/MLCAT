"""
wulff.py
Wulff construction (pymatgen WulffShape), facet colour maps and OBJ export.
"""

from __future__ import annotations

import colorsys

import numpy as np
from pymatgen.core import Structure
from pymatgen.analysis.wulff import WulffShape

from .surface_energy import SurfaceEnergyResult


# ─────────────────────────────────────────────────────────────────────────────
# Color utilities
# ─────────────────────────────────────────────────────────────────────────────

def _hsl_to_hex(h: float, s: float, l: float) -> str:
    r, g, b = colorsys.hls_to_rgb(h, l, s)
    return f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"


#: selectable Wulff color schemes (UI label -> internal key)
WULFF_COLOR_SCHEMES = {
    "Hue cycle": "hue",
    "Viridis": "viridis",
    "Plasma": "plasma",
    "Turbo": "turbo",
    "Cool": "cool",
    "Tab10": "tab10",
    "Pastel": "pastel",
    "Grayscale": "grayscale",
}


def _get_cmap(name):
    """matplotlib colormap accessor that works old and new (>=3.7) APIs."""
    try:
        import matplotlib
        return matplotlib.colormaps[name]
    except Exception:
        import matplotlib.cm as cm
        return cm.get_cmap(name)


def build_color_map(
    miller_list: list[tuple[int, int, int]],
    exposed_millers: set[tuple[int, int, int]] | None = None,
    scheme: str = "hue",
) -> dict[tuple, str]:
    """
    Assign a distinct hex color to each Miller index using ``scheme``.
    Unexposed facets get a muted gray.

    scheme : 'hue' (default) | 'viridis' | 'plasma' | 'turbo' | 'cool'
             | 'tab10' | 'pastel' | 'grayscale'
    """
    import matplotlib.colors as mcolors
    n = len(miller_list)
    scheme = (scheme or "hue").lower()
    cont = {"viridis", "plasma", "turbo", "cool"}
    qual = {"tab10": "tab10", "pastel": "Pastel1"}
    cmap_obj = _get_cmap(scheme) if scheme in cont else None
    qmap_obj = _get_cmap(qual[scheme]) if scheme in qual else None

    color_map = {}
    for i, hkl in enumerate(miller_list):
        if exposed_millers is not None and hkl not in exposed_millers:
            color_map[hkl] = "#AAAAAA"
            continue
        t = i / max(n - 1, 1)
        if cmap_obj is not None:
            color_map[hkl] = mcolors.to_hex(cmap_obj(t))
        elif qmap_obj is not None:
            color_map[hkl] = mcolors.to_hex(qmap_obj(i % qmap_obj.N))
        elif scheme == "grayscale":
            g = 0.30 + 0.50 * t
            color_map[hkl] = _hsl_to_hex(0.0, 0.0, g)
        else:  # hue
            color_map[hkl] = _hsl_to_hex(i / max(n, 1), 0.75, 0.55)
    return color_map


def wulff_to_obj(wulff_shape) -> str:
    """Export the Wulff polyhedron as a Wavefront .obj mesh (vertices + triangles).

    Lets the equilibrium shape be opened in Blender/MeshLab/ParaView etc.
    """
    verts: list[tuple] = []
    vmap: dict[tuple, int] = {}
    faces: list[tuple] = []

    def vid(p):
        key = (round(float(p[0]), 6), round(float(p[1]), 6), round(float(p[2]), 6))
        if key not in vmap:
            vmap[key] = len(verts) + 1   # OBJ is 1-indexed
            verts.append(key)
        return vmap[key]

    for facet in wulff_shape.facets:
        for tri in (facet.points or []):
            tri = np.asarray(tri, dtype=float)
            if tri.shape != (3, 3):
                continue
            faces.append((vid(tri[0]), vid(tri[1]), vid(tri[2])))

    lines = ["# Wulff shape exported by mlcat",
             "# arbitrary units: the surface energies (J/m^2) are used as plane distances",
             f"# {len(verts)} vertices, {len(faces)} faces"]
    lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for (x, y, z) in verts]
    lines += [f"f {a} {b} {c}" for (a, b, c) in faces]
    return "\n".join(lines) + "\n"


# ─────────────────────────────────────────────────────────────────────────────
# Core Wulff construction
# ─────────────────────────────────────────────────────────────────────────────

def compute_wulff(
    structure: Structure,
    miller_energies: list[tuple[tuple[int, int, int], float]],
) -> tuple[WulffShape, dict[tuple, float]]:
    """
    Build a pymatgen WulffShape from structure lattice and surface energies.

    Parameters
    ----------
    structure       : Bulk crystal structure (provides lattice)
    miller_energies : List of ((h,k,l), energy_j_m2) tuples

    Returns
    -------
    (wulff_shape, area_fraction_dict)
        area_fraction_dict maps (h,k,l) -> fractional area on Wulff shape

    Facets that WulffShape treats as one family (see ``merge_lattice_equivalent``)
    are reduced to the one with the lowest energy, so the shape never depends on
    the order of the list.
    """
    miller_energies = list(miller_energies)
    fams = _lattice_families(structure, [hkl for hkl, _ in miller_energies])
    miller_energies = [miller_energies[min(idx, key=lambda i: miller_energies[i][1])]
                       for idx in fams]
    miller_list = [hkl for hkl, _ in miller_energies]
    energy_list = [e for _, e in miller_energies]

    wulff = WulffShape(
        lattice=structure.lattice,
        miller_list=miller_list,
        e_surf_list=energy_list,
    )

    # area_fraction_dict is a native attribute: {(h,k,l): float}
    area_fractions = {
        tuple(hkl): float(frac)
        for hkl, frac in wulff.area_fraction_dict.items()
    }

    return wulff, area_fractions


def compute_wulff_from_results(
    structure: Structure,
    results: list[SurfaceEnergyResult],
) -> tuple[WulffShape, dict[tuple, float]]:
    """
    Convenience wrapper: build Wulff from SurfaceEnergyResult list.
    Uses energy_j_m2 from each result.
    """
    miller_energies = [(r.miller, r.energy_j_m2) for r in results]
    return compute_wulff(structure, miller_energies)


def _lattice_families(structure: Structure, millers, symprec: float = 1e-5) -> list:
    """Indices of ``millers`` grouped into the facet families WulffShape uses: it
    generates the equivalent facets with the symmetry operations of the LATTICE
    (``get_recp_symmetry_operation``, e.g. m-3m for every cubic crystal), not of
    the crystal's point group."""
    ops = structure.lattice.get_recp_symmetry_operation(symprec)
    families = []                          # [(orbit set, [indices])]
    for i, hkl in enumerate(millers):
        hkl = tuple(int(x) for x in hkl)
        for orbit, members in families:
            if hkl in orbit:
                members.append(i)
                break
        else:
            orbit = {tuple(int(round(float(x))) for x in op.operate(hkl)) for op in ops}
            orbit.add(hkl)
            families.append((orbit, [i]))
    return [members for _orbit, members in families]


def merge_lattice_equivalent(structure: Structure, results: list, symprec: float = 1e-5):
    """Keep one result per family of facets that pymatgen's WulffShape treats as
    equivalent (see ``_lattice_families``), namely the one with the LOWEST γ.

    Two given facets related only by the lattice symmetry (e.g. (1 1 1) and
    (-1 -1 -1) of a non-centrosymmetric crystal, or (1 0 0) and (0 1 0) typed
    for a cubic lattice) cannot keep different γ in the construction; WulffShape
    itself would let the first one listed win. Returns ``(kept, merged)`` with
    ``merged`` a list of ``(dropped_hkl, kept_hkl)``.
    """
    kept, merged = [], []
    for idx in _lattice_families(structure, [r.miller for r in results], symprec):
        members = [results[i] for i in idx]
        best = min(members, key=lambda m: m.energy_j_m2)
        kept.append(best)
        merged += [(tuple(m.miller), tuple(best.miller)) for m in members if m is not best]
    return kept, merged
