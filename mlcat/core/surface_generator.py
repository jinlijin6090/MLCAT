"""
surface_generator.py
Slab generation using pymatgen SlabGenerator (symmetric terminations preferred),
with FixAtoms constraints on the slab interior and plotly export helpers
(plotly is imported only by ``slab_to_plotly_traces``, so the core needs no
GUI/plotting packages).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from ase.constraints import FixAtoms
from pymatgen.core import Structure
from pymatgen.core.surface import (
    SlabGenerator,
    get_symmetrically_distinct_miller_indices,
)
from pymatgen.io.ase import AseAtomsAdaptor

if TYPE_CHECKING:                    # annotations only; plotly stays optional
    import plotly.graph_objects as go

# CPK-like color map (element symbol -> hex color)
_CPK_COLORS: dict[str, str] = {
    "H": "#FFFFFF", "C": "#909090", "N": "#3050F8", "O": "#FF0D0D",
    "F": "#90E050", "S": "#FFFF30", "Cl": "#1FF01F", "Fe": "#E06633",
    "Cu": "#C88033", "Pd": "#006985", "Pt": "#D0D0E0", "Au": "#FFD123",
    "Ag": "#C0C0C0", "Al": "#BFA6A6", "Ti": "#BFC2C7", "Ni": "#50D050",
    "Co": "#F090A0", "Cr": "#8A99C7", "Mn": "#9C7AC7", "Zn": "#7D80B0",
    "Sb": "#9E63B5", "In": "#A67573", "Sn": "#668080", "Mo": "#54B5B5",
    "W": "#2194D6", "Ir": "#175487", "Ru": "#248F8F", "Rh": "#0A7D8C",
    "Re": "#267DAB", "Os": "#266696", "Si": "#F0C8A0", "Ge": "#668F8F",
    "As": "#BD80E3",
}
_DEFAULT_COLOR = "#BBBBBB"


def _element_color(symbol: str) -> str:
    return _CPK_COLORS.get(symbol, _DEFAULT_COLOR)


# Covalent radii in Angstrom (rough values for marker sizing)
_COVALENT_RADII: dict[str, float] = {
    "H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57, "S": 1.05,
    "Cl": 1.02, "Fe": 1.32, "Cu": 1.32, "Pd": 1.39, "Pt": 1.36, "Au": 1.36,
    "Ag": 1.45, "Al": 1.21, "Ti": 1.60, "Ni": 1.24, "Co": 1.26, "Cr": 1.39,
    "Mn": 1.61, "Zn": 1.22, "Si": 1.11, "Ge": 1.20, "Sn": 1.39, "Mo": 1.54,
    "W": 1.62, "Ir": 1.41, "Ru": 1.46, "Rh": 1.42, "Sb": 1.39,
}
_DEFAULT_RADIUS = 1.20


def enumerate_miller_indices(
    structure: Structure, max_index: int = 3
) -> list[tuple[int, int, int]]:
    """Return symmetrically distinct Miller indices up to max_index."""
    return list(
        get_symmetrically_distinct_miller_indices(structure, max_index=max_index)
    )


def _surface_normal(cell) -> np.ndarray:
    """Unit normal of the slab surface (the a×b plane), oriented along +c.

    pymatgen slabs keep c along cartesian z, so for facets whose c vector is not
    perpendicular to the surface (e.g. B2 (1 1 0) / (1 1 1)) the surface plane is
    tilted and cartesian z is NOT the height above the surface; heights must be
    measured along this normal instead.
    """
    cell = np.asarray(cell, dtype=float)
    n = np.cross(cell[0], cell[1])
    n /= np.linalg.norm(n)
    if float(np.dot(cell[2], n)) < 0:
        n = -n
    return n


#: how ``z_cutoff`` is measured (see constrain_slab_atoms)
Z_ALONG_NORMAL = "normal"
Z_ALONG_C = "c"


def constrain_slab_atoms(atoms, z_cutoff: float = 4.0, z_along: str = Z_ALONG_C):
    """Fix the slab interior; atoms within ``z_cutoff`` Å of the top or bottom
    surface stay free to relax.

    ``z_along="c"`` (default) measures ``z_cutoff`` along the slab's c vector,
    i.e. as the fraction ``z_cutoff/|c|`` of fractional c — the rule of the slab
    scripts used for the paper and of the original mlcat, so default results
    reproduce the published ones. ``z_along="normal"`` measures it along the
    surface normal instead. Both agree when c is perpendicular to the surface;
    for an oblique c (e.g. B2 (1 1 1)) the "c" rule frees only
    ``z_cutoff·(c·n̂)/|c|`` Å along the normal.
    """
    if z_along not in (Z_ALONG_NORMAL, Z_ALONG_C):
        raise ValueError(f"z_along must be '{Z_ALONG_NORMAL}' or '{Z_ALONG_C}', "
                         f"not {z_along!r}")
    atoms = atoms.copy()
    spz = np.asarray(atoms.get_scaled_positions())[:, 2]
    cell = np.asarray(atoms.cell)
    if z_along == Z_ALONG_C:
        cell_h = float(np.linalg.norm(cell[2]))
    else:
        # height along the surface normal per unit of fractional c (the c·n
        # projection)
        cell_h = abs(float(np.dot(cell[2], _surface_normal(cell))))
    max_z = float(np.max(spz))
    min_z = float(np.min(spz))
    upper = max_z - z_cutoff / cell_h
    lower = min_z + z_cutoff / cell_h
    mask = (spz >= lower) & (spz <= upper)
    atoms.set_constraint(FixAtoms(mask=mask))
    return atoms


#: atoms within this height (Å) of the outermost atom count as the same top layer
_TOP_LAYER_TOL = 0.1


def top_layer_species(slab, tol: float = _TOP_LAYER_TOL) -> str:
    """Element(s) of the outermost atomic layer, measured along the surface normal.

    Returns e.g. ``"Pd"``, or ``"In+Pd"`` for a mixed layer (such as B2 (1 1 0)).
    """
    h = np.asarray(slab.cart_coords) @ _surface_normal(slab.lattice.matrix)
    top = float(np.max(h))
    species = sorted({str(slab.species[i]) for i in np.where(h >= top - tol)[0]})
    return "+".join(species)


def generate_slabs(
    structure: Structure,
    miller_indices: list[tuple[int, int, int]],
    min_slab_size: float = 15.0,
    min_vacuum_size: float = 15.0,
    z_cutoff: float = 4.0,
    primitive: bool = True,
    center_slab: bool = True,
    in_unit_planes: bool = False,
    tol_sym: float = 0.10,
    tol_asym: float = 0.05,
    progress_callback=None,
    should_stop=None,
    z_along: str = Z_ALONG_C,
) -> list[dict]:
    """
    Generate slabs for each Miller index.

    ``z_cutoff`` / ``z_along``: the free (relaxable) layer at each surface, see
    ``constrain_slab_atoms``.

    Returns list of dicts with keys:
        miller   : (h, k, l) tuple
        shift    : termination shift value
        index    : termination index
        label    : human-readable string for UI dropdown
        slab     : pymatgen Slab
        symmetric: bool (True if slab was symmetrized)
        atoms    : ASE Atoms with FixAtoms constraints applied
    """
    if z_along not in (Z_ALONG_NORMAL, Z_ALONG_C):
        raise ValueError(f"z_along must be '{Z_ALONG_NORMAL}' or '{Z_ALONG_C}', "
                         f"not {z_along!r}")
    adaptor = AseAtomsAdaptor()
    results = []
    total = len(miller_indices)

    for i, hkl in enumerate(miller_indices):
        if should_stop is not None and should_stop():
            break
        if progress_callback:
            progress_callback(i, total, hkl)
        # stop may have been set during the callback — re-check before the heavy
        # symmetric probe + get_slabs() so we don't do a full facet's work after a stop.
        if should_stop is not None and should_stop():
            break

        # Probe whether symmetric terminations exist
        try:
            sg_probe = SlabGenerator(
                initial_structure=structure,
                miller_index=hkl,
                min_slab_size=min_slab_size,
                min_vacuum_size=min_vacuum_size,
                primitive=primitive,
                center_slab=center_slab,
                in_unit_planes=in_unit_planes,
            )
            probe_slabs = sg_probe.get_slabs(tol=tol_sym, symmetrize=True)
            is_sym = len(probe_slabs) > 0
        except Exception:
            is_sym = False

        tol = tol_sym if is_sym else tol_asym

        try:
            sg = SlabGenerator(
                initial_structure=structure,
                miller_index=hkl,
                min_slab_size=min_slab_size,
                min_vacuum_size=min_vacuum_size,
                primitive=primitive,
                center_slab=center_slab,
                in_unit_planes=in_unit_planes,
            )
            slabs = sg.get_slabs(tol=tol, symmetrize=is_sym)
        except Exception as e:
            # Record failure as empty entry
            results.append({
                "miller": hkl,
                "shift": 0.0,
                "index": 0,
                "label": f"({hkl[0]} {hkl[1]} {hkl[2]}) — FAILED: {e}",
                "slab": None,
                "symmetric": False,
                "atoms": None,
                "error": str(e),
            })
            continue

        for j, slab in enumerate(slabs):
            if should_stop is not None and should_stop():
                break
            shift_val = getattr(slab, "shift", 0.0)
            sym_tag = "sym" if is_sym else "asym"

            # Termination chemistry: shift can repeat across distinct terminations
            # (symmetrize=True splits one shift into chemically different slabs),
            # so surface the top-layer element(s) + composition to tell them apart.
            try:
                top_element = top_layer_species(slab)
                composition = slab.composition.reduced_formula
            except Exception:
                top_element, composition = "", ""

            label = (f"({hkl[0]} {hkl[1]} {hkl[2]})  shift={shift_val:.4f}  "
                     f"[{sym_tag}]  term-{j}  top={top_element}")

            try:
                ase_atoms = adaptor.get_atoms(slab)
                ase_atoms = constrain_slab_atoms(ase_atoms, z_cutoff=z_cutoff,
                                                 z_along=z_along)
            except Exception:
                ase_atoms = None

            results.append({
                "miller": hkl,
                "shift": shift_val,
                "index": j,
                "label": label,
                "slab": slab,
                "symmetric": is_sym,
                "top_element": top_element,
                "composition": composition,
                # stable termination identity: distinguishes two terminations of the
                # SAME facet (same top element + reduced formula but different shift/
                # index) so a Method 3 thickness fit never mixes them.
                "termination_key": (tuple(int(x) for x in hkl),
                                    round(float(shift_val), 3), int(j),
                                    top_element, composition),
                "atoms": ase_atoms,
                "error": None,
            })

    return results


def parse_miller_string(text: str) -> list[tuple[int, int, int]]:
    """
    Parse user-typed Miller indices from text.
    Accepts formats like: "1,1,1  0,0,1  1,1,0" or "111 001 110"
    Returns list of (h,k,l) tuples.
    """
    import re

    results = []
    # Try comma-separated triplets: each component is 1-2 digits  e.g. "1,1,1" or "1 1 0"
    triplets = re.findall(r"-?\d{1,2}[,\s]+-?\d{1,2}[,\s]+-?\d{1,2}", text)
    for t in triplets:
        parts = re.findall(r"-?\d+", t)
        if len(parts) == 3:
            results.append((int(parts[0]), int(parts[1]), int(parts[2])))

    if not results:
        # Try bare 3-char tokens like "111" → (1,1,1), "1-10" not supported here
        tokens = text.split()
        for tok in tokens:
            tok = tok.strip("()[]")
            if len(tok) == 3 and tok.lstrip("-").isdigit():
                results.append((int(tok[0]), int(tok[1]), int(tok[2])))

    # Deduplicate
    seen = set()
    unique = []
    for hkl in results:
        if hkl not in seen:
            unique.append(hkl)
            seen.add(hkl)
    return unique


def generate_slab_series(
    structure: Structure,
    miller_indices: list[tuple[int, int, int]],
    thicknesses=(10.0, 14.0, 18.0, 22.0),
    *,
    min_vacuum_size: float = 15.0,
    z_cutoff: float = 4.0,
    primitive: bool = True,
    center_slab: bool = True,
    z_along: str = Z_ALONG_C,
    keep_failed: bool = False,
    progress_callback=None,
) -> list[dict]:
    """Generate every Miller index at EACH slab thickness (Å): the thickness
    series Method 3 needs (the same loop as the GUI's ``SlabWorker``, for
    scripts / the Python API).

    Each entry is a :func:`generate_slabs` dict plus ``thickness`` (Å) and a
    unique ``uid``; with more than one thickness ``"  slab=<t>A"`` is appended
    to the label, as in the GUI. Failed facets (``slab is None``) are dropped
    unless ``keep_failed``.
    """
    thicks = sorted({float(t) for t in thicknesses})       # as the GUI's series field
    if not thicks or thicks[0] <= 0:
        raise ValueError(f"thicknesses must be positive values (Å), got {thicknesses!r}")
    multi = len(thicks) > 1
    out: list[dict] = []
    for t in thicks:
        slabs = generate_slabs(structure, list(miller_indices), min_slab_size=t,
                               min_vacuum_size=min_vacuum_size, z_cutoff=z_cutoff,
                               primitive=primitive, center_slab=center_slab,
                               z_along=z_along, progress_callback=progress_callback)
        for sd in slabs:
            if sd.get("slab") is None and not keep_failed:
                continue
            sd["thickness"] = t
            if multi and sd.get("label"):
                sd["label"] += f"  slab={t:g}A"
            out.append(sd)
    for i, sd in enumerate(out):
        sd["uid"] = f"s{i:03d}"
    return out


def slab_to_plotly_traces(slab_dict: dict) -> list[go.Scatter3d]:
    """
    Convert a slab entry (from generate_slabs) to plotly Scatter3d traces.
    One trace per element, colored by CPK scheme, sized by covalent radius.
    Fixed atoms shown as slightly smaller and with a different symbol.

    Returns list of go.Scatter3d traces ready for go.Figure(data=traces).
    """
    import plotly.graph_objects as go
    if slab_dict.get("atoms") is None and slab_dict.get("slab") is None:
        return []

    # Prefer ASE Atoms (has constraints); fallback to pymatgen Slab
    atoms = slab_dict.get("atoms")
    if atoms is not None:
        symbols = atoms.get_chemical_symbols()
        positions = atoms.get_positions()
        # Fixed atom mask
        fixed_mask = np.zeros(len(atoms), dtype=bool)
        for c in atoms.constraints:
            if isinstance(c, FixAtoms):
                fixed_mask[c.index] = True
    else:
        slab = slab_dict["slab"]
        from pymatgen.io.ase import AseAtomsAdaptor
        atoms = AseAtomsAdaptor().get_atoms(slab)
        symbols = atoms.get_chemical_symbols()
        positions = atoms.get_positions()
        fixed_mask = np.zeros(len(atoms), dtype=bool)

    # Group by element
    element_groups: dict[str, dict] = {}
    for idx, (sym, pos, fixed) in enumerate(zip(symbols, positions, fixed_mask)):
        if sym not in element_groups:
            element_groups[sym] = {"x": [], "y": [], "z": [], "fixed": [], "idx": []}
        element_groups[sym]["x"].append(pos[0])
        element_groups[sym]["y"].append(pos[1])
        element_groups[sym]["z"].append(pos[2])
        element_groups[sym]["fixed"].append(fixed)
        element_groups[sym]["idx"].append(idx)

    traces = []
    for sym, data in element_groups.items():
        color = _element_color(sym)
        radius = _COVALENT_RADII.get(sym, _DEFAULT_RADIUS)
        # Size: fixed atoms smaller
        sizes = [int(radius * 12) if not f else int(radius * 8)
                 for f in data["fixed"]]
        hover_texts = [
            f"{sym} #{i}<br>({'fixed' if f else 'free'})<br>"
            f"x={x:.3f} y={y:.3f} z={z:.3f}"
            for i, f, x, y, z in zip(
                data["idx"], data["fixed"],
                data["x"], data["y"], data["z"]
            )
        ]
        traces.append(go.Scatter3d(
            x=data["x"], y=data["y"], z=data["z"],
            mode="markers",
            name=sym,
            text=hover_texts,
            hoverinfo="text",
            marker=dict(
                size=sizes,
                color=color,
                opacity=0.9,
                line=dict(width=0.5, color="black"),
            ),
        ))
    return traces
