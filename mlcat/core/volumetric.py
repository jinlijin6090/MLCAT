"""
volumetric.py — read 3-D scalar fields (charge density etc.) for isosurfaces.

Supports VASP CHGCAR/CHG (via pymatgen) and Gaussian .cube (via ASE). Returns the
atoms, the raw (nx,ny,nz) data grid, and the 3x3 cell so the viewer can map the
grid onto a (possibly non-orthogonal) cell and contour it.
"""
from __future__ import annotations

import os

import numpy as np


def read_volumetric(path: str):
    """Return (ase_atoms, channels, cell 3x3).

    ``channels`` is an ordered dict {name: data[nx,ny,nz]} — always has "total";
    spin-polarised CHGCARs add "spin" (the up−down difference, which has both
    signs and is ideal for a ± two-color isosurface).
    """
    low = os.path.basename(path).lower()
    if low.endswith((".cube", ".cub")):
        from ase.io.cube import read_cube_data
        data, atoms = read_cube_data(path)          # (data, Atoms)
        cell = np.asarray(atoms.get_cell()[:], float)
        if not np.any(cell):                        # cube without a cell → bounding box
            p = atoms.get_positions()
            span = (p.max(0) - p.min(0)) + 6.0
            cell = np.diag(span)
        return atoms, {"total": np.asarray(data, float)}, cell

    # default: VASP CHGCAR / CHG
    from pymatgen.io.vasp.outputs import Chgcar
    from pymatgen.io.ase import AseAtomsAdaptor
    chg = Chgcar.from_file(path)
    atoms = AseAtomsAdaptor().get_atoms(chg.structure)
    cell = np.asarray(chg.structure.lattice.matrix, float)
    channels = {}
    if "total" in chg.data:
        channels["total"] = np.asarray(chg.data["total"], float)
    if "diff" in chg.data:
        channels["spin"] = np.asarray(chg.data["diff"], float)
    if not channels:
        k = next(iter(chg.data))
        channels[k] = np.asarray(chg.data[k], float)
    return atoms, channels, cell
