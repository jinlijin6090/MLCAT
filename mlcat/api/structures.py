"""
mlcat.api.structures
Loading the bulk crystal: a file (POSCAR/CONTCAR/CIF/... anything pymatgen or
ASE reads), a Materials Project ID, or an existing Structure / ASE Atoms.
Like the GUI, the bulk is converted to its conventional standard cell
(SpacegroupAnalyzer, symprec 1e-2) so Miller indices refer to that cell.
"""
from __future__ import annotations

import os
from importlib import resources

from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer


def conventional(structure: Structure, symprec: float = 1e-2) -> Structure:
    return SpacegroupAnalyzer(structure, symprec=symprec).get_conventional_standard_structure()


def example_path(name: str = "Cu") -> str:
    """Path of a bundled example POSCAR: 'Cu', 'InPd' or 'PdZn'."""
    fn = name if name.endswith("_POSCAR") else f"{name}_POSCAR"
    return str(resources.files("mlcat") / "examples" / fn)


def load_bulk(source, *, to_conventional: bool = True, mp_api_key: str | None = None) -> Structure:
    """Bulk structure from a path, an 'mp-XXXX' id, a Structure or ASE Atoms."""
    if isinstance(source, Structure):
        s = source.copy()
    elif hasattr(source, "get_positions"):
        from pymatgen.io.ase import AseAtomsAdaptor
        s = AseAtomsAdaptor().get_structure(source)
    elif isinstance(source, (str, os.PathLike)) and os.path.exists(source):
        try:
            s = Structure.from_file(str(source))
        except Exception:
            from ase.io import read
            from pymatgen.io.ase import AseAtomsAdaptor
            s = AseAtomsAdaptor().get_structure(read(str(source)))
    elif isinstance(source, str) and source.lower().startswith("mp-"):
        key = (mp_api_key or os.environ.get("MLCAT_MP_API_KEY")
               or os.environ.get("MP_API_KEY"))
        if not key:
            raise ValueError("loading an MPID needs mp_api_key= or $MLCAT_MP_API_KEY")
        from mp_api.client import MPRester
        with MPRester(key) as mpr:
            s = mpr.get_structure_by_material_id(source, conventional_unit_cell=True)
    elif isinstance(source, str) and source in ("Cu", "InPd", "PdZn"):
        s = Structure.from_file(example_path(source))
    else:
        raise FileNotFoundError(f"cannot load a bulk structure from {source!r}")
    return conventional(s) if to_conventional else s


def structure_info(structure: Structure) -> dict:
    sga = SpacegroupAnalyzer(structure, symprec=1e-2)
    lat = structure.lattice
    return {"formula": structure.composition.reduced_formula,
            "spacegroup": f"{sga.get_space_group_symbol()} (#{sga.get_space_group_number()})",
            "a": lat.a, "b": lat.b, "c": lat.c,
            "alpha": lat.alpha, "beta": lat.beta, "gamma": lat.gamma,
            "n_atoms": len(structure)}
