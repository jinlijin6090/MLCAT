"""
mlcat.api.relax
Slab and bulk relaxations with a :class:`~mlcat.api.ForceField`, and importing
energies computed elsewhere (e.g. VASP) into the same result format.

The relaxation is the GUI's own (``mlcat.core.optimizer.relax_with_calc``):
LBFGS, positions only, the slab interior fixed by the FixAtoms constraint set
at slab generation, default fmax 0.05 eV/Å and 300 steps.

A *slab result* is a dict::

    {"entry": <slab entry from generate_slabs>, "label", "miller",
     "energy_ev", "converged", "fmax_final", "steps_taken", "atoms", "slab",
     "n_atoms", "area_ang2", "force_field", "model", "task", "backend", "error"}
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
from pymatgen.io.ase import AseAtomsAdaptor

from mlcat.constants import DEFAULT_FMAX, DEFAULT_STEPS
from mlcat.core import optimizer as OPT

from .calculators import ForceField


def slab_area(atoms) -> float:
    """|a × b| of the cell (Å²): the area of ONE slab face."""
    c = np.asarray(atoms.get_cell())
    return float(np.linalg.norm(np.cross(c[0], c[1])))


def _fmax_of(forces) -> float:
    return float((np.asarray(forces) ** 2).sum(axis=1).max() ** 0.5)


def _entry_atoms(entry: dict):
    atoms = entry.get("atoms")
    if atoms is None:
        slab = entry.get("slab")
        if slab is None:
            raise ValueError("slab entry has no 'atoms' or 'slab'")
        atoms = AseAtomsAdaptor().get_atoms(slab)
    return atoms.copy()


def _freeze(atoms, energy):
    """Replace a (possibly shared, cached) live calculator on ``atoms`` by a
    SinglePointCalculator holding THIS structure's energy and forces, so the
    result keeps its own numbers after the calculator moves on to other
    structures. Call right after the calculator last evaluated ``atoms``."""
    from ase.calculators.singlepoint import SinglePointCalculator
    if atoms is None:
        return
    calc = atoms.calc
    if calc is None or isinstance(calc, SinglePointCalculator):
        return
    if energy is None:
        atoms.calc = None
        return
    forces = None
    try:
        forces = calc.get_property("forces", atoms, allow_calculation=False)
    except Exception:
        forces = None
    atoms.calc = SinglePointCalculator(
        atoms, energy=float(energy), **({"forces": forces} if forces is not None else {}))


def _tag(res: dict, entry: dict, ff_label: str, model: str, task: str, backend: str):
    atoms = res.get("atoms")
    _freeze(atoms, res.get("energy_ev"))
    if atoms is not None:
        res["n_atoms"] = len(atoms)
        res["area_ang2"] = slab_area(atoms)
    res.update(entry=entry, force_field=ff_label, model=model, task=task, backend=backend)
    return res


def relax_slab(entry: dict, ff: ForceField | None = None, *, fmax: float = DEFAULT_FMAX,
               steps: int = DEFAULT_STEPS,
               progress: Callable[[int, float], None] | None = None) -> dict:
    """Relax one slab entry; returns a slab result (see module docstring).

    A failed relaxation is returned with ``energy_ev=None`` and ``error`` set (as
    in the GUI), not raised — except when the force field itself cannot be
    loaded (:class:`~mlcat.api.calculators.ForceFieldUnavailable`).
    """
    ff = ff or ForceField()
    calc = ff.get_calculator()
    res = OPT.relax_with_calc(entry, calc, label=ff.label, fmax=fmax, steps=steps,
                              progress_callback=progress)
    res["miller"] = tuple(res.get("miller", (0, 0, 0)))
    return _tag(res, entry, ff.label, ff.model_name, ff.task_name, ff.backend)


def relax_slabs(entries: Iterable[dict], ff: ForceField | None = None, *,
                fmax: float = DEFAULT_FMAX, steps: int = DEFAULT_STEPS,
                verbose: bool = False) -> list[dict]:
    """Relax every slab entry with one force field (like the GUI's Optimize tab)."""
    ff = ff or ForceField()
    entries = list(entries)
    out = []
    for i, sd in enumerate(entries, 1):
        r = relax_slab(sd, ff, fmax=fmax, steps=steps)
        if verbose:
            e = r["energy_ev"]
            print(f"[{i}/{len(entries)}] {sd.get('label', '')}: "
                  + (f"E={e:.4f} eV, {r['steps_taken']} steps"
                     + ("" if r["converged"] else " (NOT converged)")
                     if e is not None else f"FAILED {r['error']}"), flush=True)
        out.append(r)
    return out


def _relax_cell(atoms, calc, fmax, steps):
    from ase.optimize import LBFGS
    try:
        from ase.filters import FrechetCellFilter
    except ImportError:                                  # older ASE
        from ase.constraints import ExpCellFilter as FrechetCellFilter
    atoms.calc = calc
    opt = LBFGS(FrechetCellFilter(atoms), logfile=None)
    n = [0]
    opt.attach(lambda: n.__setitem__(0, n[0] + 1), interval=1)
    conv = False
    for conv in opt.irun(fmax=fmax, steps=steps):
        pass
    return bool(conv), n[0]


def relax_bulk(structure, ff: ForceField | None = None, *, fmax: float = DEFAULT_FMAX,
               steps: int = DEFAULT_STEPS, relax_cell: bool = False) -> dict:
    """Relax a bulk structure (pymatgen Structure or ASE Atoms).

    ``relax_cell=False`` (default, the GUI's References tab): positions only, the
    cell is kept (e.g. a Materials Project lattice). ``relax_cell=True`` also
    relaxes the cell (FrechetCellFilter).

    Returns {formula, energy_ev, energy_per_atom_ev, n_atoms, converged,
    fmax_final, steps_taken, atoms, force_field, error}.
    """
    ff = ff or ForceField()
    calc = ff.get_calculator()
    atoms = (structure.copy() if hasattr(structure, "get_positions")
             else AseAtomsAdaptor().get_atoms(structure))
    n = len(atoms)
    formula = atoms.get_chemical_formula()
    out = {"formula": formula, "n_atoms": n, "force_field": ff.label}
    if not relax_cell:
        r = OPT.relax_with_calc({"atoms": atoms, "label": formula, "miller": (0, 0, 0)},
                                calc, fmax=fmax, steps=steps)
        e = r.get("energy_ev")
        _freeze(r.get("atoms"), e)
        out.update(energy_ev=e, energy_per_atom_ev=(e / n if e is not None else None),
                   converged=r.get("converged"), fmax_final=r.get("fmax_final"),
                   steps_taken=r.get("steps_taken"), atoms=r.get("atoms"), error=r.get("error"))
        return out
    try:
        conv, nsteps = _relax_cell(atoms, calc, fmax, steps)
        e = float(atoms.get_potential_energy())
        fm = _fmax_of(atoms.get_forces())
        _freeze(atoms, e)
        out.update(energy_ev=e, energy_per_atom_ev=e / n, converged=conv,
                   fmax_final=fm, steps_taken=nsteps, atoms=atoms, error=None)
    except Exception as ex:
        atoms.calc = None
        out.update(energy_ev=None, energy_per_atom_ev=None, converged=False, fmax_final=None,
                   steps_taken=0, atoms=atoms, error=f"{type(ex).__name__}: {ex}")
    return out


def slab_result_from_energy(entry: dict, energy_ev: float, *, atoms=None,
                            converged: bool = True, force_field: str = "DFT") -> dict:
    """Wrap an energy computed elsewhere (e.g. a VASP relaxation of the inputs
    written by :func:`mlcat.api.write_vasp_inputs`) as a slab result, so it can
    go into the surface-energy methods. ``atoms`` defaults to the entry's slab."""
    a = atoms if atoms is not None else _entry_atoms(entry)
    res = {"label": entry.get("label", ""), "miller": tuple(entry.get("miller", (0, 0, 0))),
           "energy_ev": float(energy_ev), "converged": bool(converged), "fmax_final": None,
           "steps_taken": None, "atoms": a, "slab": None, "error": None}
    return _tag(res, entry, force_field, force_field, "-", "external")


def slab_result_from_file(entry: dict, path: str, *, converged: bool = True,
                          force_field: str = "DFT") -> dict:
    """Read the final energy (and geometry) from an OUTCAR / vasprun.xml / extxyz
    file (anything ``ase.io.read`` understands) and wrap it as a slab result."""
    from ase.io import read
    atoms = read(path, index=-1)
    n_entry = len(_entry_atoms(entry))
    if len(atoms) != n_entry:
        raise ValueError(f"{path}: {len(atoms)} atoms, but the slab entry has {n_entry}")
    return slab_result_from_energy(entry, atoms.get_potential_energy(), atoms=atoms,
                                   converged=converged, force_field=force_field)
