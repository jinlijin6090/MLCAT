"""
mlcat.api.references
Elemental references μ° (eV/atom), the bulk compound energy and the bulk
formation energy E_form — the inputs of surface-energy Methods 1 and 2.

Three ways to get them (paper §3.2: the most accurate route uses DFT μ° and
bulk energies with UMA slab energies):

* typed values: ``References(mu={...}, bulk_energy_per_atom=..., stoich=...)``;
* relaxed with a force field: :func:`compute_references`, with the elemental
  structures given, fetched from Materials Project (``mp_api_key``; same query as
  the GUI's References tab) or built with ``ase.build.bulk`` (offline fallback
  for elements ASE knows a simple reference structure for).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from mlcat.constants import DEFAULT_FMAX, DEFAULT_STEPS
from mlcat.core.surface_energy import calc_bulk_formation_energy_per_atom

from .calculators import ForceField
from .relax import relax_bulk


def stoich_of(structure) -> dict[str, float]:
    """Reduced composition {element: x} in pymatgen order (the GUI's default
    'Bulk stoichiometry'; Method 1 normalises by the LAST element)."""
    comp = structure.composition.reduced_composition
    return {str(el): float(comp[el]) for el in comp}


def stoich_mismatch(stoich: dict, structure) -> str | None:
    """None when ``stoich`` describes ``structure`` (same elements and ratio)."""
    comp = structure.composition.reduced_composition
    bulk = {str(el): float(comp[el]) for el in comp}
    if set(stoich) != set(bulk):
        return (f"elements {sorted(stoich)} differ from the bulk's {sorted(bulk)}")
    ratios = [stoich[e] / bulk[e] for e in bulk]
    if min(ratios) <= 0 or (max(ratios) - min(ratios)) > 1e-6 * max(ratios):
        return "element ratio differs from the bulk"
    return None


@dataclass
class References:
    """μ° and bulk energy for one force field (or typed DFT values).

    mu                    : {element: μ° in eV/atom}
    bulk_energy_per_atom  : bulk compound energy (eV/atom), or None
    stoich                : formula unit {element: x}; Method 1 normalises by the
                            LAST element listed (reorder to change it)
    sources               : free text describing where each value came from
    """
    mu: dict[str, float]
    bulk_energy_per_atom: float | None = None
    stoich: dict[str, float] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    details: dict = field(default_factory=dict, repr=False)

    @classmethod
    def from_values(cls, mu: dict, *, bulk_energy_per_fu: float | None = None,
                    bulk_energy_per_atom: float | None = None, stoich: dict | None = None,
                    structure=None, source: str = "typed") -> "References":
        """Typed references. Give the bulk energy per formula unit (with
        ``stoich`` or ``structure``) or per atom."""
        st = dict(stoich) if stoich else (stoich_of(structure) if structure is not None else {})
        if not st and (bulk_energy_per_fu is not None or bulk_energy_per_atom is not None):
            raise ValueError("give structure= (the bulk) or stoich= with the bulk energy, so "
                             "the formula unit is known")
        if bulk_energy_per_fu is not None:
            if not st:
                raise ValueError("bulk_energy_per_fu needs stoich= or structure=")
            bulk_energy_per_atom = float(bulk_energy_per_fu) / sum(st.values())
        if structure is not None and st:
            bad = stoich_mismatch(st, structure)
            if bad:
                raise ValueError(f"stoich {st} does not match the bulk: {bad}")
        need = list(st) or ([str(e) for e in structure.composition.elements]
                            if structure is not None else [])
        missing = [el for el in need if el not in mu]
        if missing:
            raise ValueError(f"mu has no value for {', '.join(missing)} (given: "
                             f"{', '.join(mu) or 'none'}; element symbols are case-sensitive)")
        return cls(mu={k: float(v) for k, v in mu.items()},
                   bulk_energy_per_atom=(None if bulk_energy_per_atom is None
                                         else float(bulk_energy_per_atom)),
                   stoich=st, sources={"mu": source, "bulk": source})

    @property
    def n_atoms_per_fu(self) -> float:
        return float(sum(self.stoich.values()))

    @property
    def bulk_energy_per_fu(self) -> float | None:
        if self.bulk_energy_per_atom is None or not self.stoich:
            return None
        return self.bulk_energy_per_atom * self.n_atoms_per_fu

    @property
    def formation_energy_per_atom(self) -> float | None:
        """E_form = (E_fu − Σ x_i μ_i°) / N_fu (eV/atom)."""
        e_fu = self.bulk_energy_per_fu
        if e_fu is None or any(el not in self.mu for el in self.stoich):
            return None
        return calc_bulk_formation_energy_per_atom(e_fu, self.stoich, self.mu)

    def as_dict(self) -> dict:
        return {"mu_ev_per_atom": dict(self.mu),
                "bulk_energy_per_atom_ev": self.bulk_energy_per_atom,
                "bulk_energy_per_fu_ev": self.bulk_energy_per_fu,
                "stoich": dict(self.stoich),
                "formation_energy_per_atom_ev": self.formation_energy_per_atom,
                "sources": dict(self.sources)}


def ase_elemental_structure(element: str):
    """Elemental bulk from ``ase.build.bulk`` (ASE reference lattice constants,
    conventional cubic cell when available) as a pymatgen Structure."""
    from ase.build import bulk
    from pymatgen.io.ase import AseAtomsAdaptor
    try:
        atoms = bulk(element, cubic=True)
    except Exception:
        try:
            atoms = bulk(element)
        except Exception as e:
            raise ValueError(f"ase.build.bulk cannot build elemental {element}: {e}. "
                             f"Pass elemental_structures= or an mp_api_key.") from e
    return AseAtomsAdaptor().get_structure(atoms)


def _mp_key(explicit: str | None) -> str | None:
    return (explicit or os.environ.get("MLCAT_MP_API_KEY")
            or os.environ.get("MP_API_KEY") or None)


def elemental_structures(elements, *, source: str = "auto", mp_api_key: str | None = None):
    """{element: (pymatgen Structure, description)}.

    source: "mp" (Materials Project, most stable structure — the GUI's query),
    "ase" (ase.build.bulk) or "auto" (MP when a key is set, else ASE).
    """
    key = _mp_key(mp_api_key)
    if source == "auto":
        source = "mp" if key else "ase"
    if source == "mp":
        if not key:
            raise ValueError("Materials Project source needs mp_api_key= or "
                             "$MLCAT_MP_API_KEY / $MP_API_KEY")
        from mlcat.core.reference_calculator import fetch_elemental_structures
        got = fetch_elemental_structures(list(elements), key)
        missing = [el for el in elements if el not in got]
        if missing:
            raise ValueError(f"no Materials Project structure for {missing}")
        return {el: (got[el]["structure"], f"MP {got[el]['mpid']}") for el in elements}
    if source == "ase":
        return {el: (ase_elemental_structure(el), "ase.build.bulk") for el in elements}
    raise ValueError(f"source must be 'auto', 'mp' or 'ase', not {source!r}")


def compute_references(bulk, ff: ForceField | None = None, *,
                       elemental: dict | None = None, source: str = "auto",
                       mp_api_key: str | None = None, stoich: dict | None = None,
                       relax_cell: bool = False, fmax: float = DEFAULT_FMAX,
                       steps: int = DEFAULT_STEPS, verbose: bool = False) -> References:
    """Relax the elemental solids and the bulk compound with ONE force field and
    return their :class:`References` (μ°, bulk energy, E_form).

    elemental  : optional {element: Structure/Atoms} to use instead of fetching.
    relax_cell : False (default, the GUI's rule): positions only, every cell is
                 kept as given (Materials Project, ase.build.bulk or your own).
                 True: the cells of the ELEMENTAL solids are relaxed too (needs a
                 force field with stress), which changes μ°.
                 The bulk compound always keeps ``bulk``'s lattice: the slabs are
                 cut from it, so its energy must refer to the same lattice, or
                 the interior strain of the slabs would enter γ and grow with
                 thickness.
    """
    from pymatgen.core import Structure
    if not isinstance(bulk, Structure):
        from .structures import load_bulk
        bulk = load_bulk(bulk, to_conventional=False)
    ff = ff or ForceField()
    els = [str(e) for e in bulk.composition.elements]
    if elemental:
        structs = {el: (elemental[el], "given") for el in els if el in elemental}
        rest = [el for el in els if el not in structs]
        if rest:
            structs.update(elemental_structures(rest, source=source, mp_api_key=mp_api_key))
    else:
        structs = elemental_structures(els, source=source, mp_api_key=mp_api_key)
    relax_cell = bool(relax_cell)
    if relax_cell:
        props = getattr(ff.get_calculator(), "implemented_properties", None)
        if props is not None and "stress" not in props:
            raise ValueError(f"relax_cell=True needs stress, which {ff.label} does not provide")
    mu, src, details = {}, {}, {}
    for el in els:
        s, desc = structs[el]
        r = relax_bulk(s, ff, fmax=fmax, steps=steps, relax_cell=relax_cell)
        if r["energy_per_atom_ev"] is None:
            raise RuntimeError(f"relaxing elemental {el} failed: {r['error']}")
        mu[el] = r["energy_per_atom_ev"]
        src[el] = (f"relaxed{' incl. cell' if relax_cell else ''}, {ff.label} ({desc})"
                   + ("" if r["converged"] else " (not converged)"))
        details[el] = r
        if verbose:
            print(f"μ°({el}) = {mu[el]:.4f} eV/atom  [{src[el]}]", flush=True)
    rb = relax_bulk(bulk, ff, fmax=fmax, steps=steps, relax_cell=False)
    if rb["energy_per_atom_ev"] is None:
        raise RuntimeError(f"relaxing the bulk compound failed: {rb['error']}")
    details["bulk"] = rb
    st = dict(stoich) if stoich else stoich_of(bulk)
    refs = References(mu=mu, bulk_energy_per_atom=rb["energy_per_atom_ev"], stoich=st,
                      sources={"mu": "; ".join(f"{k}: {v}" for k, v in src.items()),
                               "bulk": f"relaxed, {ff.label}"
                                       + ("" if rb["converged"] else " (not converged)")},
                      details=details)
    if verbose:
        print(f"E_bulk = {refs.bulk_energy_per_atom:.4f} eV/atom; "
              f"E_form = {refs.formation_energy_per_atom:.4f} eV/atom", flush=True)
    return refs
