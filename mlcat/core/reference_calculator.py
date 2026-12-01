"""
reference_calculator.py
Fetch elemental bulk structures from Materials Project and compute formation energies.
"""

from __future__ import annotations


def fetch_elemental_structures(
    elements: list[str],
    api_key: str,
) -> dict[str, dict]:
    """
    Fetch the lowest-energy stable elemental bulk structure for each element from MP.

    Returns
    -------
    dict mapping element symbol → {
        "structure"   : pymatgen Structure,
        "mpid"        : str,
        "formula"     : str,
        "dft_energy_per_atom" : float (eV/atom from MP GGA/GGA+U),
    }
    """
    from mp_api.client import MPRester

    results = {}
    with MPRester(api_key) as mpr:
        for el in elements:
            docs = mpr.summary.search(
                elements=[el],
                num_elements=1,
                is_stable=True,
                fields=["material_id", "structure", "energy_per_atom", "formula_pretty"],
            )
            if not docs:
                # Fallback: search without stability filter
                docs = mpr.summary.search(
                    elements=[el],
                    num_elements=1,
                    fields=["material_id", "structure", "energy_per_atom", "formula_pretty"],
                )
            docs = [d for d in docs if getattr(d, "structure", None) is not None]
            if docs:
                best = min(docs, key=lambda d: (d.energy_per_atom
                                                if d.energy_per_atom is not None else float("inf")))
                results[el] = {
                    "structure": best.structure,
                    "mpid": str(best.material_id),
                    "formula": best.formula_pretty,
                    "dft_energy_per_atom": best.energy_per_atom,
                }
    return results


def fetch_elemental_polymorphs(
    elements: list[str],
    api_key: str,
    max_per_element: int = 10,
) -> dict[str, list[dict]]:
    """
    Fetch *all* pure-element bulk polymorphs for each element from MP (not just
    the single stable one), sorted by MP DFT energy ascending and capped at
    ``max_per_element``. Each one is meant to be re-optimised with the configured
    MLIP so the lowest relaxed energy can be taken as μ°.

    Returns
    -------
    dict mapping element symbol → list of {
        "structure", "mpid", "formula", "dft_energy_per_atom"
    } (lowest MP energy first).
    """
    from mp_api.client import MPRester

    out: dict[str, list[dict]] = {}
    with MPRester(api_key) as mpr:
        for el in elements:
            docs = mpr.summary.search(
                elements=[el],
                num_elements=1,
                fields=["material_id", "structure", "energy_per_atom", "formula_pretty"],
            )
            docs = [d for d in docs if getattr(d, "structure", None) is not None]
            docs.sort(key=lambda d: (d.energy_per_atom
                                     if d.energy_per_atom is not None else 1e9))
            out[el] = [{
                "structure": d.structure,
                "mpid": str(d.material_id),
                "formula": d.formula_pretty,
                "dft_energy_per_atom": d.energy_per_atom,
            } for d in docs[:max_per_element]]
    return out


def calc_formation_energy_per_atom(
    compound_energy_per_atom_ev: float,
    compound_composition: dict[str, float],
    elemental_energies_ev: dict[str, float],
) -> float:
    """
    Compute formation energy per atom of a compound.

    E_form/atom = E_compound/atom - Σ (x_i * μ_i°)
    where x_i = atom fraction of element i.

    Parameters
    ----------
    compound_energy_per_atom_ev : total DFT/MLFF energy divided by N_atoms
    compound_composition        : {element: stoich_count}, e.g. {"Pd": 1, "Al": 1}
    elemental_energies_ev       : {element: eV/atom}

    Returns
    -------
    float : formation energy per atom (eV/atom), negative for stable compounds
    """
    total = sum(compound_composition.values())
    e_elem_weighted = sum(
        (compound_composition[el] / total) * elemental_energies_ev[el]
        for el in compound_composition
        if el in elemental_energies_ev
    )
    return compound_energy_per_atom_ev - e_elem_weighted
