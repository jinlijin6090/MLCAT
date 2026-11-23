"""
mlcat.api.methods
Surface energies from relaxed slabs by the paper's three methods, with the same
bookkeeping as the GUI's Energies tab (``mlcat/app/tabs/energies_tab.py``):

* only slabs relaxed with ONE force field are combined (default: the one with
  the most relaxed slabs; the others are reported in ``notes``);
* Method 1 (explicit decomposition) and Method 2 (formation-energy reference)
  give one result per slab;
* Method 3 is the reference-free direct fit E_slab = a·N + b of each thickness
  series, grouped by a stable termination identity (Miller index, shift,
  termination index, top layer, composition, force field) so two terminations
  or two force fields are never mixed; γ = b / 2A;
* a result whose slab relaxation(s) hit the step limit is flagged not converged
  (and the Wulff construction leaves it out).

The formulas themselves are in :mod:`mlcat.core.surface_energy` (shared with
the GUI).
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from mlcat.constants import DEFAULT_METHOD3_MIN_R2
from mlcat.core import surface_energy as SE

from .references import References, stoich_mismatch

METHOD_NAMES = {1: "method1", 2: "method2", 3: "method3"}


def _mil(h) -> str:
    return f"({h[0]} {h[1]} {h[2]})"


def _positive(g) -> bool:
    try:
        return math.isfinite(float(g)) and float(g) > 0
    except (TypeError, ValueError):
        return False


def _slab_identity(sd, res) -> dict:
    return {"termination": str(sd.get("top_element") or ""),
            "composition": str(sd.get("composition") or ""),
            "shift": round(float(sd.get("shift", 0.0)), 4),
            "term_index": int(sd.get("index", 0)),
            "n_atoms": res.get("n_atoms"),
            "thickness": sd.get("thickness"),
            "force_field": res.get("force_field", ""),
            "task": _task(res),
            "model": str(res.get("model") or ""),
            "symmetric": sd.get("symmetric")}


def _task(res) -> str:
    t = str(res.get("task") or "").strip()
    return "" if t == "-" else t


def _flag_relaxation(r, flags) -> None:
    flags = [bool(c) for c in flags]
    ok = all(flags)
    r.metadata["relax_converged"] = ok
    if not ok:
        r.metadata["n_relax_unconverged"] = sum(1 for c in flags if not c)
    r.converged = bool(r.converged) and ok


def termination_note(r) -> str:
    """Short description of a result (the GUI's 'note' column)."""
    md = r.metadata or {}
    parts = []
    if "r2" in md:
        parts.append(f"R²={md['r2']:.3f}")
    if md.get("termination"):
        parts.append(f"top={md['termination']}")
    if md.get("composition"):
        parts.append(str(md["composition"]))
    if md.get("n_atoms"):
        parts.append(f"N={md['n_atoms']}")
    elif md.get("n_atoms_list"):
        ns = [int(n) for n in md["n_atoms_list"]]
        parts.append(f"N={min(ns)}–{max(ns)}")
    if md.get("normalizing_element"):
        parts.append(f"n={md['normalizing_element']}")
    note = " · ".join(parts)
    if md.get("relax_converged") is False:
        note += " (not converged: slab relaxation hit the step limit)"
    elif not r.converged:
        note += " (not converged: R² below the minimum)" if "r2" in md else " (not converged)"
    if not _positive(r.energy_j_m2):
        note += " (γ ≤ 0: not used for Wulff)"
    if md.get("symmetric") is False:
        note += " (asymmetric slab: γ is the mean of its two surfaces)"
    return note


@dataclass
class SurfaceEnergyTable:
    """Results of one method, with the force field used and notes."""
    method: str
    results: list = field(default_factory=list)       # list[SurfaceEnergyResult]
    force_field: str | None = None
    notes: list = field(default_factory=list)
    skipped: dict = field(default_factory=dict)        # termination -> (reason, detail)

    def __iter__(self):
        return iter(self.results)

    def __len__(self):
        return len(self.results)

    def by_miller(self, lowest: bool = True) -> dict:
        """{(h,k,l): γ J/m²} — the lowest positive γ per facet by default."""
        out = {}
        for r in self.results:
            if not _positive(r.energy_j_m2):
                continue
            h = tuple(r.miller)
            if h not in out or (lowest and r.energy_j_m2 < out[h]):
                out[h] = r.energy_j_m2
        return out

    def rows(self) -> list[dict]:
        rows = []
        for r in self.results:
            md = r.metadata or {}
            rows.append({
                "method": self.method, "miller": _mil(r.miller),
                "h": r.miller[0], "k": r.miller[1], "l": r.miller[2],
                "gamma_J_m2": r.energy_j_m2, "gamma_eV_A2": r.energy_ev_ang2,
                "converged": r.converged, "force_field": md.get("force_field", ""),
                "termination": md.get("termination", ""),
                "composition": md.get("composition", ""), "shift": md.get("shift"),
                "term_index": md.get("term_index"),
                "n_atoms": md.get("n_atoms") or (
                    "/".join(str(int(n)) for n in md["n_atoms_list"])
                    if md.get("n_atoms_list") else ""),
                "thickness_A": md.get("thickness"), "r2": md.get("r2"),
                "symmetric": md.get("symmetric"), "references": md.get("references", ""),
                "note": termination_note(r)})
        return rows

    def to_csv(self, path) -> None:
        write_rows_csv(self.rows(), path)

    def summary(self) -> str:
        lines = [f"{self.method}: {len(self.results)} result(s)"
                 + (f" [{self.force_field}]" if self.force_field else "")]
        for row in self.rows():
            lines.append(f"  {row['miller']:<10} γ = {row['gamma_J_m2']:.4f} J/m²   "
                         f"{row['note']}")
        lines += [f"  note: {n}" for n in self.notes]
        return "\n".join(lines)


def write_rows_csv(rows: list[dict], path) -> None:
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v)
                        for k, v in r.items()})


# ── selecting the slabs ───────────────────────────────────────────────────────
def _usable(results):
    for res in results:
        sd = res.get("entry") or {}
        if res.get("energy_ev") is None or sd.get("slab") is None:
            continue
        yield sd, res


def select_force_field(results, force_field: str | None = None):
    """(items of one force field, its name, Counter of the others)."""
    items_all = list(_usable(results))
    counts = Counter(res.get("force_field", "") for _sd, res in items_all)
    if force_field is None:
        force_field = counts.most_common(1)[0][0] if counts else None
    items = [(sd, res) for sd, res in items_all if res.get("force_field", "") == force_field]
    others = Counter({k: v for k, v in counts.items() if k != force_field})
    return items, force_field, others


def _dropped_note(results) -> list:
    """Results that cannot enter any method (as in the GUI): no energy (failed or
    cancelled relaxation) or no slab structure in the entry."""
    no_e = sum(1 for r in results if r.get("energy_ev") is None)
    no_slab = sum(1 for r in results if r.get("energy_ev") is not None
                  and (r.get("entry") or {}).get("slab") is None)
    notes = []
    if no_e:
        notes.append(f"{no_e} slab(s) without an energy (failed relaxation) were left out.")
    if no_slab:
        notes.append(f"{no_slab} result(s) whose entry has no 'slab' structure were left "
                     f"out (use entries from generate_slabs / generate_slab_series).")
    return notes


def _ff_note(ff, others) -> list:
    if not others:
        return []
    return [f"{sum(others.values())} slab(s) relaxed with another force field "
            f"({', '.join(sorted(others))}) were not used (pass force_field=...)."]


def _common_notes(out) -> list:
    notes = []
    n_unc = sum(1 for r in out if (r.metadata or {}).get("relax_converged") is False)
    if n_unc:
        notes.append(f"{n_unc} result(s) from slab relaxations that hit the step limit "
                     f"(not converged; left out of the Wulff shape).")
    bad = [r for r in out if not _positive(r.energy_j_m2)]
    if bad:
        notes.append(f"{len(bad)} result(s) with γ ≤ 0 "
                     f"({', '.join(sorted({_mil(r.miller) for r in bad}))}); left out of Wulff.")
    asym = [r for r in out if (r.metadata or {}).get("symmetric") is False]
    if asym:
        notes.append(f"{len(asym)} result(s) from asymmetric slabs: γ is the mean of the "
                     f"two different surfaces.")
    return notes


# ── the three methods ─────────────────────────────────────────────────────────
def method1(results, refs: References, *, bulk=None, force_field: str | None = None,
            normalizing_element: str | None = None) -> SurfaceEnergyTable:
    """Method 1 — explicit thermodynamic decomposition (needs μ° and the bulk
    energy per formula unit; normalises by the LAST element of ``refs.stoich``
    unless ``normalizing_element`` is given)."""
    if refs is None or not refs.stoich or not refs.mu:
        raise ValueError("Method 1 needs References with stoich and mu")
    if refs.bulk_energy_per_fu is None:
        raise ValueError("Method 1 needs the bulk energy (refs.bulk_energy_per_atom)")
    if bulk is not None:
        bad = stoich_mismatch(refs.stoich, bulk)
        if bad:
            raise ValueError(f"refs.stoich {refs.stoich} does not match the bulk: {bad}")
    results = list(results)
    items, ff, others = select_force_field(results, force_field)
    e_fu = refs.bulk_energy_per_fu
    ref_txt = (f"μ° {refs.mu} eV/atom [{refs.sources.get('mu', '')}]; "
               f"E_bulk {e_fu:.4f} eV/f.u. [{refs.sources.get('bulk', '')}]")
    out, notes = [], []
    for sd, res in items:
        try:
            r = SE.calc_surface_energy_method1(
                sd["slab"], res["energy_ev"], e_fu, refs.stoich, refs.mu,
                normalizing_element=normalizing_element,
                area_ang2=res.get("area_ang2"), miller=sd["miller"])
        except Exception as e:
            notes.append(f"M1 {_mil(sd['miller'])} skipped: {e}")
            continue
        r.metadata.update(_slab_identity(sd, res))
        r.metadata["references"] = ref_txt
        _flag_relaxation(r, [res.get("converged")])
        out.append(r)
    return SurfaceEnergyTable("method1", out, ff,
                              notes + _common_notes(out) + _ff_note(ff, others)
                              + _dropped_note(results))


def method2(results, refs: References, *, force_field: str | None = None) -> SurfaceEnergyTable:
    """Method 2 — formation-energy reference (needs μ° and E_form)."""
    ef = refs.formation_energy_per_atom if refs is not None else None
    if refs is None or not refs.mu or ef is None:
        raise ValueError("Method 2 needs refs.mu and a bulk energy (for E_form)")
    results = list(results)
    items, ff, others = select_force_field(results, force_field)
    ref_txt = (f"μ° {refs.mu} eV/atom [{refs.sources.get('mu', '')}]; "
               f"E_form {ef:.4f} eV/atom")
    out, notes = [], []
    for sd, res in items:
        try:
            r = SE.calc_surface_energy_method2(
                sd["slab"], res["energy_ev"], refs.mu, ef,
                area_ang2=res.get("area_ang2"), miller=sd["miller"])
        except Exception as e:
            notes.append(f"M2 {_mil(sd['miller'])} skipped: {e}")
            continue
        r.metadata.update(_slab_identity(sd, res))
        r.metadata["references"] = ref_txt
        _flag_relaxation(r, [res.get("converged")])
        out.append(r)
    return SurfaceEnergyTable("method2", out, ff,
                              notes + _common_notes(out) + _ff_note(ff, others)
                              + _dropped_note(results))


def _term(key):
    hkl, shift, idx, top, _comp, ff, _task = key
    return (hkl, shift, idx, top, ff)


def method3(results, *, min_r2: float = DEFAULT_METHOD3_MIN_R2,
            force_field: str | None = None) -> SurfaceEnergyTable:
    """Method 3 — reference-free linear fit E_slab = a·N + b over each
    termination's thickness series (needs ≥ 2 distinct atom counts); γ = b/2A."""
    results = list(results)
    items, ff, others = select_force_field(results, force_field)
    groups, models, symm = defaultdict(list), {}, {}
    for sd, res in items:
        n, e, a = res.get("n_atoms"), res.get("energy_ev"), res.get("area_ang2")
        if not (n and a):
            continue
        hkl = tuple(int(x) for x in sd["miller"])
        key = (hkl, round(float(sd.get("shift", 0.0)), 3), int(sd.get("index", 0)),
               str(sd.get("top_element", "")), str(sd.get("composition", "")),
               res.get("force_field", ""), _task(res))
        groups[key].append((n, e, a, bool(res.get("converged"))))
        models.setdefault(key, str(res.get("model") or ""))
        symm.setdefault(key, sd.get("symmetric"))
    comps_by_term = defaultdict(set)
    for key in groups:
        comps_by_term[_term(key)].add(key[4])
    out, skipped = [], {}
    for key, pts in groups.items():
        hkl, shift, idx, top, comp, g_ff, g_task = key
        ns = [p[0] for p in pts]
        es = [p[1] for p in pts]
        if len(set(ns)) < 2:
            comps = comps_by_term[_term(key)]
            if len(comps) > 1:
                skipped[_term(key)] = ("composition", ", ".join(sorted(comps)))
            else:
                skipped.setdefault(_term(key), ("series", len(set(ns))))
            continue
        try:
            r = SE.calc_surface_energy_method3_direct(ns, es, pts[0][2], miller=hkl,
                                                      min_r2=min_r2)
        except Exception as e:
            skipped[_term(key)] = ("error", str(e))
            continue
        if top:
            r.metadata["termination"] = top
        if comp:
            r.metadata["composition"] = comp
        r.metadata.update(shift=shift, term_index=idx, force_field=g_ff, task=g_task,
                          model=models.get(key, ""), symmetric=symm.get(key),
                          references="reference-free (linear fit)")
        _flag_relaxation(r, [p[3] for p in pts])
        out.append(r)
    notes = []
    for term, (why, detail) in sorted(skipped.items(), key=lambda kv: str(kv[0])):
        hkl, shift, _idx, top, _ff = term
        name = f"{_mil(hkl)} top={top or '?'} (shift {shift:.3f})"
        if why == "composition":
            notes.append(f"{name}: composition changes with thickness ({detail}) — "
                         f"Method 3 not applicable, use Method 1 or 2.")
        elif why == "series":
            notes.append(f"{name}: only {detail} relaxed thickness — needs ≥ 2.")
        else:
            notes.append(f"{name}: fit failed ({detail}).")
    return SurfaceEnergyTable("method3", out, ff,
                              notes + _common_notes(out) + _ff_note(ff, others)
                              + _dropped_note(results), skipped)


def surface_energies(results, method: int | str, refs: References | None = None,
                     **kw) -> SurfaceEnergyTable:
    """Dispatch to :func:`method1` / :func:`method2` / :func:`method3`."""
    m = str(method).lower().replace("method", "").replace("m", "").strip()
    if m == "1":
        return method1(results, refs, **kw)
    if m == "2":
        return method2(results, refs, **kw)
    if m == "3":
        return method3(results, **kw)
    raise ValueError(f"method must be 1, 2 or 3, not {method!r}")
