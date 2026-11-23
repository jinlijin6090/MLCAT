"""
mlcat.api.workflow
The whole surface-energy workflow in one object:

    bulk → slabs (thickness series) → relaxation (UMA / EMT / custom, or DFT
    energies imported) → references (μ°, bulk) → γ by Methods 1/2/3 → Wulff

Every step is also available as a plain function (see the package docs); this
class only keeps the intermediate results together and writes them out.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from mlcat.constants import (DEFAULT_FMAX, DEFAULT_METHOD3_MIN_R2, DEFAULT_STEPS,
                             DEFAULT_THICKNESSES, DEFAULT_VACUUM, DEFAULT_Z_CUTOFF)
from mlcat.core.surface_generator import (Z_ALONG_C, enumerate_miller_indices,
                                          generate_slab_series)

from .calculators import ForceField
from .methods import SurfaceEnergyTable, surface_energies, write_rows_csv  # noqa: F401
from .references import References, compute_references
from .relax import relax_slabs
from .structures import load_bulk
from .wulff import WulffResult, build_wulff


@dataclass
class SurfaceEnergyWorkflow:
    """bulk: path / 'mp-…' id / Structure / ASE Atoms (converted to the
    conventional cell). millers: list of (h,k,l); default: all symmetrically
    distinct indices up to ``max_index``."""
    bulk: object
    ff: ForceField = field(default_factory=ForceField)
    millers: list | None = None
    max_index: int = 1
    thicknesses: tuple = DEFAULT_THICKNESSES
    vacuum: float = DEFAULT_VACUUM
    z_cutoff: float = DEFAULT_Z_CUTOFF
    z_along: str = Z_ALONG_C
    fmax: float = DEFAULT_FMAX
    steps: int = DEFAULT_STEPS
    min_r2: float = DEFAULT_METHOD3_MIN_R2
    verbose: bool = False

    slabs: list = field(default_factory=list, init=False)
    relaxed: list = field(default_factory=list, init=False)
    references: References | None = field(default=None, init=False)
    tables: dict = field(default_factory=dict, init=False)
    wulff: WulffResult | None = field(default=None, init=False)
    errors: list = field(default_factory=list, init=False)   # problems met by run()

    def __post_init__(self):
        thick = sorted({float(t) for t in self.thicknesses})
        if not thick or thick[0] <= 0:
            raise ValueError(f"thicknesses must be positive (Å), got {self.thicknesses!r}")
        self.thicknesses = tuple(thick)
        self.bulk = load_bulk(self.bulk)
        if self.millers is None:
            self.millers = enumerate_miller_indices(self.bulk, self.max_index)
        self.millers = [tuple(int(x) for x in h) for h in self.millers]

    def _say(self, msg):
        if self.verbose:
            print(msg, flush=True)

    # ── steps ──
    def generate_slabs(self) -> list:
        self.slabs = generate_slab_series(
            self.bulk, self.millers, self.thicknesses, min_vacuum_size=self.vacuum,
            z_cutoff=self.z_cutoff, z_along=self.z_along)
        self._say(f"Generated {len(self.slabs)} slab(s) for {len(self.millers)} facet(s) × "
                  f"{len(self.thicknesses)} thickness(es).")
        return self.slabs

    def relax(self) -> list:
        if not self.slabs:
            self.generate_slabs()
        self._say(f"Relaxing {len(self.slabs)} slab(s) with {self.ff.label} …")
        self.relaxed = relax_slabs(self.slabs, self.ff, fmax=self.fmax, steps=self.steps,
                                   verbose=self.verbose)
        return self.relaxed

    def compute_references(self, refs: References | None = None, **kw) -> References:
        """Use ``refs`` (e.g. typed DFT values) or relax the elemental solids and
        the bulk with ``self.ff`` (kw → :func:`mlcat.api.compute_references`)."""
        if refs is None:
            kw.setdefault("fmax", self.fmax)
            kw.setdefault("steps", self.steps)
            kw.setdefault("verbose", self.verbose)
            refs = compute_references(self.bulk, self.ff, **kw)
        self.references = refs
        return refs

    def surface_energies(self, methods=(1, 2, 3)) -> dict:
        for m in methods:
            m = int(m)
            if m in (1, 2) and self.references is None:
                raise ValueError(f"Method {m} needs references: call compute_references()")
            kw = {"min_r2": self.min_r2} if m == 3 else {}
            if m == 1:
                kw["bulk"] = self.bulk
            t = surface_energies(self.relaxed, m, self.references, **kw)
            self.tables[m] = t
            self._say(t.summary())
        return self.tables

    def build_wulff(self, method: int | None = None, manual: dict | None = None) -> WulffResult:
        """Wulff shape from one method's γ (default: 3 if computed, else the
        lowest-numbered one) or from manual γ {(h,k,l): J/m²}."""
        if manual is not None:
            src = manual
        else:
            if not self.tables:
                raise ValueError("no surface energies computed yet")
            if method is None:
                method = 3 if self.tables.get(3) and len(self.tables[3]) else min(self.tables)
            if int(method) not in self.tables:
                raise ValueError(f"Method {method} was not computed (have: "
                                 f"{', '.join(map(str, sorted(self.tables)))})")
            src = self.tables[int(method)]
        self.wulff = build_wulff(self.bulk, src)
        self._say(self.wulff.summary())
        return self.wulff

    def run(self, *, methods=(1, 2, 3), references: References | None = None,
            reference_kw: dict | None = None, wulff_method: int | None = None):
        """All steps. References are only computed when Method 1 or 2 is asked.

        Once the slabs are relaxed nothing is thrown away: a failure in the
        references, a method or the Wulff construction is recorded in
        ``self.errors`` (and printed when verbose) and the remaining steps run,
        so ``save()`` still writes everything that was computed."""
        self.errors = []
        methods = [int(m) for m in dict.fromkeys(methods)]
        self.generate_slabs()
        self.relax()
        failed = [r for r in self.relaxed if r.get("energy_ev") is None]
        if failed:
            self._error(f"{len(failed)} of {len(self.relaxed)} slab relaxation(s) failed "
                        f"(first: {failed[0].get('error')})")
        if any(m in (1, 2) for m in methods):
            try:
                self.compute_references(references, **(reference_kw or {}))
            except Exception as e:
                self._error(f"references failed ({type(e).__name__}: {e}); "
                            f"Methods 1/2 skipped")
                methods = [m for m in methods if m == 3]
        for m in methods:
            try:
                self.surface_energies((m,))
            except Exception as e:
                self._error(f"Method {m} failed: {type(e).__name__}: {e}")
        try:
            self.build_wulff(wulff_method)
        except Exception as e:
            self._error(f"Wulff not built: {e}")
        return self

    def _error(self, msg):
        self.errors.append(msg)
        self._say(f"WARNING: {msg}")

    def missing_methods(self, methods) -> list:
        """Methods asked for that gave no result (not computed, or no rows)."""
        return [int(m) for m in methods if not len(self.tables.get(int(m), ()))]

    # ── output ──
    def rows(self) -> list:
        return [row for m in sorted(self.tables) for row in self.tables[m].rows()]

    def summary_dict(self) -> dict:
        return {
            "bulk": self.bulk.composition.reduced_formula,
            "force_field": self.ff.label,
            "millers": [list(h) for h in self.millers],
            "thicknesses_A": list(self.thicknesses),
            "slabs": [{"label": r["label"], "miller": list(r["miller"]),
                       "thickness_A": (r.get("entry") or {}).get("thickness"),
                       "n_atoms": r.get("n_atoms"), "area_A2": r.get("area_ang2"),
                       "energy_eV": r.get("energy_ev"), "converged": r.get("converged"),
                       "steps": r.get("steps_taken"), "error": r.get("error")}
                      for r in self.relaxed],
            "references": self.references.as_dict() if self.references else None,
            "surface_energies": {f"method{m}": {"force_field": t.force_field,
                                                "rows": t.rows(), "notes": t.notes}
                                 for m, t in sorted(self.tables.items())},
            "wulff": self.wulff.as_dict() if self.wulff else None,
            "errors": list(self.errors),
        }

    def save(self, out_dir, *, structures: bool = True, png: bool = True) -> dict:
        """Write surface_energies.csv, summary.json, wulff.obj (+ wulff.png when
        matplotlib works) and, with ``structures``, relaxed slabs as extxyz."""
        os.makedirs(out_dir, exist_ok=True)
        files = {}
        p = os.path.join(out_dir, "surface_energies.csv")
        write_rows_csv(self.rows(), p)
        files["csv"] = p
        p = os.path.join(out_dir, "summary.json")
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(self.summary_dict(), fh, indent=2, default=str)
        files["json"] = p
        if self.wulff is not None:
            p = os.path.join(out_dir, "wulff.obj")
            self.wulff.to_obj(p)
            files["obj"] = p
            if png:
                try:
                    p = os.path.join(out_dir, "wulff.png")
                    self.wulff.to_png(p)
                    files["png"] = p
                except Exception as e:      # plotting is optional
                    self._say(f"wulff.png not written: {e}")
        good = [r for r in self.relaxed
                if r.get("atoms") is not None and r.get("energy_ev") is not None]
        if structures and good:
            from ase.calculators.singlepoint import SinglePointCalculator
            from ase.io import write
            d = os.path.join(out_dir, "relaxed_slabs")
            os.makedirs(d, exist_ok=True)
            for r in good:
                # write each slab with ITS OWN stored energy (and forces): never
                # with a calculator that other structures share (e.g. cached UMA)
                a = r["atoms"].copy()
                forces = None
                calc = r["atoms"].calc
                if isinstance(calc, SinglePointCalculator):
                    forces = calc.results.get("forces")
                a.calc = SinglePointCalculator(a, energy=float(r["energy_ev"]),
                                               **({"forces": forces} if forces is not None else {}))
                uid = (r.get("entry") or {}).get("uid", "slab")
                h = "".join(str(x) for x in r["miller"]).replace("-", "m")
                write(os.path.join(d, f"{uid}_{h}.extxyz"), a, format="extxyz")
            files["structures"] = d
        return files
