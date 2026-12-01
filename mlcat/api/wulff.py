"""
mlcat.api.wulff
Wulff construction from surface energies, with the GUI's Wulff-tab rules
(``mlcat/app/tabs/wulff_tab.py``):

* only converged results are used (relaxation not at the step limit; Method 3
  R² ≥ min_r2);
* per facet the lowest positive γ is used; γ ≤ 0 / non-finite are left out;
* facets the construction treats as one family under the lattice symmetry are
  merged, keeping the lower γ.

The core (``compute_wulff``, ``merge_lattice_equivalent``, ``wulff_to_obj``,
colour maps) is the GUI's, in :mod:`mlcat.core.wulff`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from mlcat.core.surface_energy import EV_ANG2_TO_J_M2, SurfaceEnergyResult
from mlcat.core.wulff import (WULFF_COLOR_SCHEMES, build_color_map,  # noqa: F401
                              compute_wulff, compute_wulff_from_results,
                              merge_lattice_equivalent, wulff_to_obj)


def _mil(h) -> str:
    return f"({h[0]} {h[1]} {h[2]})"


@dataclass
class WulffResult:
    shape: object                         # pymatgen WulffShape
    area_fractions: dict                  # {(h,k,l): fraction}
    facets: list                          # SurfaceEnergyResult used
    notes: list = field(default_factory=list)

    @property
    def weighted_surface_energy(self) -> float:
        return float(self.shape.weighted_surface_energy)

    @property
    def anisotropy(self) -> float:
        return float(self.shape.anisotropy)

    @property
    def shape_factor(self) -> float:
        a, v = float(self.shape.surface_area), float(self.shape.volume)
        return a / v ** (2.0 / 3.0) if v > 0 else float("nan")

    @property
    def exposed(self) -> dict:
        """{(h,k,l): area fraction} of the facets actually on the shape."""
        return {h: f for h, f in self.area_fractions.items() if f > 1e-6}

    def metrics(self) -> dict:
        return {"exposed_facets": len(self.exposed),
                "weighted_gamma_J_m2": self.weighted_surface_energy,
                "anisotropy": self.anisotropy,
                "shape_factor": self.shape_factor,
                "surface_area_arb": float(self.shape.surface_area),
                "volume_arb": float(self.shape.volume)}

    def as_dict(self) -> dict:
        return {"facets": [{"miller": list(r.miller), "gamma_J_m2": r.energy_j_m2,
                            "area_fraction": self.area_fractions.get(tuple(r.miller), 0.0),
                            "method": r.method} for r in self.facets],
                "metrics": self.metrics(), "notes": list(self.notes)}

    def summary(self) -> str:
        lines = ["Wulff shape:"]
        for r in sorted(self.facets, key=lambda r: -self.area_fractions.get(tuple(r.miller), 0)):
            f = self.area_fractions.get(tuple(r.miller), 0.0)
            lines.append(f"  {_mil(r.miller):<10} γ = {r.energy_j_m2:.4f} J/m²   "
                         f"area fraction = {f:.3f}")
        m = self.metrics()
        lines.append(f"  weighted γ = {m['weighted_gamma_J_m2']:.4f} J/m², "
                     f"anisotropy = {m['anisotropy']:.4f}, shape factor = {m['shape_factor']:.4f}")
        lines += [f"  note: {n}" for n in self.notes]
        return "\n".join(lines)

    def to_obj(self, path) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(wulff_to_obj(self.shape))

    def to_png(self, path, *, scheme: str = "hue", dpi: int = 200) -> None:
        """Render with pymatgen's matplotlib plot (needs matplotlib). The current
        matplotlib backend is left as it is (matplotlib itself falls back to Agg
        when there is no display)."""
        import matplotlib.pyplot as plt
        import matplotlib.colors as mcolors
        given = [tuple(int(x) for x in r.miller) for r in self.facets]
        cmap = build_color_map(given, exposed_millers=set(self.exposed), scheme=scheme)
        custom = {h: list(mcolors.to_rgba(c)) for h, c in cmap.items()}
        ax = self.shape.get_plot(custom_colors=custom, bar_on=False, legend_on=True,
                                 aspect_ratio=(6, 6))
        fig = ax.get_figure() if hasattr(ax, "get_figure") else plt.gcf()
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)


def _as_results(source) -> list:
    """Accept a SurfaceEnergyTable, a list of SurfaceEnergyResult, a
    {(h,k,l): γ J/m²} dict or a list of ((h,k,l), γ J/m²) pairs."""
    if hasattr(source, "results"):
        return list(source.results)
    if isinstance(source, dict):
        source = list(source.items())
    out = []
    for item in source:
        if isinstance(item, SurfaceEnergyResult):
            out.append(item)
        else:
            h, g = item
            out.append(SurfaceEnergyResult.from_ev_ang2(
                tuple(int(x) for x in h), float(g) / EV_ANG2_TO_J_M2, True, "manual"))
    return out


def build_wulff(bulk, source, *, only_converged: bool = True) -> WulffResult:
    """Wulff shape of ``bulk`` (pymatgen Structure) from surface energies.

    ``source``: a SurfaceEnergyTable / list of SurfaceEnergyResult (γ from a
    method) or manual γ in J/m² as {(h,k,l): γ} or [((h,k,l), γ), ...].
    """
    all_src = _as_results(source)
    notes = []
    src = [r for r in all_src if r.converged is True] if only_converged else all_src
    if len(src) < len(all_src):
        notes.append(f"{len(all_src) - len(src)} not-converged result(s) left out.")
    best = {}
    for r in src:
        h = tuple(r.miller)
        if h == (0, 0, 0) or not (math.isfinite(r.energy_j_m2) and r.energy_j_m2 > 0):
            continue
        if h not in best or r.energy_j_m2 < best[h].energy_j_m2:
            best[h] = r
    bad = sorted({tuple(r.miller) for r in src if tuple(r.miller) != (0, 0, 0)
                  and not (math.isfinite(r.energy_j_m2) and r.energy_j_m2 > 0)})
    if bad:
        notes.append(f"γ ≤ 0 left out for {', '.join(_mil(h) for h in bad)}.")
    results, merged = merge_lattice_equivalent(bulk, list(best.values()))
    if merged:
        notes.append("; ".join(f"{_mil(a)} merged into {_mil(b)}" for a, b in merged)
                     + " (one facet family under the lattice symmetry; lower γ used).")
    if not results:
        raise ValueError("No valid surface energies for Wulff (need a converged, "
                         "positive γ for ≥ 1 facet). " + " ".join(notes))
    try:
        shape, fracs = compute_wulff_from_results(bulk, results)
    except Exception as e:       # e.g. scipy QhullError: the planes enclose no volume
        facets = ", ".join(_mil(r.miller) for r in results)
        raise ValueError(f"the facets {facets} do not enclose a closed Wulff shape for "
                         f"this lattice — add more facets (e.g. all of max_index=1). "
                         f"[{type(e).__name__}]") from e
    return WulffResult(shape, fracs, results, notes)
