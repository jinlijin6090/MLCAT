"""The three surface-energy formulas against hand calculations."""
import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

import mlcat as mp
from mlcat.core import surface_energy as SE

A_X, A_Y = 3.0, 4.0
AREA = A_X * A_Y


def _slab(species):
    n = len(species)
    coords = [[0.1, 0.1, 0.05 + 0.4 * i / max(n - 1, 1)] for i in range(n)]
    return Structure(Lattice.orthorhombic(A_X, A_Y, 30.0), species, coords)


def test_unit_conversion():
    assert mp.EV_ANG2_TO_J_M2 == pytest.approx(16.0218)
    r = mp.SurfaceEnergyResult.from_ev_ang2((1, 1, 1), 0.1, True, "x")
    assert r.energy_j_m2 == pytest.approx(1.60218)


def test_method1_by_hand():
    # slab Pd3Zn2 from bulk PdZn (x=1:1); normalise by Zn (last): λ = 2
    slab = _slab(["Pd", "Pd", "Pd", "Zn", "Zn"])
    mu = {"Pd": -5.0, "Zn": -1.0}
    e_fu, e_slab = -7.0, -19.0
    r = SE.calc_surface_energy_method1(slab, e_slab, e_fu, {"Pd": 1, "Zn": 1}, mu)
    # γ = (E_slab − λ E_fu − (a_Pd − λ x_Pd) μ_Pd) / 2A = (−19 + 14 + 5) / 24 = 0
    assert r.energy_ev_ang2 == pytest.approx(0.0, abs=1e-14)
    r = SE.calc_surface_energy_method1(slab, -18.0, e_fu, {"Pd": 1, "Zn": 1}, mu)
    assert r.energy_ev_ang2 == pytest.approx(1.0 / (2 * AREA))
    assert r.metadata["normalizing_element"] == "Zn"
    assert r.metadata["lambda_formula_units"] == 2


def test_method2_by_hand_and_agrees_with_m1_for_stoichiometric_slab():
    slab = _slab(["Pd", "Pd", "Zn", "Zn"])
    mu = {"Pd": -5.0, "Zn": -1.0}
    refs = mp.References(mu=mu, bulk_energy_per_atom=-3.25, stoich={"Pd": 1.0, "Zn": 1.0})
    ef = refs.formation_energy_per_atom          # (−6.5 − (−6)) / 2 = −0.25
    assert ef == pytest.approx(-0.25)
    e_slab = -12.0
    r2 = SE.calc_surface_energy_method2(slab, e_slab, mu, ef)
    e_ref = 2 * -5.0 + 2 * -1.0 + 4 * ef        # −13
    assert r2.energy_ev_ang2 == pytest.approx((e_slab - e_ref) / (2 * AREA))
    r1 = SE.calc_surface_energy_method1(slab, e_slab, refs.bulk_energy_per_fu, refs.stoich, mu)
    assert r1.energy_ev_ang2 == pytest.approx(r2.energy_ev_ang2)


def test_method3_direct_recovers_gamma():
    gamma = 0.08                                   # eV/Å²
    ns = [8, 12, 16, 20]
    es = [-3.7 * n + 2 * gamma * AREA for n in ns]
    r = SE.calc_surface_energy_method3_direct(ns, es, AREA, miller=(1, 0, 0))
    assert r.energy_ev_ang2 == pytest.approx(gamma)
    assert r.metadata["slope_ev_atom"] == pytest.approx(-3.7)
    assert r.metadata["r2"] == pytest.approx(1.0)
    assert r.converged


def test_references_from_values():
    bulk = mp.load_bulk("PdZn")
    refs = mp.References.from_values({"Pd": -5.2, "Zn": -1.3}, bulk_energy_per_fu=-7.0,
                                     structure=bulk)
    assert refs.bulk_energy_per_atom == pytest.approx(-3.5)
    assert refs.formation_energy_per_atom == pytest.approx((-7.0 + 6.5) / 2)
    with pytest.raises(ValueError):
        mp.References.from_values({"Pd": -5.2}, bulk_energy_per_fu=-7.0,
                                  stoich={"Pd": 1, "In": 1}, structure=bulk)


def test_wulff_manual_cubic_shapes(cu_bulk):
    # equal γ for {100} only -> a cube: 100 % (1 0 0)
    w = mp.build_wulff(cu_bulk, {(1, 0, 0): 1.0, (1, 1, 1): 5.0})
    assert w.exposed == {(1, 0, 0): pytest.approx(1.0)}
    # (1 1 1) low enough -> both exposed, fractions sum to 1
    w = mp.build_wulff(cu_bulk, {(1, 0, 0): 1.0, (1, 1, 1): 0.9})
    assert set(w.exposed) == {(1, 0, 0), (1, 1, 1)}
    assert sum(w.area_fractions.values()) == pytest.approx(1.0)
    assert w.weighted_surface_energy == pytest.approx(
        1.0 * w.area_fractions[(1, 0, 0)] + 0.9 * w.area_fractions[(1, 1, 1)])
    # lattice-equivalent facets are merged, the lower γ is kept
    w = mp.build_wulff(cu_bulk, {(1, 0, 0): 1.2, (0, 1, 0): 1.0, (1, 1, 1): 1.1})
    assert any("merged" in n for n in w.notes)
    assert {tuple(r.miller): r.energy_j_m2 for r in w.facets}[(0, 1, 0)] == 1.0
    # γ ≤ 0 is left out
    w = mp.build_wulff(cu_bulk, {(1, 0, 0): 1.0, (1, 1, 1): -0.5})
    assert [tuple(r.miller) for r in w.facets] == [(1, 0, 0)]
    with pytest.raises(ValueError):
        mp.build_wulff(cu_bulk, {(1, 0, 0): -1.0})


def test_method3_bookkeeping_on_synthetic_results(cu_bulk):
    """Grouping by termination, ≥2 thicknesses, and unconverged flagging."""
    slabs = mp.generate_slab_series(cu_bulk, [(1, 0, 0), (1, 1, 1)], (8, 12, 16))
    res = []
    for sd in slabs:
        n = len(sd["atoms"])
        area = mp.slab_area(sd["atoms"])
        g = 0.07 if sd["miller"] == (1, 0, 0) else 0.06
        r = mp.slab_result_from_energy(sd, -3.5 * n + 2 * g * area, force_field="synthetic")
        res.append(r)
    # one (1 1 1) relaxation "hit the step limit"
    next(r for r in res if r["miller"] == (1, 1, 1))["converged"] = False
    t = mp.method3(res)
    by = {tuple(r.miller): r for r in t}
    assert by[(1, 0, 0)].energy_ev_ang2 == pytest.approx(0.07)
    assert by[(1, 1, 1)].energy_ev_ang2 == pytest.approx(0.06)
    assert by[(1, 0, 0)].converged and not by[(1, 1, 1)].converged
    assert by[(1, 1, 1)].metadata["n_relax_unconverged"] == 1
    w = mp.build_wulff(cu_bulk, t)               # the unconverged (1 1 1) is left out
    assert [tuple(r.miller) for r in w.facets] == [(1, 0, 0)]
    # a single thickness cannot be fitted -> reported, not raised
    t1 = mp.method3([r for r in res if r["entry"]["thickness"] == 8])
    assert len(t1) == 0 and len(t1.skipped) == 2
    # a second force field is not mixed in, and is reported
    other = [dict(r, force_field="other") for r in res[:1]]
    t2 = mp.method3(res + other)
    assert t2.force_field == "synthetic" and any("another force field" in n for n in t2.notes)
