"""End-to-end workflow on CPU with ASE EMT (no ML weights needed), the CLI,
and the no-GUI import guarantee."""
import json
import os
import subprocess
import sys

import pytest

import mlcat as mp
from conftest import subprocess_env


def test_workflow_methods_consistent(emt_workflow):
    wf = emt_workflow
    assert len(wf.slabs) == 9 and all(r["energy_ev"] is not None for r in wf.relaxed)
    assert all(r["converged"] for r in wf.relaxed)
    t1, t2, t3 = wf.tables[1], wf.tables[2], wf.tables[3]
    assert len(t1) == len(t2) == 9 and len(t3) == 3
    # elemental Cu: Method 1 and Method 2 are the same formula
    for a, b in zip(t1, t2):
        assert a.energy_j_m2 == pytest.approx(b.energy_j_m2, abs=1e-9)
    # EMT Cu γ ~ 1.0-1.3 J/m²; (111) lowest; Method 3 close to the thick-slab M1
    g3 = {tuple(r.miller): r.energy_j_m2 for r in t3}
    assert all(0.8 < g < 1.6 for g in g3.values())
    assert g3[(1, 1, 1)] < g3[(1, 0, 0)] < g3[(1, 1, 0)]
    thick = {tuple(r.miller): r.energy_j_m2 for r in t1 if r.metadata["thickness"] == 16}
    for h in g3:
        assert g3[h] == pytest.approx(thick[h], abs=0.05)
    assert all(r.metadata["r2"] > 0.9 for r in t3)


def test_workflow_wulff(emt_workflow):
    w = emt_workflow.wulff
    assert w is not None
    fr = w.area_fractions
    assert max(fr, key=fr.get) == (1, 1, 1)          # fcc: (111)-dominated
    assert sum(fr.values()) == pytest.approx(1.0)
    m = w.metrics()
    assert 1.0 < m["weighted_gamma_J_m2"] < 1.3 and m["exposed_facets"] >= 2


def test_workflow_save(emt_workflow, tmp_path):
    files = emt_workflow.save(tmp_path)
    for k in ("csv", "json", "obj", "png", "structures"):
        assert k in files and os.path.exists(files[k]), k
    js = json.load(open(files["json"], encoding="utf-8"))
    assert set(js["surface_energies"]) == {"method1", "method2", "method3"}
    # μ° from the cell-relaxed fcc Cu, the "compound" at the slabs' lattice:
    # E_form of elemental Cu is only the small strain energy of that lattice
    assert js["references"]["formation_energy_per_atom_ev"] == pytest.approx(0, abs=5e-3)
    assert js["errors"] == []
    assert len(open(files["csv"], encoding="utf-8").read().splitlines()) == 1 + 9 + 9 + 3
    assert open(files["obj"]).read().startswith("# Wulff shape")


def test_relaxed_reference_cells_do_not_strain_the_slabs(emt_workflow, cu_bulk):
    """relax_cell=True relaxes the ELEMENTAL cells only; the compound keeps the
    lattice the slabs are cut from, so Method 1/2 γ does not drift with
    thickness (it would by ~0.02 J/m² over 8–16 Å if the compound cell relaxed)."""
    wf = emt_workflow
    bulk_atoms = wf.references.details["bulk"]["atoms"]
    assert abs(bulk_atoms.cell.lengths()[0] - cu_bulk.lattice.a) < 1e-9
    for h in ((1, 0, 0), (1, 1, 1), (1, 1, 0)):
        gs = [r.energy_j_m2 for r in wf.tables[1] if tuple(r.miller) == h]
        assert max(gs) - min(gs) < 0.01, (h, gs)


def test_typed_references_must_cover_all_elements(inpd_bulk):
    with pytest.raises(ValueError, match="no value for"):
        mp.References.from_values({"in": -2.7, "Pd": -5.2}, bulk_energy_per_atom=-4.3,
                                  structure=inpd_bulk)


def test_run_keeps_results_when_references_fail(cu_bulk, emt, monkeypatch):
    monkeypatch.delenv("MLCAT_MP_API_KEY", raising=False)
    monkeypatch.delenv("MP_API_KEY", raising=False)
    wf = mp.SurfaceEnergyWorkflow(cu_bulk, ff=emt, millers=[(1, 1, 1)], thicknesses=(8, 12))
    wf.run(methods=(1, 3), reference_kw={"source": "mp"})       # no MP key -> fails
    assert any("references failed" in e for e in wf.errors)
    assert set(wf.tables) == {3} and len(wf.tables[3]) == 1
    assert wf.wulff is not None
    with pytest.raises(ValueError, match="not computed"):
        wf.build_wulff(1)


def test_typed_references_match_relaxed(emt_workflow):
    """Typed μ°/bulk equal to the relaxed ones reproduce Method 1 exactly."""
    wf = emt_workflow
    refs = mp.References.from_values(wf.references.mu,
                                     bulk_energy_per_atom=wf.references.bulk_energy_per_atom,
                                     structure=wf.bulk)
    t = mp.method1(wf.relaxed, refs, bulk=wf.bulk)
    assert [r.energy_j_m2 for r in t] == [r.energy_j_m2 for r in wf.tables[1]]


def _run(args, cwd):
    return subprocess.run([sys.executable, "-m", "mlcat", *args], cwd=cwd,
                          env=subprocess_env(), capture_output=True, encoding="utf-8", errors="replace", timeout=900)


def test_cli_run_emt(tmp_path):
    out = tmp_path / "res"
    p = _run(["run", "Cu", "--miller", "100", "111", "--thickness", "8", "12", "16",
              "--backend", "emt", "--refs", "ase", "--relax-cell-refs", "--out", str(out),
              "--quiet"], tmp_path)
    assert p.returncode == 0, p.stderr
    assert (out / "surface_energies.csv").exists() and (out / "wulff.png").exists()
    js = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert js["force_field"] == "emt" and js["wulff"]["facets"]


def test_cli_other_commands(tmp_path):
    p = _run(["info", "InPd"], tmp_path)
    assert p.returncode == 0 and '"formula": "InPd"' in p.stdout
    p = _run(["slabs", "InPd", "--miller", "110", "--thickness", "8", "12",
              "--out", str(tmp_path / "s")], tmp_path)
    assert p.returncode == 0, p.stderr
    assert len(list((tmp_path / "s").glob("*.vasp"))) >= 2
    p = _run(["vasp", "Cu", "--miller", "111", "--thickness", "8", "--refs",
              "--ref-source", "ase", "--out", str(tmp_path / "d.zip")], tmp_path)
    assert p.returncode == 0, p.stderr
    assert (tmp_path / "d.zip").exists() and (tmp_path / "d_bulk_refs.zip").exists()
    p = _run(["wulff", "Cu", "--gamma", "100=1.4", "111=1.25", "110=1.5",
              "--out", str(tmp_path / "w.obj")], tmp_path)
    assert p.returncode == 0 and "area fraction" in p.stdout
    p = _run(["run", "Cu", "--backend", "emt", "--refs", "none", "--methods", "1"], tmp_path)
    assert p.returncode != 0
    # folder output: references go to a SIBLING folder, slab folders are uids
    p = _run(["vasp", "Cu", "--miller", "100", "--thickness", "8", "--refs",
              "--ref-source", "ase", "--out", str(tmp_path / "dd")], tmp_path)
    assert p.returncode == 0, p.stderr
    assert (tmp_path / "dd" / "index.json").exists() and (tmp_path / "dd" / "s000").is_dir()
    assert (tmp_path / "dd_bulk_refs" / "bulk_Cu" / "POSCAR").exists()


def test_cli_negative_miller_indices(tmp_path):
    p = _run(["slabs", "Cu", "--miller", "-1-1-1", "1-10", "-100", "--thickness", "8"],
             tmp_path)
    assert p.returncode == 0, p.stderr
    assert "(-1 -1 -1)" in p.stdout and "(1 -1 0)" in p.stdout and "(-1 0 0)" in p.stdout
    p = _run(["wulff", "Cu", "--gamma", "-1-1-1=1.25", "100=1.4"], tmp_path)
    assert p.returncode == 0, p.stderr
    assert "(-1 -1 -1)" in p.stdout


def test_cli_rejects_bad_input_before_relaxing(tmp_path):
    """Each of these must fail fast (no slab is relaxed) with a clear message."""
    cases = [
        (["--methods", "3", "--wulff-method", "1"], "--wulff-method 1"),
        (["--bulk-energy", "-1.0"], "--bulk-energy needs --mu"),
        (["--mu", "cu=-0.005", "--bulk-energy", "-0.005"], "no value for Cu"),
        (["--thickness", "8", "-4"], "must be > 0"),
    ]
    for extra, msg in cases:
        p = _run(["run", "Cu", "--backend", "emt", "--miller", "111", *extra], tmp_path)
        assert p.returncode != 0, extra
        assert msg in (p.stderr + p.stdout), (extra, p.stderr[-500:])
        assert "Relaxing" not in p.stdout, extra


def test_save_with_a_shared_calculator_keeps_each_energy(cu_bulk, tmp_path):
    """UMA's calculator is one cached instance shared by every relaxation; each
    saved structure must still carry its own energy (not the last computed)."""
    from ase.calculators.emt import EMT
    from ase.io import read
    shared = mp.ForceField("custom", calculator=EMT(), name="shared-emt")
    wf = mp.SurfaceEnergyWorkflow(cu_bulk, ff=shared, millers=[(1, 0, 0)],
                                  thicknesses=(8, 12, 16))
    wf.run(methods=(3,))
    files = wf.save(tmp_path)
    by_uid = {r["entry"]["uid"]: r for r in wf.relaxed}
    saved = list((tmp_path / "relaxed_slabs").glob("*.extxyz"))
    assert len(saved) == 3
    for p in saved:
        a = read(p)
        r = by_uid[p.name.split("_")[0]]
        assert len(a) == r["n_atoms"]
        assert a.get_potential_energy() == pytest.approx(r["energy_ev"], abs=1e-9)
    # the results themselves also keep their own energies
    for r in wf.relaxed:
        assert r["atoms"].get_potential_energy() == pytest.approx(r["energy_ev"], abs=1e-9)
    assert files["json"]


def test_wulff_that_does_not_close_is_a_clear_error(cu_bulk):
    from pymatgen.core import Lattice, Structure
    tet = Structure(Lattice.tetragonal(3.0, 4.0), ["Cu"], [[0, 0, 0]])
    with pytest.raises(ValueError, match="do not enclose"):
        mp.build_wulff(tet, {(0, 0, 1): 1.0})


def test_compute_references_accepts_ase_atoms(emt):
    from ase.build import bulk
    refs = mp.compute_references(bulk("Cu", cubic=True), emt, source="ase")
    assert set(refs.mu) == {"Cu"} and refs.formation_energy_per_atom is not None
    assert "incl. cell" not in refs.sources["mu"]    # GUI rule: the cell is kept ...
    a0 = bulk("Cu", cubic=True).cell.lengths()[0]
    assert refs.details["Cu"]["atoms"].cell.lengths()[0] == pytest.approx(a0, abs=1e-9)
    rel = mp.compute_references(bulk("Cu", cubic=True), emt, source="ase", relax_cell=True)
    assert "incl. cell" in rel.sources["mu"] and rel.mu["Cu"] < refs.mu["Cu"]   # ... opt-in


def test_typed_references_need_the_formula_unit():
    with pytest.raises(ValueError, match="structure="):
        mp.References.from_values({"Cu": -0.1}, bulk_energy_per_atom=-0.1)


def test_cli_exit_code_reports_missing_results(tmp_path):
    # one thickness: Method 3 cannot fit anything -> outputs written, rc 1
    p = _run(["run", "Cu", "--backend", "emt", "--miller", "111", "--thickness", "8",
              "--refs", "none", "--methods", "3", "--out", str(tmp_path / "o"), "--quiet"],
             tmp_path)
    assert p.returncode == 1 and "no result for Method(s) 3" in p.stderr
    assert (tmp_path / "o" / "summary.json").exists()


def test_cli_refs_mp_without_key_fails_fast(tmp_path):
    env = subprocess_env()
    env.pop("MLCAT_MP_API_KEY", None)
    env.pop("MP_API_KEY", None)
    p = subprocess.run([sys.executable, "-m", "mlcat", "run", "Cu", "--backend", "emt",
                        "--miller", "111", "--refs", "mp"], cwd=tmp_path, env=env,
                       capture_output=True, encoding="utf-8", errors="replace", timeout=300)
    assert p.returncode != 0 and "needs a Materials Project key" in p.stderr
    assert "Relaxing" not in p.stdout


def test_cli_vasp_incar_overrides_reach_the_references(tmp_path):
    p = _run(["vasp", "Cu", "--miller", "100", "--thickness", "8", "--refs", "--ref-source",
              "ase", "--incar", "ENCUT=500", "ISMEAR=0", "--out", str(tmp_path / "v")], tmp_path)
    assert p.returncode == 0, p.stderr
    for incar in [tmp_path / "v" / "s000" / "INCAR",
                  tmp_path / "v_bulk_refs" / "bulk_Cu" / "INCAR",
                  tmp_path / "v_bulk_refs" / "ref_Cu" / "INCAR"]:
        txt = incar.read_text()
        assert "ENCUT = 500" in txt and "ISMEAR = 0" in txt, incar


def test_cli_slabs_poscar_one_block_per_species(tmp_path):
    p = _run(["slabs", "InPd", "--miller", "111", "--thickness", "10",
              "--out", str(tmp_path / "s")], tmp_path)
    assert p.returncode == 0, p.stderr
    for f in (tmp_path / "s").glob("*.vasp"):
        lines = f.read_text().splitlines()
        species = lines[5].split()
        assert sorted(species) == ["In", "Pd"], (f.name, species)


def test_cli_output_survives_a_non_utf8_console(tmp_path):
    """γ / Å / μ° must not crash the CLI when stdout cannot encode them."""
    env = subprocess_env()
    env["PYTHONIOENCODING"] = "cp1252"
    p = subprocess.run([sys.executable, "-m", "mlcat", "wulff", "Cu", "--gamma", "100=1.4",
                        "111=1.25"], cwd=tmp_path, env=env, capture_output=True,
                       encoding="cp1252", errors="replace", timeout=300)
    assert p.returncode == 0, p.stderr[-1500:]
    assert "area fraction" in p.stdout


def test_cli_unknown_command_does_not_open_gui(tmp_path):
    p = _run(["rnu", "Cu"], tmp_path)
    assert p.returncode == 2 and "unknown command" in p.stderr
    p = _run(["--hlep"], tmp_path)                    # a mistyped flag: argparse error
    assert p.returncode == 2 and "usage" in p.stderr


def test_cli_paths_starting_with_minus_digit_are_untouched(tmp_path):
    p = _run(["slabs", "Cu", "--miller", "100", "--thickness", "8", "--out=-1out"],
             tmp_path)
    assert p.returncode == 0, p.stderr
    assert (tmp_path / "-1out").is_dir() and not (tmp_path / " -1out").exists()


def test_cli_rejects_malformed_key_values(tmp_path):
    for args, msg in ((["wulff", "Cu", "--gamma", "111"], "KEY=VALUE"),
                      (["wulff", "Cu", "--gamma", "111=abc"], "bad entry"),
                      (["vasp", "Cu", "--miller", "111", "--thickness", "8", "--incar",
                        "EDIFFG", "--out", "x.zip"], "KEY=VALUE"),
                      (["slabs", "Cu", "--thickness", "inf"], "must be > 0"),
                      (["slabs", "Cu", "--vacuum", "-3"], "must be > 0")):
        p = _run(args, tmp_path)
        assert p.returncode != 0 and msg in p.stderr, (args, p.stderr[-400:])


def test_references_without_stress_keep_the_cell(cu_bulk):
    """A force field without stress works by default (cells are kept); asking
    for cell relaxation is a clear error."""
    from ase.calculators.emt import EMT

    class NoStressEMT(EMT):
        implemented_properties = ["energy", "forces"]

    ff = mp.ForceField("custom", calculator=NoStressEMT(), name="nostress")
    refs = mp.compute_references(cu_bulk, ff, source="ase")
    assert set(refs.mu) == {"Cu"} and "incl. cell" not in refs.sources["mu"]
    with pytest.raises(ValueError, match="needs stress"):
        mp.compute_references(cu_bulk, ff, source="ase", relax_cell=True)


def test_no_gui_imports(tmp_path):
    code = ("import sys, mlcat, mlcat.api, mlcat.cli, mlcat.api.cli; mlcat.SurfaceEnergyWorkflow;"
            "bad=[m for m in ('PySide6','PyQt5','PyQt6','pyvista','pyvistaqt','vtk','mlcat.app') "
            "if m in sys.modules]; print('BAD', bad); sys.exit(1 if bad else 0)")
    p = subprocess.run([sys.executable, "-c", code], env=subprocess_env(),
                       capture_output=True, encoding="utf-8", errors="replace")
    assert p.returncode == 0, p.stdout + p.stderr
