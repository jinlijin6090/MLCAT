"""Slab generation and DFT (VASP) input preparation / energy import."""
import io
import json
import zipfile

import numpy as np
import pytest
from ase.constraints import FixAtoms

import mlcat as mp
from mlcat.api.cli import _miller


def _n_fixed(atoms):
    return sum(len(c.get_indices()) for c in atoms.constraints if isinstance(c, FixAtoms))


def test_bulk_loading(cu_bulk, inpd_bulk):
    info = mp.structure_info(cu_bulk)
    assert info["formula"] == "Cu" and info["n_atoms"] == 4
    assert "Fm-3m" in info["spacegroup"]
    assert mp.stoich_of(inpd_bulk) == {"In": 1.0, "Pd": 1.0}


def test_slab_series_cu(cu_bulk):
    slabs = mp.generate_slab_series(cu_bulk, [(1, 0, 0), (1, 1, 1)], (8, 12))
    assert len(slabs) == 4
    assert len({s["uid"] for s in slabs}) == 4
    for s in slabs:
        assert s["symmetric"] and s["slab"] is not None
        assert s["label"].endswith(f"slab={s['thickness']:g}A")
        nfix = _n_fixed(s["atoms"])
        assert 0 <= nfix < len(s["atoms"])           # surfaces are free
    n = {(s["miller"], s["thickness"]): len(s["atoms"]) for s in slabs}
    assert n[((1, 0, 0), 12.0)] > n[((1, 0, 0), 8.0)]
    assert n[((1, 1, 1), 12.0)] > n[((1, 1, 1), 8.0)]


def test_slab_series_thicknesses_sorted_and_checked(cu_bulk):
    slabs = mp.generate_slab_series(cu_bulk, [(1, 0, 0)], (12, 8, 12))
    assert [s["thickness"] for s in slabs] == [8.0, 12.0]
    with pytest.raises(ValueError):
        mp.generate_slab_series(cu_bulk, [(1, 0, 0)], (8, 0))


def test_enumerate_millers(cu_bulk):
    assert sorted(mp.enumerate_miller_indices(cu_bulk, 1)) == [(1, 0, 0), (1, 1, 0), (1, 1, 1)]


def test_binary_terminations_distinct(inpd_bulk):
    slabs = mp.generate_slab_series(inpd_bulk, [(1, 0, 0)], (10,))
    keys = {s["termination_key"] for s in slabs}
    tops = {s["top_element"] for s in slabs}
    assert len(keys) == len(slabs) >= 2 and tops == {"In", "Pd"}


def test_cli_miller_parser():
    assert _miller("111") == (1, 1, 1)
    assert _miller("1-10") == (1, -1, 0)
    assert _miller("1,1,0") == (1, 1, 0)


def test_vasp_inputs_zip_and_folder(cu_bulk, tmp_path):
    slabs = mp.generate_slab_series(cu_bulk, [(1, 1, 1)], (8, 12))
    data = mp.write_vasp_inputs(slabs, incar_overrides={"ENCUT": 450})
    zf = zipfile.ZipFile(io.BytesIO(data))
    names = zf.namelist()
    dirs = {n.split("/")[0] for n in names if "/" in n}
    assert dirs == {s["uid"] for s in slabs}           # one folder per slab, named by uid
    index = json.loads(zf.read("index.json"))
    assert {e["folder"] for e in index} == dirs
    assert {tuple(e["miller"]) for e in index} == {(1, 1, 1)}
    assert sorted(e["thickness_A"] for e in index) == [8.0, 12.0]
    for d in dirs:
        for f in ("POSCAR", "INCAR", "KPOINTS", "POTCAR.note"):
            assert f"{d}/{f}" in names
        incar = zf.read(f"{d}/INCAR").decode()
        assert "ENCUT = 450" in incar and "ISIF = 2" in incar
        assert "Selective dynamics" in zf.read(f"{d}/POSCAR").decode()
    out = tmp_path / "dft"
    mp.write_vasp_inputs(slabs, out)
    assert len(list(out.glob("*/POSCAR"))) == 2
    mp.write_vasp_bulk_inputs({"bulk_Cu": cu_bulk}, tmp_path / "bulk.zip")
    zb = zipfile.ZipFile(tmp_path / "bulk.zip")
    assert "7 7 7" in zb.read("bulk_Cu/KPOINTS").decode()


def test_failed_relaxation_is_written_as_generated(cu_bulk, emt):
    slabs = mp.generate_slab_series(cu_bulk, [(1, 0, 0)], (8, 12))
    good = mp.relax_slab(slabs[0], emt)
    failed = dict(mp.relax_slab(slabs[1], emt), energy_ev=None, error="boom")
    zf = zipfile.ZipFile(io.BytesIO(mp.write_vasp_inputs([good, failed])))
    index = {e["folder"]: e for e in json.loads(zf.read("index.json"))}
    assert index[slabs[0]["uid"]]["geometry"] == "relaxed"
    assert index[slabs[1]["uid"]]["geometry"] == "as generated"
    assert f"{slabs[1]['uid']}/GEOMETRY.txt" not in zf.namelist()


def test_dft_energy_import_roundtrip(cu_bulk, emt, tmp_path):
    """DFT route: inputs written from relaxed geometry; energies read back from
    a file (here an extxyz standing in for an OUTCAR) into the methods."""
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write
    slabs = mp.generate_slab_series(cu_bulk, [(1, 0, 0)], (8, 12, 16))
    relaxed = mp.relax_slabs(slabs, emt)
    data = mp.write_vasp_inputs(relaxed)
    zf = zipfile.ZipFile(io.BytesIO(data))
    assert any(n.endswith("GEOMETRY.txt") for n in zf.namelist())
    imported = []
    for r in relaxed:
        a = r["atoms"].copy()
        a.calc = SinglePointCalculator(a, energy=r["energy_ev"])
        p = tmp_path / f"{r['entry']['uid']}.extxyz"
        write(p, a)
        imported.append(mp.slab_result_from_file(r["entry"], str(p)))
    assert all(i["force_field"] == "DFT" for i in imported)
    g_ml = mp.method3(relaxed).results[0].energy_j_m2
    g_dft = mp.method3(imported).results[0].energy_j_m2
    assert g_dft == pytest.approx(g_ml, rel=1e-9)
