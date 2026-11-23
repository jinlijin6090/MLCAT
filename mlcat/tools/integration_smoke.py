#!/usr/bin/env python3
"""
Fast offscreen integration smoke for the mlcat app (CPU only, no ML model needed).

Exercises the wiring of both feature pages:
  Surface Energy : shell + 7 tabs -> stale-input reset on a new bulk -> InPd
                   termination labels / free layers along the surface normal
                   (and along c, the paper scripts' rule) -> InPd VASP inputs
                   with one POSCAR block per element -> load Cu -> generate
                   (1 1 1) slabs at two thicknesses -> EMT relax through the
                   RelaxWorker thread (+ failure summary) -> Method 3 (Energies
                   tab) -> Wulff (manual energies) -> project save/load round
                   trip -> Settings <-> Optimize sync -> a running batch keeps
                   its settings (controls locked) -> unconverged relaxations
                   flagged + left out of the Wulff shape -> VASP inputs from the
                   relaxed geometry -> slabs of two force fields / UMA tasks are
                   never combined -> force-field labels are unique (OCP
                   checkpoints with one file name, xTB temperatures) -> a failed
                   or stopped attempt keeps the earlier relaxation -> reference
                   sources recorded / reopened / in the CSV -> Save asks about
                   unreadable manual energies -> γ ≤ 0 facets named in the Wulff
                   status -> bar labels below the title -> dark formula colours
                   -> the Open filter lists the examples -> results of a job for
                   replaced data are dropped, slab ids stay unique -> a damaged
                   project leaves the session alone -> Clear during a batch
                   stops it
  DFT Dataset    : benchmark + error/force-coverage UI (dataset_selftest.run())
  Backends       : an absent external (conda-env) backend fails gracefully with a
                   clear message instead of raising; mixed-PBC frames need vacuum
  Settings       : settings.json with a BOM / bad values / broken JSON

Run:  QT_QPA_PLATFORM=offscreen python -m mlcat.tools.integration_smoke
"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import tempfile

import numpy as np

import mlcat
from PySide6 import QtWidgets
from mlcat.app import theme, viz
from mlcat.app.main_window import MainWindow
from mlcat.core import surface_generator as SG
from mlcat.core import optimizer as OPT
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

EXD = os.path.join(os.path.dirname(mlcat.__file__), "examples")
EX = os.path.join(EXD, "Cu_POSCAR")


def _conventional(path):
    return SpacegroupAnalyzer(Structure.from_file(path), symprec=1e-2)\
        .get_conventional_standard_structure()


def _free_fixed_depths(a):
    """(depth below the nearer surface along the normal, fixed mask) per atom."""
    n = SG._surface_normal(a.cell)
    h = a.positions @ n
    depth = np.minimum(h.max() - h, h - h.min())
    fixed = np.zeros(len(a), bool)
    for c in a.constraints:
        fixed[c.get_indices()] = True
    return depth, fixed


def _check_inpd_terminations():
    """Top-layer labels are measured along the surface normal, also for facets
    whose c vector is oblique (B2 (1 1 0)/(1 1 1)). The free (relaxable) layer
    follows z_along: "normal" measures relax z along the normal; "c" (the
    default) reproduces the rule of the paper's slab scripts (z/|c| of c)."""
    inpd = _conventional(os.path.join(EXD, "InPd_POSCAR"))
    zc = 2.0
    seen = {}
    for sd in SG.generate_slabs(inpd, [(1, 1, 1), (1, 1, 0), (1, 0, 0)], min_slab_size=8.0,
                                min_vacuum_size=10.0, z_cutoff=zc, z_along="normal"):
        hkl = tuple(sd["miller"]); comp = sd["slab"].composition
        top = sd["top_element"]
        if hkl == (1, 1, 0):
            assert top == "In+Pd", f"B2 (1 1 0) layers are mixed, got top={top}"
        else:
            # symmetric In-/Pd-rich slabs end with their majority element
            major = max(comp.elements, key=lambda e: comp[e])
            assert top == str(major), f"{hkl} {comp.reduced_formula}: top={top}"
        depth, fixed = _free_fixed_depths(sd["atoms"])
        assert (depth[~fixed] <= zc + 1e-6).all() and (depth[fixed] > zc - 1e-6).all(), \
            f"{hkl}: free/fixed atoms do not follow relax z = {zc} A along the normal"
        seen.setdefault(hkl, set()).add(top)
    assert seen[(1, 1, 1)] == {"In", "Pd"} and seen[(1, 0, 0)] == {"In", "Pd"}, seen
    # the paper scripts' rule: z measured along c, i.e. z·(c·n)/|c| along the normal
    for sd in SG.generate_slabs(inpd, [(1, 1, 1)], min_slab_size=8.0, min_vacuum_size=10.0,
                                z_cutoff=zc, z_along="c"):
        a = sd["atoms"]
        c = np.asarray(a.cell)[2]
        cos = abs(float(c @ SG._surface_normal(a.cell))) / float(np.linalg.norm(c))
        assert cos < 0.99, f"B2 (1 1 1) slab c should be oblique, cos={cos:.3f}"
        depth, fixed = _free_fixed_depths(a)
        zn = zc * cos
        assert (depth[~fixed] <= zn + 1e-6).all() and (depth[fixed] > zn - 1e-6).all(), \
            f"z_along='c': free layer does not follow z·cos = {zn:.2f} A"
    # the default must be the paper scripts' rule, so default results reproduce the paper
    kw = dict(min_slab_size=8.0, min_vacuum_size=10.0, z_cutoff=zc)
    for d, e in zip(SG.generate_slabs(inpd, [(1, 1, 1)], **kw),
                    SG.generate_slabs(inpd, [(1, 1, 1)], z_along="c", **kw)):
        assert (_free_fixed_depths(d["atoms"])[1] == _free_fixed_depths(e["atoms"])[1]).all(), \
            "default free layer must follow z_along='c' (paper scripts)"
    return {k: sorted(v) for k, v in seen.items()}

def _check_vasp_species_blocks():
    """DFT (VASP files): a slab whose layers alternate between elements (B2 InPd)
    is written with ONE POSCAR block per element, the POTCAR note names that
    order, the fixed atoms stay fixed and no atom is lost or moved."""
    import io
    import re
    import zipfile
    from ase.io import read as ase_read
    inpd = _conventional(os.path.join(EXD, "InPd_POSCAR"))
    slabs = [s for s in SG.generate_slabs(inpd, [(1, 0, 0), (1, 1, 0), (1, 1, 1)],
                                          min_slab_size=10.0, min_vacuum_size=12.0,
                                          z_cutoff=2.0) if s.get("slab") is not None]
    zf = zipfile.ZipFile(io.BytesIO(OPT.generate_vasp_inputs(slabs)))
    dirs = sorted({n.split("/")[0] for n in zf.namelist()})
    assert len(dirs) == len(slabs), (len(dirs), len(slabs))
    by_n = {}
    for s in slabs:
        by_n.setdefault(len(s["atoms"]), []).append(s["atoms"])
    for d in dirs:
        text = zf.read(f"{d}/POSCAR").decode()
        lines = text.splitlines()
        species = lines[5].split()
        assert species == ["In", "Pd"], (d, species)
        cat = [ln for ln in zf.read(f"{d}/POTCAR.note").decode().splitlines()
               if ln.startswith("# Example: cat")][0]
        assert re.findall(r"/([A-Z][a-z]?)/POTCAR", cat) == species, (d, cat)
        a = ase_read(io.StringIO(text), format="vasp")
        n_fixed = sum(1 for ln in lines[9:] if ln.split()[-3:] == ["F", "F", "F"])
        ref = [x for x in by_n[len(a)]
               if sorted(x.get_chemical_symbols()) == sorted(a.get_chemical_symbols())]

        def rows(at):
            return sorted(map(tuple, np.round(at.get_positions(), 4).tolist()))
        match = [x for x in ref if rows(x) == rows(a)]
        assert match, f"{d}: POSCAR positions differ from the slab"
        fixed_ref = sum(len(c.get_indices()) for c in match[0].constraints)
        assert n_fixed == fixed_ref, (d, n_fixed, fixed_ref)
    print(f"[2c] VASP inputs: {len(dirs)} InPd slabs written with one POSCAR block per "
          f"element (In Pd), POTCAR note in that order, fixed atoms kept")


_DIALOGS = ("warning", "critical", "information", "about", "question")


def _col(table, name):
    """Index of the table column with header ``name``."""
    heads = [table.horizontalHeaderItem(c).text() for c in range(table.columnCount())]
    return heads.index(name)


def main():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    theme.apply_theme(app, "light"); viz.set_dark(False)
    # never block on a modal message box in a headless run
    _orig = {m: getattr(QtWidgets.QMessageBox, m) for m in _DIALOGS}
    for m in _DIALOGS:
        setattr(QtWidgets.QMessageBox, m,
                staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Ok))
    try:
        _run(app)
    finally:
        for m, fn in _orig.items():
            setattr(QtWidgets.QMessageBox, m, fn)
        from mlcat.app import release_widgets
        release_widgets()  # before interpreter exit (PySide6 6.12 crash on exit)
    print("\nINTEGRATION SMOKE: ALL PASS")


def _run(app):
    win = MainWindow(); win.show()

    def settle(n=8):
        for _ in range(n):
            app.processEvents()

    titles = [p.NAV_TITLE for p in win.pages]
    assert win.stack.count() == 2, f"expected 2 feature pages, got {win.stack.count()}"
    assert titles == ["Surface Energy", "DFT Dataset"], titles
    assert win.nav.count() == 2, "sidebar must list exactly the 2 pages"
    sp = win.surface_page
    tabs = [sp.tabs.tabText(i) for i in range(sp.tabs.count())]
    assert len(tabs) == 7, tabs
    print("[1] shell + 2 pages OK:", titles, "| surface tabs:", tabs)

    # ── a NEW bulk resets the inputs typed for the previous one ──
    st = sp.state
    inpd = _conventional(os.path.join(EXD, "InPd_POSCAR"))
    st.set_bulk(inpd, "InPd"); settle()
    assert sp.tab_ref.stoich.text() == "In=1, Pd=1", sp.tab_ref.stoich.text()
    assert sp.tab_en.stoich.text() == "In=1, Pd=1", sp.tab_en.stoich.text()
    sp.tab_ref.e_comp.setValue(-7.74); sp.tab_en.e_comp.setValue(-7.74)
    sp.tab_ref.form_lbl.setText("E_form = -0.4900 eV/atom")
    win._toggle_theme(); settle(); win._toggle_theme(); settle()    # same bulk: kept
    assert sp.tab_en.e_comp.value() == -7.74, "a theme change must not reset inputs"
    print("[2a] InPd termination labels:", _check_inpd_terminations())
    _check_vasp_species_blocks()

    # ── Surface Energy: load + generate a thickness series ──
    cu = _conventional(EX)
    st.set_bulk(cu, cu.composition.reduced_formula); settle()
    assert sp.tab_ref.stoich.text() == "Cu=1" and sp.tab_en.stoich.text() == "Cu=1"
    assert sp.tab_ref.e_comp.value() == 0.0 and sp.tab_en.e_comp.value() == 0.0, \
        "bulk energy of the previous structure survived a new bulk"
    assert "—" in sp.tab_ref.form_lbl.text(), sp.tab_ref.form_lbl.text()
    print("[2b] new bulk resets stoichiometry / bulk energy / E_form inputs")
    for t in (6.0, 9.0):
        slabs = SG.generate_slabs(cu, [(1, 1, 1)], min_slab_size=t,
                                  min_vacuum_size=10.0, z_cutoff=2.0)
        st.add_slabs([s for s in slabs if s.get("slab") is not None])
    settle()
    assert len(st.slabs) >= 2, "need >=2 slabs for the Method 3 series"
    assert sp.tab_surf.table.rowCount() == len(st.slabs)
    assert sp.tab_opt.table.rowCount() == len(st.slabs)
    print(f"[2] Cu loaded; {len(st.slabs)} (1 1 1) slab(s) generated; tables refreshed")

    # ── relax through the real RelaxWorker thread with the EMT backend ──
    from mlcat.app.workers import RelaxWorker
    win.settings.backend = "emt"
    summaries = []
    w = RelaxWorker([(s["uid"], s) for s in st.slabs], win.settings)
    w.item_done.connect(st.set_relaxed)
    w.done.connect(summaries.append)
    w.start()
    assert w.wait(300000), "RelaxWorker did not finish"
    settle(20)
    es = [st.relaxed[s["uid"]].get("energy_ev") for s in st.slabs]
    assert all(e is not None for e in es), f"EMT relax failed: {es}"
    assert summaries and summaries[-1]["n_ok"] == len(st.slabs) and not summaries[-1]["failed"]
    print("[3] EMT relax via RelaxWorker:", [round(e, 3) for e in es])

    # a failing relaxation reports WHY (EMT has no In potential): worker summary,
    # status line, failure box and the table's note column
    bad = SG.generate_slabs(inpd, [(1, 0, 0)], min_slab_size=6.0, min_vacuum_size=10.0)[0]
    bad["uid"] = "smoke_bad"
    w2 = RelaxWorker([("smoke_bad", bad)], win.settings)
    w2.done.connect(summaries.append)
    w2.start(); assert w2.wait(120000); settle(20)
    fs = summaries[-1]
    assert fs["n_ok"] == 0 and len(fs["failed"]) == 1 and "EMT" in fs["failed"][0][1], fs
    msgs, boxes = [], []
    st.sig.status.connect(msgs.append)
    QtWidgets.QMessageBox.warning = staticmethod(lambda *a, **k: boxes.append(a[2]))
    sp.tab_opt._on_done(fs); settle()
    assert "failed" in msgs[-1] and "complete" not in msgs[-1], msgs[-1]
    assert boxes and "EMT" in boxes[-1], boxes
    print("[3b] failed relaxation reported:", fs["failed"][0][1])

    # ── Method 3 (Energies tab) + Wulff ──
    sp.tab_en._m3(); settle()
    m3 = st.energies["method3"]
    assert m3, "Method 3 produced no result"
    g = m3[0].energy_j_m2
    assert 0.3 < g < 3.0, f"implausible EMT Cu(111) gamma {g}"
    note = sp.tab_en.table.item(0, _col(sp.tab_en.table, "note")).text()
    assert "top=Cu" in note and "R²=" in note, note
    assert sp.tab_en.table.item(0, _col(sp.tab_en.table, "force field")).text() == "emt"
    from mlcat.app.tabs.wulff_tab import parse_manual_energies
    ok, bad_lines = parse_manual_energies(
        "1 1 1  1.25\n(1 0 0) 1.40 J/m²\n110 1.5   # compact form\n1 1  2\n0 0 0 1\n")
    assert ok == [((1, 1, 1), 1.25), ((1, 0, 0), 1.40), ((1, 1, 0), 1.5)], ok
    assert bad_lines == ["1 1  2", "0 0 0 1"], bad_lines
    wt = sp.tab_wulff
    wt.source.setCurrentText("Manual"); settle()
    assert not wt.manual_box.isHidden(), "manual energy editor not shown for 'Manual'"
    wt.manual_edit.setPlainText(f"1 1 1 {g:.4f}\n1 0 0 {g * 1.10:.4f}\n1 1 0 {g * 1.15:.4f}")
    wt._build_clicked(); settle()
    assert len(st.manual_energies) == 3, st.manual_energies
    assert wt.metrics.rowCount() == 6, "Wulff metrics not filled"
    labels = [wt.metrics.item(r, 0).text() for r in range(wt.metrics.rowCount())]
    assert not any("Å" in x for x in labels), labels
    print(f"[4] Method 3 Cu(111) gamma = {g:.3f} J/m^2 (R2={m3[0].metadata.get('r2'):.4f}); "
          f"Wulff built from manual energies typed in the tab")

    # ── project round trip ──
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "smoke.seproj")
        n = len(st.slabs)
        sp.save_project(p); sp.open_project(p); settle()
        assert len(st.slabs) == n and st.energies["method3"], "project round trip lost data"
        csvp = os.path.join(d, "smoke.csv"); sp.export_csv(csvp)
        assert os.path.getsize(csvp) > 0, "CSV not written"
    print("[5] project save/load + CSV export OK")

    # ── every page/tab can be activated ──
    for row in range(win.nav.count()):
        win.nav.setCurrentRow(row); settle()
    for i in range(sp.tabs.count()):
        sp.tabs.setCurrentIndex(i); settle()
    win.nav.setCurrentRow(1); settle()
    print("[6] all pages and tabs activate")

    # ── Settings dialog <-> Optimize tab <-> header chip stay in sync ──
    opt = sp.tab_opt
    win.settings.backend, win.settings.model_name = "uma", "uma-m-1p1"
    for p in win.pages:                       # what MainWindow._settings() does on OK
        p.sync_from_settings()
    win._refresh_chip()
    assert opt.backend.currentIndex() == opt._backend_codes.index("uma")
    assert opt.model.currentText() == "uma-m-1p1", opt.model.currentText()
    opt.model.setCurrentText("uma-s-1p1"); settle()          # change it in the tab
    assert win.settings.model_name == "uma-s-1p1", win.settings.model_name
    assert "uma-s-1p1" in win.chip.text(), win.chip.text()
    opt.backend.setCurrentIndex(opt._backend_codes.index("emt")); settle()
    assert win.settings.backend == "emt" and "emt" in win.chip.text(), win.chip.text()
    print("[6b] Settings / Optimize tab / header chip in sync:", win.chip.text().strip())

    _check_batch_isolation(app, win, settle)
    _check_unconverged_and_vasp(app, win, settle, cu)
    _check_force_field_isolation(win, settle)
    _check_unique_force_field_labels(win, settle)
    _check_failed_attempt_keeps_result(win, settle)
    _check_reference_sources(win, settle)
    _check_manual_save_and_wulff_report(app, win, settle)
    _check_wulff_families_and_asymmetric(win, settle)
    _check_stale_results(win, settle, cu)

    # ── DFT Dataset page: benchmark + error/force-coverage UI ──
    from mlcat.tools import dataset_selftest
    groups = dataset_selftest.run(); settle()
    print(f"[7] DFT dataset benchmark + UI coverage OK ({groups} groups)")

    # ── an absent external backend env fails gracefully (no exception) ──
    import dataclasses
    s2 = dataclasses.replace(win.settings, backend="ocp", ocp_env="__mlcat_missing_env__",
                             ocp_checkpoint="dummy.pt")
    r = OPT.relax({"atoms": st.slabs[0]["atoms"], "label": "x", "miller": (1, 1, 1)}, s2)
    assert r["energy_ev"] is None and "not found" in (r.get("error") or ""), r.get("error")
    sp_res = OPT.singlepoint({"atoms": st.slabs[0]["atoms"]},
                             dataclasses.replace(s2, backend="mace",
                                                 mace_env="__mlcat_missing_env__"))
    assert sp_res["energy_ev"] is None and "not found" in (sp_res.get("error") or "")
    print("[8] missing external backend env -> clear error:",
          r["error"].split(".")[0] + ".")

    _check_mixed_pbc()
    _check_settings_files()
    _check_damaged_project_and_clear(win, settle)      # clears the slabs: keep last


def _check_batch_isolation(app, win, settle):
    """A running batch relaxes every slab with the settings it was started with,
    and the Optimize tab locks its force-field controls until it has finished."""
    sp = win.surface_page; st = sp.state; opt = sp.tab_opt
    opt._check_all(True)
    opt._run()
    w = opt.worker
    locked = not any(x.isEnabled() for x in (opt.backend, opt.model, opt.task,
                                             opt.export_btn, opt.run_btn))
    # e.g. the Settings dialog switches the force field while the batch runs
    win.settings.backend, win.settings.model_name = "uma", "uma-m-1p1"
    assert w.wait(300000), "RelaxWorker did not finish"
    settle(30)
    assert w.s is not win.settings and w.label == "emt", (w.label, w.s.backend)
    assert locked, "force-field controls must be locked while a batch runs"
    assert opt.backend.isEnabled() and opt.run_btn.isEnabled(), "controls not unlocked"
    models = {st.relaxed[s["uid"]].get("model") for s in st.slabs}
    assert models == {"emt"}, models
    assert len(opt._selected_uids()) == len(st.slabs), "the slab ticks were lost"
    win.settings.backend, win.settings.model_name = "emt", "uma-s-1p1"
    print("[6c] running batch keeps its settings (snapshot); controls locked meanwhile; "
          "ticks kept")


def _check_unconverged_and_vasp(app, win, settle, cu):
    """A relaxation stopped at the step limit is flagged in the surface energies
    and left out of the Wulff shape; VASP inputs can use the relaxed geometry."""
    import io
    import zipfile
    from ase.io import read as ase_read
    sp = win.surface_page; st = sp.state; opt = sp.tab_opt
    mu = OPT.relax_bulk_with_backend(cu, win.settings)["energy_per_atom_ev"]
    st.ref_elemental = {"Cu": mu}; st.ref_compound_per_atom = mu
    st.ref_formation_per_atom = 0.0
    st.sig.refsChanged.emit(); settle()
    uid_bad = st.slabs[0]["uid"]
    r_bad = dict(st.relaxed[uid_bad]); r_bad["converged"] = False
    assert st.set_relaxed(uid_bad, r_bad)
    sp.tab_en._m2(); settle()
    m2 = st.energies["method2"]
    assert {r.metadata.get("relax_converged") for r in m2} == {True, False}, \
        [r.metadata.get("relax_converged") for r in m2]
    assert sum(1 for r in m2 if not r.converged) == 1
    nc = _col(sp.tab_en.table, "note")
    notes = [sp.tab_en.table.item(i, nc).text() for i in range(sp.tab_en.table.rowCount())]
    assert sum("not converged" in n for n in notes) == 1, notes
    sp.tab_en._m3(); settle()
    assert st.energies["method3"] and not st.energies["method3"][0].converged, \
        "a Method 3 series with an unconverged slab must not count as converged"
    msgs = []
    st.sig.status.connect(msgs.append)
    wt = sp.tab_wulff
    wt.source.setCurrentText("Method 2"); settle()
    wt._build_clicked(); settle()
    assert wt.metrics.rowCount() == 6 and any("1 not-converged" in m for m in msgs), msgs[-3:]
    print("[6d] unconverged relaxation flagged (M2 note, M3) and left out of Wulff:",
          [m for m in msgs if "Wulff built" in m][-1])

    # DFT (VASP files) with the relaxed geometries
    with tempfile.TemporaryDirectory() as d:
        zp = os.path.join(d, "vasp.zip")
        orig_save = QtWidgets.QFileDialog.getSaveFileName
        QtWidgets.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (zp, ""))
        opt._ask_vasp_geometry = lambda n_rel, n_tot: "relaxed"
        try:
            opt.backend.setCurrentIndex(opt._backend_codes.index("dft")); settle()
            opt._check_all(True); opt._run()
        finally:
            QtWidgets.QFileDialog.getSaveFileName = orig_save
            del opt._ask_vasp_geometry
            opt.backend.setCurrentIndex(opt._backend_codes.index("emt")); settle()
        with zipfile.ZipFile(zp) as zf:
            names = zf.namelist()
            geo = [n for n in names if n.endswith("GEOMETRY.txt")]
            poscars = sorted(n for n in names if n.endswith("POSCAR"))
            assert len(geo) == len(st.slabs) == len(poscars), names
            # EMT is not an MLFF: GEOMETRY.txt names the force field instead
            assert all("Pre-optimised geometry (emt)" in zf.read(n).decode() for n in geo)
            assert not any("MLFF" in zf.read(n).decode() for n in geo)
            assert any("NOT converged" in zf.read(n).decode() for n in geo)
            # every POSCAR holds one of the relaxed geometries, not the generated one
            rel = [st.relaxed[s["uid"]]["atoms"] for s in st.slabs]
            gen = [s["atoms"] for s in st.slabs]
            for n in poscars:
                a = ase_read(io.StringIO(zf.read(n).decode()), format="vasp")
                d_rel = min(float(np.abs(a.positions - r.positions).max())
                            for r in rel if len(r) == len(a))
                d_gen = min(float(np.abs(a.positions - g.positions).max())
                            for g in gen if len(g) == len(a))
                assert d_rel < 1e-4 < d_gen, (n, d_rel, d_gen)
    print(f"[6e] VASP inputs written from the relaxed geometries ({len(poscars)} slabs; "
          f"GEOMETRY.txt names the force field)")


def _check_force_field_isolation(win, settle):
    """Slabs relaxed with different force fields (another backend, or another
    UMA task) are never combined: the Energies tab uses the slabs of ONE force
    field (chosen under 'Slabs relaxed with'), says which were left out, and the
    Optimize table / CSV name the force field and task of every slab."""
    import csv
    sp = win.surface_page; st = sp.state; en = sp.tab_en; opt = sp.tab_opt
    uids = [s["uid"] for s in st.slabs]
    keep = {u: dict(st.relaxed[u]) for u in uids}
    other = dict(keep[uids[1]])
    other.update(force_field="uma-s-1p1/omat", model="uma-s-1p1", task="omat",
                 backend="uma", converged=True, energy_ev=keep[uids[1]]["energy_ev"] - 50.0)
    assert st.set_relaxed(uids[1], other); settle()
    offered = {en.ff.itemData(i) for i in range(en.ff.count())}
    assert offered == {"emt", "uma-s-1p1/omat"}, offered
    msgs = []
    st.sig.status.connect(msgs.append)
    en.ff.setCurrentIndex(en.ff.findData("emt")); en._m2(); settle()
    m2 = st.energies["method2"]
    assert [r.metadata.get("force_field") for r in m2] == ["emt"], m2
    assert "not used" in msgs[-1] and "uma-s-1p1/omat" in msgs[-1], msgs[-1]
    en._m3(); settle()
    assert not st.energies["method3"], "Method 3 fitted slabs of two force fields together"
    en.ff.setCurrentIndex(en.ff.findData("uma-s-1p1/omat")); en._m2(); settle()
    assert [r.metadata.get("force_field") for r in st.energies["method2"]] \
        == ["uma-s-1p1/omat"]
    assert [r.metadata.get("task") for r in st.energies["method2"]] == ["omat"]
    ffc = _col(opt.table, "force field")
    shown = {opt.table.item(r, ffc).text() for r in range(opt.table.rowCount())}
    assert shown == {"emt", "uma-s-1p1/omat"}, shown
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "ff.csv")
        sp.export_csv(p)
        with open(p, encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
    head = rows[0]
    fi, ti = head.index("force_field"), head.index("task")
    rel = {(r[fi], r[ti]) for r in rows[1:] if r[0] == "relaxed"}
    assert rel == {("emt", ""), ("uma-s-1p1/omat", "omat")}, rel
    for u in uids:                                      # restore the EMT results
        st.set_relaxed(u, keep[u])
    settle()
    assert en.ff.count() == 1 and en.ff.currentData() == "emt"
    print("[6g] two force fields never mixed: Energies uses one (chosen), says which "
          "were left out; Optimize table + CSV name force field / task")


def _check_unique_force_field_labels(win, settle):
    """Two models never share a force-field label: OCP checkpoints with the same
    file name (two training runs) and xTB at two electronic temperatures; legacy
    results (model path only) are named by the same rule. The Energies tab then
    keeps them apart (Method 3 never fits them together)."""
    import dataclasses
    from PySide6 import QtCore
    from mlcat.app.workers import backend_label
    from mlcat.app.tabs.base import force_field_of
    sp = win.surface_page; st = sp.state; en = sp.tab_en; opt = sp.tab_opt
    s = win.settings
    cka = os.path.join("runs", "gemnet_A", "checkpoints", "best_checkpoint.pt")
    ckb = os.path.join("runs", "painn_B", "checkpoints", "best_checkpoint.pt")
    la = backend_label(dataclasses.replace(s, backend="ocp", ocp_checkpoint=cka))
    lb = backend_label(dataclasses.replace(s, backend="ocp", ocp_checkpoint=ckb))
    assert la != lb and la.startswith("ocp:best_checkpoint.pt#"), (la, lb)
    assert force_field_of({"model": cka, "task": "-"}) == la, "legacy OCP label differs"
    x1 = backend_label(dataclasses.replace(s, backend="xtb", xtb_etemp=300.0))
    x2 = backend_label(dataclasses.replace(s, backend="xtb", xtb_etemp=3000.0))
    assert x1 == "xtb:GFN2-xTB@300K" and x1 != x2, (x1, x2)
    uids = [x["uid"] for x in st.slabs]
    keep = {u: dict(st.relaxed[u]) for u in uids}
    for u, ck, lab in zip(uids, (cka, ckb), (la, lb)):
        r = dict(keep[u]); r.update(model=ck, task="-", backend="ocp", force_field=lab)
        assert st.set_relaxed(u, r)
    settle()
    offered = [en.ff.itemData(i) for i in range(en.ff.count())]
    assert {la, lb} <= set(offered) and en.ff.isEnabled(), offered
    tips = {en.ff.itemData(i): en.ff.itemData(i, QtCore.Qt.ToolTipRole)
            for i in range(en.ff.count())}
    assert "checkpoint:" in str(tips[la]) and "checkpoint:" in str(tips[lb]), tips
    ffc = _col(opt.table, "force field")
    assert "checkpoint:" in opt.table.item(0, ffc).toolTip()
    for lab in (la, lb):
        en.ff.setCurrentIndex(en.ff.findData(lab)); en._m3(); settle()
        assert not st.energies["method3"], "Method 3 fitted two OCP checkpoints together"
    for u in uids:                                      # back to the EMT results
        st.set_relaxed(u, keep[u])
    settle()
    st.set_energies("method3", [])
    print(f"[6i] force-field labels unique: {la} vs {lb}; {x1} vs {x2}; kept apart on ⑥")


def _check_failed_attempt_keeps_result(win, settle):
    """A relaxation that fails (absent optional backend env) or is stopped never
    replaces a slab's earlier relaxation: the real Optimize path keeps it, says
    so (status, failure box, note column, CSV) and the project keeps the note."""
    import csv
    sp = win.surface_page; st = sp.state; opt = sp.tab_opt; en = sp.tab_en
    uids = [x["uid"] for x in st.slabs]
    before = {u: st.relaxed[u]["energy_ev"] for u in uids}
    assert all(e is not None for e in before.values())
    msgs, boxes, asked = [], [], []
    st.sig.status.connect(msgs.append)
    w_orig, q_orig = QtWidgets.QMessageBox.warning, QtWidgets.QMessageBox.question
    QtWidgets.QMessageBox.warning = staticmethod(lambda *a, **k: boxes.append(a[2]))
    QtWidgets.QMessageBox.question = staticmethod(
        lambda *a, **k: (asked.append(a[2]), QtWidgets.QMessageBox.Yes)[1])
    env_orig = win.settings.mace_env
    try:
        win.settings.mace_env = "__mlcat_missing_env__"
        opt.backend.setCurrentIndex(opt._backend_codes.index("mace")); settle()
        opt._check_all(True); opt._run()
        assert asked and "another force field (emt)" in asked[-1], asked
        assert opt.worker.wait(300000), "RelaxWorker did not finish"
        settle(30)
    finally:
        QtWidgets.QMessageBox.warning, QtWidgets.QMessageBox.question = w_orig, q_orig
        win.settings.mace_env = env_orig
        opt.backend.setCurrentIndex(opt._backend_codes.index("emt")); settle()
    after = {u: st.relaxed[u]["energy_ev"] for u in uids}
    assert after == before, f"a failed batch replaced earlier relaxations: {after}"
    assert all(st.relaxed[u]["last_attempt"]["force_field"].startswith("mace:") for u in uids)
    assert any("keep their earlier relaxation" in m for m in msgs), msgs[-3:]
    assert boxes and "a failed attempt overwrites nothing" in boxes[-1], boxes[-1:]
    nc = _col(opt.table, "note")
    notes = [opt.table.item(r, nc).text() for r in range(opt.table.rowCount())]
    assert all("failed; earlier result kept" in n for n in notes), notes
    assert en.ff.count() == 1 and en.ff.currentData() == "emt"
    # a stopped attempt ('cancelled') keeps the result as well; a slab without an
    # earlier relaxation stores the failure
    assert st.set_relaxed(uids[0], {"energy_ev": None, "error": "cancelled",
                                    "force_field": "emt", "miller": (1, 1, 1)})
    assert st.relaxed[uids[0]]["energy_ev"] == before[uids[0]]
    assert st.relaxed[uids[0]]["last_attempt"]["error"] == "cancelled"
    settle()
    assert "cancelled; earlier result kept" in opt.table.item(0, nc).text()
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "kept.seproj")
        sp.save_project(p); sp.open_project(p); settle()
        assert {u: st.relaxed[u]["energy_ev"] for u in uids} == before
        assert st.relaxed[uids[1]]["last_attempt"]["force_field"].startswith("mace:")
        cp = os.path.join(d, "kept.csv"); sp.export_csv(cp)
        with open(cp, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
    rel = [r for r in rows if r["section"] == "relaxed"]
    assert len(rel) == len(uids) and all("earlier result kept" in r["note"] for r in rel)
    for u in uids:                       # drop the notes for the following checks
        st.relaxed[u].pop("last_attempt", None)
    st.sig.relaxedChanged.emit(); settle()
    print("[6j] failed / stopped attempts keep the earlier relaxation (status, box, note, "
          "project, CSV)")


def _check_reference_sources(win, settle):
    """Where μ°, the bulk energy and E_form came from is recorded (typed /
    relaxed with which force field), shown on ⑤ and ⑥, saved with the project
    (and shown after reopening) and written to the CSV."""
    import csv
    sp = win.surface_page; st = sp.state; rt = sp.tab_ref; en = sp.tab_en
    st.ref_elemental = {"Cu": -3.712345678}
    st.ref_elemental_source = {"Cu": "relaxed, emt (MP mp-30)"}
    st.ref_compound_per_atom, st.ref_compound_source = None, ""
    st.ref_formation_per_atom, st.ref_formation_source = None, ""
    st.sig.refsChanged.emit(); rt._detect(); settle()
    assert rt.tableA.item(0, 2).text() == "relaxed, emt (MP mp-30)"
    rt._save_refs()                     # shown value unchanged: kept as stored
    assert st.ref_elemental == {"Cu": -3.712345678}, st.ref_elemental
    assert st.ref_elemental_source == {"Cu": "relaxed, emt (MP mp-30)"}
    rt.e_comp.setValue(-3.65); rt._compute_form(); settle()
    assert st.ref_compound_source == "typed", st.ref_compound_source
    assert st.ref_formation_source == "E_bulk typed; μ° relaxed, emt (MP mp-30)", \
        st.ref_formation_source
    assert "[E_bulk typed; μ° relaxed, emt (MP mp-30)]" in rt.form_lbl.text()
    assert "relaxed, emt (MP mp-30)" in en.refs_lbl.text(), en.refs_lbl.text()
    rt.tableA.item(0, 1).setText("-3.60"); rt._save_refs()          # typed
    assert st.ref_elemental_source == {"Cu": "typed"} and st.ref_elemental["Cu"] == -3.60
    rt._compute_form(); settle()                   # bulk field unchanged: its source kept
    assert st.ref_compound_source == "typed" and st.ref_compound_per_atom == -3.65
    en._m2(); settle()
    m2 = st.energies["method2"]
    assert m2 and all("[typed]" in r.metadata.get("references", "") for r in m2), \
        [r.metadata.get("references") for r in m2]
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "refs.seproj")
        sp.save_project(p); sp.new_project(); settle()
        assert st.ref_formation_source == "" and "—" in rt.form_lbl.text()
        sp.open_project(p); settle()
        assert st.ref_elemental_source == {"Cu": "typed"}
        assert st.ref_formation_source == "E_bulk typed; μ° typed", st.ref_formation_source
        assert "[E_bulk typed; μ° typed]" in rt.form_lbl.text(), rt.form_lbl.text()
        assert rt.tableA.item(0, 2).text() == "typed"
        cp = os.path.join(d, "refs.csv"); sp.export_csv(cp)
        with open(cp, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
    refs = {r["label/top"]: (r["energy_eV"], r["note"]) for r in rows
            if r["section"] == "reference"}
    assert refs.get("μ°(Cu) eV/atom") == ("-3.6", "typed"), refs
    assert refs.get("E_form eV/atom", ("", ""))[1] == "E_bulk typed; μ° typed", refs
    en_rows = [r for r in rows if r["section"] == "energy"]
    assert en_rows and all("E_form" in r["references"] for r in en_rows)
    assert all(r["model"] == "emt" for r in en_rows), [r["model"] for r in en_rows]
    print("[6k] reference sources recorded, shown after reopening, written to the CSV:",
          refs.get("E_form eV/atom", ("", ""))[1])


def _check_manual_save_and_wulff_report(app, win, settle):
    """File → Save asks when the manual-energy editor holds unreadable lines (No:
    nothing saved; Yes: the values applied last); a facet with γ ≤ 0 is named in
    the Wulff status and flagged on ⑥; the bar labels stay below the title at
    the minimum window size; the formula window is readable in the dark theme;
    the Open-structure filter lists the bundled examples."""
    import fnmatch
    import json
    from mlcat.app import formulas
    from mlcat.core.surface_energy import SurfaceEnergyResult
    from mlcat.app.tabs.energies_tab import termination_note
    sp = win.surface_page; st = sp.state; wt = sp.tab_wulff
    win.nav.setCurrentRow(0); sp.tabs.setCurrentWidget(wt); settle()
    wt.source.setCurrentText("Manual"); settle()
    wt.manual_edit.setPlainText("1 1 1 1.25\n1 0 0 1.40"); wt._build_clicked(); settle()
    applied = list(st.manual_energies)
    wt.manual_edit.setPlainText("1 1 1 1.30\n1 1 0 1,60   # comma decimal")
    asked, dialogs = [], []
    q_orig = QtWidgets.QMessageBox.question
    fd_orig = QtWidgets.QFileDialog.getSaveFileName
    last_dir = win.settings.last_dir
    try:
        QtWidgets.QMessageBox.question = staticmethod(
            lambda *a, **k: (asked.append(a[2]), QtWidgets.QMessageBox.No)[1])
        QtWidgets.QFileDialog.getSaveFileName = staticmethod(
            lambda *a, **k: (dialogs.append(1), ("", ""))[1])
        win._save(); settle()
        assert asked and "1,60" in asked[-1] and not dialogs, (asked, dialogs)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "manual.seproj")
            QtWidgets.QMessageBox.question = staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Yes)
            QtWidgets.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (p, ""))
            win._save(); settle()
            with open(p, encoding="utf-8") as fh:
                saved = [(tuple(h), e) for h, e in json.load(fh)["manual_energies"]]
            assert saved == applied, (saved, applied)
            wt.manual_edit.setPlainText("1 1 1 1.30\n1 1 0 1.60")
            asked.clear()
            QtWidgets.QMessageBox.question = staticmethod(
                lambda *a, **k: (asked.append(a[2]), QtWidgets.QMessageBox.No)[1])
            assert sp.prepare_save() and not asked
            win._save(); settle()
            with open(p, encoding="utf-8") as fh:
                saved = [(tuple(h), e) for h, e in json.load(fh)["manual_energies"]]
            assert saved == [((1, 1, 1), 1.30), ((1, 1, 0), 1.60)], saved
    finally:
        QtWidgets.QMessageBox.question = q_orig
        QtWidgets.QFileDialog.getSaveFileName = fd_orig
        win.settings.last_dir = last_dir
    print("[10a] Save with unreadable manual lines asks (No: not saved; Yes: values "
          "applied last); readable lines are saved as shown")

    # a facet whose γ ≤ 0 (references inconsistent with the slabs) is named
    def res(h, g):
        return SurfaceEnergyResult(miller=h, energy_ev_ang2=g / 16.0218, energy_j_m2=g,
                                   converged=True, method="method2_formation", metadata={})
    msgs = []
    st.sig.status.connect(msgs.append)
    st.set_energies("method2", [res((1, 1, 1), 1.30), res((1, 0, 0), -0.05),
                                res((1, 1, 0), -0.10), res((1, 1, 0), 1.6)])
    wt.source.setCurrentText("Method 2"); wt._build_clicked(); settle()
    m = [x for x in msgs if "Wulff built" in x][-1]
    assert "(1 0 0) missing from the shape" in m and "(1 1 0): its lowest positive" in m, m
    assert "γ ≤ 0" in termination_note(st.energies["method2"][1])
    print("[10b] γ ≤ 0 named in the Wulff status and flagged on ⑥:", m.split("). ")[-1][:110])

    # bar labels inside the axes (below the title), also at the minimum size
    wt.source.setCurrentText("Manual"); settle()
    wt.manual_edit.setPlainText("1 1 0 1.20\n1 0 0 1.35\n1 1 1 1.40"); wt._build_clicked()
    for size in ((1300, 840), (1040, 680)):
        win.resize(*size); settle(20)
        fig = wt.bar.fig; fig.canvas.draw()
        ax = fig.axes[0]; r = fig.canvas.get_renderer()
        top = ax.get_window_extent(r).y1
        over = [t.get_text() for t in ax.texts if t.get_window_extent(r).y1 > top + 0.5]
        assert not over, (size, wt.bar.canvas.height(), over)
    win.resize(1300, 840); settle(10)
    print("[10c] Wulff bar labels stay inside the axes at 1300x840 and 1040x680 "
          f"(canvas height {wt.bar.canvas.height()} px)")

    # formula window colours follow the theme (light text on a dark box)
    theme.apply_theme(app, "dark")
    try:
        css = formulas._css()
        assert "color:#e6e9f0" in css and "background-color:#262b36" in css, css
    finally:
        theme.apply_theme(app, "light")
    assert "background-color:#eef2fb" in formulas._css()

    # the Open-structure filter lists the bundled examples
    seen = []
    o_orig = QtWidgets.QFileDialog.getOpenFileName
    QtWidgets.QFileDialog.getOpenFileName = staticmethod(
        lambda *a, **k: (seen.append(a[3] if len(a) > 3 else k.get("filter", "")), ("", ""))[1])
    try:
        sp.tab_load._load_file()
    finally:
        QtWidgets.QFileDialog.getOpenFileName = o_orig
    pats = seen[-1].split(";;")[0].split("(", 1)[1].rstrip(")").split()
    for name in os.listdir(EXD):
        assert any(fnmatch.fnmatchcase(name, p) for p in pats), (name, pats)
    print("[10d] formula window readable in the dark theme; Open structure lists",
          sorted(os.listdir(EXD)))


def _check_wulff_families_and_asymmetric(win, settle):
    """Facets that the Wulff construction treats as one family (lattice symmetry)
    get one γ - the lower - whatever their order, and the status says so; results
    from asymmetric slabs (a facet without symmetric terminations, e.g. B20 PdGa
    (1 1 1)) are flagged on ⑥ and in the Wulff status."""
    from pymatgen.core import Lattice
    from mlcat.core import wulff as W
    from mlcat.core.surface_energy import SurfaceEnergyResult
    from mlcat.app.tabs.energies_tab import termination_note, _slab_identity
    sp = win.surface_page; st = sp.state; wt = sp.tab_wulff

    def res(h, g, **md):
        return SurfaceEnergyResult(miller=h, energy_ev_ang2=g / 16.0218, energy_j_m2=g,
                                   converged=True, method="method2_formation", metadata=md)
    cu = st.bulk
    a = [res((1, 0, 0), 1.2), res((0, 1, 0), 1.0), res((1, 1, 1), 1.1)]
    for lst in (a, a[::-1]):
        kept, merged = W.merge_lattice_equivalent(cu, lst)
        assert sorted((tuple(r.miller), r.energy_j_m2) for r in kept) == \
            [((0, 1, 0), 1.0), ((1, 1, 1), 1.1)], kept
        assert merged == [((1, 0, 0), (0, 1, 0))], merged
    msgs = []
    st.sig.status.connect(msgs.append)
    win.nav.setCurrentRow(0); sp.tabs.setCurrentWidget(wt); settle()
    wt.source.setCurrentText("Manual"); settle()
    wt.manual_edit.setPlainText("1 0 0 1.2\n0 1 0 1.0\n1 1 1 1.1"); wt._build_clicked(); settle()
    m = [x for x in msgs if "Wulff built" in x][-1]
    assert "(1 0 0) merged into (0 1 0)" in m and "Wulff built from 2 facet(s)" in m, m
    # B20 PdGa (P2_1 3): (1 1 1) has no symmetric termination
    pdga = Structure.from_spacegroup("P2_13", Lattice.cubic(4.896), ["Pd", "Ga"],
                                     [[0.142, 0.142, 0.142], [0.843, 0.843, 0.843]])
    sd = [s for s in SG.generate_slabs(pdga, [(1, 1, 1)], min_slab_size=8.0,
                                       min_vacuum_size=10.0) if s.get("slab") is not None][0]
    md = _slab_identity(sd, {"n_atoms": len(sd["atoms"])})
    assert md["symmetric"] is False, md
    r = res((1, 1, 1), 0.9, **md)
    assert "asymmetric slab" in termination_note(r), termination_note(r)
    st.set_energies("method2", [r, res((1, 0, 0), 1.1, symmetric=True)])
    wt.source.setCurrentText("Method 2"); wt._build_clicked(); settle()
    m = [x for x in msgs if "Wulff built" in x][-1]
    assert "(1 1 1): from asymmetric slabs" in m, m
    st.set_energies("method2", [])
    print("[10e] lattice-equivalent facets merged (lower γ, order-independent, named); "
          "asymmetric-slab results flagged on ⑥ and ⑦")


def _check_damaged_project_and_clear(win, settle):
    """A damaged project file leaves the session alone; Surfaces > Clear asks
    while a relaxation runs, stops it and drops its results, and keeps the
    manual surface energies (user input)."""
    sp = win.surface_page; st = sp.state; opt = sp.tab_opt
    before = (len(st.slabs), sorted(st.relaxed), st.bulk_label, st.generation)
    bad = st.to_dict()
    bad["bulk_label"] = "OTHER"
    bad["slabs"][-1]["slab"] = {"not": "a slab"}
    try:
        st.load_dict(bad)
    except Exception:
        pass
    else:
        raise AssertionError("a damaged project was accepted")
    assert (len(st.slabs), sorted(st.relaxed), st.bulk_label, st.generation) == before
    st.manual_energies = [((1, 1, 1), 1.2)]
    # a relaxation that runs until it is told to stop, then still delivers an
    # energy: that late result must be dropped
    import time
    relax_orig = OPT.relax

    def slow_relax(sd, s, should_stop=None, **kw):
        t0 = time.time()
        while not (should_stop and should_stop()) and time.time() - t0 < 60:
            time.sleep(0.01)
        return {"label": sd.get("label"), "miller": sd.get("miller"), "converged": True,
                "energy_ev": -1.0, "fmax_final": 0.0, "steps_taken": 1,
                "atoms": sd.get("atoms"), "error": None}
    OPT.relax = slow_relax
    try:
        opt._check_all(True); opt._run()
        w = opt.worker
        settle(5)
        assert w.isRunning() and st.running_jobs(slabs_only=True)
        asked, msgs = [], []
        st.sig.status.connect(msgs.append)
        q_orig = QtWidgets.QMessageBox.question
        QtWidgets.QMessageBox.question = staticmethod(
            lambda *a, **k: (asked.append(a[2]), QtWidgets.QMessageBox.Yes)[1])
        try:
            sp.tab_surf._clear()
        finally:
            QtWidgets.QMessageBox.question = q_orig
        assert asked and "Still running" in asked[-1], asked
        assert w.wait(120000), "the relaxation did not stop after Clear"
        settle(30)
    finally:
        OPT.relax = relax_orig
    assert not st.slabs and not st.relaxed and not st.running_jobs()
    assert st.manual_energies == [((1, 1, 1), 1.2)], st.manual_energies
    assert any("discarded" in m for m in msgs), msgs[-4:]
    assert not any("Relaxation complete" in m for m in msgs), msgs
    print("[6h] damaged project leaves the session alone; Clear during a batch asks, "
          "stops it, drops its results, keeps manual energies")


def _check_stale_results(win, settle, cu):
    """Results of a job started for replaced data are dropped; slab ids stay
    unique across New / Open / new bulk, so a late result can never match."""
    sp = win.surface_page; st = sp.state
    old = {s["uid"] for s in st.slabs}
    uid0 = st.slabs[0]["uid"]
    tok = st.generation
    st.set_bulk(cu, "Cu"); settle()
    assert not st.set_relaxed(uid0, {"energy_ev": -1.0}, token=tok), "stale result stored"
    st.load_dict({}); settle()                       # File -> New project
    st.set_bulk(cu, "Cu"); settle()
    for t in (6.0, 9.0):
        st.add_slabs([s for s in SG.generate_slabs(cu, [(1, 1, 1)], min_slab_size=t,
                                                   min_vacuum_size=10.0, z_cutoff=2.0)
                      if s.get("slab") is not None])
    settle()
    new = {s["uid"] for s in st.slabs}
    assert new and not (new & old), (old, new)
    assert not st.set_relaxed("slab_does_not_exist", {"energy_ev": -1.0})
    assert not st.running_jobs()
    print("[6f] results for replaced data are dropped; slab ids unique per session")


def _check_mixed_pbc():
    """Mixed-PBC frames are made fully periodic for UMA only with enough vacuum."""
    from ase.build import fcc111
    a = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)              # pbc T T F, 16 A vacuum
    full, why = OPT._full_pbc_for_uma(a)
    assert why is None and full.pbc.all() and not a.pbc.all()
    b = a.copy()
    z = b.positions[:, 2]
    cell = np.array(b.cell); cell[2, 2] = (z.max() - z.min()) + 1.0
    b.positions[:, 2] -= z.min(); b.set_cell(cell)
    same, why = OPT._full_pbc_for_uma(b)
    assert why and "vacuum" in why and same is b, why
    print("[8b] mixed-PBC frames: padded slab -> full PBC; no vacuum ->", why.split(";")[0])


def _check_settings_files():
    """settings.json with a BOM / wrong value types / broken JSON."""
    import json
    from mlcat.app import settings as S
    old_home = os.environ.get("MLCAT_HOME")
    try:
        with tempfile.TemporaryDirectory() as d:
            os.environ["MLCAT_HOME"] = d
            p = S.Settings.path()
            p.write_bytes(b"\xef\xbb\xbf" + json.dumps(
                {"backend": "emt", "max_steps": 123.0, "fmax": "x",
                 "mp_api_key": "", "theme": "dark"}).encode("utf-8"))
            s = S.Settings.load()
            assert (s.backend, s.max_steps, s.fmax, s.theme) == ("emt", 123, 0.05, "dark")
            assert not getattr(s, "load_error", None)
            p.write_text("{ not json", encoding="utf-8")
            s = S.Settings.load()
            bak = p.with_name(p.name + ".bak")
            assert getattr(s, "load_error", None) and bak.exists() and not p.exists()
            assert bak.read_text(encoding="utf-8") == "{ not json"
            s.save()                                  # defaults; the bad file is kept
            assert bak.exists() and p.exists()
    finally:
        S._LOAD_ERROR = None
        if old_home is None:
            os.environ.pop("MLCAT_HOME", None)
        else:
            os.environ["MLCAT_HOME"] = old_home
    print("[9] settings.json: BOM read, bad values -> defaults, broken file kept as .bak")


if __name__ == "__main__":
    main()
