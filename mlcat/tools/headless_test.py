#!/usr/bin/env python3
"""
Headless end-to-end smoke test with the UMA force field (no display required).

Builds the full app under the Qt 'offscreen' platform and drives a mini
surface-energy workflow: load a bulk -> generate (100) slabs at two thicknesses
-> UMA relax -> Method 3 -> Wulff -> project save/load -> CSV export.

Needs the UMA weights: either a local ``<model>.pt`` in the models folder
(``MLCAT_MODELS_DIR``) or access to the gated facebook/UMA Hugging Face repo.
The model defaults to uma-s-1p1; override with ``MLCAT_TEST_MODEL``.

Run:
    QT_QPA_PLATFORM=offscreen python -m mlcat.tools.headless_test [POSCAR]
(default POSCAR: the bundled mlcat/examples/Cu_POSCAR)
"""
import os, sys, tempfile, warnings
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import mlcat
from PySide6 import QtWidgets
from mlcat.app.main_window import MainWindow
from mlcat.core import surface_generator as SG
from mlcat.core import optimizer as OPT
import numpy as np

POSCAR = (sys.argv[1] if len(sys.argv) > 1
          else os.path.join(os.path.dirname(mlcat.__file__), "examples", "Cu_POSCAR"))
MODEL = os.environ.get("MLCAT_TEST_MODEL", OPT.DEFAULT_UMA_MODEL)


def area(atoms):
    c = np.asarray(atoms.get_cell()); return float(np.linalg.norm(np.cross(c[0], c[1])))


def main():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    # never block on a modal message box in a headless run (print it instead)
    for m in ("warning", "critical", "information", "question"):
        setattr(QtWidgets.QMessageBox, m, staticmethod(
            lambda *a, _m=m, **k: (print(f"    [{_m}] {a[1] if len(a) > 1 else ''}"),
                                   QtWidgets.QMessageBox.Ok)[1]))
    win = MainWindow()
    win.show()
    OPT.set_models_dir(win.settings.resolved_models_dir())
    sp = win.pages[0]            # SurfacePage
    st = sp.state
    print("[1] MainWindow + sidebar shell + Surface page (7 tabs) built OK")

    # load the bulk
    from pymatgen.core import Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    s = SpacegroupAnalyzer(Structure.from_file(POSCAR), symprec=1e-2).get_conventional_standard_structure()
    st.set_bulk(s, s.composition.reduced_formula)
    app.processEvents()
    print(f"[2] Loaded bulk {st.bulk_label}; Load+Preview refreshed")

    # generate (100) at two thicknesses
    for t in (6.0, 12.0):
        slabs = SG.generate_slabs(s, [(1, 0, 0)], min_slab_size=t,
                                  min_vacuum_size=12.0, z_cutoff=2.0)
        st.add_slabs([x for x in slabs if x.get("slab") is not None])
    app.processEvents()
    print(f"[3] Generated {len(st.slabs)} slab(s); Surfaces table rows="
          f"{sp.tab_surf.table.rowCount()}")

    # relax each with UMA
    for sd in st.slabs:
        r = OPT.relax_mlff(sd, model_name=MODEL, task_name="oc20", fmax=0.05, steps=300)
        assert r.get("energy_ev") is not None, f"UMA relax failed: {r.get('error')}"
        a = r["atoms"]; r["n_atoms"] = len(a); r["area_ang2"] = area(a)
        r["model"] = MODEL; r["task"] = "oc20"
        st.set_relaxed(sd["uid"], r)
    app.processEvents()
    print(f"[4] Relaxed {len(st.relaxed)} slab(s) with {MODEL}; "
          f"E={[round(st.relaxed[s['uid']]['energy_ev'],2) for s in st.slabs]}")

    # Method 3 via the Energies tab
    sp.tab_en._m3()
    app.processEvents()
    m3 = st.energies["method3"]
    assert m3, "Method 3 produced no result"
    print(f"[5] Method 3: (100) gamma={m3[0].energy_j_m2:.3f} J/m^2 "
          f"R2={m3[0].metadata.get('r2'):.4f}; Energies rows={sp.tab_en.table.rowCount()}")

    # Wulff (needs >=1 facet; add 2 manual facets so a closed shape forms)
    st.manual_energies = [((1, 0, 0), m3[0].energy_j_m2),
                          ((1, 1, 1), m3[0].energy_j_m2 * 0.92),
                          ((1, 1, 0), m3[0].energy_j_m2 * 1.1)]
    sp.tab_wulff.source.setCurrentText("Manual")
    sp.tab_wulff._rebuild()
    app.processEvents()
    print(f"[6] Wulff built; metrics rows={sp.tab_wulff.metrics.rowCount()}")

    # project save/load roundtrip
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.seproj")
        st.save_project(p)
        n_slabs = len(st.slabs)
        st.open_project(p)
        app.processEvents()
        assert len(st.slabs) == n_slabs, "project roundtrip lost slabs"
        print(f"[7] Project save/load roundtrip OK ({len(st.slabs)} slabs preserved)")
        # CSV export (real call on the Surface page)
        csvp = os.path.join(d, "r.csv")
        win.settings.last_dir = d
        sp.export_csv(csvp)
        assert os.path.exists(csvp) and os.path.getsize(csvp) > 0, "CSV not written"
        print("[8] CSV export OK ->", os.path.basename(csvp))

    from mlcat.app import release_widgets
    release_widgets()      # before interpreter exit (PySide6 6.12 crash on exit)
    print("\nHEADLESS E2E: ALL PASS")


if __name__ == "__main__":
    main()
