"""Run the desktop app (offscreen Qt) and the Python API on identical relaxed
slabs and references, and dump both results as JSON. Used by
test_gui_app.py in a subprocess so Qt never enters the test process.

usage: python _gui_compare.py <out.json>
"""
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
out_path = sys.argv[1]

import numpy as np                                            # noqa: E402
from PySide6 import QtWidgets                                 # noqa: E402

import mlcat as mp                                            # noqa: E402
from mlcat.app.main_window import MainWindow                  # noqa: E402
from mlcat.core.surface_energy import calc_bulk_formation_energy_per_atom  # noqa: E402

app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
for m in ("warning", "critical", "information", "question"):
    setattr(QtWidgets.QMessageBox, m, staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Ok))
win = MainWindow()
sp = win.pages[0]
st = sp.state

inpd = mp.load_bulk("InPd")
st.set_bulk(inpd, inpd.composition.reduced_formula)

# B2 InPd (100): In- and Pd-terminated, non-stoichiometric (M3 not applicable);
# (110): mixed, stoichiometric. Synthetic but realistic slab energies.
series = mp.generate_slab_series(inpd, [(1, 0, 0), (1, 1, 0)], (8, 12, 16))
mu = {"In": -2.7, "Pd": -5.2}
e_pa = -4.3                                  # 4 decimals: the GUI field holds it exactly
rng = np.random.default_rng(0)
results = []
for i, sd in enumerate(series):
    a = sd["atoms"]
    n = len(a)
    area = mp.slab_area(a)
    comp = {el: a.get_chemical_symbols().count(el) for el in ("In", "Pd")}
    g = {(1, 0, 0): 0.09, (1, 1, 0): 0.07}[sd["miller"]]
    e = (sum(comp[el] * mu[el] for el in comp) + n * (-0.45) + 2 * g * area
         + float(rng.normal(0, 0.01)))
    r = mp.slab_result_from_energy(sd, e, force_field="test-ff")
    r["converged"] = i != 3                  # one relaxation "hit the step limit"
    results.append(r)

refs = mp.References(mu=dict(mu), bulk_energy_per_atom=e_pa, stoich=mp.stoich_of(inpd))
t1 = mp.method1(results, refs, bulk=inpd)
t2 = mp.method2(results, refs)
t3 = mp.method3(results)

# feed the GUI exactly the same slabs, results and references
gslabs = [dict(r["entry"]) for r in results]
st.add_slabs(gslabs)
for sd, r in zip(gslabs, results):
    st.set_relaxed(sd["uid"], {k: v for k, v in r.items() if k != "entry"})
st.ref_elemental = dict(mu)
st.ref_compound_per_atom = e_pa
st.ref_formation_per_atom = calc_bulk_formation_energy_per_atom(
    e_pa * sum(refs.stoich.values()), refs.stoich, mu)
st.sig.refsChanged.emit()
app.processEvents()
sp.tab_en._m1(); sp.tab_en._m2(); sp.tab_en._m3()
app.processEvents()


def dump(rs):
    return sorted([[list(r.miller), r.metadata.get("shift"), r.metadata.get("term_index"),
                    r.metadata.get("n_atoms") or r.metadata.get("n_atoms_list"),
                    r.energy_j_m2, bool(r.converged)] for r in rs], key=str)


out = {"gui": {k: dump(st.energies[k]) for k in ("method1", "method2", "method3")},
       "api": {"method1": dump(t1), "method2": dump(t2), "method3": dump(t3)}}

sp.tab_wulff.source.setCurrentIndex(2)          # Wulff from Method 3
sp.tab_wulff._rebuild()
app.processEvents()
met = {sp.tab_wulff.metrics.item(i, 0).text(): sp.tab_wulff.metrics.item(i, 1).text()
       for i in range(sp.tab_wulff.metrics.rowCount())}
w = mp.build_wulff(inpd, t3)
out["wulff_gui"] = [met.get("Weighted γ (J/m²)"), met.get("Anisotropy"),
                    met.get("Exposed facets")]
out["wulff_api"] = [f"{w.weighted_surface_energy:.4f}", f"{w.anisotropy:.4f}",
                    str(len(w.exposed))]

with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=1)

from mlcat.app import release_widgets                       # noqa: E402
release_widgets()          # before interpreter exit (PySide6 6.12 crash on exit)
print("done")
