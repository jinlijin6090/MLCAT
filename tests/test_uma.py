"""UMA (fairchem) — a real CPU calculation when local weights are available,
plus mocked tests of the UMA code path that always run."""
import pytest

import mlcat as mp
from mlcat.api import calculators as C
from conftest import models_dir


# ── mocked: no weights or fairchem needed ─────────────────────────────────────
def test_forcefield_labels_and_aliases():
    ff = mp.ForceField()
    assert (ff.backend, ff.model, ff.task, ff.label) == ("uma", "uma-s-1p1", "oc20", "uma-s-1p1/oc20")
    assert mp.ForceField(model="uma-s-1").model == "uma-s-1p1"      # archived name mapped
    assert mp.ForceField(device="CPU").device == "cpu"
    assert mp.ForceField(device="auto").device is None
    assert mp.ForceField("emt").label == "emt"
    # fine-tuned / custom weights are never labelled as the stock model
    a = mp.ForceField("uma", checkpoint="runs/a/best.pt")
    b = mp.ForceField("uma", checkpoint="runs/b/best.pt", task="omat")
    assert a.label.startswith("uma:best.pt#") and a.label.endswith("/oc20")
    assert b.label.endswith("/omat") and a.label.split("/")[0] != b.label.split("/")[0]
    with pytest.raises(ValueError):
        mp.ForceField("mace")


def test_missing_checkpoint_is_reported(tmp_path):
    ff = mp.ForceField("uma", checkpoint=str(tmp_path / "nope.pt"))
    with pytest.raises(mp.ForceFieldUnavailable):
        ff.get_calculator()
    assert "not found" in ff.check()
    assert mp.uma_available(models_dir=str(tmp_path)) is False


def test_uma_path_with_mocked_calculator(cu_bulk, monkeypatch):
    """The UMA branch (labels, caching key, relax, methods) with EMT standing in
    for the fairchem calculator."""
    from ase.calculators.emt import EMT
    calls = []

    def fake_get(self):
        calls.append((self.model, self.task, self.device))
        return EMT()

    monkeypatch.setattr(C.ForceField, "get_calculator", fake_get)
    ff = mp.ForceField("uma", task="omat", device="cpu")
    slabs = mp.generate_slab_series(cu_bulk, [(1, 0, 0)], (8, 12))
    res = mp.relax_slabs(slabs, ff)
    assert calls and calls[0] == ("uma-s-1p1", "omat", "cpu")
    assert {r["force_field"] for r in res} == {"uma-s-1p1/omat"}
    assert {(r["model"], r["task"], r["backend"]) for r in res} == {("uma-s-1p1", "omat", "uma")}
    t = mp.method3(res)
    assert t.force_field == "uma-s-1p1/omat" and len(t) == 1


# ── real UMA on CPU ───────────────────────────────────────────────────────────
_MD = models_dir()
needs_uma = pytest.mark.skipif(not mp.uma_available(models_dir=_MD),
                               reason="fairchem-core or local uma-s-1p1.pt not available "
                                      "(set MLCAT_MODELS_DIR)")


@pytest.mark.uma
@needs_uma
def test_uma_cpu_cu_surface_energies(cu_bulk):
    ff = mp.ForceField("uma", model="uma-s-1p1", task="oc20", device="cpu", models_dir=_MD)
    assert ff.check() is None
    wf = mp.SurfaceEnergyWorkflow(cu_bulk, ff=ff, millers=[(1, 0, 0), (1, 1, 1)],
                                  thicknesses=(8, 12, 16))
    # μ°(Cu) from the same bulk cell as the slabs (positions-only relax, GUI rule)
    wf.run(methods=(1, 2, 3), reference_kw={"elemental": {"Cu": cu_bulk}})
    assert all(r["energy_ev"] is not None and r["converged"] for r in wf.relaxed)
    assert all(r["force_field"] == "uma-s-1p1/oc20" for r in wf.relaxed)
    mu = wf.references.mu["Cu"]
    assert -6.0 < mu < -1.0       # uma-s-1p1/oc20 gives ≈ −3.25 eV/atom (oc20 energy scale)
    g3 = {tuple(r.miller): r.energy_j_m2 for r in wf.tables[3]}
    g1 = {tuple(r.miller): r.energy_j_m2 for r in wf.tables[1]
          if r.metadata["thickness"] == 16}
    print("UMA Cu γ (J/m²): M3", g3, "M1@16Å", g1, "μ°", mu)
    for h in ((1, 0, 0), (1, 1, 1)):
        assert 0.8 < g3[h] < 2.2, (h, g3[h])      # DFT-PBE Cu: ~1.3–1.5 J/m²
        assert g3[h] == pytest.approx(g1[h], abs=0.15)
    assert g3[(1, 1, 1)] < g3[(1, 0, 0)]
    assert wf.wulff is not None and max(wf.wulff.area_fractions,
                                        key=wf.wulff.area_fractions.get) == (1, 1, 1)
