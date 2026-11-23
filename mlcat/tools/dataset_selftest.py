#!/usr/bin/env python3
"""
Persistent CPU/offscreen self-test for the DFT Dataset benchmark paths.

Covers the nuanced behaviour that several recent fixes introduced and that the
top-level integration smoke does not otherwise exercise:
  - dataset.benchmark(): all-fail, mixed fail/success, NaN/Inf energy, NaN forces,
    missing predicted forces, and partial force coverage.
  - DatasetPage._on_bench() / _compare_html(): all-failed, force-failed, and
    partial-force payloads (status text + comparison HTML).
  - ParityDialog._draw(): model-label HTML escaping + force-coverage text.
  - build_portable._warn_if_source_secret(): default warning vs strict raise.

`run()` raises AssertionError on the first failure and returns the number of
checks that passed. It assumes a QApplication already exists (the integration
smoke provides one); `main()` creates one for standalone runs.

Run standalone:  QT_QPA_PLATFORM=offscreen python -m mlcat.tools.dataset_selftest
"""
from __future__ import annotations

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from ase import Atoms


def _h2(i):
    return {"atoms": Atoms("H2", positions=[[0, 0, 0], [0, 0, 1]]),
            "source": f"s{i}", "frame": 0, "n_atoms": 2, "energy": -1.0,
            "forces": np.zeros((2, 3)), "converged": True, "fmax": 0.0,
            "functional": "X"}


def _check_benchmark():
    from mlcat.core import dataset as DS
    n = 0

    # all predictions fail with an error
    r = DS.benchmark([_h2(0)], lambda a: (None, None, "missing env"))
    a = r["aggregate"]
    assert a["n_eval"] == 0 and a["n_error"] == 1, "all-fail n_eval/n_error"
    assert a["error_sample"] == "missing env", "all-fail error_sample"
    assert r["per_structure"][0].get("error") == "missing env", "all-fail per error"
    assert a["e_mae"] is None, "all-fail e_mae None"
    n += 1

    # mixed fail / success
    calls = {"n": 0}
    def mixed(atoms):
        calls["n"] += 1
        return (None, None, "boom") if calls["n"] == 1 else (-1.0, np.zeros((2, 3)))
    r = DS.benchmark([_h2(0), _h2(1)], mixed)
    a = r["aggregate"]
    assert a["n_eval"] == 1 and a["n_error"] == 1, "mixed counts"
    assert r["per_structure"][0].get("error") == "boom", "mixed per error"
    assert r["per_structure"][1].get("e_pred") == -1.0, "mixed per ok"
    n += 1

    # non-finite energy -> failed prediction
    for bad in (float("nan"), float("inf")):
        r = DS.benchmark([_h2(0)], lambda a, _b=bad: (_b, np.zeros((2, 3)), None))
        a = r["aggregate"]
        assert a["n_eval"] == 0 and a["n_error"] == 1, f"non-finite energy {bad}"
        assert "non-finite" in str(a["error_sample"]), "non-finite energy sample"
    n += 1

    # finite energy but NaN forces -> energy counts, force frame dropped + flagged
    bad_f = np.array([[np.nan, 0, 0], [0, 0, 0]], float)
    r = DS.benchmark([_h2(0)], lambda a: (-1.0, bad_f, None))
    a = r["aggregate"]
    assert a["n_eval"] == 1, "nan-force energy counts"
    assert a["n_force_eval"] == 0 and a["n_force_error"] == 1, "nan-force counters"
    assert a.get("f_mae") is None and r["force_parity"] is None, "nan-force no metrics"
    assert r["per_structure"][0].get("force_error") == "non-finite forces", "nan-force flag"
    assert np.isfinite(a["e_mae_per_atom"]), "nan-force energy finite"
    n += 1

    # missing predicted forces (forces=None) while ref has forces -> coverage error
    r = DS.benchmark([_h2(0), _h2(1)], lambda a: (-1.0, None, None))
    a = r["aggregate"]
    assert a["n_eval"] == 2 and a["n_force_eval"] == 0, "missing-force energy/eval"
    assert a["n_force_error"] == 2, "missing-force count"
    assert a["force_error_sample"] == "missing predicted forces", "missing-force sample"
    n += 1

    # partial force coverage: 1 valid + 1 nan
    good_f = np.array([[0.1, 0, 0], [0, 0.2, 0]], float)
    calls = {"n": 0}
    def pf(atoms):
        calls["n"] += 1
        return (-1.0, good_f if calls["n"] == 1 else bad_f, None)
    r = DS.benchmark([_h2(0), _h2(1)], pf)
    a = r["aggregate"]
    assert a["n_force_eval"] == 1 and a["n_force_error"] == 1, "partial-force counters"
    assert a.get("f_mae") is not None and np.isfinite(a["f_mae"]), "partial-force f_mae finite"
    n += 1
    return n


def _payload(aggregate, per=None, force_parity=None, label="UMA"):
    per = per if per is not None else [
        {"source": "s0", "frame": 0, "n_atoms": 2, "e_ref": -1.0, "e_pred": -1.0,
         "e_err_per_atom": 0.0}]
    return {"models": [label], "specs": [{"label": label}], "cancelled": False,
            "results": {label: {"per_structure": per, "aggregate": aggregate,
                                "force_parity": force_parity, "stopped": False}}}


_DIALOG_METHODS = ("warning", "critical", "information", "about", "question")


def _silence_dialogs():
    """Stub modal QMessageBox methods so headless tests never block; returns the
    originals so the caller can restore them in a finally."""
    from PySide6 import QtWidgets
    orig = {m: getattr(QtWidgets.QMessageBox, m) for m in _DIALOG_METHODS}
    for m in _DIALOG_METHODS:
        setattr(QtWidgets.QMessageBox, m,
                staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Ok))
    return orig


def _restore_dialogs(orig):
    from PySide6 import QtWidgets
    for m, fn in orig.items():
        setattr(QtWidgets.QMessageBox, m, fn)


def _check_ui():
    _orig = _silence_dialogs()
    try:
        return _check_ui_body()
    finally:
        _restore_dialogs(_orig)


def _check_ui_body():
    from mlcat.app.settings import Settings
    from mlcat.app.pages.dataset_page import DatasetPage, ParityDialog
    n = 0
    page = DatasetPage(Settings())
    page._records = [_h2(0), _h2(1)]
    msgs = []
    page.statusMessage.connect(lambda m: msgs.append(m))

    # all-failed
    af = {"e_mae_per_atom": None, "e_rmse_per_atom": None, "f_mae": None,
          "f_angle_mean_deg": None, "n_eval": 0, "n_total": 2, "n_error": 2,
          "error_sample": "missing env", "n_force_eval": 0, "n_force_error": 0,
          "force_error_sample": None}
    page._on_bench(_payload(af, per=[]))
    assert "failed" in msgs[-1].lower() and "complete" not in msgs[-1].lower(), "all-fail status"
    assert "no valid predictions" in page._compare_html(_payload(af, per=[])), "all-fail html"
    n += 1

    # force-only failure (missing forces)
    ff = {"e_mae_per_atom": 0.0, "e_rmse_per_atom": 0.0, "f_mae": None,
          "f_angle_mean_deg": None, "n_eval": 2, "n_total": 2, "n_error": 0,
          "n_force_eval": 0, "n_force_error": 2,
          "force_error_sample": "missing predicted forces"}
    msgs.clear(); page._on_bench(_payload(ff))
    assert "forces failed for 1" in msgs[-1], "force-fail status"
    assert "forces failed: missing predicted forces" in page._compare_html(_payload(ff)), "force-fail html"
    n += 1

    # partial force coverage
    fpar = {"ref": np.array([0.1, 0.2]), "pred": np.array([0.1, 0.2]),
            "n_components": 6, "n_plotted": 6, "f_mae": 0.05, "f_rmse": 0.06, "f_r2": 0.99}
    pf = dict(ff); pf.update({"f_mae": 0.05, "f_angle_mean_deg": 3.0,
                              "n_force_eval": 1, "n_force_error": 1,
                              "force_error_sample": "non-finite forces"})
    msgs.clear(); page._on_bench(_payload(pf, force_parity=fpar))
    assert "partial forces for 1" in msgs[-1], "partial status"
    assert "forces: 1/2, 1 skipped" in page._compare_html(_payload(pf, force_parity=fpar)), "partial html"
    n += 1

    # ParityDialog: force coverage text on the force tab
    dlg = ParityDialog(_payload(pf, force_parity=fpar))
    dlg.qsel.setCurrentIndex(1); dlg._draw()
    assert "1/2 frames, 1 skipped" in dlg.stats.text(), "parity force coverage"
    n += 1

    # ParityDialog: model-label HTML escaping (energy tab)
    lbl = "<b>M&x</b>"
    bench_lbl = _payload({"n_eval": 1, "n_total": 1}, label=lbl,
                         per=[{"source": "a", "frame": 0, "n_atoms": 2,
                               "e_ref": -2.0, "e_pred": -1.9}])
    dlg2 = ParityDialog(bench_lbl)
    dlg2.qsel.setCurrentIndex(0); dlg2._draw()
    assert "<b>M&x</b>" not in dlg2.stats.text(), "parity label not raw"
    assert "&lt;b&gt;M&amp;x&lt;/b&gt;" in dlg2.stats.text(), "parity label escaped"
    n += 1
    return n


def _check_portable():
    import tempfile, json, shutil
    from mlcat.tools import build_portable as BP
    tmp = tempfile.mkdtemp()
    # isolate the env var so a caller (e.g. CI) that already set strict mode
    # globally cannot break the default-warning assertion, and restore it after.
    prev_strict = os.environ.get("MLCAT_PORTABLE_STRICT_SECRETS")
    try:
        os.makedirs(os.path.join(tmp, "config"))
        with open(os.path.join(tmp, "config", "settings.json"), "w", encoding="utf-8") as f:
            json.dump({"mp_api_key": "LIVE"}, f)
        os.environ.pop("MLCAT_PORTABLE_STRICT_SECRETS", None)   # default mode
        # capture the (expected, synthetic) warning so it does NOT pollute normal
        # smoke stdout where a log scanner could mistake it for a real leak — while
        # still asserting the warning actually fired.
        import io as _io, contextlib as _ctx
        _cap = _io.StringIO()
        with _ctx.redirect_stdout(_cap):
            BP._warn_if_source_secret(tmp)        # default: must NOT raise; warns
        assert "mp_api_key" in _cap.getvalue(), "default mode should emit a warning"
        os.environ["MLCAT_PORTABLE_STRICT_SECRETS"] = "1"       # strict mode
        raised = False
        try:
            BP._warn_if_source_secret(tmp)        # strict: must raise
        except RuntimeError:
            raised = True
        assert raised, "strict mode should raise on a source key"
    finally:
        if prev_strict is None:
            os.environ.pop("MLCAT_PORTABLE_STRICT_SECRETS", None)
        else:
            os.environ["MLCAT_PORTABLE_STRICT_SECRETS"] = prev_strict
        shutil.rmtree(tmp, ignore_errors=True)
    return 1


def _check_settings_clear():
    """SettingsDialog 'Clear' + OK persists an empty mp_api_key (secret removal)."""
    import tempfile, json, shutil
    from mlcat.app.settings import Settings
    from mlcat.app.settings_dialog import SettingsDialog
    tmp = tempfile.mkdtemp()
    prev_home = os.environ.get("MLCAT_HOME")
    prev_env_key = os.environ.get("MLCAT_MP_API_KEY")
    _orig = _silence_dialogs()
    try:
        os.environ["MLCAT_HOME"] = tmp
        os.environ.pop("MLCAT_MP_API_KEY", None)   # test the Clear path, not env-scrub
        s = Settings(); s.mp_api_key = "SECRET"
        dlg = SettingsDialog(s)
        assert dlg.mp.text() == "SECRET", "dialog loads the saved key"
        dlg.mp.clear()                              # the Clear button action
        dlg._accept()                               # OK -> writes fields + save()
        saved = json.loads((Settings.path()).read_text(encoding="utf-8"))
        assert saved.get("mp_api_key", "x") == "", "Clear + OK persists empty key"
    finally:
        _restore_dialogs(_orig)
        if prev_home is None:
            os.environ.pop("MLCAT_HOME", None)
        else:
            os.environ["MLCAT_HOME"] = prev_home
        if prev_env_key is not None:
            os.environ["MLCAT_MP_API_KEY"] = prev_env_key
        shutil.rmtree(tmp, ignore_errors=True)
    return 1


def _check_mp_key_resolution():
    """Settings.resolved_mp_api_key() prefers MLCAT_MP_API_KEY over the persisted
    config value and falls back to it when the env var is unset. This is the
    credential path the MPID load + elemental-reference fetch rely on, so guard it
    so an env-only key workflow can't silently break."""
    from mlcat.app.settings import Settings
    prev = os.environ.get("MLCAT_MP_API_KEY")
    try:
        os.environ.pop("MLCAT_MP_API_KEY", None)
        s = Settings(); s.mp_api_key = "FROMCONFIG"
        assert s.resolved_mp_api_key() == "FROMCONFIG", "config used when no env"
        os.environ["MLCAT_MP_API_KEY"] = "FROMENV"
        assert s.resolved_mp_api_key() == "FROMENV", "env overrides config"
        s2 = Settings(); s2.mp_api_key = ""
        assert s2.resolved_mp_api_key() == "FROMENV", "env used even if config empty"
        os.environ.pop("MLCAT_MP_API_KEY", None)
        assert s2.resolved_mp_api_key() == "", "empty when neither set"
    finally:
        if prev is None:
            os.environ.pop("MLCAT_MP_API_KEY", None)
        else:
            os.environ["MLCAT_MP_API_KEY"] = prev
    return 1


def _check_references():
    """Literature benchmark references are well-formed and render into HTML."""
    from mlcat.core import benchmark_refs as BR
    refs = BR.LITERATURE_REFERENCES
    assert isinstance(refs, list) and len(refs) >= 1, "references present"
    for r in refs:
        for k in ("model", "family", "dataset", "n_test", "paper"):
            assert str(r.get(k, "")).strip(), f"reference missing '{k}'"
    fams = {r["family"] for r in refs}
    assert "UMA" in fams and "MACE" in fams, "UMA and MACE references both present"
    from mlcat.app.settings import Settings
    from mlcat.app.pages.dataset_page import DatasetPage
    page = DatasetPage(Settings())
    h = page._reference_html()
    assert "Literature reference" in h, "reference block renders"
    assert refs[0]["model"] in h and refs[0]["n_test"] in h, "reference rows render"
    # and it is appended to a real benchmark comparison
    full = page._compare_html({"models": ["EMT"], "specs": [{"label": "EMT"}],
                               "cancelled": False, "results": {"EMT": {
                                   "per_structure": [], "aggregate": {"n_eval": 1, "n_total": 1},
                                   "force_parity": None, "stopped": False}}})
    assert "Benchmark comparison" in full and "Literature reference" in full, "appended to results"
    return 1


def run() -> int:
    """Run all DFT-dataset self-tests. Raises AssertionError on failure."""
    total = 0
    total += _check_benchmark()
    total += _check_ui()
    total += _check_portable()
    total += _check_settings_clear()
    total += _check_mp_key_resolution()
    total += _check_references()
    return total


def main():
    from PySide6 import QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    _ = app
    try:
        n = run()
    finally:
        from mlcat.app import release_widgets
        release_widgets()  # before interpreter exit (PySide6 6.12 crash on exit)
    print(f"DATASET SELFTEST: ALL PASS ({n} groups)")


if __name__ == "__main__":
    main()
