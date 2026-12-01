"""The desktop app (offscreen Qt): its own self-tests, and the Python API giving
exactly the GUI's Method 1/2/3 and Wulff numbers. Skipped without PySide6."""
import json
import os
import subprocess
import sys

import pytest

from conftest import HAS_QT, subprocess_env

pytestmark = [pytest.mark.gui, pytest.mark.skipif(not HAS_QT, reason="PySide6 not installed")]


def _py(args, tmp_path, timeout=1200):
    return subprocess.run([sys.executable, *args], env=subprocess_env(tmp_path / "home"),
                          cwd=tmp_path, capture_output=True, encoding="utf-8", errors="replace", timeout=timeout)


def test_gui_selftest(tmp_path):
    p = _py(["-m", "mlcat", "--selftest"], tmp_path)
    assert p.returncode == 0, p.stderr[-3000:]
    assert "self-test: window built OK" in p.stdout


def test_gui_dataset_selftest(tmp_path):
    p = _py(["-m", "mlcat.tools.dataset_selftest"], tmp_path)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]


def test_gui_integration_smoke(tmp_path):
    """Both pages driven end to end with EMT relaxations (CPU)."""
    p = _py(["-m", "mlcat.tools.integration_smoke"], tmp_path)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]


@pytest.mark.uma
def test_gui_uma_headless_run(tmp_path):
    """The app's own UMA smoke test (mlcat.tools.headless_test); needs local weights."""
    from conftest import models_dir
    import mlcat
    md = models_dir()
    if not mlcat.uma_available(models_dir=md):
        pytest.skip("fairchem-core or local uma-s-1p1.pt not available (set MLCAT_MODELS_DIR)")
    env = subprocess_env(tmp_path / "home")
    env["MLCAT_MODELS_DIR"] = md
    p = subprocess.run([sys.executable, "-m", "mlcat.tools.headless_test"], env=env,
                       cwd=tmp_path, capture_output=True, encoding="utf-8", errors="replace", timeout=1800)
    assert p.returncode == 0 and "HEADLESS E2E: ALL PASS" in p.stdout, \
        p.stdout[-3000:] + p.stderr[-3000:]


def test_api_equals_gui_tabs(tmp_path):
    out = tmp_path / "cmp.json"
    p = _py([os.path.join(os.path.dirname(__file__), "_gui_compare.py"), str(out)], tmp_path)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-4000:]
    d = json.loads(out.read_text(encoding="utf-8"))
    for k in ("method1", "method2", "method3"):
        gui, api = d["gui"][k], d["api"][k]
        assert len(gui) == len(api) > 0, k
        for g, a in zip(gui, api):
            assert g[:4] == a[:4] and g[5] == a[5], (k, g, a)
            assert g[4] == pytest.approx(a[4], abs=1e-12), (k, g, a)
    assert any(not row[5] for row in d["api"]["method1"])      # the unconverged slab
    assert d["wulff_gui"] == d["wulff_api"]
