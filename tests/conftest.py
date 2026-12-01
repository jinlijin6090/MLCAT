import importlib.util
import os
import sys
import warnings

import pytest

warnings.filterwarnings("ignore")

# in a source checkout, test THIS checkout (even if another mlcat is installed);
# a copied tests/ folder without the package next to it tests the installed one
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.isfile(os.path.join(_ROOT, "mlcat", "__init__.py")):
    sys.path.insert(0, _ROOT)

HAS_QT = importlib.util.find_spec("PySide6") is not None


def subprocess_env(tmp_home=None):
    """Environment whose PYTHONPATH finds the SAME mlcat the tests import
    (installed wheel or source checkout); Qt offscreen; settings in a temp dir."""
    import mlcat
    root = os.path.dirname(os.path.dirname(os.path.abspath(mlcat.__file__)))
    env = dict(os.environ)
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["PYTHONIOENCODING"] = "utf-8"          # tests decode child output as UTF-8
    env.setdefault("HF_HUB_OFFLINE", "1")
    if tmp_home is not None:
        env["MLCAT_HOME"] = str(tmp_home)
    return env


def models_dir():
    """Folder with local UMA checkpoints (``MLCAT_MODELS_DIR``); the real-UMA
    tests run only when it holds ``uma-s-1p1.pt``."""
    d = os.environ.get("MLCAT_MODELS_DIR", "")
    return d if d and os.path.isdir(d) else None


@pytest.fixture(scope="session")
def cu_bulk():
    import mlcat as mp
    return mp.load_bulk("Cu")


@pytest.fixture(scope="session")
def inpd_bulk():
    import mlcat as mp
    return mp.load_bulk("InPd")


@pytest.fixture(scope="session")
def emt():
    import mlcat as mp
    return mp.ForceField("emt")


@pytest.fixture(scope="session")
def emt_workflow(cu_bulk, emt):
    """Cu (100)/(111)/(110) at 3 thicknesses, relaxed with EMT, all 3 methods."""
    import mlcat as mp
    wf = mp.SurfaceEnergyWorkflow(cu_bulk, ff=emt, millers=[(1, 0, 0), (1, 1, 1), (1, 1, 0)],
                                  thicknesses=(8, 12, 16))
    wf.run(methods=(1, 2, 3), reference_kw={"source": "ase", "relax_cell": True})
    return wf
