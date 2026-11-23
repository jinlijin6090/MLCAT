"""mlcat — surface energy & Wulff construction with machine-learning potentials.

Implements the workflow of "Leveraging Pretrained Machine Learning Models for
Surface Energy Prediction and Wulff Construction of Intermetallic Nanoparticles"
(J. Li, G. Sly, M. J. Janik, Penn State), in two ways on one shared core:

  * a desktop application (PySide6; from the source folder ``pip install ".[gui]"``):
      Surface Energy  slab generation, MLFF relaxation (fairchem UMA by default),
                      surface energy by three methods, Wulff construction
      DFT Dataset     parse DFT calculations and benchmark MLFF energies/forces
                      directly against DFT (MAE/RMSE, force direction, parity)
  * a Python API and command line without any GUI dependency (``mlcat.api``,
    also importable as ``mlcat.<name>``; ``mlcat run …`` on the command line).

``mlcat`` / ``python -m mlcat`` with no command opens the GUI; ``mlcat --help``
lists the command-line tools.
"""

__version__ = "1.0.0"


def __getattr__(name):
    """Lazy access to the Python API (``mlcat.SurfaceEnergyWorkflow`` etc.), so
    ``import mlcat`` itself stays light and never imports Qt."""
    if name.startswith("__"):
        raise AttributeError(name)
    import importlib
    api = importlib.import_module("mlcat.api")
    if name == "api":
        return api
    if name in api.__all__:
        return getattr(api, name)
    raise AttributeError(f"module 'mlcat' has no attribute {name!r}")


def __dir__():
    import importlib
    return sorted(set(globals()) | set(importlib.import_module("mlcat.api").__all__))
