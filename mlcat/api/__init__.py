"""
mlcat.api — the surface-energy workflow as a Python API (no GUI, no Qt).

    bulk → slabs → relaxation (fairchem UMA / EMT / any ASE calculator, or DFT
    inputs + imported energies) → μ° / bulk references → γ by the paper's three
    methods → Wulff construction

It is built on ``mlcat.core`` — the same code the desktop app runs — and
reproduces the app's Energies / Wulff tabs
(``tests/test_gui_app.py::test_api_equals_gui_tabs``).
Every name here is also available as ``mlcat.<name>``::

    import mlcat
    wf = mlcat.SurfaceEnergyWorkflow("Cu", ff=mlcat.ForceField("uma", device="cpu"),
                                     millers=[(1, 0, 0), (1, 1, 1)], thicknesses=(8, 12, 16))
    wf.run(methods=(1, 2, 3))
    print(wf.wulff.summary())
"""
from mlcat.constants import DEFAULT_UMA_MODEL, UMA_MODELS  # noqa: F401
from mlcat.core.surface_energy import EV_ANG2_TO_J_M2, SurfaceEnergyResult  # noqa: F401
from mlcat.core.surface_generator import (Z_ALONG_C, Z_ALONG_NORMAL,  # noqa: F401
                                          enumerate_miller_indices, generate_slab_series,
                                          generate_slabs, parse_miller_string)

from .calculators import ForceField, ForceFieldUnavailable, release_models, uma_available  # noqa: F401
from .structures import example_path, load_bulk, structure_info  # noqa: F401
from .relax import (relax_bulk, relax_slab, relax_slabs, slab_area,  # noqa: F401
                    slab_result_from_energy, slab_result_from_file)
from .references import (References, compute_references, elemental_structures,  # noqa: F401
                         stoich_of)
from .methods import (SurfaceEnergyTable, method1, method2, method3,  # noqa: F401
                      surface_energies)
from .wulff import WulffResult, build_wulff  # noqa: F401
from .dft import write_vasp_bulk_inputs, write_vasp_inputs  # noqa: F401
from .workflow import SurfaceEnergyWorkflow  # noqa: F401

__all__ = [
    "DEFAULT_UMA_MODEL", "UMA_MODELS", "EV_ANG2_TO_J_M2", "SurfaceEnergyResult",
    "Z_ALONG_C", "Z_ALONG_NORMAL", "enumerate_miller_indices", "generate_slab_series",
    "generate_slabs", "parse_miller_string", "ForceField", "ForceFieldUnavailable",
    "release_models", "uma_available", "example_path", "load_bulk", "structure_info",
    "relax_bulk", "relax_slab", "relax_slabs", "slab_area", "slab_result_from_energy",
    "slab_result_from_file", "References", "compute_references", "elemental_structures",
    "stoich_of", "SurfaceEnergyTable", "method1", "method2", "method3",
    "surface_energies", "WulffResult", "build_wulff", "write_vasp_bulk_inputs",
    "write_vasp_inputs", "SurfaceEnergyWorkflow",
]
