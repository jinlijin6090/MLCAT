"""Constants shared by the GUI and the core (no heavy imports)."""

#: Default UMA checkpoint: the model used in the paper's Methods.
DEFAULT_UMA_MODEL = "uma-s-1p1"

#: UMA checkpoints offered in the UI (names in fairchem-core's pretrained-model
#: registry). A checkpoint is loaded from "<models folder>/<name>.pt" when that
#: file exists, otherwise it is downloaded from the gated facebook/UMA Hugging
#: Face repository.
UMA_MODELS = ["uma-s-1p1", "uma-s-1p2", "uma-m-1p1"]

#: Archived checkpoint names that settings files from pre-release builds may
#: still contain, mapped to the checkpoint this release uses instead.
DEPRECATED_UMA_MODELS = {"uma-s-1": DEFAULT_UMA_MODEL}

#: Defaults of the Python API (mlcat.api), taken from the GUI's Settings,
#: Surfaces tab (vacuum, relax z, and its thickness-series field) and Energies
#: tab. (The GUI's Surfaces tab starts with a single 15 Å slab and the series
#: unticked; the API defaults to the series, which Method 3 needs.)
DEFAULT_TASK = "oc20"
DEFAULT_FMAX = 0.05
DEFAULT_STEPS = 300
DEFAULT_THICKNESSES = (10.0, 14.0, 18.0, 22.0)
DEFAULT_VACUUM = 15.0
DEFAULT_Z_CUTOFF = 4.0
DEFAULT_METHOD3_MIN_R2 = 0.90
