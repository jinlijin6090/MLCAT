"""
mlcat.api.calculators
Force fields for relaxations: fairchem UMA (in-process, cached), ASE EMT (CPU,
common fcc metals; handy for tests) or any ASE calculator you pass in.

UMA weights: a local file (``checkpoint=`` or ``<models_dir>/<model>.pt``) is
preferred (offline) and loaded with fairchem's ``load_predict_unit`` as in the
GUI; otherwise the named model is downloaded from the gated facebook/UMA
Hugging Face repository through the GUI's loader (``mlcat.core.optimizer``).
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field

from mlcat.constants import DEFAULT_TASK, DEFAULT_UMA_MODEL, DEPRECATED_UMA_MODELS
from mlcat.core import optimizer as OPT

_LOCK = threading.RLock()
_CKPT_CACHE: dict[tuple, object] = {}       # explicit checkpoint files


class ForceFieldUnavailable(RuntimeError):
    """The requested force field cannot be loaded (no fairchem, no weights, ...)."""


def release_models() -> None:
    """Drop cached UMA models and free GPU memory."""
    _CKPT_CACHE.clear()
    OPT.release_models()


@dataclass
class ForceField:
    """Which force field relaxes slabs and bulks.

    backend    : "uma" (fairchem UMA, default), "emt" (ASE EMT) or "custom"
                 (``calculator`` is used as given).
    model      : UMA checkpoint name, e.g. "uma-s-1p1" (paper default).
    task       : UMA task head: "oc20" (paper, slabs), "omat", "omol", ...
    device     : None/"auto" (CUDA if available), "cuda" or "cpu".
    models_dir : folder holding "<model>.pt" (offline). Default: $MLCAT_MODELS_DIR.
    checkpoint : explicit path to a UMA .pt file (overrides the models_dir lookup).
    calculator : an ASE calculator, used when backend == "custom".
    name       : label for a custom calculator (default "custom").
    """
    backend: str = "uma"
    model: str = DEFAULT_UMA_MODEL
    task: str = DEFAULT_TASK
    device: str | None = None
    models_dir: str | None = None
    checkpoint: str | None = None
    calculator: object | None = field(default=None, repr=False)
    name: str | None = None

    def __post_init__(self):
        self.backend = (self.backend or "uma").lower()
        if self.backend == "mlff":
            self.backend = "uma"
        if self.calculator is not None and self.backend == "uma":
            self.backend = "custom"
        if self.backend not in ("uma", "emt", "custom"):
            raise ValueError(f"backend must be 'uma', 'emt' or 'custom', not {self.backend!r} "
                             f"(MACE / xTB / OCP: wrap them as an ASE calculator, "
                             f"ForceField('custom', calculator=..., name=...))")
        if self.backend == "custom" and self.calculator is None:
            raise ValueError("backend='custom' needs calculator=<ASE calculator>")
        self.model = DEPRECATED_UMA_MODELS.get(self.model, self.model)
        d = str(self.device or "auto").strip().lower()
        self.device = d if d in ("cuda", "cpu") else None

    # ── naming (the GUI's force-field labels) ──
    @property
    def label(self) -> str:
        """Force-field name stored with every result; surface energies never
        combine results with different labels. An explicit checkpoint file is
        named ``uma:<file>#<hash of its path>/<task>`` so fine-tuned weights are
        never taken for the stock model."""
        if self.backend == "uma":
            if self.checkpoint:
                import hashlib
                norm = os.path.normcase(os.path.abspath(self.checkpoint))
                tag = hashlib.sha1(norm.encode("utf-8", "surrogatepass")).hexdigest()[:6]
                return f"uma:{os.path.basename(self.checkpoint)}#{tag}/{self.task}"
            return f"{self.model}/{self.task}"
        if self.backend == "emt":
            return "emt"
        return self.name or "custom"

    @property
    def model_name(self) -> str:
        if self.backend == "uma":
            return self.checkpoint or self.model
        return self.name or self.backend

    @property
    def task_name(self) -> str:
        return self.task if self.backend == "uma" else "-"

    # ── calculator ──
    def _models_dir(self) -> str:
        return self.models_dir or os.environ.get("MLCAT_MODELS_DIR", "")

    def resolved_checkpoint(self) -> str | None:
        """The local .pt file that will be loaded, or None (download)."""
        if self.checkpoint:
            if not os.path.isfile(self.checkpoint):
                raise ForceFieldUnavailable(f"UMA checkpoint not found: {self.checkpoint}")
            return self.checkpoint
        d = self._models_dir()
        cand = os.path.join(d, f"{self.model}.pt") if d else ""
        return cand if cand and os.path.isfile(cand) else None

    def get_calculator(self):
        """ASE calculator for this force field (UMA ones are cached per process)."""
        if self.backend == "emt":
            from ase.calculators.emt import EMT
            return EMT()
        if self.backend == "custom":
            return self.calculator
        with _LOCK:
            try:
                ckpt = self.resolved_checkpoint()
                if ckpt:            # a local file: cached by its path (two folders
                    return self._from_checkpoint(ckpt)   # never share weights)
                # download by name through the GUI's loader
                OPT.set_models_dir(self._models_dir())
                OPT.set_device(self.device or "auto")
                return OPT._get_calculator(self.model, self.task)
            except ImportError as e:
                raise ForceFieldUnavailable(
                    "fairchem-core >= 2.x is required for UMA (from the mlcat source "
                    "folder: pip install \".[uma]\").") from e
            except ForceFieldUnavailable:
                raise
            except RuntimeError as e:
                raise ForceFieldUnavailable(
                    f"{e} (Python API / command line: put '{self.model}.pt' in a folder "
                    f"and pass ForceField(models_dir=...) / --models-dir, or set "
                    f"MLCAT_MODELS_DIR.)") from e

    def _from_checkpoint(self, ckpt):
        key = (os.path.normcase(os.path.abspath(ckpt)), self.task, self.device)
        if key not in _CKPT_CACHE:
            from fairchem.core import pretrained_mlip
            try:
                from fairchem.core import FAIRChemCalculator
            except ImportError:
                from fairchem.core.units.mlip_unit import FAIRChemCalculator
            dev = {"device": self.device} if self.device else {}
            pred = pretrained_mlip.load_predict_unit(ckpt, **dev)
            _CKPT_CACHE[key] = OPT._serialise_calls(FAIRChemCalculator(pred, task_name=self.task))
        return _CKPT_CACHE[key]

    def check(self) -> str | None:
        """None when the force field can be used, else the reason it cannot."""
        try:
            self.get_calculator()
        except Exception as e:
            return str(e) or type(e).__name__
        return None


def uma_available(model: str = DEFAULT_UMA_MODEL, models_dir: str | None = None) -> bool:
    """True when fairchem is importable and a local '<model>.pt' exists
    (no network access is attempted)."""
    try:
        import fairchem.core  # noqa: F401
    except Exception:
        return False
    try:
        return ForceField("uma", model=model, models_dir=models_dir).resolved_checkpoint() is not None
    except Exception:
        return False
