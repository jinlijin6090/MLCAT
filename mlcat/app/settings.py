"""
settings.py
Persisted application settings (model, task, optimisation params, paths, MP key).

Stored as JSON in ``<MLCAT_HOME>/config/settings.json`` when the ``MLCAT_HOME``
environment variable is set, otherwise in the per-user config directory:
  Windows : %APPDATA%\\SurfaceEnergyDesktop\\settings.json
  Linux   : ~/.config/SurfaceEnergyDesktop/settings.json
  macOS   : ~/Library/Application Support/SurfaceEnergyDesktop/settings.json
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, asdict, field
from pathlib import Path

# The UMA checkpoints offered in the UI (fairchem pretrained-model registry names)
# and the default "uma-s-1p1" (the model used in the paper's Methods) are defined
# once in mlcat.constants and shared with the core.
from mlcat.constants import DEFAULT_UMA_MODEL, DEPRECATED_UMA_MODELS, UMA_MODELS  # noqa: F401


def _config_dir() -> Path:
    """Where settings.json lives.

    If ``MLCAT_HOME`` is set (the self-contained install root, e.g. the project
    folder) config is kept *inside* it at ``<MLCAT_HOME>/config`` so the whole
    app is portable and leaves no trace elsewhere. Otherwise fall back to the
    per-user OS config location.
    """
    home = os.environ.get("MLCAT_HOME")
    if home:
        d = Path(home) / "config"
    elif os.name == "nt":
        d = Path(os.environ.get("APPDATA", str(Path.home()))) / "SurfaceEnergyDesktop"
    elif sys.platform == "darwin":
        d = Path.home() / "Library" / "Application Support" / "SurfaceEnergyDesktop"
    else:
        d = Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config"))) / "SurfaceEnergyDesktop"
    d.mkdir(parents=True, exist_ok=True)
    return d


TASKS = ["oc20", "omat", "omol", "odac"]
BACKENDS = ["uma", "emt", "mace", "xtb", "ocp"]

# Pretrained MACE foundation models the user can pick (the identifier is passed
# straight to mace_mp(model=...), except "off-*" which uses mace_off for the
# MACE-OFF organic force field). All auto-download to ~/.cache/mace on first use.
#   small/medium/large      -> MACE-MP-0   (inorganic, MPtrj)
#   *-0b3                    -> MACE-MP-0b3 (improved MP-0)
#   medium-mpa-0            -> MACE-MPA-0   (MPtrj + Alexandria, more accurate)
#   medium-omat-0          -> MACE-OMAT-0  (OMat24, strong for solids)
#   off-small/medium/large  -> MACE-OFF23  (organic / molecular chemistry)
MACE_MODELS = [
    "small", "medium", "large",
    "small-0b3", "medium-0b3",
    "medium-mpa-0", "medium-omat-0",
    "off-small", "off-medium", "off-large",
]
#: xTB (tblite) methods. GFN1 converges many metals that GFN2 cannot.
XTB_METHODS = ["GFN2-xTB", "GFN1-xTB", "IPEA1-xTB"]

#: human-readable description of each model family (shown in Settings as a hint)
MACE_MODEL_HELP = (
    "small/medium/large = MACE-MP-0 (inorganic) · *-0b3 = improved MP-0 · "
    "medium-mpa-0 = MACE-MPA-0 (MPtrj+Alexandria) · medium-omat-0 = MACE-OMAT-0 "
    "(OMat24) · off-* = MACE-OFF23 (organic). Auto-downloads to ~/.cache/mace. "
    "You may also type a local .model path or a Hugging Face id."
)

_NOTIFIED: set = set()      # archived model names already reported on stderr
_LOAD_ERROR: str | None = None   # why settings.json was set aside (this process)


@dataclass
class Settings:
    # MLFF
    backend: str = "uma"           # uma | emt | mace | xtb | ocp
    model_name: str = DEFAULT_UMA_MODEL
    task_name: str = "oc20"
    fmax: float = 0.05
    max_steps: int = 300
    device: str = "auto"           # auto | cuda | cpu

    # external (subprocess) backends
    mace_model: str = "medium"     # MACE foundation model id (see MACE_MODELS)
    mace_device: str = "cpu"       # cpu | cuda  (mlcat_mace torch must support cuda)
    mace_env: str = "mlcat_mace"   # conda env with mace-torch
    xtb_method: str = "GFN2-xTB"
    xtb_etemp: float = 1000.0      # Fermi smearing temp (K) — needed for metals
    xtb_maxiter: int = 500         # max SCF iterations
    xtb_env: str = "mlcat_xtb"     # conda env with tblite

    # OCP checkpoint backend (optional)
    ocp_checkpoint: str = ""
    ocp_env: str = "fairchem_old_OCP"

    # Materials Project
    mp_api_key: str = ""

    # Local folder of UMA checkpoints (offline use). If set and it contains
    # "<model_name>.pt", that file is used instead of downloading.
    models_dir: str = ""

    # UI / misc
    theme: str = "light"           # light | dark
    last_dir: str = field(default_factory=lambda: str(Path.home()))

    # 3-D viewer per-element appearance overrides (persisted)
    element_colors: dict = field(default_factory=dict)   # {symbol: "#rrggbb"}
    element_radius: dict = field(default_factory=dict)    # {symbol: scale float}

    @classmethod
    def path(cls) -> Path:
        return _config_dir() / "settings.json"

    @classmethod
    def load(cls) -> "Settings":
        """Settings from settings.json (defaults when there is none).

        The file may carry a byte-order mark (Notepad "UTF-8 with BOM", PowerShell
        5 ``-Encoding utf8`` or UTF-16). A value of the wrong type is replaced by
        its default.
        A file that cannot be read at all is renamed to ``settings.json.bak``
        (never silently overwritten by the next save) and the defaults are used;
        ``load_error`` then says so (shown in the status bar).
        """
        p = cls.path()
        if not p.exists():
            obj = cls()
            if _LOAD_ERROR:            # set aside earlier in this process
                obj.load_error = _LOAD_ERROR
            return obj
        try:
            raw = p.read_bytes()
            # UTF-8 with or without a BOM; UTF-16 with a BOM (PowerShell 5 Out-File)
            text = (raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff")
                    else raw.decode("utf-8-sig"))
            data = json.loads(text)
            if not isinstance(data, dict):
                raise ValueError("the file does not contain a JSON object")
        except Exception as e:
            return cls._unreadable(p, e)
        known, bad = cls._typed_fields(data)
        obj = cls(**known)
        if bad:
            print(f"mlcat: ignored invalid value(s) in {p} for: {', '.join(bad)} "
                  "(defaults used).", file=sys.stderr)
        # warn if a secret is persisted on disk while an env key is also set
        # (env wins at runtime; the next save() blanks the on-disk key).
        if os.environ.get("MLCAT_MP_API_KEY", "").strip() and str(obj.mp_api_key).strip():
            print("mlcat: MLCAT_MP_API_KEY is set; the mp_api_key persisted in "
                  f"{p} is ignored and will be cleared on next save.",
                  file=sys.stderr)
        obj._migrate()
        return obj

    @classmethod
    def _typed_fields(cls, data: dict):
        """(known fields with a value of the default's type, names of the others)."""
        defaults = cls()
        known, bad = {}, []
        for k, v in data.items():
            if k not in cls.__dataclass_fields__:
                continue
            d = getattr(defaults, k)
            if isinstance(d, bool):
                ok = isinstance(v, bool)
            elif isinstance(d, float):
                ok = isinstance(v, (int, float)) and not isinstance(v, bool)
                v = float(v) if ok else v
            elif isinstance(d, int):
                ok = ((isinstance(v, int) and not isinstance(v, bool))
                      or (isinstance(v, float) and v.is_integer()))
                v = int(v) if ok else v
            elif isinstance(d, str):
                ok = isinstance(v, str)
            elif isinstance(d, dict):
                ok = isinstance(v, dict)
            else:
                ok = True
            if ok:
                known[k] = v
            else:
                bad.append(k)
        return known, bad

    @classmethod
    def _unreadable(cls, p: Path, exc: Exception) -> "Settings":
        """Set an unreadable settings file aside and fall back to the defaults."""
        global _LOAD_ERROR
        bak = p.with_name(p.name + ".bak")
        if bak.exists():                   # never overwrite an earlier backup
            import time
            bak = p.with_name(f"{p.name}.{time.strftime('%Y%m%d-%H%M%S')}.bak")
        try:
            os.replace(p, bak)
            kept = f"it was renamed to {bak.name}"
        except OSError:
            kept = "it could not be renamed and will be overwritten on the next save"
        obj = cls()
        detail = str(exc).splitlines()[0] if str(exc) else ""
        obj.load_error = _LOAD_ERROR = (
            f"{p} could not be read ({type(exc).__name__}: {detail}); {kept} and the "
            f"default settings are used.")
        print(f"mlcat: {obj.load_error}", file=sys.stderr)
        return obj

    def _migrate(self) -> None:
        """Repair values persisted by pre-release builds.

        * an archived UMA checkpoint (``uma-s-1``: superseded, known extensivity
          bug, no longer in fairchem's registry) -> the release default; the old
          name is kept in ``migrated_model_from`` so the GUI can say so once;
        * ``last_dir`` pointing at a file (older builds stored the loaded
          structure's path) -> its folder.
        """
        new = DEPRECATED_UMA_MODELS.get(str(self.model_name or "").strip())
        if new:
            if self.model_name not in _NOTIFIED:          # say it once per process
                _NOTIFIED.add(self.model_name)
                print(f"mlcat: UMA model '{self.model_name}' is archived; using '{new}' "
                      "instead.", file=sys.stderr)
            self.migrated_model_from = self.model_name
            self.model_name = new
        try:
            if self.last_dir and os.path.isfile(self.last_dir):
                self.last_dir = os.path.dirname(self.last_dir)
        except Exception:
            pass

    def save(self) -> None:
        try:
            data = asdict(self)
            # when the MP key is supplied via the environment, never write it to
            # disk — keeps the secret out of the persisted workspace config
            if os.environ.get("MLCAT_MP_API_KEY", "").strip():
                data["mp_api_key"] = ""
            self.path().write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception:
            pass

    def resolved_models_dir(self) -> str:
        """Folder with local ``<model>.pt`` UMA checkpoints (offline use).

        Priority: explicit setting → ``MLCAT_MODELS_DIR`` env →
        ``<MLCAT_HOME>/model_bundle/models`` if it exists → "".
        """
        if self.models_dir:
            return self.models_dir
        env = os.environ.get("MLCAT_MODELS_DIR")
        if env:
            return env
        home = os.environ.get("MLCAT_HOME")
        if home:
            cand = Path(home) / "model_bundle" / "models"
            if cand.exists():
                return str(cand)
        return ""

    def resolved_mp_api_key(self) -> str:
        """Materials Project API key, preferring the ``MLCAT_MP_API_KEY`` env var.

        Lets a shared/dev workspace keep ``mp_api_key=""`` in config and supply the
        secret via the environment instead, so the key is never persisted to disk.
        """
        return os.environ.get("MLCAT_MP_API_KEY", "").strip() or self.mp_api_key

    def resolved_device(self) -> str:
        """Resolve 'auto' to cuda if available, else cpu."""
        if self.device != "auto":
            return self.device
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
