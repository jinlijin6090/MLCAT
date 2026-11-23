"""
optimizer.py
Structure optimization backends: in-process MLFF (fairchem 2.x UMA) and EMT,
external MACE / xTB / OCP (sibling conda envs, run as subprocesses), and DFT
(VASP input-file generation).
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import zipfile
from pathlib import Path
from typing import Callable

from pymatgen.io.ase import AseAtomsAdaptor

from mlcat.constants import DEFAULT_UMA_MODEL


# ─────────────────────────────────────────────────────────────────────────────
# MLFF relaxation using fairchem 2.x
# ─────────────────────────────────────────────────────────────────────────────

# Module-level caches: avoids reloading model weights and re-building calculators
_PREDICTOR_CACHE: dict[tuple, object] = {}   # key: (model_name, device)
_CALCULATOR_CACHE: dict[tuple, object] = {}  # key: (model_name, task_name, device)

# A cached calculator is shared by every tab and background thread. An ASE
# calculator keeps per-call state (the last atoms and results), so two threads
# using it at the same time could hand one structure the other's energy. Every
# energy/force request on a cached UMA calculator is therefore serialised.
_CALC_LOCK = threading.RLock()


def _serialise_calls(calc):
    """Make ``calc.get_property`` (behind get_potential_energy / get_forces)
    hold ``_CALC_LOCK`` for the whole check-state + calculate + read cycle."""
    unlocked = calc.get_property

    def get_property(name, atoms=None, allow_calculation=True):
        with _CALC_LOCK:
            return unlocked(name, atoms=atoms, allow_calculation=allow_calculation)

    calc.get_property = get_property
    return calc

# Optional local checkpoint folder (offline use). If it contains
# "<model_name>.pt", that file is loaded instead of downloading from HuggingFace.
_MODELS_DIR: str = os.environ.get("MLCAT_MODELS_DIR", "")

# Torch device for the in-process UMA model: None = fairchem's default
# (CUDA if available, else CPU); "cuda" / "cpu" force it (Settings -> Device).
_DEVICE: str | None = None


def set_models_dir(path: str | None) -> None:
    """Point the loader at a local folder of UMA ``<model>.pt`` checkpoints (offline use)."""
    global _MODELS_DIR
    _MODELS_DIR = path or ""


def set_device(device: str | None) -> None:
    """Select the torch device for UMA: 'auto' (default), 'cuda' or 'cpu'.

    Models already loaded on another device are released, so a change in
    Settings takes effect on the next calculation and memory is not held twice.
    """
    global _DEVICE
    d = str(device or "auto").strip().lower()
    new = d if d in ("cuda", "cpu") else None
    if new != _DEVICE:
        _DEVICE = new
        if _PREDICTOR_CACHE or _CALCULATOR_CACHE:   # never import torch needlessly
            release_models()


def _local_checkpoint(model_name: str) -> str | None:
    if _MODELS_DIR:
        cand = os.path.join(_MODELS_DIR, f"{model_name}.pt")
        if os.path.exists(cand):
            return cand
    return None


_HF_ACCESS_HINT = (
    "UMA weights are gated on Hugging Face: request access to the facebook/UMA "
    "repository (https://huggingface.co/facebook/UMA), accept the FAIR Chemistry "
    "License, then log in once with `hf auth login` (or the older "
    "`huggingface-cli login`). Alternatively put '<model>.pt' in a local folder and "
    "select it in Settings -> Models folder (or set MLCAT_MODELS_DIR).")


def _is_download_error(exc: BaseException) -> bool:
    """True if ``exc`` looks like a Hugging Face / network download failure
    (gated repo, missing token, offline, HTTP error) rather than a model bug."""
    for e in (exc, getattr(exc, "__cause__", None), getattr(exc, "__context__", None)):
        if e is None:
            continue
        mod = type(e).__module__ or ""
        name = type(e).__name__
        if mod.startswith(("huggingface_hub", "requests", "httpx", "urllib3")):
            return True
        if name in ("GatedRepoError", "RepositoryNotFoundError", "LocalEntryNotFoundError",
                    "HfHubHTTPError", "OfflineModeIsEnabled", "ConnectionError",
                    "ConnectTimeout", "ReadTimeout"):
            return True
    return False


def _get_predictor(model_name: str):
    """Load (or return cached) fairchem predict unit for the given model.

    Prefers a local checkpoint ``<models folder>/<model_name>.pt`` (offline) when
    available, else downloads the named model from Hugging Face into the
    fairchem cache (needs access to the gated facebook/UMA repo).
    """
    key = (model_name, _DEVICE)
    if key not in _PREDICTOR_CACHE:
        from fairchem.core import pretrained_mlip
        dev = {"device": _DEVICE} if _DEVICE else {}
        local = _local_checkpoint(model_name)
        if local:
            _PREDICTOR_CACHE[key] = pretrained_mlip.load_predict_unit(local, **dev)
        else:
            try:
                _PREDICTOR_CACHE[key] = pretrained_mlip.get_predict_unit(model_name, **dev)
            except KeyError as e:
                # model name not in this fairchem version's registry AND no local
                # <name>.pt -> give a clear, actionable message instead of a raw
                # KeyError.
                avail = ""
                try:
                    from fairchem.core.calculate.pretrained_mlip import _MODEL_CKPTS
                    avail = ", ".join(sorted(_MODEL_CKPTS.checkpoints))
                except Exception:
                    pass
                raise RuntimeError(
                    f"Model '{model_name}' is not available: no local checkpoint "
                    f"'{model_name}.pt' was found in the models folder "
                    f"({_MODELS_DIR or 'not set'}), and it is not in this fairchem "
                    f"build's registry."
                    + (f" Available: {avail}." if avail else "")
                    + " Pick an available model in Settings, or put the .pt file in "
                    "the models folder.") from e
            except Exception as e:
                if not _is_download_error(e):
                    raise
                # the actionable part first; the (often long) library detail last,
                # so a shortened message still says what to do
                detail = f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"
                if len(detail) > 160:
                    detail = detail[:159] + "…"
                raise RuntimeError(
                    f"Could not download UMA model '{model_name}' from Hugging Face, and "
                    f"there is no '{model_name}.pt' in the models folder "
                    f"({_MODELS_DIR or 'not set'}). " + _HF_ACCESS_HINT
                    + f" [{detail}]") from e
    return _PREDICTOR_CACHE[key]


def _get_calculator(model_name: str, task_name: str):
    """Return a cached FAIRChemCalculator for (model_name, task_name) on the
    current device."""
    key = (model_name, task_name, _DEVICE)
    if key not in _CALCULATOR_CACHE:
        # FAIRChemCalculator moved across fairchem 2.x releases. The canonical
        # location (and what the standalone scripts use) is fairchem.core;
        # fall back to the older mlip_unit path for early 2.x installs.
        try:
            from fairchem.core import FAIRChemCalculator
        except ImportError:
            from fairchem.core.units.mlip_unit import FAIRChemCalculator
        _CALCULATOR_CACHE[key] = _serialise_calls(FAIRChemCalculator(
            _get_predictor(model_name), task_name=task_name
        ))
    return _CALCULATOR_CACHE[key]


def release_models() -> None:
    """Drop cached UMA predictors/calculators and free GPU memory.

    Used between models when benchmarking several models in turn, so two large
    UMA checkpoints never sit in (limited) VRAM at the same time.
    """
    _CALCULATOR_CACHE.clear()
    _PREDICTOR_CACHE.clear()
    try:
        import gc
        gc.collect()
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


# ─────────────────────────────────────────────────────────────────────────────
# Backend abstraction: in-process (UMA, EMT) + external/subprocess (MACE, xTB, OCP)
# ─────────────────────────────────────────────────────────────────────────────
IN_PROCESS_BACKENDS = ("uma", "emt")
EXTERNAL_BACKENDS = ("mace", "xtb", "ocp")
ALL_BACKENDS = ("uma", "emt", "mace", "xtb", "ocp")
BACKEND_LABELS = {
    "uma": "UMA — fairchem (GPU)",
    "emt": "EMT — ASE built-in (CPU, common metals)",
    "mace": "MACE — mace-mp (external env)",
    "xtb": "xTB — tblite GFN2 (external env)",
    "ocp": "OCP checkpoint (external env)",
}
_EXTERNAL_ENV_DEFAULT = {"mace": "mlcat_mace", "xtb": "mlcat_xtb", "ocp": "fairchem_old_OCP"}


def make_calculator(backend: str = "uma", *, model_name=DEFAULT_UMA_MODEL, task_name="oc20"):
    """Return an in-process ASE calculator for 'uma' or 'emt'.

    MACE / xTB / OCP run in a sibling conda env via subprocess (see relax_external),
    because MACE pins e3nn 0.4.4 (incompatible with fairchem's e3nn>=0.5) and
    tblite has no Windows pip wheel.
    """
    backend = (backend or "uma").lower()
    if backend in ("uma", "mlff"):
        return _get_calculator(model_name, task_name)
    if backend == "emt":
        from ase.calculators.emt import EMT
        return EMT()
    raise ValueError(f"Backend '{backend}' is not in-process; use relax_external().")


def _relax_atoms(atoms, calc, fmax, steps, progress_callback=None, should_stop=None):
    from ase.optimize import LBFGS
    atoms.calc = calc
    sc = [0]; fl = [None]

    def obs():
        sc[0] += 1
        f = atoms.get_forces()
        fl[0] = float((f ** 2).sum(axis=1).max() ** 0.5)
        if progress_callback:
            progress_callback(sc[0], fl[0])

    opt = LBFGS(atoms, logfile=None)
    opt.attach(obs, interval=1)
    converged = False
    cancelled = False
    for converged in opt.irun(fmax=fmax, steps=steps):
        if should_stop is not None and should_stop():
            cancelled = True
            break
    return bool(converged), sc[0], fl[0], cancelled


def relax_with_calc(slab_dict: dict, calc, *, label: str = "", fmax: float = 0.05,
                    steps: int = 200, progress_callback=None, should_stop=None) -> dict:
    """Relax a slab_dict with any in-process ASE calculator. Standard result dict."""
    atoms = slab_dict.get("atoms")
    if atoms is None:
        slab = slab_dict.get("slab")
        if slab is None:
            raise ValueError("slab_dict has no 'atoms' or 'slab'.")
        atoms = AseAtomsAdaptor().get_atoms(slab)
    atoms = atoms.copy()
    miller = slab_dict.get("miller", (0, 0, 0))
    lab = slab_dict.get("label", label)
    try:
        converged, nsteps, fmax_last, cancelled = _relax_atoms(
            atoms, calc, fmax, steps, progress_callback, should_stop)
    except Exception as e:
        return {"label": lab, "miller": miller, "converged": False, "energy_ev": None,
                "fmax_final": None, "atoms": atoms, "slab": None, "steps_taken": 0,
                "error": str(e)}
    # A user-cancelled relaxation is not a result: null energy + error="cancelled"
    # so the workers don't store partial energies as real data.
    if cancelled:
        return {"label": lab, "miller": miller, "converged": False, "energy_ev": None,
                "fmax_final": fmax_last, "atoms": atoms, "slab": None,
                "steps_taken": nsteps, "error": "cancelled"}
    energy = float(atoms.get_potential_energy())
    f = atoms.get_forces()
    fmax_final = float((f ** 2).sum(axis=1).max() ** 0.5)
    try:
        rel = AseAtomsAdaptor().get_structure(atoms)
    except Exception:
        rel = None
    return {"label": lab, "miller": miller, "converged": converged, "energy_ev": energy,
            "fmax_final": fmax_final, "atoms": atoms, "slab": rel,
            "steps_taken": nsteps, "error": None}


def relax_mlff(
    slab_dict: dict,
    model_name: str = DEFAULT_UMA_MODEL,
    fmax: float = 0.05,
    steps: int = 200,
    task_name: str = "oc20",
    progress_callback: Callable[[int, float], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> dict:
    """Relax a slab with a fairchem 2.x UMA model (in-process)."""
    try:
        calc = _get_calculator(model_name, task_name)
    except ImportError as e:
        raise ImportError(
            "fairchem-core >= 2.x is required for UMA relaxation. Install it in the "
            "app's Python environment (e.g. `pip install fairchem-core`, see README / "
            "environment.yml).") from e
    return relax_with_calc(slab_dict, calc, label=model_name, fmax=fmax, steps=steps,
                           progress_callback=progress_callback, should_stop=should_stop)


# ── external (subprocess) backends: MACE / xTB / OCP in a sibling conda env ───
def external_env_name(backend: str, settings=None) -> str:
    if settings is not None:
        nm = {"mace": getattr(settings, "mace_env", ""),
              "xtb": getattr(settings, "xtb_env", ""),
              "ocp": getattr(settings, "ocp_env", "")}.get(backend, "")
        if nm:
            return nm
    return _EXTERNAL_ENV_DEFAULT.get(backend, "")


def _missing_env_message(backend: str, env: str) -> str:
    return (f"The '{backend}' backend runs in its own conda environment, but env "
            f"'{env}' was not found (searched next to the running Python and in the "
            f"usual conda roots). This backend is optional: create the env (see README "
            f"-> 'Optional backends'), or enter the env name - or the full path to the "
            f"env folder / its python executable - in Settings. UMA and EMT need no "
            f"extra environment.")


def check_backend(settings) -> str | None:
    """``None`` when the force field selected in ``settings`` can be used, else a
    short reason (UMA weights not available, optional backend env missing, ...).

    For UMA this loads the model, which stays cached for the calculations that
    follow. Lets a multi-structure job fail once, early, instead of once per
    structure.
    """
    b = str(getattr(settings, "backend", "uma") or "uma").lower()
    if b in ("uma", "mlff"):
        try:
            _get_calculator(settings.model_name, settings.task_name)
        except ImportError:
            return ("fairchem-core >= 2.x is required for UMA; install it in the app's "
                    "Python environment (see README / environment.yml).")
        except Exception as e:
            return str(e) or type(e).__name__
        return None
    if b == "emt":
        return None
    if b in EXTERNAL_BACKENDS:
        env = external_env_name(b, settings)
        if _conda_env_python(env) is None:
            return _missing_env_message(b, env)
        if b == "ocp" and not str(getattr(settings, "ocp_checkpoint", "") or "").strip():
            return "no OCP checkpoint (.pt) is set (Optimize tab or Settings)."
        return None
    return f"unknown backend '{b}'."


def _subprocess_env(env_python: str) -> dict:
    """os.environ copy with the conda env's native DLL dirs prepended to PATH.

    Calling ``<env>/python.exe`` directly does NOT run conda activation, so
    conda-native packages (e.g. tblite) can't find their dependent DLLs in
    ``<env>/Library/bin``. Prepend those so the native libs load.
    """
    e = dict(os.environ)
    root = Path(env_python).parent
    extra = [str(root)]
    if os.name == "nt":
        extra += [str(root / "Library" / "bin"),
                  str(root / "Library" / "mingw-w64" / "bin"),
                  str(root / "Library" / "usr" / "bin"),
                  str(root / "Scripts")]
    e["PATH"] = os.pathsep.join(extra) + os.pathsep + e.get("PATH", "")
    return e


def _external_worker_src(backend, in_path, out_path, traj_path, fmax, steps, opts):
    return f'''
import json, traceback
import numpy as np
from ase.io import read, write
from ase.optimize import LBFGS
try:
    atoms = read({in_path!r}, format="traj")
    backend = {backend!r}
    if backend == "mace":
        _m = {opts.get("mace_model","medium")!r}
        _dev = {opts.get("mace_device","cpu")!r}
        if _m.startswith("off-") and len(_m) > 4:
            from mace.calculators import mace_off
            calc = mace_off(model=_m[4:], device=_dev, default_dtype="float64")
        else:
            from mace.calculators import mace_mp
            calc = mace_mp(model=_m, device=_dev, default_dtype="float64")
    elif backend == "xtb":
        from tblite.ase import TBLite
        # Fermi smearing + more SCF cycles needed for metallic slabs to converge.
        calc = TBLite(method={opts.get("xtb_method","GFN2-xTB")!r}, verbosity=0,
                      electronic_temperature={float(opts.get("xtb_etemp", 1000.0))!r},
                      max_iterations={int(opts.get("xtb_maxiter", 500))!r})
    elif backend == "ocp":
        from fairchem.core import OCPCalculator
        atoms.set_tags(np.ones(len(atoms), dtype=int))
        calc = OCPCalculator(checkpoint_path={opts.get("ocp_checkpoint","")!r}, cpu={bool(opts.get("cpu", True))!r})
    else:
        raise ValueError("unknown backend " + backend)
    atoms.calc = calc
    nsteps = 0; conv = True
    if {int(steps)} > 0:
        log = []
        def _l():
            f = atoms.get_forces(); log.append(float((f**2).sum(axis=1).max()**0.5))
        opt = LBFGS(atoms, logfile=None); opt.attach(_l, interval=1)
        conv = bool(opt.run(fmax={float(fmax)!r}, steps={int(steps)!r}))
        nsteps = len(log)
        write({traj_path!r}, atoms, format="traj")
    e = float(atoms.get_potential_energy()); f = atoms.get_forces()
    res = {{"converged": conv, "energy_ev": e, "forces": f.tolist(),
            "fmax_final": float((f**2).sum(axis=1).max()**0.5),
            "steps_taken": nsteps, "error": None}}
except Exception:
    res = {{"converged": False, "energy_ev": None, "fmax_final": None,
            "steps_taken": 0, "error": traceback.format_exc()}}
with open({out_path!r}, "w") as fp:
    json.dump(res, fp)
'''


def _kill_process_tree(proc) -> None:
    """Kill a subprocess AND all of its children, robustly, cross-platform.

    Calling proc.kill() alone leaves grandchildren (e.g. torch/OpenMP worker
    threads spawned by the worker) running. On Windows taskkill /T walks the
    whole tree; on POSIX we fall back to proc.kill().
    """
    if proc is None or proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                           capture_output=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception:
            pass
    try:
        proc.kill()
    except Exception:
        pass
    try:
        proc.wait(timeout=5)
    except Exception:
        pass


def relax_external(slab_dict, backend, *, settings=None, fmax=0.05, steps=200,
                   opts=None, should_stop=None) -> dict:
    """Relax in a sibling conda env via subprocess (MACE / xTB / OCP).

    The child process is launched with Popen and polled so that (a) the 2 h
    overall timeout is still enforced and (b) if ``should_stop()`` becomes True
    (worker cancelled / app closing) the whole process tree is killed promptly
    instead of leaking a long-running MACE/xTB/OCP child.
    """
    from ase.io import write as ase_write, read as ase_read
    opts = dict(opts or {})
    backend = backend.lower()
    miller = slab_dict.get("miller", (0, 0, 0))
    lab = slab_dict.get("label", "")
    atoms = slab_dict.get("atoms")
    if atoms is None and slab_dict.get("slab") is not None:
        atoms = AseAtomsAdaptor().get_atoms(slab_dict["slab"])

    def _fail(msg, a=atoms, err="error"):
        return {"label": lab, "miller": miller, "converged": False, "energy_ev": None,
                "fmax_final": None, "atoms": a, "slab": None, "steps_taken": 0,
                "error": msg}

    if atoms is None:
        return _fail("slab_dict has no atoms.")
    atoms = atoms.copy()
    env = external_env_name(backend, settings)
    py = _conda_env_python(env)
    if py is None:
        return _fail(_missing_env_message(backend, env))
    with tempfile.TemporaryDirectory() as d:
        ip = Path(d) / "in.traj"; op = Path(d) / "out.json"; tp = Path(d) / "relaxed.traj"
        ase_write(str(ip), atoms, format="traj")
        (Path(d) / "worker.py").write_text(
            _external_worker_src(backend, str(ip), str(op), str(tp), fmax, steps, opts),
            encoding="utf-8")
        import time as _time
        deadline = _time.monotonic() + 7200.0   # keep the 2 h overall timeout
        # Redirect child stdout/stderr to FILES, not PIPE: a chatty backend (MACE
        # prints a lot loading the model) would fill the ~64 KB pipe buffer and
        # block on write while proc.wait() spins forever — a deadlock. Files have
        # no such limit, and we read their tails afterwards for error messages.
        olog = Path(d) / "stdout.log"; elog = Path(d) / "stderr.log"
        try:
            ofh = open(olog, "w", encoding="utf-8", errors="replace")
            efh = open(elog, "w", encoding="utf-8", errors="replace")
            proc = subprocess.Popen([py, str(Path(d) / "worker.py")],
                                    stdout=ofh, stderr=efh, env=_subprocess_env(py))
        except Exception as ex:
            return _fail(f"Failed to launch external worker: {ex}")
        try:
            while True:                       # poll in short slices for stop/timeout
                try:
                    proc.wait(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if should_stop is not None and should_stop():
                    _kill_process_tree(proc)
                    return _fail("cancelled", err="cancelled")
                if _time.monotonic() > deadline:
                    _kill_process_tree(proc)
                    return _fail("External relaxation timed out (2 h).")
        finally:
            for _fh in (ofh, efh):
                try:
                    _fh.close()
                except Exception:
                    pass

        def _tail(pth):
            try:
                return pth.read_text(encoding="utf-8", errors="replace")[-1200:]
            except Exception:
                return ""
        if not op.exists():
            return _fail(f"External worker failed.\nSTDOUT:{_tail(olog)}\nSTDERR:{_tail(elog)}")
        res = json.loads(op.read_text())
        err = res.get("error")
        if err and backend == "xtb" and "SCF not converged" in err:
            res["error"] = (
                "xTB SCF did not converge. Semi-empirical GFN2-xTB struggles with "
                "metallic surfaces. Try: set xTB method to GFN1-xTB in Settings (it "
                "converges most metals), raise the electronic temperature, or use the "
                "UMA / MACE backend for metals.\n\n" + err)
        ra = ase_read(str(tp)) if tp.exists() else atoms
        try:
            rel = AseAtomsAdaptor().get_structure(ra)
        except Exception:
            rel = None
        return {"label": lab, "miller": miller, "converged": res["converged"],
                "energy_ev": res["energy_ev"], "fmax_final": res["fmax_final"],
                "forces": res.get("forces"), "atoms": ra, "slab": rel,
                "steps_taken": res["steps_taken"], "error": res["error"]}


#: Interaction cutoff of the UMA models (Å). A frame that is periodic in some
#: directions only is evaluated fully periodic only when its atoms are at least
#: this far from their periodic images along every non-periodic axis.
UMA_CUTOFF_ANG = 6.0


def _full_pbc_for_uma(atoms):
    """``(atoms, error)``: a frame UMA can evaluate, or the reason it cannot.

    A frame that is periodic in some directions only (e.g. a slab read from an
    extxyz file with ``pbc="T T F"``) is returned as a copy with PBC on in all
    three directions when its cell leaves a vacuum gap of at least
    ``UMA_CUTOFF_ANG`` along every non-periodic axis: fairchem refuses mixed PBC,
    and the DFT reference of such a frame (VASP) was computed fully periodic in
    the same vacuum-padded cell. Without that gap a fully periodic evaluation
    would make the atoms overlap their periodic images, so ``error`` explains why
    the frame is skipped. Fully periodic and fully non-periodic frames are
    returned unchanged.
    """
    import numpy as np
    pbc = np.asarray(atoms.get_pbc(), dtype=bool)
    if pbc.all() or not pbc.any():
        return atoms, None
    flags = " ".join("T" if p else "F" for p in pbc)
    cell = np.asarray(atoms.get_cell(), dtype=float)
    pos = np.asarray(atoms.get_positions(), dtype=float)
    for q in np.flatnonzero(~pbc):
        j, k = [i for i in range(3) if i != q]
        n = np.cross(cell[j], cell[k])
        nn = float(np.linalg.norm(n))
        if nn < 1e-8 or float(np.linalg.norm(cell[q])) < 1e-8:
            return atoms, (f"frame periodic only along some axes (pbc={flags}) without a "
                           f"full 3-D cell; UMA needs full periodicity")
        n /= nn
        spacing = abs(float(cell[q] @ n))          # distance between periodic images
        h = pos @ n
        gap = spacing - float(h.max() - h.min())
        if gap < UMA_CUTOFF_ANG:
            return atoms, (f"mixed-PBC frame (pbc={flags}) has only {gap:.1f} Å of vacuum "
                           f"along its non-periodic axis {'abc'[q]}; a fully periodic UMA "
                           f"evaluation needs at least {UMA_CUTOFF_ANG:g} Å (add vacuum or "
                           f"store the frame with full periodicity)")
    atoms = atoms.copy()
    atoms.set_pbc(True)
    return atoms, None


def singlepoint(slab_dict, settings, should_stop=None) -> dict:
    """Single-point energy + forces for any backend (used by the benchmark page).

    Returns {energy_ev: float|None, forces: np.ndarray|None, error: str|None}.
    """
    import numpy as np
    b = getattr(settings, "backend", "uma").lower()
    atoms = slab_dict.get("atoms")
    if atoms is None and slab_dict.get("slab") is not None:
        atoms = AseAtomsAdaptor().get_atoms(slab_dict["slab"])
    if atoms is None:
        return {"energy_ev": None, "forces": None, "error": "no atoms"}
    if should_stop is not None and should_stop():
        return {"energy_ev": None, "forces": None, "error": "cancelled"}
    if b in IN_PROCESS_BACKENDS:
        try:
            a = atoms
            if b in ("uma", "mlff"):
                a, why = _full_pbc_for_uma(atoms)
                if why:
                    return {"energy_ev": None, "forces": None, "error": why}
            calc = make_calculator(b, model_name=settings.model_name, task_name=settings.task_name)
            a = a.copy(); a.calc = calc
            e = float(a.get_potential_energy()); fr = np.asarray(a.get_forces())
            # a stop that arrived WHILE the calculator was running must not yield a
            # usable result: discard the energy/forces just computed
            if should_stop is not None and should_stop():
                return {"energy_ev": None, "forces": None, "error": "cancelled"}
            return {"energy_ev": e, "forces": fr, "error": None}
        except Exception as ex:
            return {"energy_ev": None, "forces": None, "error": str(ex)}
    opts = {"mace_model": getattr(settings, "mace_model", "medium"),
            "mace_device": getattr(settings, "mace_device", "cpu"),
            "xtb_method": getattr(settings, "xtb_method", "GFN2-xTB"),
            "xtb_etemp": getattr(settings, "xtb_etemp", 1000.0),
            "xtb_maxiter": getattr(settings, "xtb_maxiter", 500),
            "ocp_checkpoint": getattr(settings, "ocp_checkpoint", ""), "cpu": True}
    r = relax_external(slab_dict, b, settings=settings, fmax=0.0, steps=0, opts=opts,
                       should_stop=should_stop)
    f = r.get("forces")
    return {"energy_ev": r.get("energy_ev"),
            "forces": (np.asarray(f) if f is not None else None), "error": r.get("error")}


def relax(slab_dict, settings, *, fmax=None, steps=None,
          progress_callback=None, should_stop=None) -> dict:
    """Backend-dispatching relaxation driven by settings.backend."""
    b = getattr(settings, "backend", "uma").lower()
    fmax = settings.fmax if fmax is None else fmax
    steps = settings.max_steps if steps is None else steps
    if b in IN_PROCESS_BACKENDS:
        calc = make_calculator(b, model_name=settings.model_name, task_name=settings.task_name)
        return relax_with_calc(slab_dict, calc, label=b, fmax=fmax, steps=steps,
                               progress_callback=progress_callback, should_stop=should_stop)
    opts = {"mace_model": getattr(settings, "mace_model", "medium"),
            "mace_device": getattr(settings, "mace_device", "cpu"),
            "xtb_method": getattr(settings, "xtb_method", "GFN2-xTB"),
            "xtb_etemp": getattr(settings, "xtb_etemp", 1000.0),
            "xtb_maxiter": getattr(settings, "xtb_maxiter", 500),
            "ocp_checkpoint": getattr(settings, "ocp_checkpoint", ""),
            "cpu": True if b in ("mace", "xtb") else (settings.resolved_device() == "cpu")}
    return relax_external(slab_dict, b, settings=settings, fmax=fmax, steps=steps,
                          opts=opts, should_stop=should_stop)


def relax_bulk_with_backend(structure, settings, progress_callback=None, should_stop=None) -> dict:
    """Relax a bulk structure (positions only) with the backend in Settings.

    Used by the References tab so elemental μ° and the compound energy are all
    produced by the SAME model the user selected (UMA / EMT / MACE / xTB / OCP).
    Returns the relax_bulk_mlff-style dict (formula, energy_ev, energy_per_atom_ev,
    n_atoms, converged, fmax_final, steps_taken, atoms, error).
    """
    b = getattr(settings, "backend", "uma").lower()
    if b == "uma":
        return relax_bulk_mlff(structure, model_name=settings.model_name,
                               task_name=settings.task_name, fmax=settings.fmax,
                               steps=settings.max_steps, progress_callback=progress_callback,
                               should_stop=should_stop)
    atoms = AseAtomsAdaptor().get_atoms(structure)
    sd = {"atoms": atoms, "label": structure.formula, "miller": (0, 0, 0)}
    if b == "emt":
        from ase.calculators.emt import EMT
        r = relax_with_calc(sd, EMT(), label="emt", fmax=settings.fmax,
                            steps=settings.max_steps, progress_callback=progress_callback,
                            should_stop=should_stop)
    else:
        opts = {"mace_model": getattr(settings, "mace_model", "medium"),
                "mace_device": getattr(settings, "mace_device", "cpu"),
                "xtb_method": getattr(settings, "xtb_method", "GFN2-xTB"),
                "xtb_etemp": getattr(settings, "xtb_etemp", 1000.0),
                "xtb_maxiter": getattr(settings, "xtb_maxiter", 500),
                "ocp_checkpoint": getattr(settings, "ocp_checkpoint", ""), "cpu": True}
        r = relax_external(sd, b, settings=settings, fmax=settings.fmax,
                           steps=settings.max_steps, opts=opts, should_stop=should_stop)
    a = r.get("atoms")
    n = len(a) if a is not None else None
    e = r.get("energy_ev")
    return {"formula": (a.get_chemical_formula() if a is not None else structure.formula),
            "energy_ev": e, "energy_per_atom_ev": (e / n if (e is not None and n) else None),
            "n_atoms": n, "converged": r.get("converged"), "fmax_final": r.get("fmax_final"),
            "steps_taken": r.get("steps_taken"), "atoms": a, "error": r.get("error")}


# ─────────────────────────────────────────────────────────────────────────────
# Locating the sibling conda env of an external backend (MACE / xTB / OCP)
# ─────────────────────────────────────────────────────────────────────────────

def _conda_roots() -> list[Path]:
    """Candidate conda installation roots (each may contain ``envs/<name>``)."""
    exe = Path(sys.executable).resolve()
    roots: list[Path] = []
    if os.name == "nt":
        # <root>\envs\<cur>\python.exe  or  <root>\python.exe (base env)
        roots += [exe.parent.parent.parent, exe.parent]
    else:
        # <root>/envs/<cur>/bin/python  or  <root>/bin/python (base env)
        roots += [exe.parent.parent.parent.parent, exe.parent.parent]
    for var in ("CONDA_EXE", "MAMBA_EXE"):
        ce = os.environ.get(var)
        if ce:
            roots.append(Path(ce).resolve().parent.parent)   # <root>/Scripts|bin/conda
    mh = os.environ.get("MLCAT_HOME")
    if mh:
        roots.append(Path(mh) / "miniforge3")
    home = Path.home()
    roots += [home / "miniforge3", home / "mambaforge", home / "miniconda3",
              home / "anaconda3"]
    out, seen = [], set()
    for r in roots:
        key = os.path.normcase(str(r))
        if key not in seen:
            seen.add(key); out.append(r)
    return out


def _conda_env_python(conda_env: str) -> str | None:
    """Locate an external backend's conda-env python executable, cross-platform.

    ``conda_env`` is either an env NAME — searched as ``<root>/envs/<name>`` under
    the conda root that holds the running interpreter, ``$CONDA_EXE``'s root,
    ``$MLCAT_HOME/miniforge3`` and the usual ~/miniforge3, ~/mambaforge,
    ~/miniconda3, ~/anaconda3 — or an explicit PATH to an env folder or to its
    python executable. Returns None when nothing is found (the caller reports a
    clear error; the backend is optional).
    """
    if not conda_env or not str(conda_env).strip():
        return None
    conda_env = str(conda_env).strip()
    rel_py = Path("python.exe") if os.name == "nt" else Path("bin") / "python"
    # explicit path (absolute, or containing a path separator)
    if os.path.isabs(conda_env) or any(s in conda_env for s in ("/", "\\")):
        p = Path(os.path.expanduser(conda_env))
        if p.is_file():
            return str(p)
        if (p / rel_py).is_file():
            return str(p / rel_py)
        return None
    for root in _conda_roots():
        c = root / "envs" / conda_env / rel_py
        if c.is_file():
            return str(c)
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Bulk structure relaxation (positions only, fixed cell from MP)
# ─────────────────────────────────────────────────────────────────────────────

def relax_bulk_mlff(
    structure,
    model_name: str = DEFAULT_UMA_MODEL,
    fmax: float = 0.05,
    steps: int = 300,
    task_name: str = "omat",
    progress_callback=None,
    should_stop=None,
) -> dict:
    """
    Relax a bulk structure (positions only, fixed cell) using a fairchem 2.x UMA model.

    Parameters
    ----------
    structure         : pymatgen Structure (lattice from MP, to be used as-is)
    model_name        : UMA model name
    fmax              : Force convergence (eV/Å)
    steps             : Max steps
    task_name         : "omat" is best for bulk; "oc20" also works
    progress_callback : Optional fn(step, fmax_now)

    Returns
    -------
    dict: formula, energy_ev, energy_per_atom_ev, n_atoms, converged,
          fmax_final, steps_taken, atoms, error
    """
    from ase.optimize import LBFGS

    atoms = AseAtomsAdaptor().get_atoms(structure)
    n_atoms = len(atoms)
    formula = structure.formula

    try:
        atoms.calc = _get_calculator(model_name, task_name)
    except Exception as e:
        # model not available (gated / offline / unknown name) or fairchem missing:
        # a result with the reason, like every other failure of this function
        msg = (("fairchem-core >= 2.x is required for UMA; install it in the app's "
                "Python environment (see README / environment.yml).")
               if isinstance(e, ImportError) else (str(e) or type(e).__name__))
        return {
            "formula": formula, "energy_ev": None, "energy_per_atom_ev": None,
            "n_atoms": n_atoms, "converged": False, "fmax_final": None,
            "steps_taken": 0, "atoms": atoms, "error": msg,
        }

    step_counter = [0]
    fmax_log = [None]

    def obs():
        step_counter[0] += 1
        forces = atoms.get_forces()
        fmax_now = float((forces ** 2).sum(axis=1).max() ** 0.5)
        fmax_log[0] = fmax_now
        if progress_callback:
            progress_callback(step_counter[0], fmax_now)

    opt = LBFGS(atoms, logfile=None)
    opt.attach(obs, interval=1)

    cancelled = False
    try:
        # poll cancellation between steps (irun) instead of an uninterruptible run()
        converged = False
        for converged in opt.irun(fmax=fmax, steps=steps):
            if should_stop is not None and should_stop():
                cancelled = True
                break
        converged = bool(converged)
    except Exception as e:
        return {
            "formula": formula, "energy_ev": None, "energy_per_atom_ev": None,
            "n_atoms": n_atoms, "converged": False, "fmax_final": fmax_log[0],
            "steps_taken": step_counter[0], "atoms": atoms, "error": str(e),
        }

    # A user-cancelled relaxation is NOT a scientific result — return null energies
    # with error="cancelled" so references / formation-energy never accept it.
    if cancelled:
        return {
            "formula": formula, "energy_ev": None, "energy_per_atom_ev": None,
            "n_atoms": n_atoms, "converged": False, "fmax_final": fmax_log[0],
            "steps_taken": step_counter[0], "atoms": atoms, "error": "cancelled",
        }

    energy = float(atoms.get_potential_energy())
    forces = atoms.get_forces()
    fmax_final = float((forces ** 2).sum(axis=1).max() ** 0.5)

    return {
        "formula": formula,
        "energy_ev": energy,
        "energy_per_atom_ev": energy / n_atoms,
        "n_atoms": n_atoms,
        "converged": bool(converged),
        "fmax_final": fmax_final,
        "steps_taken": step_counter[0],
        "atoms": atoms,
        "error": None,
    }


# ─────────────────────────────────────────────────────────────────────────────
# DFT VASP input file generation
# ─────────────────────────────────────────────────────────────────────────────

# Default INCAR settings for slab relaxation
_DEFAULT_INCAR = {
    "SYSTEM": "slab relaxation",
    "ISTART": 0,
    "ICHARG": 2,
    "PREC": "Accurate",
    "ENCUT": 400,
    "EDIFF": 1e-5,
    "EDIFFG": -0.02,
    "NSW": 100,
    "IBRION": 2,
    "ISIF": 2,          # Relax ions only, not cell
    "POTIM": 0.3,
    "ISMEAR": 1,        # Methfessel-Paxton for metals
    "SIGMA": 0.1,
    "ALGO": "Fast",
    "GGA": "PE",
    "LWAVE": ".FALSE.",
    "LCHARG": ".FALSE.",
    "NCORE": 4,
    "KPAR": 1,
}

_DEFAULT_KPOINTS = """\
Automatic mesh
0
Gamma
3 3 1
0 0 0
"""


def generate_vasp_inputs(
    slab_dicts: list[dict],
    incar_overrides: dict | None = None,
    kpoints_text: str | None = None,
    potcar_functional: str = "PBE",
) -> bytes:
    """
    Generate VASP input files for a list of slabs.

    Creates one subdirectory per slab with:
        POSCAR   — slab structure in VASP format (fixed atoms -> Selective dynamics)
        INCAR    — DFT settings (slab-appropriate defaults)
        KPOINTS  — k-point mesh (Gamma-centered 3x3x1)
        GEOMETRY.txt — where the POSCAR geometry comes from, when the slab entry
                   has a ``geometry_note`` (e.g. an MLFF pre-optimised geometry)

    Parameters
    ----------
    slab_dicts        : List of slab entries from surface_generator.generate_slabs();
                        ``atoms`` is the geometry written (pass the MLFF-relaxed atoms
                        for an ML pre-optimisation before DFT)
    incar_overrides   : Dict to merge into/override the default INCAR settings
    kpoints_text      : Override KPOINTS file content (default: Gamma 3x3x1)
    potcar_functional : Functional tag for POTCAR note in INCAR (PBE or LDA)

    Returns
    -------
    bytes : ZIP archive of the directory tree (the GUI writes it to a .zip file)
    """
    incar = dict(_DEFAULT_INCAR)
    if incar_overrides:
        incar.update(incar_overrides)

    kpoints = kpoints_text or _DEFAULT_KPOINTS

    with tempfile.TemporaryDirectory() as tmpdir:
        used: set = set()
        for slab_dict in slab_dicts:
            if slab_dict.get("atoms") is None and slab_dict.get("slab") is None:
                continue

            atoms = slab_dict.get("atoms")
            if atoms is None:
                atoms = AseAtomsAdaptor().get_atoms(slab_dict["slab"])

            # Sanitize label for directory name; slabs with the same label (e.g.
            # one facet generated at two thicknesses) get distinct folders
            label = str(slab_dict.get("label") or "slab")
            safe_label = (
                label.replace(" ", "_")
                     .replace("(", "").replace(")", "")
                     .replace("/", "-")
                     .replace(".", "p")
            )
            slab_dir = Path(tmpdir) / _unique_dir(safe_label, used, len(atoms))
            slab_dir.mkdir(parents=True, exist_ok=True)

            # POSCAR (one block per species, see _write_poscar_by_species)
            poscar_path = slab_dir / "POSCAR"
            elements = _write_poscar_by_species(str(poscar_path), atoms)

            # INCAR
            incar_path = slab_dir / "INCAR"
            _write_incar(incar, str(incar_path))

            # KPOINTS
            kpoints_path = slab_dir / "KPOINTS"
            kpoints_path.write_text(kpoints)

            # POTCAR note (actual POTCAR requires local PP files), in the order of
            # the POSCAR species line
            (slab_dir / "POTCAR.note").write_text(_potcar_note(elements, potcar_functional))

            if slab_dict.get("geometry_note"):
                (slab_dir / "GEOMETRY.txt").write_text(
                    f"{slab_dict['geometry_note']}\n", encoding="utf-8")

        # Zip the directory
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            for file_path in Path(tmpdir).rglob("*"):
                if file_path.is_file():
                    arcname = file_path.relative_to(tmpdir)
                    zf.write(file_path, arcname)
        zip_buffer.seek(0)
        return zip_buffer.read()


def _n_fixed(atoms) -> int:
    from ase.constraints import FixAtoms
    return sum(len(c.get_indices()) for c in atoms.constraints if isinstance(c, FixAtoms))


def _write_poscar_by_species(path: str, atoms) -> list:
    """Write ``atoms`` as a POSCAR with ONE block per species and return the
    species in that order — the order in which the element POTCARs must be
    concatenated. A slab whose layers alternate between elements would otherwise
    be written with a block per layer (``In Pd In Pd …``), which no
    one-POTCAR-per-element file matches. The atoms are ordered by element
    (alphabetically, keeping their order within an element); fixed atoms stay
    fixed (Selective dynamics)."""
    import numpy as np
    from ase.io import write as ase_write
    syms = np.asarray(atoms.get_chemical_symbols())
    order = np.argsort(syms, kind="stable")
    elements = list(dict.fromkeys(syms[order].tolist()))
    if np.array_equal(order, np.arange(len(syms))):
        ase_write(path, atoms, format="vasp")
        return elements
    grouped = atoms[order]                      # constraints are re-indexed by ASE
    if (len(grouped.constraints) == len(atoms.constraints)
            and _n_fixed(grouped) == _n_fixed(atoms)):
        ase_write(path, grouped, format="vasp")
    else:                                       # a constraint ASE cannot re-index
        ase_write(path, atoms, format="vasp", sort=True)
    return elements


def _potcar_note(elements, functional: str) -> str:
    return (f"# Generate POTCAR by concatenating {functional} POTCARs in the order of\n"
            f"# the POSCAR species line: {' '.join(elements)}\n"
            f"# Example: cat {' '.join(f'$VASP_PP_PATH/{functional}/{e}/POTCAR' for e in elements)}"
            f" > POTCAR\n")


def _unique_dir(base: str, used: set, n_atoms: int | None = None) -> str:
    """``base`` or, when an earlier entry of the same archive already took that
    folder name, ``base__N<atoms>`` / ``base_2``, ``base_3``, ... (compared
    case-insensitively, as on Windows). Records the chosen name in ``used``."""
    base = base or "structure"
    cands = [base] + ([f"{base}__N{n_atoms}"] if n_atoms else [])
    name = next((c for c in cands if c.lower() not in used), None)
    k = 2
    while name is None or name.lower() in used:
        name = f"{base}_{k}"; k += 1
    used.add(name.lower())
    return name


def _write_incar(incar_dict: dict, path: str):
    """Write INCAR file from dict."""
    lines = []
    for key, val in incar_dict.items():
        if isinstance(val, float):
            # Scientific notation for small floats
            if abs(val) < 0.01 and val != 0:
                lines.append(f"  {key} = {val:.0e}")
            else:
                lines.append(f"  {key} = {val}")
        else:
            lines.append(f"  {key} = {val}")
    Path(path).write_text("\n".join(lines) + "\n")


def get_default_incar() -> dict:
    """Return a copy of the default INCAR settings for display in UI."""
    return dict(_DEFAULT_INCAR)


_DEFAULT_INCAR_BULK = {
    "SYSTEM": "bulk relaxation",
    "ISTART": 0,
    "ICHARG": 2,
    "PREC": "Accurate",
    "ENCUT": 520,
    "EDIFF": 1e-6,
    "EDIFFG": -0.02,
    "NSW": 200,
    "IBRION": 2,
    "ISIF": 2,          # positions only, fixed cell (lattice from MP)
    "POTIM": 0.3,
    "ISMEAR": 1,
    "SIGMA": 0.2,
    "ALGO": "Fast",
    "GGA": "PE",
    "LWAVE": ".FALSE.",
    "LCHARG": ".FALSE.",
    "NCORE": 4,
    "KPAR": 1,
}

_DEFAULT_KPOINTS_BULK = """\
Automatic mesh
0
Gamma
7 7 7
0 0 0
"""


def generate_vasp_bulk_inputs(
    structures: list[tuple[str, object]],
    incar_overrides: dict | None = None,
    kpoints_text: str | None = None,
    potcar_functional: str = "PBE",
) -> bytes:
    """
    Generate VASP input files for bulk structure relaxation (positions only, ISIF=2).

    Parameters
    ----------
    structures  : list of (label, pymatgen Structure or ASE Atoms)
    incar_overrides : overrides merged into _DEFAULT_INCAR_BULK
    kpoints_text    : override KPOINTS content (default: Gamma 7×7×7)
    potcar_functional : PBE / LDA / PBEsol

    Returns
    -------
    bytes : ZIP archive
    """
    incar = dict(_DEFAULT_INCAR_BULK)
    if incar_overrides:
        incar.update(incar_overrides)

    kpoints = kpoints_text or _DEFAULT_KPOINTS_BULK

    with tempfile.TemporaryDirectory() as tmpdir:
        used: set = set()
        for label, structure in structures:
            # Get ASE atoms
            if hasattr(structure, "get_positions"):
                atoms = structure
            else:
                atoms = AseAtomsAdaptor().get_atoms(structure)

            safe_label = (
                str(label).replace(" ", "_").replace("/", "-").replace(".", "p")
                     .replace("(", "").replace(")", "")
            )
            struct_dir = Path(tmpdir) / _unique_dir(safe_label, used, len(atoms))
            struct_dir.mkdir(parents=True, exist_ok=True)

            poscar_path = struct_dir / "POSCAR"
            elements = _write_poscar_by_species(str(poscar_path), atoms)

            incar_path = struct_dir / "INCAR"
            _write_incar(incar, str(incar_path))

            kpoints_path = struct_dir / "KPOINTS"
            kpoints_path.write_text(kpoints)

            (struct_dir / "POTCAR.note").write_text(_potcar_note(elements, potcar_functional))

        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            for file_path in Path(tmpdir).rglob("*"):
                if file_path.is_file():
                    arcname = file_path.relative_to(tmpdir)
                    zf.write(file_path, arcname)
        zip_buffer.seek(0)
        return zip_buffer.read()
