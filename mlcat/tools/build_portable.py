"""Build a RELOCATABLE portable mlcat folder that runs at any path.

Cross-platform: run this tool ON the target OS. conda-pack packs the CURRENT
platform's binaries, so a Linux/macOS bundle MUST be built on Linux/macOS (you
cannot cross-build it from Windows, or vice-versa).

Usage:  python -m mlcat.tools.build_portable DEST
          [--src ROOT] [--envs a,b,c] [--envs-root DIR]
          [--with-models [--models-src DIR]]

Run it with the python of the app's conda environment (e.g. after
`conda activate mlcat`): by default it packs THAT environment, plus the optional
`mlcat_mace` / `mlcat_xtb` environments when they exist next to it.

Each env is packed with conda-pack format="no-archive", which makes it resolve
everything relative to its own python — so the folder runs from whatever path it
sits in WITHOUT a separate conda-unpack step. The launcher (run_mlcat.bat on
Windows, run_mlcat.sh on Linux/macOS) only sets MLCAT_HOME / PYTHONPATH and starts
the app. A CUDA torch build keeps GPU support and falls back to CPU where absent.

Produces DEST/ with miniforge3/envs/<env>..., mlcat/ (the app), the release
documents (README, TUTORIAL, LICENSE, CITATION.cff, CHANGELOG, environment.yml)
and the platform launcher.

Model weights are NOT bundled by default: the UMA checkpoints are distributed by
Meta under the FAIR Chemistry License through the gated facebook/UMA Hugging Face
repo. Pass --with-models to copy a local model_bundle/ (for a private/offline
build) only if the license terms allow it for your use. A build without
--with-models removes a DEST/model_bundle/ left by an earlier --with-models build
into the same folder, and README_PORTABLE.txt / the build marker state whether
the finished folder holds weights. The user config folder (config/, may hold an
API key) is never bundled.

DEST safety: DEST must be a new or empty folder, or one a previous run of this
tool created (it holds a ``.mlcat-portable-build`` marker); it may not contain
the source checkout or a conda environment to be packed. Only then does the
build replace DEST/mlcat, DEST/miniforge3/envs/<env> and DEST/model_bundle, and
an env is reused ("already packed") only when its own ``.mlcat-packed`` marker
says this tool packed and cleaned it.

Build-machine traces: conda-pack copies some files that name the machine the
bundle was built on (and usually the user name): conda-meta/history, the
editable mlcat install of this checkout, pip console-script launchers and
scripts whose shebang is an absolute python path (dead on any other machine;
also paths left from an earlier location of a relocated env), and .pth /
direct_url.json records of local installs. They are removed or neutralised in
the envs packed by this run, and the build fails if a shipped file still names
this checkout, the conda root, the home folder or an earlier conda root
recorded in conda-meta/history, or if a launcher, script, .pth entry or
direct_url.json still points at an absolute local path
(MLCAT_PORTABLE_ALLOW_PATHS=1 turns that into a warning). Files conda itself
manages may still hold the old env prefix until a `conda-unpack`; mlcat does not
need them.
"""
from __future__ import annotations
import glob
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

IS_WIN = (os.name == "nt")
IS_MAC = (sys.platform == "darwin")

# Source checkout root = two levels up from this file, so the builder packages
# THIS checkout, not a hard-coded path. Override with --src.
SRC = str(Path(__file__).resolve().parents[2])
# Optional backend envs packed by default when they exist (override with --envs).
OPTIONAL_ENVS = ["mlcat_mace", "mlcat_xtb"]
#: written into DEST by this tool: only a folder holding it may be rebuilt
BUILD_MARKER = ".mlcat-portable-build"
#: written into DEST/miniforge3/envs/<env> once that env was packed and cleaned
ENV_MARKER = ".mlcat-packed"


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _running_env():
    """(conda root, env name) of the interpreter running this tool when it is a
    named conda env (``<root>/envs/<name>``), else (None, None)."""
    prefix = Path(sys.prefix).resolve()
    if prefix.parent.name.lower() == "envs":
        return str(prefix.parent.parent), prefix.name
    return None, None


# ── platform helpers ────────────────────────────────────────────────────────────
def _env_python(env_dir):
    """Path to an env's python interpreter (per OS layout)."""
    return os.path.join(env_dir, "python.exe") if IS_WIN \
        else os.path.join(env_dir, "bin", "python")


def _site_packages(env_dir):
    """site-packages dir(s) for an env (per OS layout)."""
    if IS_WIN:
        return [os.path.join(env_dir, "Lib", "site-packages")]
    return glob.glob(os.path.join(env_dir, "lib", "python*", "site-packages"))


def _import_check_modules(env_name):
    """Key module(s) to import-test a packed env, inferred from its name."""
    n = env_name.lower()
    if "mace" in n:
        return "mace"
    if "xtb" in n or "tblite" in n:
        return "tblite"
    if "ocp" in n:
        return "torch, fairchem.core"
    return "torch, fairchem.core, PySide6, pyvista, pymatgen"


def _run_env(env_dir):
    """os.environ with the packed env's native lib dirs on the loader path, so
    native deps (tblite, vtk, ...) import correctly during the sanity check."""
    env = dict(os.environ)
    if IS_WIN:
        parts = [env_dir,
                 os.path.join(env_dir, "Library", "bin"),
                 os.path.join(env_dir, "Library", "mingw-w64", "bin"),
                 os.path.join(env_dir, "Library", "usr", "bin"),
                 os.path.join(env_dir, "Scripts")]
        env["PATH"] = os.pathsep.join(parts) + os.pathsep + env.get("PATH", "")
    else:
        env["PATH"] = os.path.join(env_dir, "bin") + os.pathsep + env.get("PATH", "")
        key = "DYLD_LIBRARY_PATH" if IS_MAC else "LD_LIBRARY_PATH"
        env[key] = os.path.join(env_dir, "lib") + os.pathsep + env.get(key, "")
    return env


def _copy_models(mb_src, mb_dst):
    """Make ``mb_dst`` (inside DEST) an exact copy of the offline model bundle:
    robocopy /MIR on Windows (unchanged files are skipped, files no longer in the
    source are removed), a fresh copytree elsewhere."""
    if IS_WIN:
        rc = subprocess.run(
            ["robocopy", mb_src, mb_dst, "/MIR", "/MT:16", "/R:1", "/W:1",
             "/NFL", "/NDL", "/NJH", "/NJS", "/NC", "/NS", "/NP"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
        # robocopy exit codes: 0-7 = success/partial, >=8 = failure.
        if rc >= 8:
            raise RuntimeError(f"robocopy failed copying model_bundle (exit code {rc}).")
        return f"robocopy code {rc}"
    if os.path.lexists(mb_dst):
        _rm(mb_dst)
    shutil.copytree(mb_src, mb_dst)
    return "copytree"


#: file types of model weights (UMA / OCP checkpoints, MACE models)
_WEIGHT_SUFFIXES = (".pt", ".pth", ".ckpt", ".model", ".safetensors")


def _bundled_weights(dest) -> list:
    """Model-weight files under DEST/model_bundle (relative paths)."""
    mb = os.path.join(dest, "model_bundle")
    out = []
    for cur, _dirs, files in os.walk(mb):
        out += [os.path.relpath(os.path.join(cur, f), dest) for f in files
                if f.lower().endswith(_WEIGHT_SUFFIXES)]
    return sorted(out)


# ── secret / safety guards (platform-independent) ───────────────────────────────
def _assert_no_secrets(dest) -> None:
    """Fail the build if any settings.json under `dest` carries a non-empty
    mp_api_key, so a portable bundle can never leak the developer's API key."""
    import json
    for cur, _dirs, files in os.walk(dest):
        for fn in files:
            if fn.lower() != "settings.json":
                continue
            p = os.path.join(cur, fn)
            try:
                with open(p, "r", encoding="utf-8") as fp:
                    data = json.load(fp)
            except Exception:
                continue
            if str(data.get("mp_api_key", "")).strip():
                raise RuntimeError(
                    f"refusing to ship: {p} contains a non-empty mp_api_key. "
                    f"Remove the secret before packaging (the portable app creates "
                    f"its own empty config on first run).")


def _warn_if_source_secret(root) -> None:
    """Warn (non-fatal) if the SOURCE workspace config holds a live mp_api_key.

    The bundle never copies config/, so this can't leak into the output, but the
    source workspace itself is a leak vector (zip/screenshot/share). We only warn
    so the developer's own working key doesn't block their build. Set
    MLCAT_PORTABLE_STRICT_SECRETS=1 to make a source key a hard failure instead
    (for CI / shared-build pipelines)."""
    import json
    p = os.path.join(root, "config", "settings.json")
    try:
        with open(p, "r", encoding="utf-8") as fp:
            has_key = bool(str(json.load(fp).get("mp_api_key", "")).strip())
    except Exception:
        return
    if not has_key:
        return
    if os.environ.get("MLCAT_PORTABLE_STRICT_SECRETS", "").strip():
        raise RuntimeError(
            f"strict mode: {p} contains a live mp_api_key. Clear it (empty the "
            f"field in Settings) or unset MLCAT_PORTABLE_STRICT_SECRETS to proceed.")
    log(f"WARNING: {p} contains a live mp_api_key. It is NOT bundled, "
        f"but consider clearing it or using the MLCAT_MP_API_KEY env var.")


# ── build-machine traces (paths that must not ship) ─────────────────────────────
def _path_pattern(paths):
    """Compiled bytes regex matching any of ``paths`` (backslash, forward-slash
    and URL-quoted spellings; case-insensitive on Windows) when it is not merely
    the start of a longer name (``C:\\Users\\jo`` does not match ``C:\\Users\\joe``).
    None when there is nothing to look for."""
    from urllib.parse import quote
    alts = set()
    for p in paths:
        if not p:
            continue
        a = os.path.abspath(str(p)).rstrip("\\/")
        if len(a) < 4:                       # a drive / file-system root
            continue
        fwd = a.replace("\\", "/")
        bwd = a.replace("/", "\\")
        for v in (a, fwd, bwd, bwd.replace("\\", "\\\\"),      # JSON-escaped
                  quote(fwd, safe="/:")):                     # file:// URL
            for enc in ("utf-8", "mbcs") if IS_WIN else ("utf-8",):
                try:
                    alts.add(v.encode(enc))
                except (LookupError, UnicodeEncodeError):
                    pass
    if not alts:
        return None
    body = b"|".join(re.escape(x) for x in sorted(alts, key=len, reverse=True))
    return re.compile(b"(?:" + body + b")(?![A-Za-z0-9_.-])",
                      re.IGNORECASE if IS_WIN else 0)


def _rm(path) -> bool:
    """Delete a file or folder; False (and a log line) when that failed."""
    if os.path.isdir(path) and not os.path.islink(path):
        shutil.rmtree(path, ignore_errors=True)
    else:
        try:
            os.remove(path)
        except OSError:
            pass
    if os.path.lexists(path):
        log(f"  (could not remove {path})")
        return False
    return True


def _bin_dir(env_dir):
    return os.path.join(env_dir, "Scripts" if IS_WIN else "bin")


def _is_text(data: bytes) -> bool:
    if b"\x00" in data[:8192]:
        return False
    try:
        data.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def _neutral_shebang(data: bytes):
    """``data`` with a shebang that names some python replaced by
    ``#!/usr/bin/env python`` (also pip's ``#!/bin/sh`` + ``'''exec'`` form for
    long paths); None when the file does not start with a shebang."""
    lines = data.split(b"\n")
    if not lines or not lines[0].startswith(b"#!"):
        return None
    cr = b"\r" if lines[0].endswith(b"\r") else b""
    if (lines[0].strip() == b"#!/bin/sh" and len(lines) > 2
            and lines[1].startswith(b"'''exec'")):
        rest = lines[3:]
    else:
        rest = lines[1:]
    return b"\n".join([b"#!/usr/bin/env python" + cr] + rest)


# absolute paths: a Windows drive or UNC path, or a POSIX path
_ABS_PATH = re.compile(rb"^(?:[A-Za-z]:[\\/]|\\\\|/)")
_PYTHON_EXE = re.compile(rb"^pythonw?(?:\d+(?:\.\d+)*)?(?:\.exe)?$", re.IGNORECASE)
# the shebang distlib (pip) writes into a Windows console-script launcher .exe,
# in front of the zip archive holding the script: #!<python> or #!"<python>"
_LAUNCHER_SHEBANG = re.compile(
    rb'#!\s*"?((?:[A-Za-z]:[\\/]|\\\\)[^"\r\n]*?pythonw?(?:\d+(?:\.\d+)*)?\.exe)"?[ \t]*\r?\n',
    re.IGNORECASE)


def _shebang_interpreter(data: bytes):
    """Interpreter path named by a script's shebang (also pip's long-path
    ``#!/bin/sh`` + ``'''exec' "<python>"`` form), or None."""
    if not data.startswith(b"#!"):
        return None
    lines = data.split(b"\n", 2)
    first = lines[0].rstrip(b"\r")[2:].strip()
    if first == b"/bin/sh" and len(lines) > 1 and lines[1].startswith(b"'''exec'"):
        m = re.match(rb"'''exec'\s+\"?([^\"\r\n]+?)\"?\s+\"\$0\"", lines[1])
        return m.group(1) if m else None
    if first.startswith(b'"'):
        return first[1:].split(b'"', 1)[0]
    return first.split()[0] if first else None


def _abs_python(interp) -> bool:
    """True for an absolute path to a python executable (``/usr/bin/env`` is not)."""
    if not interp or not _ABS_PATH.match(interp):
        return False
    name = re.split(rb"[\\/]", interp.rstrip(b"\\/"))[-1]
    return bool(_PYTHON_EXE.match(name))


def _launcher_python(data: bytes):
    """Absolute python path a Windows (distlib/pip) launcher .exe is bound to, or
    None (not such a launcher, or a relative ``#!python.exe`` one)."""
    for m in _LAUNCHER_SHEBANG.finditer(data):
        if b"PK\x05\x06" in data[m.end():]:          # the appended script archive
            return m.group(1)
    return None


def _abs_pth_line(line: bytes) -> bool:
    """A .pth line that adds an absolute (build-machine) folder to sys.path."""
    s = line.strip()
    return bool(s) and not s.startswith((b"#", b"import ", b"import\t")) \
        and bool(_ABS_PATH.match(s))


def _local_direct_url(rec: bytes) -> bool:
    """A pip direct_url.json record of an install from a local folder / file."""
    return re.search(rb'"url"\s*:\s*"file:', rec, re.IGNORECASE) is not None


def _conda_root_of(path: str):
    """The conda installation a path belongs to (the folder above ``envs``, or
    above ``Scripts`` / ``bin`` / ``condabin``), or None."""
    parts = re.split(r"[\\/]+", path.rstrip("\\/"))
    low = [x.lower() for x in parts]
    for marker in ("envs", "scripts", "condabin", "bin"):
        if marker in low[1:]:
            i = low.index(marker, 1)
            root = os.sep.join(parts[:i]) if not path.startswith("/") \
                else "/" + "/".join(p for p in parts[:i] if p)
            if len(root) >= 4:
                return root
    return None


_SYSTEM_DIRS = re.compile(r"^(?:/(?:usr|bin|sbin|lib\w*|etc|opt|tmp|var|System|Library)"
                          r"(?:/[^/]*)?|[A-Za-z]:[\\/](?:Windows|Program Files[^\\/]*)"
                          r"(?:[\\/][^\\/]*)?)$", re.IGNORECASE)


def _history_paths(env_dir) -> list:
    """Absolute paths recorded in an env's conda-meta/history '# cmd:' lines (the
    conda installation(s) that created / changed it, e.g. a build folder the env
    was moved away from) and the conda roots they belong to. System folders
    (/usr, /opt/x, C:\\Windows, ...) are left out: they name no build machine."""
    hist = os.path.join(env_dir, "conda-meta", "history")
    out = []
    try:
        if not os.path.isfile(hist) or os.path.getsize(hist) > 16 * 1024 * 1024:
            return out
        with open(hist, "r", encoding="utf-8", errors="replace") as fh:
            lines = fh.read().splitlines()
    except OSError:
        return out
    abs_tok = re.compile(r'"([A-Za-z]:[\\/][^"]+|/[^"]+)"|([A-Za-z]:[\\/]\S+|/\S+)')
    for ln in lines:
        if not ln.startswith("# cmd:"):
            continue
        for m in abs_tok.finditer(ln[len("# cmd:"):]):
            p = (m.group(1) or m.group(2)).rstrip("\\/")
            for cand in (p, _conda_root_of(p)):
                if cand and len(cand) >= 4 and not _SYSTEM_DIRS.match(cand):
                    out.append(cand)
    return list(dict.fromkeys(out))


def _sanitize_env(env_dir, pattern, main=False) -> list:
    """Remove / neutralise the build-machine traces conda-pack leaves in a packed
    env (see the module docstring). Returns log lines. Only call it on an env
    this run has just packed into DEST (never on a source env)."""
    notes = []
    hist = os.path.join(env_dir, "conda-meta", "history")
    if os.path.isfile(hist) and os.path.getsize(hist):
        open(hist, "w").close()               # its '# cmd:' lines name the conda root
        notes.append("emptied conda-meta/history")
    sps = [sp for sp in _site_packages(env_dir) if os.path.isdir(sp)]
    bindir = _bin_dir(env_dir)
    if main:
        # the editable install of this checkout: the bundle ships mlcat/ as a
        # folder on PYTHONPATH, and these records point at the build checkout
        for sp in sps:
            for f in os.listdir(sp):
                fl = f.lower()
                if (fl.startswith(("__editable__.mlcat", "__editable___mlcat"))
                        or fl == "mlcat.egg-link"
                        or (fl.startswith("mlcat-") and fl.endswith((".dist-info", ".egg-info")))):
                    _rm(os.path.join(sp, f)); notes.append(f"removed {f}")
        if os.path.isdir(bindir):
            for f in os.listdir(bindir):
                fl = f.lower()
                if (fl in ("mlcat", "mlcat-gui") or (IS_WIN and fl.startswith("mlcat")
                        and fl.endswith((".exe", "-script.py", "-script.pyw")))):
                    _rm(os.path.join(bindir, f)); notes.append(f"removed launcher {f}")

    def _bad(data: bytes) -> bool:
        return pattern is not None and pattern.search(data) is not None

    # .pth entries / direct_url.json records pointing into the build machine
    for sp in sps:
        for f in os.listdir(sp):
            p = os.path.join(sp, f)
            if f.endswith(".pth") and os.path.isfile(p):
                with open(p, "rb") as fh:
                    lines = fh.read().splitlines(keepends=True)
                keep = [ln for ln in lines if not (_bad(ln) or _abs_pth_line(ln))]
                if len(keep) != len(lines):
                    if any(ln.strip() for ln in keep):
                        with open(p, "wb") as fh:
                            fh.writelines(keep)
                    else:
                        _rm(p)
                    notes.append(f"removed build-machine path entries from {f} "
                                 f"(an editable / local install is not portable)")
            elif f.endswith(".dist-info") and os.path.isdir(p):
                du = os.path.join(p, "direct_url.json")
                if os.path.isfile(du):
                    with open(du, "rb") as fh:
                        rec = fh.read()
                    if _bad(rec) or _local_direct_url(rec):   # (closed first: Windows)
                        _rm(du); notes.append(f"removed {f}/direct_url.json")
    # console scripts: pip writes an absolute python path into them (the build
    # env's, or that of an earlier location of a relocated env) - dead here
    n_text = n_exe = 0
    if os.path.isdir(bindir):
        for f in os.listdir(bindir):
            p = os.path.join(bindir, f)
            if not os.path.isfile(p) or os.path.getsize(p) > 4 * 1024 * 1024:
                continue
            with open(p, "rb") as fh:
                data = fh.read()
            if _is_text(data):
                if _abs_python(_shebang_interpreter(data)) or _bad(data):
                    new = _neutral_shebang(data)
                    if new is not None and new != data:
                        with open(p, "wb") as fh:
                            fh.write(new)
                        n_text += 1
            elif IS_WIN and f.lower().endswith(".exe"):
                if _launcher_python(data) is not None or _bad(data):
                    _rm(p)      # launcher bound to an absolute python: dead here
                    n_exe += 1
    if n_text:
        notes.append(f"neutralised the shebang of {n_text} script(s)")
    if n_exe:
        notes.append(f"removed {n_exe} pip launcher(s) bound to an absolute python "
                     f"path (use `python -m <module>` in the bundle)")
    return notes


def _assert_no_build_paths(dest, env_dirs, pattern) -> None:
    """Fail when files that ship with the bundle still point at the build
    machine: the app, the documents and each env's conda-meta, script folder,
    .pth files and direct_url.json records are searched for this checkout, the
    conda root, the home folder and earlier conda roots (``pattern``); in
    addition every launcher / script bound to an absolute python, .pth entry
    with an absolute folder and direct_url.json of a local install counts.
    MLCAT_PORTABLE_ALLOW_PATHS=1 downgrades the failure to a warning."""
    cands = [os.path.join(dest, f) for f in os.listdir(dest)
             if os.path.isfile(os.path.join(dest, f))]
    for cur, _dirs, files in os.walk(os.path.join(dest, "mlcat")):
        cands += [os.path.join(cur, f) for f in files]
    generic = []          # (path, kind) checked for absolute local paths
    for env_dir in env_dirs:
        cm = os.path.join(env_dir, "conda-meta")
        if os.path.isdir(cm):
            cands += [os.path.join(cm, f) for f in os.listdir(cm)]
            if _history_paths(env_dir):
                generic.append((os.path.join(cm, "history"), "history"))
        bindir = _bin_dir(env_dir)
        if os.path.isdir(bindir):
            for f in os.listdir(bindir):
                cands.append(os.path.join(bindir, f))
                generic.append((os.path.join(bindir, f), "script"))
        for sp in _site_packages(env_dir):
            if not os.path.isdir(sp):
                continue
            for f in os.listdir(sp):
                p = os.path.join(sp, f)
                if f.endswith((".pth", ".egg-link")):
                    cands.append(p); generic.append((p, "pth"))
                elif f.endswith(".dist-info"):
                    du = os.path.join(p, "direct_url.json")
                    cands.append(du); generic.append((du, "direct_url"))
    hits = []
    for p in cands:
        if pattern is None:
            break
        try:
            if not os.path.isfile(p) or os.path.getsize(p) > 64 * 1024 * 1024:
                continue
            with open(p, "rb") as fh:
                if pattern.search(fh.read()):
                    hits.append(os.path.relpath(p, dest))
        except OSError:
            continue
    for p, kind in generic:
        try:
            if not os.path.isfile(p) or os.path.getsize(p) > 64 * 1024 * 1024:
                continue
            with open(p, "rb") as fh:
                data = fh.read()
        except OSError:
            continue
        if kind == "history":
            bad = True
        elif kind == "script":
            bad = (_abs_python(_shebang_interpreter(data)) if _is_text(data)
                   else _launcher_python(data) is not None)
        elif kind == "pth":
            bad = any(_abs_pth_line(ln) for ln in data.splitlines())
        else:
            bad = _local_direct_url(data)
        rel = os.path.relpath(p, dest)
        if bad and rel not in hits:
            hits.append(rel)
    if not hits:
        log("build-machine path check: OK")
        return
    msg = (f"{len(hits)} shipped file(s) still point at the build machine (checkout, "
           f"conda root, home folder, or an absolute local python / folder): "
           + ", ".join(hits[:20]) + (" ..." if len(hits) > 20 else ""))
    if os.environ.get("MLCAT_PORTABLE_ALLOW_PATHS", "").strip():
        log("WARNING: " + msg)
    else:
        raise RuntimeError("refusing to ship: " + msg + ". Clean them up, or set "
                           "MLCAT_PORTABLE_ALLOW_PATHS=1 to build anyway.")


# ── DEST safety ─────────────────────────────────────────────────────────────────
def _norm(p) -> str:
    """Absolute, symlink-resolved, case-normalised (Windows) form of ``p``."""
    return os.path.normcase(os.path.realpath(os.path.abspath(str(p))))


def _inside(child, parent) -> bool:
    """True when ``child`` is ``parent`` or lies below it (normalised paths)."""
    try:
        return os.path.commonpath([child, parent]) == parent
    except ValueError:                       # different drives
        return False


def _dest_problem(dest, root, env_dirs=()):
    """Why building into ``dest`` could destroy data, or None.

    Refused: ``dest`` is the source checkout ``root`` or lies inside its
    copied subtrees (root/mlcat, root/miniforge3); ``dest`` contains the checkout
    (e.g. its parent folder: DEST/mlcat would be the checkout itself); ``dest``
    contains, or lies inside, a conda environment that is to be packed
    (DEST/miniforge3/envs/<env> would be the live environment). A separate
    artifact folder such as root/dist is allowed."""
    d, r = _norm(dest), _norm(root)
    if d == r or any(_inside(d, _norm(os.path.join(root, sub)))
                     for sub in ("mlcat", "miniforge3")):
        return ("it is the source checkout or inside its mlcat/ or miniforge3/ tree, "
                "which would delete/overwrite the source")
    if _inside(r, d):
        return f"it contains the source checkout {root}, which would be overwritten"
    for env in env_dirs:
        e = _norm(env)
        if _inside(e, d):
            return (f"it contains the conda environment {env} that is to be packed, "
                    f"which would be modified")
        if _inside(d, e):
            return f"it lies inside the conda environment {env} that is to be packed"
    return None


def _dest_not_ours(dest):
    """Why ``dest`` may not be used as the output folder, or None: it must not
    exist yet, be empty, or hold the BUILD_MARKER of an earlier build."""
    if not os.path.lexists(dest):
        return None
    if not os.path.isdir(dest):
        return "it exists and is not a folder"
    try:
        entries = os.listdir(dest)
    except OSError as e:
        return f"it cannot be listed ({e})"
    if not entries or BUILD_MARKER in entries:
        return None
    return (f"it is not empty and was not created by build_portable (no "
            f"{BUILD_MARKER} marker)")


# ── launchers ───────────────────────────────────────────────────────────────────
_LAUNCHER_BAT = r'''@echo off
REM ============================================================
REM  mlcat portable launcher (Windows). Fully relocatable: the bundled conda
REM  env resolves everything relative to its own python.exe, so this folder runs
REM  from any path/drive on any Windows PC. No setup.
REM ============================================================
setlocal EnableExtensions
REM This folder (where the .bat lives), with no trailing backslash. Derive it
REM from %~dp0 (NOT %CD%, which would capture the caller's directory).
set "MLCAT_HOME=%~dp0"
if "%MLCAT_HOME:~-1%"=="\" set "MLCAT_HOME=%MLCAT_HOME:~0,-1%"
set "MLCAT_MODELS_DIR=%MLCAT_HOME%\model_bundle\models"
REM Portable app package goes first on the path (the bundled env had its
REM editable finder removed, so this is how `python -m mlcat` resolves it).
set "PYTHONPATH=%MLCAT_HOME%"
set "PY=%MLCAT_HOME%\miniforge3\envs\__MAIN_ENV__\python.exe"
if not exist "%PY%" (
  echo [mlcat] Environment not found at "%PY%".
  pause & exit /b 1
)
cd /d "%MLCAT_HOME%"
echo [mlcat] MLCAT_HOME=%MLCAT_HOME%
"%PY%" -m mlcat %*
if errorlevel 1 pause
endlocal
'''

_LAUNCHER_SH = '''#!/usr/bin/env bash
# ============================================================
#  mlcat portable launcher (Linux/macOS). Fully relocatable: the bundled conda
#  env resolves everything relative to its own python, so this folder runs from
#  any path on any compatible machine. No setup.
# ============================================================
set -e
# Folder where this script lives (NOT the caller's cwd).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export MLCAT_HOME="$HERE"
export MLCAT_MODELS_DIR="$HERE/model_bundle/models"
# Portable app package first on the path (the bundled env's editable finder was
# removed, so this is how `python -m mlcat` resolves it).
export PYTHONPATH="$HERE"
PY="$HERE/miniforge3/envs/__MAIN_ENV__/bin/python"
if [ ! -x "$PY" ]; then
  echo "[mlcat] Environment not found at $PY"; exit 1
fi
cd "$HERE"
echo "[mlcat] MLCAT_HOME=$HERE"
exec "$PY" -m mlcat "$@"
'''


def _readme(launcher_name, run_hint, with_models=False, python_rel="python"):
    if with_models:
        models = ("  * Offline: the UMA/OCP checkpoints are bundled under model_bundle/\n"
                  "    (FAIR Chemistry License -- see the README before sharing).\n")
    else:
        models = ("  * UMA weights are NOT bundled. Either log in to Hugging Face once\n"
                  "    (request access to facebook/UMA, accept the FAIR Chemistry License,\n"
                  "    then run, in this folder:\n"
                  f"      {python_rel} -m huggingface_hub.cli.hf auth login\n"
                  "    ), or copy <model>.pt files into model_bundle/models/ next to the\n"
                  "    launcher (or pick a folder in Settings -> Models folder).\n")
    return f"""mlcat -- portable build (relocatable)
=====================================

This folder is a self-contained mlcat install. No Python / conda setup needed.

HOW TO RUN:
  1. Copy this whole folder anywhere (any drive/path, incl. external/USB).
  2. {run_hint}

NOTES:
  * GPU: if the machine has an NVIDIA GPU, UMA uses it automatically. Without one,
    UMA falls back to CPU (slow) -- prefer the EMT backend for quick tests.
{models}  * Optional MACE / xTB backends run from the bundled sibling envs
    (miniforge3/envs) when they were packed.
  * Relocatable: it runs from whatever folder it sits in; move/rename freely.
  * Launcher: {launcher_name}
"""


def main():
    import argparse
    parser = argparse.ArgumentParser(
        prog="build_portable",
        description="Build a relocatable portable mlcat folder (Windows/Linux/macOS).")
    parser.add_argument("dest", help="output folder: a new or empty folder (or one an "
                                     "earlier run of this tool built) that does not "
                                     "contain the source checkout or a conda env")
    parser.add_argument("--src", default=SRC,
                        help="source checkout to package (default: this checkout)")
    parser.add_argument("--envs", default=None,
                        help="comma-separated conda env names to pack; the FIRST is "
                             "the main app env that holds mlcat (default: the env "
                             "running this tool, plus mlcat_mace / mlcat_xtb if they "
                             "exist)")
    parser.add_argument("--envs-root", default=None,
                        help="folder containing envs/<name> (default: the conda root "
                             "of the env running this tool, else <src>/miniforge3)")
    parser.add_argument("--with-models", action="store_true",
                        help="also copy the local model_bundle/ (UMA/OCP weights) into "
                             "the bundle. Off by default: the weights are under the "
                             "FAIR Chemistry License — only bundle them if its terms "
                             "allow it for your use.")
    parser.add_argument("--models-src", default=None,
                        help="model_bundle folder to copy with --with-models "
                             "(default <src>/model_bundle)")
    args = parser.parse_args()
    dest, root = args.dest, args.src
    run_root, run_env = _running_env()
    envs_root = args.envs_root or run_root or os.path.join(root, "miniforge3")
    if args.envs:
        envs = [e.strip() for e in args.envs.split(",") if e.strip()]
    elif run_env:
        envs = [run_env] + [e for e in OPTIONAL_ENVS if e != run_env and
                            os.path.isdir(os.path.join(envs_root, "envs", e))]
    else:
        raise SystemExit(
            "This python is not a named conda environment (<root>/envs/<name>): pass "
            "the environment(s) to pack with --envs (the first one holds mlcat) and "
            "--envs-root (the folder that contains envs/).")
    if not envs:
        raise SystemExit("no envs to pack (use --envs).")
    main_env = envs[0]
    log(f"envs to pack: {envs} (from {envs_root})")
    src_envs = [os.path.join(envs_root, "envs", e) for e in envs]

    # SAFETY: never build into (or around) the source checkout or a source env,
    # and only into a folder that is new, empty or an earlier build of this tool.
    why = _dest_problem(dest, root, src_envs)
    if why:
        raise SystemExit(
            f"Refusing to build into {dest!r}: {why}. Use a new, separate output "
            f"folder (a sibling, or e.g. {os.path.join(root, 'dist')}).")
    why = _dest_not_ours(dest)
    if why:
        raise SystemExit(
            f"Refusing to build into {dest!r}: {why}. Use a new or empty folder; a "
            f"folder from an earlier build (with {BUILD_MARKER}) can be rebuilt.")

    import conda_pack
    _warn_if_source_secret(root)
    os.makedirs(dest, exist_ok=True)
    with open(os.path.join(dest, BUILD_MARKER), "w", encoding="utf-8") as fp:
        fp.write("Created by mlcat.tools.build_portable; this folder may be rebuilt "
                 "(its mlcat/, miniforge3/envs/ and model_bundle/ are replaced).\n")
    plat = "windows" if IS_WIN else ("macos" if IS_MAC else "linux")
    log(f"building portable mlcat ({plat}): src={root} -> dest={dest}")

    # paths that must not ship: this checkout, the conda root, the home folder and
    # the conda installation(s) recorded in each source env's history (an env
    # moved from an earlier location still names it) - read before packing
    hist_paths = []
    for src_env in src_envs:
        hist_paths += _history_paths(src_env)
    build_paths = _path_pattern([root, envs_root, str(Path.home())] + hist_paths)

    # 1) pack each env directly as a relocatable folder (no tar round-trip); an
    #    env is reused only when its marker says this tool packed and cleaned it
    packed_now = []
    for e, src_env in zip(envs, src_envs):
        dst_env = os.path.join(dest, "miniforge3", "envs", e)
        if (os.path.isfile(os.path.join(dst_env, ENV_MARKER))
                and os.path.exists(_env_python(dst_env))):
            log(f"env {e}: already packed by an earlier build into this folder, skipping")
            continue
        if not os.path.isdir(src_env):
            raise FileNotFoundError(
                f"conda env {e!r} not found at {src_env}. Point --envs-root at the "
                f"folder that contains envs/{e} (e.g. your conda root, ~/miniforge3).")
        if os.path.lexists(dst_env):        # a half-finished earlier attempt (ours)
            shutil.rmtree(dst_env, ignore_errors=True)
        os.makedirs(os.path.dirname(dst_env), exist_ok=True)
        log(f"packing env {e} (relocatable)...")
        t0 = time.time()
        conda_pack.pack(prefix=src_env, output=dst_env, format="no-archive", force=True,
                        n_threads=-1, ignore_missing_files=True,
                        ignore_editable_packages=True)   # mlcat is editable; supplied separately
        log(f"  {e}: packed in {time.time() - t0:.0f}s")
        packed_now.append(e)

    # 2) remove the build-machine traces conda-pack leaves behind in the envs
    #    packed above (never in a source env): the editable mlcat install of this
    #    checkout in the MAIN env (it would hijack `import mlcat` on a copy),
    #    conda-meta/history, and pip launchers / script shebangs bound to an
    #    absolute python (see the module docstring)
    env_dirs = [os.path.join(dest, "miniforge3", "envs", e) for e in envs]
    for e, env_dir in zip(envs, env_dirs):
        if e in packed_now and os.path.isdir(env_dir):
            for note in _sanitize_env(env_dir, build_paths, main=(e == main_env)):
                log(f"  {e}: {note}")

    # 2b) sanity-check EACH packed env imports its key modules.
    for e in envs:
        env_dir = os.path.join(dest, "miniforge3", "envs", e)
        penv = _env_python(env_dir)
        if not os.path.exists(penv):
            continue
        mods = _import_check_modules(e)
        chk = subprocess.run([penv, "-c", "import " + mods],
                             capture_output=True, text=True, env=_run_env(env_dir))
        if chk.returncode != 0:
            raise RuntimeError(f"packed env {e} failed its import check ({mods}):\n"
                               + (chk.stderr or "")[-1500:])
        log(f"  packed env {e} import check OK")
        if e in packed_now:
            with open(os.path.join(env_dir, ENV_MARKER), "w", encoding="utf-8") as fp:
                fp.write("packed and cleaned by mlcat.tools.build_portable\n")

    # 3) copy the app package (DEST is new/empty or an earlier build: its mlcat/
    #    is ours, never the checkout - see _dest_problem / _dest_not_ours)
    log("copying mlcat package...")
    appdst = os.path.join(dest, "mlcat")
    if os.path.lexists(appdst):
        shutil.rmtree(appdst, ignore_errors=True)
    shutil.copytree(os.path.join(root, "mlcat"), appdst,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    # 4) release documents (an explicit allow-list: developer notes, user config
    #    and scratch files are never copied).
    for f in ("pyproject.toml", "README.md", "TUTORIAL.md", "LICENSE", "CITATION.cff",
              "CHANGELOG.md", "environment.yml"):
        s = os.path.join(root, f)
        if os.path.exists(s):
            shutil.copy2(s, os.path.join(dest, f))

    # 5) model weights: opt-in only (--with-models). Without them the app loads
    #    <model>.pt from model_bundle/models if the user adds it, or downloads the
    #    checkpoint from the gated Hugging Face repo after `hf auth login`.
    #    DEST/model_bundle always ends up as this build defines it: a copy of the
    #    source bundle with --with-models, otherwise absent - a rebuild of a
    #    folder that an earlier --with-models build filled must not keep shipping
    #    those weights (DEST is ours: new, empty or holding BUILD_MARKER).
    with_models = bool(args.with_models)
    mb_dst = os.path.join(dest, "model_bundle")
    if with_models:
        mb_src = args.models_src or os.path.join(root, "model_bundle")
        if not os.path.isdir(mb_src):
            raise FileNotFoundError(
                f"--with-models: model bundle not found at {mb_src} (use --models-src).")
        log("copying model bundle (large; FAIR Chemistry License applies to UMA weights)...")
        t0 = time.time()
        how = _copy_models(mb_src, mb_dst)
        log(f"  models copied in {time.time() - t0:.0f}s ({how})")
    else:
        if os.path.lexists(mb_dst):
            left = _bundled_weights(dest)
            log(f"removing model_bundle/ left in {dest} by an earlier build "
                f"({len(left)} weight file(s)): this build does not bundle weights.")
            if not _rm(mb_dst):
                raise RuntimeError(
                    f"could not remove {mb_dst}; delete it, or pass --with-models to "
                    f"bundle the weights on purpose.")
        log("model weights NOT bundled (default; pass --with-models to include them).")
    weights = _bundled_weights(dest)          # what the bundle really holds
    if with_models and not weights:
        log("WARNING: --with-models was given, but the copied model_bundle/ holds no "
            "weight files.")

    # 6) launcher + readme (per platform)
    if IS_WIN:
        with open(os.path.join(dest, "run_mlcat.bat"), "w", encoding="ascii", newline="\r\n") as fp:
            fp.write(_LAUNCHER_BAT.replace("__MAIN_ENV__", main_env))
        readme = _readme("run_mlcat.bat",
                         "Double-click  run_mlcat.bat  -- that's it, the app opens.",
                         bool(weights),
                         python_rel=f"miniforge3\\envs\\{main_env}\\python.exe")
    else:
        shp = os.path.join(dest, "run_mlcat.sh")
        with open(shp, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(_LAUNCHER_SH.replace("__MAIN_ENV__", main_env))
        os.chmod(shp, 0o755)
        readme = _readme("run_mlcat.sh",
                         "Run  ./run_mlcat.sh  in a terminal -- that's it, the app opens.",
                         bool(weights),
                         python_rel=f"miniforge3/envs/{main_env}/bin/python")
    with open(os.path.join(dest, "README_PORTABLE.txt"), "w", encoding="utf-8",
              newline=("\r\n" if IS_WIN else "\n")) as fp:
        fp.write(readme)

    # 7) hygiene: the finished bundle carries no live API key and does not point
    #    at the build machine (checkout, conda roots, home folder, absolute local
    #    python paths in launchers / scripts / .pth / direct_url.json).
    _assert_no_secrets(dest)
    _assert_no_build_paths(dest, [d for d in env_dirs if os.path.isdir(d)], build_paths)

    # record what this build put into the folder (the marker also allows a rebuild)
    with open(os.path.join(dest, BUILD_MARKER), "w", encoding="utf-8") as fp:
        fp.write("Created by mlcat.tools.build_portable; this folder may be rebuilt "
                 "(its mlcat/, miniforge3/envs/ and model_bundle/ are replaced).\n"
                 f"built: {time.strftime('%Y-%m-%d %H:%M:%S')} ({plat})\n"
                 f"envs: {', '.join(envs)}\n"
                 f"model weights bundled: {'yes' if weights else 'no'}"
                 + (f" ({len(weights)} file(s))" if weights else "") + "\n")

    launcher = "run_mlcat.bat" if IS_WIN else "run_mlcat.sh"
    log(f"DONE. Portable build ready at {dest}")
    log(f"Verify here with:  {os.path.join(dest, launcher)} --selftest")


if __name__ == "__main__":
    main()
