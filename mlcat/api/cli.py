"""
mlcat command line (no GUI); `mlcat` with no command (or `mlcat gui`) opens the GUI.

    mlcat info   BULK
    mlcat slabs  BULK --miller 100 111 --thickness 10 14 18 --out slabs/
    mlcat run    BULK --miller 100 111 --thickness 10 14 18 --backend uma --out results/
    mlcat vasp   BULK --miller 100 111 --thickness 10 14 --out dft_inputs.zip [--refs]
    mlcat wulff  BULK --gamma 100=1.45 111=1.28 110=1.52 [--out wulff.png]

BULK is a structure file (POSCAR, CIF, ...), an 'mp-XXXX' id (needs
$MLCAT_MP_API_KEY) or a bundled example: Cu, InPd, PdZn.
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def _miller(tok: str) -> tuple:
    import re
    from mlcat.core.surface_generator import parse_miller_string
    tok = tok.strip().strip("()[]")     # main() prefixes "-…" tokens with a space
    if re.fullmatch(r"(-?\d){3}", tok):              # 111, 1-10, -1-1-1
        got = [tuple(int(x) for x in re.findall(r"-?\d", tok))]
    else:                                            # 1,1,0 / "1 1 0"
        got = parse_miller_string(tok)
    if len(got) != 1:
        raise argparse.ArgumentTypeError(f"bad Miller index {tok!r} (use 111, 1-10 or 1,1,0)")
    return got[0]


def _positive(tok: str) -> float:
    import math
    v = float(tok)
    if not (v > 0 and math.isfinite(v)):
        raise argparse.ArgumentTypeError(f"must be > 0, got {tok!r}")
    return v


def _kv(it: str, what: str):
    if "=" not in it:
        raise SystemExit(f"--{what} expects KEY=VALUE, got {it.strip()!r}")
    k, v = it.split("=", 1)
    return k.strip(), v.strip()


def _kv_floats(items, what) -> dict:
    out = {}
    for it in items or []:
        k, v = _kv(it, what)
        try:
            out[k] = float(v)
        except ValueError:
            raise SystemExit(f"--{what}: {v!r} is not a number (in {it.strip()!r})")
    return out


def _add_bulk_and_slabs(p, with_slabs=True):
    p.add_argument("bulk", help="structure file, mp-XXXX id, or example name (Cu, InPd, PdZn)")
    if with_slabs:
        p.add_argument("--miller", nargs="+", type=_miller,
                       help="Miller indices, e.g. 100 111 1-10 (default: all up to --max-index)")
        p.add_argument("--max-index", type=int, default=1)
        p.add_argument("--thickness", nargs="+", type=_positive, default=[10, 14, 18, 22],
                       help="slab thicknesses in Å (≥ 2 values for Method 3)")
        p.add_argument("--vacuum", type=_positive, default=15.0, help="vacuum thickness, Å")
        p.add_argument("--z-cutoff", type=float, default=4.0,
                       help="free (relaxed) layer at each surface, Å")
        p.add_argument("--z-along", choices=["c", "normal"], default="c")


def _add_ff(p):
    p.add_argument("--backend", choices=["uma", "emt"], default="uma")
    p.add_argument("--model", default=None, help="UMA checkpoint name (default uma-s-1p1)")
    p.add_argument("--task", default="oc20", help="UMA task head (default oc20)")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--models-dir", default=None,
                   help="folder with <model>.pt (default $MLCAT_MODELS_DIR)")
    p.add_argument("--checkpoint", default=None, help="explicit UMA .pt file")
    p.add_argument("--fmax", type=float, default=0.05)
    p.add_argument("--steps", type=int, default=300)


def _ff(a):
    from mlcat.constants import DEFAULT_UMA_MODEL
    from .calculators import ForceField
    return ForceField(a.backend, model=a.model or DEFAULT_UMA_MODEL, task=a.task,
                      device=a.device, models_dir=a.models_dir, checkpoint=a.checkpoint)


def _slabs(a, bulk):
    from mlcat.core.surface_generator import enumerate_miller_indices, generate_slab_series
    millers = a.miller or enumerate_miller_indices(bulk, a.max_index)
    return generate_slab_series(bulk, millers, a.thickness, min_vacuum_size=a.vacuum,
                                z_cutoff=a.z_cutoff, z_along=a.z_along)


def cmd_info(a):
    from .structures import load_bulk, structure_info
    print(json.dumps(structure_info(load_bulk(a.bulk)), indent=2))


def cmd_slabs(a):
    from mlcat.core.optimizer import _write_poscar_by_species
    from .structures import load_bulk
    bulk = load_bulk(a.bulk)
    slabs = _slabs(a, bulk)
    index = []
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    for sd in slabs:
        h = "".join(str(x) for x in sd["miller"]).replace("-", "m")
        name = f"{sd['uid']}_{h}_t{sd['index']}_{sd['thickness']:g}A.vasp"
        if a.out:     # one block per species (one POTCAR per element); fixed atoms kept
            _write_poscar_by_species(os.path.join(a.out, name), sd["atoms"])
        index.append({"file": name, "label": sd["label"], "miller": list(sd["miller"]),
                      "thickness_A": sd["thickness"], "n_atoms": len(sd["atoms"]),
                      "symmetric": sd["symmetric"], "top": sd.get("top_element"),
                      "composition": sd.get("composition")})
        print(f"{name:<40} N={len(sd['atoms']):<4} {sd['label']}")
    if a.out:
        with open(os.path.join(a.out, "slabs.json"), "w", encoding="utf-8") as fh:
            json.dump(index, fh, indent=2)
        print(f"wrote {len(index)} slab(s) to {a.out}")


def cmd_run(a):
    from .references import References
    from .workflow import SurfaceEnergyWorkflow
    wf = SurfaceEnergyWorkflow(a.bulk, ff=_ff(a), millers=a.miller, max_index=a.max_index,
                               thicknesses=tuple(a.thickness), vacuum=a.vacuum,
                               z_cutoff=a.z_cutoff, z_along=a.z_along, fmax=a.fmax,
                               steps=a.steps, min_r2=a.min_r2, verbose=not a.quiet)
    # validate every input BEFORE the (long) relaxations
    methods = tuple(dict.fromkeys(a.methods))
    refs = None
    mu = _kv_floats(a.mu, "mu")
    if a.bulk_energy is not None and not mu:
        raise SystemExit("--bulk-energy needs --mu (typed μ° of every element)")
    if mu:
        if a.bulk_energy is None:
            raise SystemExit("--mu needs --bulk-energy (eV/atom of the bulk compound)")
        try:
            refs = References.from_values(mu, bulk_energy_per_atom=a.bulk_energy,
                                          structure=wf.bulk)
        except ValueError as e:
            raise SystemExit(f"--mu / --bulk-energy: {e}")
    ref_kw = {"source": a.refs, "relax_cell": a.relax_cell_refs}
    if a.refs == "none" and refs is None:
        if any(m in (1, 2) for m in methods):
            raise SystemExit("--refs none allows only Method 3: use --methods 3 "
                             "(or give --mu/--bulk-energy, or another --refs)")
        ref_kw = {}
    elif refs is None and any(m in (1, 2) for m in methods):
        from .references import _mp_key
        if a.refs == "mp" and not _mp_key(None):
            raise SystemExit("--refs mp needs a Materials Project key in $MLCAT_MP_API_KEY "
                             "(or $MP_API_KEY); or use --refs ase / --mu")
        if a.refs == "mp" or (a.refs == "auto" and _mp_key(None)):
            try:
                import mp_api.client  # noqa: F401
            except ImportError:
                raise SystemExit("Materials Project references need mp-api (from the mlcat "
                                 "source folder: pip install \".[mp]\"); or use --refs ase")
    if a.wulff_method is not None and a.wulff_method not in methods:
        raise SystemExit(f"--wulff-method {a.wulff_method} is not among --methods "
                         f"{' '.join(map(str, methods))}")
    wf.run(methods=methods, references=refs, reference_kw=ref_kw,
           wulff_method=a.wulff_method)
    if a.out:
        files = wf.save(a.out)
        print("written:", ", ".join(os.path.basename(p) for p in files.values()))
    elif a.quiet:
        for t in wf.tables.values():
            print(t.summary())
        if wf.wulff is not None:
            print(wf.wulff.summary())
    missing = wf.missing_methods(methods)
    problems = list(wf.errors) + ([f"no result for Method(s) {', '.join(map(str, missing))}"]
                                  if missing else [])
    if a.quiet:                      # otherwise the workflow has printed them already
        for msg in wf.errors:
            print(f"warning: {msg}", file=sys.stderr)
    if missing:
        print(f"warning: {problems[-1]}", file=sys.stderr)
    # non-zero when anything asked for is missing (outputs are still written)
    return 1 if problems else 0


def cmd_vasp(a):
    from .dft import write_vasp_bulk_inputs, write_vasp_inputs
    from .references import elemental_structures
    from .structures import load_bulk
    bulk = load_bulk(a.bulk)
    incar = _kv_any(a.incar)            # applied to slabs AND references alike
    structs = None
    if a.refs:                          # fetch the references first: fail before writing
        structs = {f"bulk_{bulk.composition.reduced_formula}": bulk}
        for el, (s, _desc) in elemental_structures(
                [str(e) for e in bulk.composition.elements], source=a.ref_source).items():
            structs[f"ref_{el}"] = s
    slabs = _slabs(a, bulk)
    out = a.out
    write_vasp_inputs(slabs, out, incar_overrides=incar)
    print(f"slab inputs ({len(slabs)} slab(s)) -> {out}")
    if structs:
        full = os.path.abspath(out)
        root, ext = os.path.splitext(full)
        bout = (f"{root}_bulk_refs{ext}" if ext.lower() == ".zip"
                else f"{full}_bulk_refs")                     # a sibling folder
        write_vasp_bulk_inputs(structs, bout, incar_overrides=incar)
        print(f"bulk/elemental reference inputs ({len(structs)}) -> {bout}")


def _kv_any(items) -> dict:
    out = {}
    for it in items or []:
        k, v = _kv(it, "incar")
        try:
            v = int(v)
        except ValueError:
            try:
                v = float(v)
            except ValueError:
                pass
        out[k.strip().upper()] = v
    return out


def cmd_wulff(a):
    from .structures import load_bulk
    from .wulff import build_wulff
    bulk = load_bulk(a.bulk)
    gam = {}
    for it in a.gamma:
        h, g = _kv(it, "gamma")
        try:
            gam[_miller(h)] = float(g)
        except (ValueError, argparse.ArgumentTypeError) as e:
            raise SystemExit(f"--gamma: bad entry {it.strip()!r} ({e}); use e.g. 111=1.25")
    w = build_wulff(bulk, gam)
    print(w.summary())
    if a.out:
        if a.out.lower().endswith(".obj"):
            w.to_obj(a.out)
        else:
            w.to_png(a.out)
        print("written:", a.out)


def build_parser() -> argparse.ArgumentParser:
    from mlcat import __version__
    p = argparse.ArgumentParser(prog="mlcat", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"mlcat {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("info", help="show the (conventional) bulk structure")
    _add_bulk_and_slabs(s, with_slabs=False)
    s.set_defaults(func=cmd_info)

    s = sub.add_parser("slabs", help="generate slabs and write them as POSCARs")
    _add_bulk_and_slabs(s)
    s.add_argument("--out", default=None, help="output folder (default: list only)")
    s.set_defaults(func=cmd_slabs)

    s = sub.add_parser("run", help="full workflow: slabs → relax → refs → γ → Wulff")
    _add_bulk_and_slabs(s)
    _add_ff(s)
    s.add_argument("--methods", nargs="+", type=int, choices=[1, 2, 3], default=[1, 2, 3])
    s.add_argument("--refs", choices=["auto", "mp", "ase", "none"], default="auto",
                   help="elemental structures for μ°: Materials Project (needs "
                        "$MLCAT_MP_API_KEY), ase.build.bulk, auto (MP if a key is set, "
                        "else ASE) or none (Method 3 only)")
    s.add_argument("--relax-cell-refs", action="store_true",
                   help="also relax the cells of the elemental reference solids "
                        "(default: positions only, as in the GUI); the bulk compound "
                        "always keeps the lattice the slabs are cut from")
    s.add_argument("--mu", nargs="+", metavar="EL=eV",
                   help="typed μ° (eV/atom), e.g. Pd=-5.18 In=-2.71 (with --bulk-energy)")
    s.add_argument("--bulk-energy", type=float, default=None,
                   help="typed bulk compound energy, eV/atom")
    s.add_argument("--min-r2", type=float, default=0.90, help="Method 3 minimum R²")
    s.add_argument("--wulff-method", type=int, choices=[1, 2, 3], default=None)
    s.add_argument("--out", default=None, help="output folder")
    s.add_argument("--quiet", action="store_true")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("vasp", help="write VASP inputs for the slabs (and references)")
    _add_bulk_and_slabs(s)
    s.add_argument("--out", required=True, help="a .zip file or a folder")
    s.add_argument("--incar", nargs="+", metavar="KEY=VAL", help="INCAR overrides")
    s.add_argument("--refs", action="store_true",
                   help="also write bulk + elemental reference inputs")
    s.add_argument("--ref-source", choices=["auto", "mp", "ase"], default="auto")
    s.set_defaults(func=cmd_vasp)

    s = sub.add_parser("wulff", help="Wulff shape from given γ (J/m²)")
    _add_bulk_and_slabs(s, with_slabs=False)
    s.add_argument("--gamma", nargs="+", required=True, metavar="HKL=J/m2")
    s.add_argument("--out", default=None, help="wulff.png or wulff.obj")
    s.set_defaults(func=cmd_wulff)
    return p


_MILLER_TOKEN = None


def _protect_negative(argv):
    """argparse reads a Miller token such as "-1-10" or "-111=1.2" as an unknown
    option; a leading space makes it a value (Miller parsing strips it). Only
    Miller-like tokens are touched (plain negative numbers already parse), and
    nothing after "--"."""
    import re
    global _MILLER_TOKEN
    if _MILLER_TOKEN is None:
        _MILLER_TOKEN = re.compile(r"-\d(-?\d){2}(=.*)?|-\d+,\s*-?\d+,\s*-?\d+(=.*)?")
    out, rest = [], False
    for t in argv:
        if t == "--":
            rest = True
        out.append(" " + t if (not rest and _MILLER_TOKEN.fullmatch(t)) else t)
    return out


def main(argv=None) -> int:
    import warnings
    warnings.filterwarnings("ignore", category=UserWarning)
    # output contains γ, Å, μ°: never crash on a console / redirected file whose
    # encoding cannot show them (e.g. cp1252, cp936 pipes on Windows)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(_protect_negative(argv))
    try:
        rc = args.func(args)
    except KeyboardInterrupt:
        return 130
    except SystemExit:
        raise
    except Exception as e:
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return int(rc or 0)


if __name__ == "__main__":
    sys.exit(main())
