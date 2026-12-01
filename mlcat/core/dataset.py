"""
core/dataset.py
Turn a folder of DFT calculations into a database (ASE sqlite .db — which fairchem
can train on directly — and, optionally, an ASE LMDB), then benchmark an MLIP
model's energy & force accuracy against it.

Parsing uses ASE's readers (OUTCAR / vasprun.xml / .traj / .extxyz), so every
completed ionic step (an SCF-converged point with energy + forces) is available.
Convergence filtering is by the max force per frame:
  * "geom_converged"  : the final frame of runs whose last frame has fmax < tol
  * "scf_not_geom"    : all frames with fmax >= tol (valid SCF points off the minimum)
  * "all"             : every frame
"""
from __future__ import annotations

import os

import numpy as np

PARSE_MODES = ("all", "geom_converged", "scf_not_geom")


def _fmax(forces) -> float:
    f = np.asarray(forces, dtype=float)
    return float((f ** 2).sum(axis=1).max() ** 0.5) if len(f) else 0.0


def find_calc_files(root: str) -> list[str]:
    """Recursively find DFT outputs / trajectories under root.

    A single VASP calculation often leaves BOTH an OUTCAR and a vasprun.xml in
    the same directory; parsing both would write the identical calculation twice.
    Per directory we therefore keep at most ONE of the VASP pair, preferring
    vasprun.xml over OUTCAR. Trajectory/coordinate files (.traj/.extxyz/.xyz) are
    independent datasets and are always kept.
    """
    out = []
    for dp, _, files in os.walk(root):
        vaspruns, outcars, others = [], [], []
        for f in files:
            fl = f.lower()
            if fl == "vasprun.xml":
                vaspruns.append(os.path.join(dp, f))
            elif f.startswith("OUTCAR"):
                outcars.append(os.path.join(dp, f))
            elif fl.endswith((".traj", ".extxyz")) or fl.endswith(".xyz"):
                others.append(os.path.join(dp, f))
        # Prefer vasprun.xml; else OUTCAR. Never include both of the VASP pair.
        if vaspruns:
            out.extend(vaspruns)
        elif outcars:
            out.extend(outcars)
        out.extend(others)
    return sorted(out)


def _read_frames(path: str):
    """Return [(atoms, energy, forces), ...] for all readable frames with E+F."""
    from ase.io import read
    try:
        frames = read(path, index=":")
    except Exception:
        try:
            frames = [read(path)]
        except Exception:
            return []
    if not isinstance(frames, list):
        frames = [frames]
    out = []
    for a in frames:
        try:
            e = float(a.get_potential_energy())
            f = np.asarray(a.get_forces(), dtype=float)
        except Exception:
            continue
        out.append((a, e, f))
    return out


_GGA_NAMES = {"RP": "RPBE", "PE": "PBE", "PS": "PBEsol", "91": "PW91",
              "RE": "revPBE", "B5": "BEEF-vdW", "OR": "optPBE", "BO": "optB88",
              "MK": "optB86b", "AM": "AM05", "--": "PBE(POTCAR default)"}


def _gga_to_name(g) -> str:
    if not g:
        return "?"
    g = str(g).strip().strip('"')
    return _GGA_NAMES.get(g[:2].upper() if g[:2] != "--" else "--", g)


def detect_functional(path: str) -> str:
    """Best-effort XC functional for a VASP calc (RPBE/PBE/PBEsol/SCAN/…) or '?'.

    Reads the GGA/METAGGA tag from vasprun.xml or OUTCAR (lightweight scan), or an
    INCAR in the same directory. Lets the user confirm e.g. that all calcs are RPBE.
    """
    import re
    base = os.path.basename(path).lower()
    try:
        if base == "vasprun.xml":
            with open(path, "r", errors="ignore") as f:
                head = f.read(400000)
            # allow XML attributes between the name and '>', e.g.
            # <i name="METAGGA" type="string">SCAN</i> / <i name="GGA" type="string">PE</i>
            m = re.search(r'name="METAGGA"[^>]*>\s*([A-Za-z0-9]+)\s*<', head)
            if m and m.group(1).strip() not in ("", "--", "None"):
                return m.group(1).strip()
            m = re.search(r'name="GGA"[^>]*>\s*([A-Za-z0-9\- ]+?)\s*<', head)
            if m:
                return _gga_to_name(m.group(1))
        elif base.startswith("outcar"):
            with open(path, "r", errors="ignore") as f:
                txt = f.read(300000)
            m = re.search(r"METAGGA\s*=\s*([A-Za-z0-9]+)", txt)
            if m and m.group(1).strip() not in ("", "--", "None"):
                return m.group(1).strip()
            m = re.search(r"GGA\s*=\s*([A-Za-z0-9\-]+)", txt)
            if m:
                return _gga_to_name(m.group(1))
    except Exception:
        pass
    try:
        inc = os.path.join(os.path.dirname(path), "INCAR")
        if os.path.exists(inc):
            with open(inc, "r", errors="ignore") as f:
                txt = f.read()
            m = re.search(r"(?im)^\s*GGA\s*=\s*([A-Za-z0-9\-]+)", txt)
            if m:
                return _gga_to_name(m.group(1))
    except Exception:
        pass
    return "?"


def parse_dft_folder(root: str, *, fmax: float = 0.05, mode: str = "all",
                     max_per_calc: int | None = None, progress=None) -> list[dict]:
    """Parse a folder of DFT calcs into records (each with a SinglePointCalculator)."""
    from ase.calculators.singlepoint import SinglePointCalculator
    files = find_calc_files(root)
    records = []
    for k, path in enumerate(files):
        if progress:
            progress(k, len(files), os.path.basename(os.path.dirname(path)) or os.path.basename(path))
        frames = _read_frames(path)
        if not frames:
            continue
        func = detect_functional(path)
        fmaxes = [_fmax(f) for (_, _, f) in frames]
        last_conv = fmaxes[-1] < fmax
        if mode == "geom_converged":
            chosen = [(len(frames) - 1, frames[-1])] if last_conv else []
        elif mode == "scf_not_geom":
            chosen = [(i, frames[i]) for i in range(len(frames)) if fmaxes[i] >= fmax]
        else:
            chosen = list(enumerate(frames))
        if max_per_calc:
            chosen = chosen[:max_per_calc]
        for i, (a, e, f) in chosen:
            atoms = a.copy()
            atoms.calc = SinglePointCalculator(atoms, energy=e, forces=f)
            records.append({"atoms": atoms, "energy": e, "forces": f, "fmax": fmaxes[i],
                            "n_atoms": len(atoms), "source": os.path.relpath(path, root),
                            "frame": i, "converged": bool(fmaxes[i] < fmax),
                            "functional": func})
    if progress:
        progress(len(files), len(files), "done")
    return records


def write_database(records, out_dir, *, name="dataset", write_lmdb=False,
                   lmdb_map_gb=2, progress=None) -> dict:
    """Write records to <out_dir>/<name>.db (sqlite; fairchem-readable) and,
    if write_lmdb, also <name>.aselmdb (LMDB pre-allocates ~lmdb_map_gb on Windows)."""
    from ase.db import connect
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    n = len(records)
    db_path = os.path.join(out_dir, name + ".db")
    if os.path.exists(db_path):
        os.remove(db_path)
    con = connect(db_path)
    for k, r in enumerate(records):
        if progress:
            progress(k, n, "writing .db")
        con.write(r["atoms"], source=r["source"], frame=r["frame"],
                  maxforce=float(r["fmax"]), converged=bool(r["converged"]),
                  functional=str(r.get("functional", "?")))
    # Release the SQLite handle, else Windows keeps the .db file locked and a
    # second write_database() to the same path fails with WinError 32. ASE's
    # Database caches the sqlite3 connection, so close it explicitly + force GC.
    import gc
    for _attr in ("close",):
        try:
            getattr(con, _attr)()
        except Exception:
            pass
    for _attr in ("connection", "_connection"):
        _c = getattr(con, _attr, None)
        if _c is not None:
            try:
                _c.close()
            except Exception:
                pass
    del con
    gc.collect()
    paths["db"] = db_path

    if write_lmdb:
        import lmdb
        lp = os.path.join(out_dir, name + ".aselmdb")
        if os.path.exists(lp):
            os.remove(lp)
        _orig = lmdb.open

        def _patched(*a, **kw):
            kw["map_size"] = int(lmdb_map_gb * 1024 ** 3)   # Windows lmdb pre-allocates this
            return _orig(*a, **kw)
        lmdb.open = _patched
        try:
            con2 = connect(lp)
            for k, r in enumerate(records):
                if progress:
                    progress(k, n, "writing .aselmdb")
                con2.write(r["atoms"], source=r["source"], frame=r["frame"],
                           functional=str(r.get("functional", "?")))
            del con2
            paths["lmdb"] = lp
        finally:
            lmdb.open = _orig
    if progress:
        progress(n, n, "done")
    return paths


def benchmark(records, predict_fn, *, progress=None, should_stop=None) -> dict:
    """Compare predicted vs reference energies & forces.

    predict_fn(atoms) -> (energy_ev, forces_ndarray) or (None, None).
    Force accuracy includes component MAE/RMSE, magnitude MAE, and DIRECTION
    (mean cosine similarity + the equivalent mean angular error in degrees).
    """
    e_ref, e_pred, e_pa_err = [], [], []
    f_ref_all, f_pred_all, cosines, mag_errs = [], [], [], []
    per = []
    n = len(records)
    n_error = 0
    error_sample = None
    n_force_eval = 0
    n_force_error = 0
    force_error_sample = None
    for k, r in enumerate(records):
        if should_stop and should_stop():
            break
        if progress:
            progress(k, n, r["source"])
        err = None
        try:
            pr = predict_fn(r["atoms"])
        except Exception as ex:
            pr, err = None, str(ex)
        # predict_fn may return (energy, forces) OR (energy, forces, error)
        if pr is None:
            e_p, f_p = None, None
        elif len(pr) >= 3:
            e_p, f_p = pr[0], pr[1]; err = err or pr[2]
        else:
            e_p, f_p = pr[0], pr[1]
        # a stop that landed DURING this prediction discards the active frame, so
        # a cancelled prediction is never counted in n_eval or the aggregate
        if should_stop and should_stop():
            break
        # a non-finite energy (nan/inf from an unstable backend) is NOT a valid
        # result: treat it as a failed prediction so it can't poison the metrics
        if e_p is not None and not np.isfinite(e_p):
            err = err or "non-finite prediction energy"
            e_p = None
        rec = {"source": r["source"], "frame": r["frame"], "n_atoms": r["n_atoms"],
               "e_ref": r["energy"], "e_pred": e_p}
        if e_p is None:
            # a failed prediction: record the reason so a broken backend is not
            # silently reported as an empty-but-complete benchmark
            n_error += 1
            if err:
                rec["error"] = err
                if error_sample is None:
                    error_sample = err
            per.append(rec); continue
        na = max(r["n_atoms"], 1)
        e_ref.append(r["energy"]); e_pred.append(e_p)
        e_pa_err.append(abs(e_p - r["energy"]) / na)
        rec["e_err"] = e_p - r["energy"]
        rec["e_err_per_atom"] = (e_p - r["energy"]) / na
        if f_p is not None:
            f_p = np.asarray(f_p, dtype=float); f_r = np.asarray(r["forces"], dtype=float)
            if f_p.shape != f_r.shape or not f_p.size:
                rec["force_error"] = "force shape mismatch"
                n_force_error += 1
                force_error_sample = force_error_sample or "force shape mismatch"
            elif not (np.isfinite(f_p).all() and np.isfinite(f_r).all()):
                # finite energy but non-finite forces: keep the energy, drop this
                # force frame from force metrics/parity and flag it
                rec["force_error"] = "non-finite forces"
                n_force_error += 1
                force_error_sample = force_error_sample or "non-finite forces"
            else:
                f_ref_all.append(f_r); f_pred_all.append(f_p)
                n_force_eval += 1
                mag_p = np.linalg.norm(f_p, axis=1)
                mag_r = np.linalg.norm(f_r, axis=1)
                # direction is only meaningful where the force is non-negligible
                sig = (mag_p > 1e-3) & (mag_r > 1e-3)
                rec_cos = None
                if sig.any():
                    c = (f_p[sig] * f_r[sig]).sum(axis=1) / (mag_p[sig] * mag_r[sig])
                    cosines.extend(c.tolist()); rec_cos = float(np.mean(c))
                mag_errs.extend(np.abs(mag_p - mag_r).tolist())
                rec["f_mae"] = float(np.abs(f_p - f_r).mean())
                rec["f_cos"] = rec_cos
        elif r.get("forces") is not None and np.asarray(r["forces"]).size:
            # the reference frame HAS forces but the model returned none: this is a
            # force-coverage gap, not a silent pass
            rec["force_error"] = "missing predicted forces"
            n_force_error += 1
            force_error_sample = force_error_sample or "missing predicted forces"
        per.append(rec)

    ea = np.asarray(e_ref); ep = np.asarray(e_pred)

    def mae(a, b):
        return float(np.abs(a - b).mean()) if len(a) else None

    def rmse(a, b):
        return float(np.sqrt(((a - b) ** 2).mean())) if len(a) else None

    agg = {"n_total": n, "n_eval": len(ea), "n_error": n_error,
           "error_sample": error_sample,
           "n_force_eval": n_force_eval, "n_force_error": n_force_error,
           "force_error_sample": force_error_sample,
           "e_mae": mae(ep, ea), "e_rmse": rmse(ep, ea),
           "e_mae_per_atom": float(np.mean(e_pa_err)) if e_pa_err else None,
           "e_rmse_per_atom": (float(np.sqrt(np.mean(np.square(e_pa_err))))
                               if e_pa_err else None)}
    force_parity = None
    if f_ref_all:
        Fr = np.vstack(f_ref_all); Fp = np.vstack(f_pred_all)
        f_mae = float(np.abs(Fp - Fr).mean())
        f_rmse = float(np.sqrt(((Fp - Fr) ** 2).mean()))
        agg["f_mae"] = f_mae
        agg["f_rmse"] = f_rmse
        agg["f_mag_mae"] = float(np.mean(mag_errs)) if mag_errs else None
        agg["f_cos_mean"] = float(np.mean(cosines)) if cosines else None
        # TRUE mean angular error = mean of per-component angles, NOT
        # arccos(mean cosine) (which is a biased Jensen approximation).
        agg["f_angle_mean_deg"] = (
            float(np.mean(np.degrees(np.arccos(np.clip(np.asarray(cosines), -1, 1)))))
            if cosines else None)
        # full-data force R^2 vs the y=x line (so the parity dialog reports the
        # same number as the comparison table, not a subsample re-computation)
        rfull = Fr.reshape(-1); pfull = Fp.reshape(-1)
        ss_res = float(((pfull - rfull) ** 2).sum())
        ss_tot = float(((rfull - rfull.mean()) ** 2).sum())
        agg["f_r2"] = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        # Flatten per-component forces (ref vs pred) for a force parity plot.
        # Subsample to a fixed cap so the scatter stays light for large sets;
        # carry the FULL-data metrics so the dialog displays those, not subsample.
        rf, pf = rfull, pfull
        cap = 40000
        if rf.size > cap:
            idx = np.linspace(0, rf.size - 1, cap).astype(int)
            rf, pf = rf[idx], pf[idx]
        force_parity = {"ref": rf.astype(float), "pred": pf.astype(float),
                        "n_components": int(Fr.size), "n_plotted": int(rf.size),
                        "f_mae": f_mae, "f_rmse": f_rmse, "f_r2": agg["f_r2"]}
    if progress:
        progress(n, n, "done")
    return {"aggregate": agg, "per_structure": per, "force_parity": force_parity}
