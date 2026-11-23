"""
core/batch.py
Package a batch of structures + a standalone relaxation script + a SLURM
submission script, so heavy jobs can be shipped to a cluster instead of running
locally. The generated ``mlcat_job.py`` has NO dependency on the mlcat package —
it only needs ASE + the chosen backend on the server.
"""
from __future__ import annotations

import json
import os

from ase.io import write as ase_write


_RUN_SCRIPT = r'''#!/usr/bin/env python3
"""Standalone mlcat batch relaxation (generated). Runs on a server with only
ASE + the chosen backend installed. Reads structures/*.extxyz, relaxes each,
writes relaxed/*.extxyz + results.csv."""
import os, glob, csv, json, traceback
from ase.io import read, write
from ase.optimize import LBFGS

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(HERE, "job.json")))
BACKEND, FMAX, STEPS = CFG["backend"], CFG["fmax"], CFG["steps"]
MODEL, TASK = CFG.get("model", "uma-s-1p1"), CFG.get("task", "oc20")


def make_calc():
    if BACKEND in ("uma", "mlff"):
        from fairchem.core import pretrained_mlip, FAIRChemCalculator
        md = CFG.get("models_dir", "")
        cand = os.path.join(md, MODEL + ".pt") if md else ""
        unit = (pretrained_mlip.load_predict_unit(cand) if cand and os.path.exists(cand)
                else pretrained_mlip.get_predict_unit(MODEL))
        return FAIRChemCalculator(unit, task_name=TASK)
    if BACKEND == "emt":
        from ase.calculators.emt import EMT; return EMT()
    if BACKEND == "mace":
        m = CFG.get("mace_model", "medium")
        dev = CFG.get("mace_device", "cpu")
        if m.startswith("off-") and len(m) > 4:
            from mace.calculators import mace_off
            return mace_off(model=m[4:], device=dev, default_dtype="float64")
        from mace.calculators import mace_mp
        return mace_mp(model=m, device=dev, default_dtype="float64")
    if BACKEND == "xtb":
        from tblite.ase import TBLite
        return TBLite(method=CFG.get("xtb_method", "GFN2-xTB"))
    if BACKEND == "ocp":
        ckpt = CFG.get("ocp_checkpoint", "")
        if not ckpt:
            raise SystemExit(
                "OCP backend requires a checkpoint: set 'ocp_checkpoint' "
                "to the path of your .pt checkpoint file in job.json")
        from fairchem.core import OCPCalculator
        return OCPCalculator(checkpoint_path=ckpt, cpu=True)
    raise SystemExit("unknown backend " + BACKEND)


def main():
    os.makedirs(os.path.join(HERE, "relaxed"), exist_ok=True)
    calc = make_calc()
    rows = []
    for p in sorted(glob.glob(os.path.join(HERE, "structures", "*.extxyz"))):
        name = os.path.splitext(os.path.basename(p))[0]
        try:
            atoms = read(p)
            if BACKEND == "ocp":
                import numpy as _np
                atoms.set_tags(_np.ones(len(atoms), dtype=int))
            atoms.calc = calc
            conv = LBFGS(atoms, logfile=None).run(fmax=FMAX, steps=STEPS)
            f = atoms.get_forces()
            fm = float((f ** 2).sum(axis=1).max() ** 0.5)
            e = float(atoms.get_potential_energy())
            write(os.path.join(HERE, "relaxed", name + ".extxyz"), atoms)
            rows.append([name, e, fm, bool(conv)])
            print(name, "E=%.4f" % e, "fmax=%.4f" % fm, "conv=", conv, flush=True)
        except Exception:
            rows.append([name, "", "", "ERROR"])
            print(name, "FAILED\n", traceback.format_exc(), flush=True)
    with open(os.path.join(HERE, "results.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["name", "energy_eV", "fmax", "converged"]); w.writerows(rows)
    print("DONE", len(rows), "structures")


if __name__ == "__main__":
    main()
'''


def _slurm_script(s: dict, backend: str) -> str:
    env = s.get("env", "mlcat")
    lines = ["#!/bin/bash",
             f"#SBATCH --job-name={s.get('name', 'mlcat')}",
             f"#SBATCH --partition={s.get('partition', 'gpu')}",
             f"#SBATCH --nodes={s.get('nodes', 1)}",
             f"#SBATCH --ntasks-per-node={s.get('ntasks', 1)}",
             f"#SBATCH --cpus-per-task={s.get('cpus', 8)}"]
    if backend not in ("emt", "xtb"):
        lines.append(f"#SBATCH --gres=gpu:{s.get('gpus', 1)}")
    lines += [f"#SBATCH --time={s.get('time', '24:00:00')}",
              "#SBATCH --output=mlcat_%j.out", "",
              s.get("preamble", "# module load anaconda3   # adjust for your cluster"),
              f"source activate {env} 2>/dev/null || conda activate {env}",
              "python mlcat_job.py", ""]
    return "\n".join(lines)


def _readme(cfg: dict, s: dict) -> str:
    return (
        "mlcat batch job package\n=======================\n\n"
        f"backend={cfg['backend']}  model={cfg['model']}  task={cfg['task']}  "
        f"fmax={cfg['fmax']}  steps={cfg['steps']}\n\n"
        "Files:\n"
        "  structures/   input structures (.extxyz, with constraints)\n"
        "  job.json      job config read by mlcat_job.py\n"
        "  mlcat_job.py  standalone relaxation script (ASE + backend only)\n"
        "  submit.slurm  SLURM submission script\n\n"
        "On the server:\n"
        "  1) copy this folder over:   rsync -av <folder> user@cluster:~/\n"
        "  2) edit submit.slurm (partition, conda env, modules) for your cluster\n"
        "  3) sbatch submit.slurm      # or just: python mlcat_job.py\n\n"
        "Outputs: relaxed/*.extxyz and results.csv (name, energy_eV, fmax, converged).\n\n"
        "Server needs the chosen backend: fairchem-core (UMA), ASE (EMT),\n"
        "mace-torch (MACE), or tblite (xTB). For UMA, either set 'models_dir' in\n"
        "job.json to a folder containing <model>.pt, or allow the Hugging Face\n"
        "download (facebook/UMA is gated: accept its license and run `hf auth login`\n"
        "on the server first).\n")


def write_job_package(out_dir, structures, *, job="relax", backend="uma",
                      model="uma-s-1p1", task="oc20", fmax=0.05, steps=300,
                      models_dir="", mace_model="medium", mace_device="cpu",
                      xtb_method="GFN2-xTB", ocp_checkpoint="", slurm=None) -> str:
    """Write a self-contained job package to out_dir. structures = [(name, Atoms), ...]."""
    os.makedirs(os.path.join(out_dir, "structures"), exist_ok=True)
    for i, (name, atoms) in enumerate(structures):
        safe = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(name)) or f"s{i}"
        ase_write(os.path.join(out_dir, "structures", f"{i:03d}_{safe}.extxyz"), atoms)
    cfg = {"job": job, "backend": backend, "model": model, "task": task,
           "fmax": float(fmax), "steps": int(steps),
           "models_dir": "",  # server path differs — set on the server if using local UMA weights
           "mace_model": mace_model, "mace_device": mace_device, "xtb_method": xtb_method,
           "ocp_checkpoint": ocp_checkpoint}
    with open(os.path.join(out_dir, "job.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    with open(os.path.join(out_dir, "mlcat_job.py"), "w", encoding="utf-8", newline="\n") as f:
        f.write(_RUN_SCRIPT)
    with open(os.path.join(out_dir, "submit.slurm"), "w", encoding="utf-8", newline="\n") as f:
        f.write(_slurm_script(slurm or {}, backend))
    with open(os.path.join(out_dir, "README.txt"), "w", encoding="utf-8") as f:
        f.write(_readme(cfg, slurm or {}))
    return out_dir
