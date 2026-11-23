# mlcat — surface energy & Wulff construction with machine-learning potentials

**mlcat** is a desktop application (PySide6) **and** a Python package / command
line without any GUI dependency ([Python API and command line](#python-api-and-command-line-no-gui)),
both built on one shared core, that implement the workflow of

> J. Li, G. Sly, M. J. Janik (Penn State), *Leveraging Pretrained Machine
> Learning Models for Surface Energy Prediction and Wulff Construction of
> Intermetallic Nanoparticles.*

It cuts symmetric slabs from a bulk crystal, relaxes them with a pretrained
machine-learning force field (MLFF — fairchem **UMA** `uma-s-1p1` by default),
computes surface energies with the paper's three methods, builds the Wulff shape
with its facet area fractions, and benchmarks MLFF energies and forces directly
against your own DFT calculations.

| Page | What it does |
|------|--------------|
| **Surface Energy** | ① Load (file / Materials Project ID / pasted CIF) → ② Surfaces (symmetry-distinct Miller indices, thickness series) → ③ Preview → ④ Optimize (relax, or write VASP inputs — as generated or MLFF-pre-optimised —, or export a SLURM job) → ⑤ References (μ°, formation energy) → ⑥ Energies (Methods 1/2/3) → ⑦ Wulff (shape, area fractions, PNG/OBJ export) |
| **DFT Dataset** | parse a folder of VASP outputs (OUTCAR / vasprun.xml / .traj / .extxyz) into an ASE `.db` (+ optional `.aselmdb`), then benchmark one or several force fields against it: energy MAE/RMSE per atom, force MAE/RMSE, force magnitude and direction errors, parity plots (UMA entries name the task they used, e.g. `UMA · uma-s-1p1 · oc20`) |

### Surface-energy methods

All three use symmetric slabs (two identical surfaces, area *A* each);
1 eV/Å² = 16.0218 J/m². A facet without symmetric terminations (e.g. (1 1 1) of
a non-centrosymmetric B20 compound) is generated as asymmetric slabs (✗ in the
*sym* column of ② Surfaces); their γ is then the mean of the two different
surfaces, which ⑥ Energies and ⑦ Wulff point out. The **📐 Formulas** window on
the ⑥ Energies tab shows every number of your system term by term.

* **Method 1 — explicit decomposition.** With λ = a<sub>n</sub>/x<sub>n</sub>
  formula units of the bulk compound in the slab:
  γ = [E<sub>slab</sub> − λ·E<sub>comp</sub> − Σ<sub>i≠n</sub>(a<sub>i</sub> − λx<sub>i</sub>)μ<sub>i</sub>°] / 2A.
  The normalising element n is the **last** element of the *Bulk stoichiometry*
  field on ⑥ Energies (shown as `n=…` in the note column); for a
  non-stoichiometric slab γ depends on that choice (the excess of the other
  elements is referenced to their μ°) — reorder the field to change it.
* **Method 2 — formation-energy reference.**
  E<sub>ref</sub> = Σ<sub>i</sub> a<sub>i</sub>μ<sub>i</sub>° + N·E<sub>form</sub>,
  γ = (E<sub>slab</sub> − E<sub>ref</sub>) / 2A
* **Method 3 — reference-free linear fit** over a thickness series of one
  termination: E<sub>slab</sub>(N) = a·N + b, γ = b / 2A. It needs slabs of fixed
  composition (e.g. stoichiometric terminations); for symmetric terminations
  whose composition changes with thickness use Methods 1 or 2.

The paper uses Method 2 for all of its analyses: it treats non-stoichiometric
terminations without choosing an elemental reservoir.

### Reference energies: hybrid ML–DFT workflow (recommended)

Methods 1 and 2 subtract bulk-derived references (μ°, the bulk energy,
E<sub>form</sub>) from the slab energy, and **where those references come from
controls the accuracy** (paper §3.2). UMA's `oc20` task gives accurate slab
energies, but its elemental and bulk energies carry a systematic offset, so
using the *same* model and task for the references (full ML) gives poor surface
energies.

| Scheme | Slabs | μ°, bulk energy, E<sub>form</sub> | In the paper (γ RMSE vs DFT, UMA-S) |
|--------|-------|-----------------------------------|-------------------------------------|
| **Hybrid ML–DFT** (recommended) | UMA, task `oc20` | DFT with the functional the model was trained on (RPBE for `oc20`) | 0.0029 eV/Å² |
| Mixed task (no DFT) | UMA, task `oc20` | UMA, task `omat` | 0.020 eV/Å²; 0.0085 eV/Å² after a linear correction that mlcat does **not** apply |
| Full ML | UMA, task `oc20` | UMA, task `oc20` | 0.19 eV/Å² |

In mlcat:

* **Hybrid** — relax the slabs on ④ Optimize (UMA, task `oc20`). On ⑤ References
  type the DFT energy per atom of each elemental solid into table A and click
  *Save μ° to session*, enter the DFT bulk energy per formula unit in B and
  click *Compute from value above*. Then compute **Method 2** on ⑥ Energies.
* **Mixed task** — relax the slabs with task `oc20` first, then switch the task to
  `omat` on ④ Optimize and use *Auto-compute via MP* and *Relax bulk + compute
  (current backend)* on ⑤ References; switch back to `oc20` before relaxing more
  slabs. (Surface energies never combine slabs relaxed with different force
  fields or tasks: ⑥ Energies uses the slabs of the force field chosen under
  *Slabs relaxed with* and says which were left out.)
* *Auto-compute via MP* and *Relax bulk + compute* always use the current
  backend, model and task; with the slab settings that is the full-ML scheme.

### Force-field backends

| Backend | Runs | Notes |
|---------|------|-------|
| `uma` (default) | in-process, NVIDIA GPU if available | fairchem-core; checkpoints `uma-s-1p1` (default), `uma-s-1p2`, `uma-m-1p1`; tasks `oc20` / `omat` / `omol` / `odac` |
| `emt` | in-process, CPU | ASE EMT — instant tests for Cu, Ag, Au, Ni, Pd, Pt, Al |
| `mace`, `xtb`, `ocp` | optional, each in its own conda env (subprocess) | see [Optional backends](#optional-backends) |
| DFT (VASP files) | — | writes POSCAR / INCAR / KPOINTS (+ POTCAR note) per slab into a zip: the slabs as generated or, once relaxed, their MLFF-relaxed geometries (MLFF pre-optimisation before DFT, paper §3.4); the INCAR / KPOINTS are a generic PBE template to adapt |

---

## Installation

Requirements: Windows 10/11 or Linux (64-bit), Python 3.11–3.13 (tested with
3.12). An NVIDIA GPU is recommended for UMA (tested on an 8 GB RTX 3070 with
`uma-s-1p1`; `uma-m-1p1` is an ~11 GB checkpoint and needs a large-memory GPU).
UMA also runs on the CPU — fine for small slabs, slow for big ones.

### 1. Python environment

```bash
conda env create -f environment.yml     # Python 3.12 + the tested dependency versions
conda activate mlcat
pip install -e ".[all]"                 # from this folder; adds the `mlcat` command
```

`environment.yml` installs the CUDA 12.8 build of PyTorch from the PyTorch package
index and fairchem-core from PyPI (edit the index URL inside for a CPU-only
build). It pins every direct dependency and the transitive packages whose code
the results depend on (pymatgen-core, huggingface-hub, ase-db-backends) to the
tested versions; pip resolves the rest. Without conda: install PyTorch first
(`pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128`),
then `pip install -e ".[all]"`. `pyproject.toml` only sets lower bounds, so a plain pip
install may pick newer, untested releases (a newer fairchem-core can even replace
the CUDA torch with PyPI's build); to get the tested set, install the versions
listed in `environment.yml` (e.g. copy them into a constraints file and use
`pip install -c constraints.txt -e ".[all]"`).

What to install:

| Install | You get |
|---------|---------|
| `pip install .` | Python API + command line (numpy, scipy, ASE, pymatgen; EMT backend, VASP inputs, methods, Wulff) — no GUI packages |
| `pip install ".[uma]"` | + fairchem UMA |
| `pip install ".[mp]"` | + Materials Project lookups |
| `pip install ".[gui]"` | + the desktop app (PySide6, VTK/pyvista viewers, matplotlib, plotly) |
| `pip install ".[all]"` | everything (= the full desktop app with UMA and MP) |

### 2. UMA model weights

The UMA checkpoints are published by Meta FAIR Chemistry under the **FAIR
Chemistry License** in the gated Hugging Face repository
[`facebook/UMA`](https://huggingface.co/facebook/UMA). They are **not
redistributed** with mlcat. Choose one of:

* **Download on first use** — request access on the `facebook/UMA` page, accept
  the license, create a *read* token in your Hugging Face settings and log in
  once:

  ```bash
  hf auth login            # older huggingface_hub versions: huggingface-cli login
  ```

  The first relaxation then downloads the checkpoint into the Hugging Face cache.
* **Local files (offline)** — put `<model>.pt` (e.g. `uma-s-1p1.pt`) in a folder
  and point mlcat at it: *Settings → Models folder*, or the environment variable
  `MLCAT_MODELS_DIR`, or `<MLCAT_HOME>/model_bundle/models/`. A local file always
  takes precedence over a download.

If a checkpoint can neither be found locally nor downloaded, the relaxation
reports why (missing access/login, offline, unknown name) — in a message box at
the end of the batch and in the *note* column of the Optimize table — instead of
crashing.

### 3. Materials Project API key (optional)

Only needed to load structures by MP ID (① Load) and for *Auto-compute via MP*
elemental references (⑤ References). Get a key at
<https://materialsproject.org/api> and set it as an environment variable —
it is then never written to disk:

```bash
export MLCAT_MP_API_KEY=<your key>          # PowerShell: $env:MLCAT_MP_API_KEY="<your key>"
```

(Entering it in *Settings → MP API key* also works; it is then stored in
`settings.json`. Do not commit that file.)

## Running

```bash
python -m mlcat              # or simply: mlcat  (or mlcat-gui)   -> the desktop app
python -m mlcat --selftest   # build the main window and exit (installation check)
mlcat --help                 # the command-line tools (no GUI), see below
```

On Windows you can also double-click **`run_mlcat.bat`**: it uses a bundled
runtime next to it (`miniforge3\envs\fairchem_UMA_NEW\python.exe`, portable
build) when present, otherwise the `python` on `PATH` (e.g. from a prompt where
`conda activate mlcat` was run), and keeps its settings in `config\` next to it.

## Quick start — InPd (B2) example

The example `mlcat/examples/InPd_POSCAR` is B2 (CsCl-type) InPd with
a = 3.25 Å.

1. **① Load** → *From file* → `mlcat/examples/InPd_POSCAR`.
2. **② Surfaces** → *Auto-enumerate*, max index **1**; tick **series:** and keep
   e.g. `10, 14, 18, 22` Å → **Generate slabs**. You get the (1 0 0), (1 1 0) and
   (1 1 1) terminations at every thickness; the *top* column names the outermost
   layer (In or Pd for (1 0 0) / (1 1 1), the mixed `In+Pd` layer for (1 1 0)).
   `relax z Å` (the free layer at each surface) is measured along the slab's c
   vector by default, as the paper's slab scripts did (*relax z along c (paper
   scripts)* is ticked); untick it to measure along the surface normal instead —
   this matters only for facets with an oblique c such as (1 1 1), whose γ then
   differs by 0.01–0.05 J/m² (see the TUTORIAL, ② Surfaces).
3. **④ Optimize** → Backend **UMA (MLFF)**, model **uma-s-1p1**, task **oc20** →
   *Select all* → **Relax selected** (progress in the status bar; **Stop** at any
   time). The batch keeps the backend, model and task it was started with. A
   slab whose new relaxation fails or is stopped keeps its earlier relaxation
   (the *note* column says so), and relaxing slabs that already hold a result
   from another force field asks first.
4. **⑤ References** → μ° for In and Pd and the InPd bulk energy. For the
   paper's recommended hybrid scheme type DFT values (see
   [Reference energies](#reference-energies-hybrid-mldft-workflow-recommended)):
   μ° into table A → *Save μ° to session*, bulk energy per formula unit →
   *Compute from value above*. For a quick all-ML run click *Auto-compute via MP*
   (needs the API key) and **Relax bulk + compute (current backend)**; these use
   the current backend, model and task. Where every reference came from
   (*typed*, or *relaxed* with which force field) is shown in table A and next to
   E<sub>form</sub>, saved with the project and written to the CSV.
5. **⑥ Energies** → **Compute Method 2** (the method the paper uses), and
   Methods 1 / 3 to compare. Every row names the force field and the
   termination (top layer, slab composition, number of atoms) and flags results
   whose slab relaxation hit the step limit; only slabs relaxed with one force
   field (*Slabs relaxed with*) are combined. For the stoichiometric (1 1 0)
   facet all three methods agree. The symmetric InPd (1 0 0) and (1 1 1) slabs
   are In- or Pd-rich, so their Method 3 fit is not applicable — use Methods 1/2
   for them (the tab lists them after *Compute Method 3*).
6. **⑦ Wulff** → pick the energy source (Method 1/2/3, or *Manual*: type
   `h k l γ` lines, γ in J/m², e.g. DFT values to compare with) → **Build /
   Refresh**: 3-D shape, γ per facet with area fractions, weighted γ,
   anisotropy, shape factor; export PNG or OBJ. Only converged, positive γ
   enter the shape; the status line names what was left out (a facet with
   γ ≤ 0 usually means the references do not match the slab force field).

Save the session with *File → Save project* (`.seproj`); *File → Export results
CSV* writes the references (value and source), all relaxations and surface
energies (with the force field, UMA task and model — for OCP the checkpoint
path — of each, and for Methods 1/2 the references they used). To refine the
slabs with DFT, choose **DFT (VASP files)** on ④ Optimize: after a relaxation
it offers to write the relaxed geometries as DFT starting points.

**No GPU or UMA access yet?** Load `mlcat/examples/Cu_POSCAR`, choose the
**EMT** backend and run the same steps (μ°(Cu) = bulk EMT energy). EMT is only a
toy model, but it is instant; mlcat reproduces plain-ASE EMT values of about
1.03 / 1.12 / 1.21 J/m² for Cu (1 1 1) / (1 0 0) / (1 1 0).

## Optional backends

MACE, xTB and OCP have dependencies that conflict with fairchem 2.x, so each runs
in its **own conda environment**, started as a subprocess per structure (slower
than in-process UMA/EMT). They are optional: if an environment is missing, the
relaxation (or benchmark) fails with a message saying which environment was not
found.

```bash
# MACE foundation models (tested: Python 3.11, mace-torch 0.3.16, CPU torch)
conda create -n mlcat_mace -c conda-forge python=3.11 -y
conda run -n mlcat_mace pip install mace-torch ase

# xTB via tblite (tested: Python 3.11, tblite-python 0.6.0)
conda create -n mlcat_xtb -c conda-forge python=3.11 ase tblite-python -y

# OCP checkpoints: an env with fairchem-core 1.x (provides OCPCalculator),
# installed following the fairchem v1 instructions, named e.g. fairchem_old_OCP
```

In *Settings*, the fields **MACE / xTB / OCP conda env** take an environment
**name** (looked up as `<root>/envs/<name>` under the conda installation that
runs mlcat, `$CONDA_EXE`'s root, `$MLCAT_HOME/miniforge3`, `~/miniforge3`,
`~/mambaforge`, `~/miniconda3`, `~/anaconda3`) **or a full path** to the
environment folder or its python executable. MACE downloads its foundation
models to `~/.cache/mace` on first use; the OCP backend needs the path of a
`.pt` checkpoint (Optimize tab or Settings). Results are labelled with the force
field that computed them, including the settings that change the energies:
e.g. `xtb:GFN2-xTB@1000K` (method and electronic temperature) or
`ocp:best_checkpoint.pt#1a2b3c` (checkpoint file name plus a tag of its full
path; tooltips and the CSV `model` column show the path), so slabs relaxed with
two checkpoints or two temperatures are never combined on ⑥ Energies.

## Python API and command line (no GUI)

The Surface Energy workflow is also available from Python and the shell, with
no Qt / VTK installed: `pip install .` (+ `".[uma]"` for UMA). The
API (`mlcat.api`, every name also as `mlcat.<name>`) runs the same core code as
the app and reproduces its Energies / Wulff tabs exactly
(`tests/test_gui_app.py::test_api_equals_gui_tabs`).

```python
import mlcat

wf = mlcat.SurfaceEnergyWorkflow(
    "InPd",                                     # a bundled example (Cu, InPd, PdZn), a structure file
                                                # (POSCAR/CIF/...), an "mp-1234" id, or a Structure/Atoms
    ff=mlcat.ForceField("uma", model="uma-s-1p1", task="oc20", device="cuda"),
    millers=[(1, 1, 0), (1, 1, 1)],             # default: all distinct up to max_index=1
    thicknesses=(10, 14, 18, 22),               # Å; ≥ 2 for Method 3
)
wf.run(methods=(1, 2, 3))                       # μ°: elemental solids from Materials Project
                                                # (MLCAT_MP_API_KEY / MP_API_KEY), else ase.build.bulk;
                                                # positions relaxed, cells kept (as in the app)
print(wf.tables[2].summary()); print(wf.wulff.summary())
wf.save("results/")                             # surface_energies.csv, summary.json, wulff.obj/png, relaxed slabs
```

Step by step, e.g. the recommended hybrid ML–DFT scheme (UMA slabs, DFT
references) with Method 2:

```python
bulk    = mlcat.load_bulk("InPd")                                # or "path/to/POSCAR"; conventional standard cell
slabs   = mlcat.generate_slab_series(bulk, [(1, 1, 0)], (10, 14, 18))
relaxed = mlcat.relax_slabs(slabs, mlcat.ForceField("uma", task="oc20"))
refs    = mlcat.References.from_values({"In": -2.71, "Pd": -5.18},   # DFT μ° (eV/atom)
                                       bulk_energy_per_fu=-8.95, structure=bulk)
t2 = mlcat.method2(relaxed, refs)            # also: method1(relaxed, refs, bulk=bulk), method3(relaxed)
t2.to_csv("m2.csv")
w = mlcat.build_wulff(bulk, t2)              # or {(1,1,1): 1.21, (1,0,0): 1.35} in J/m²
w.to_png("wulff.png"); print(w.area_fractions)

# references relaxed with a force field instead (full-ML / mixed-task schemes):
refs_ml = mlcat.compute_references(bulk, mlcat.ForceField("uma", task="omat"), source="mp")

# DFT route: write VASP inputs (as generated, or from the UMA geometries), read energies back
mlcat.write_vasp_inputs(relaxed, "dft_inputs.zip")                 # slab template (see note below)
mlcat.write_vasp_bulk_inputs({"bulk_InPd": bulk}, "bulk_refs.zip") # bulk/elemental template
# one folder per slab, named by its uid (s000, s001, …; index.json maps them to facets);
# after running VASP in each folder:
dft = [mlcat.slab_result_from_file(sd, f"dft_inputs/{sd['uid']}/OUTCAR") for sd in slabs]
```

The same rules as in the app apply: only slabs of one force field are combined
(`force_field=` picks it), results from relaxations that hit the step limit are
flagged and left out of the Wulff shape, Method 3 is not applied to
terminations whose composition changes with thickness (reported in
`table.notes`), and the Wulff construction uses the lowest positive γ per facet
and merges lattice-equivalent facets. Reference solids keep their cells
(positions relaxed, as in the app); `relax_cell=True` / `--relax-cell-refs` also
relaxes the cells of the elemental solids, which changes μ°. The bulk compound
always keeps the lattice the slabs are cut from. Without a Materials Project key
the elemental cells are ASE's tabulated (experimental) ones, not the force
field's. The API runs UMA, EMT or any ASE
calculator (`ForceField("custom", calculator=calc, name="mace")`); the app's
MACE / xTB / OCP sub-environment backends, the SLURM job export and the DFT
Dataset page are GUI-only. The API looks for UMA weights in `ForceField(models_dir=…)`
or `MLCAT_MODELS_DIR` (the GUI's *Settings → Models folder* and
`<MLCAT_HOME>/model_bundle/models` apply to the app only).

**VASP templates.** The slab template (ENCUT 400, SIGMA 0.1, Γ 3×3×1) and the
bulk / elemental-reference template (ENCUT 520, SIGMA 0.2, Γ 7×7×7) are generic
starting points with different settings. Surface energies from Methods 1 and 2
need slabs and references computed with consistent settings, so adapt both
(`incar_overrides=`, `--incar KEY=VAL`) to the same cutoff and smearing before
running them.

Command line:

```bash
mlcat info  InPd                     # BULK: a structure file, an mp-id, or an example (Cu, InPd, PdZn)
mlcat slabs InPd --miller 100 110 111 --thickness 10 14 18 --out slabs/
mlcat run   path/to/POSCAR --miller 110 111 --thickness 10 14 18 --device cuda --out results/
mlcat run   InPd --mu In=-2.71 Pd=-5.18 --bulk-energy -4.475 --methods 2 --out results/
                                     # typed DFT references: μ° and the bulk energy in eV/atom
mlcat run   Cu --backend emt --refs ase --out results_emt/      # quick CPU test, no ML weights
mlcat run   InPd --refs none --methods 3                 # reference-free only
mlcat vasp  InPd --miller 110 --thickness 10 14 --refs --out dft_inputs.zip
                                     # + dft_inputs_bulk_refs.zip (bulk + elemental references)
mlcat wulff Cu --gamma 100=1.45 111=1.28 110=1.52 --out wulff.png
```

Miller indices may be written `111`, `1-10`, `-1-1-1` or `1,1,0`;
`mlcat <command> --help` lists every option.

## Configuration

| Variable | Meaning |
|----------|---------|
| `MLCAT_HOME` | root folder for `config/settings.json` and the optional `model_bundle/models/`; if unset, settings go to the per-user config folder (`%APPDATA%\SurfaceEnergyDesktop`, `~/.config/SurfaceEnergyDesktop`, `~/Library/Application Support/SurfaceEnergyDesktop`) |
| `MLCAT_MODELS_DIR` | folder with local UMA checkpoints `<model>.pt` (*Settings → Models folder* takes precedence) |
| `MLCAT_MP_API_KEY` | Materials Project API key (overrides the Settings value and is never saved) |
| `MLCAT_NO_VTK=1` | use the matplotlib 3-D viewer instead of the VTK (OpenGL) one |

## Tests

```bash
pip install -e ".[all,test]"
pytest                       # everything; UMA tests skip without local weights, GUI tests without PySide6
pytest -m "not uma"          # CPU only, no ML weights
MLCAT_MODELS_DIR=/path/to/models pytest -m uma     # real uma-s-1p1 runs
```

| File | Covers |
|------|--------|
| `tests/test_formulas.py` | Methods 1/2/3 against hand calculations; Wulff rules; Method 3 grouping, unconverged flagging |
| `tests/test_slabs_dft.py` | slab series and terminations; VASP inputs; importing DFT energies |
| `tests/test_workflow_emt.py` | full API workflow with EMT on Cu; output files; command line; no GUI module imported |
| `tests/test_uma.py` | a real UMA run on CPU (skipped without weights); the UMA path with a mocked calculator |
| `tests/test_gui_app.py` | the desktop app offscreen: `--selftest`, `integration_smoke`, `dataset_selftest`, the UMA `headless_test`, and the API giving exactly the GUI's Method 1/2/3 and Wulff numbers |

The app's self-tests can also be run directly (with `QT_QPA_PLATFORM=offscreen`
— PowerShell: `$env:QT_QPA_PLATFORM="offscreen"` — to run without a display):

```bash
python -m mlcat --selftest
python -m mlcat.tools.integration_smoke   # both pages, EMT relaxations, CPU only
python -m mlcat.tools.dataset_selftest    # DFT-dataset benchmark logic + UI
python -m mlcat.tools.headless_test       # surface-energy run with UMA (needs weights)
```

## Project layout

```
mlcat/
  api/        no Qt: the Python API + command line (workflow, force fields,
              relaxations, references, Methods 1/2/3, Wulff, VASP inputs)
  app/        GUI: main window, Surface Energy + DFT Dataset pages, the 7 tabs,
              3-D viewers (VTK / matplotlib), background workers, settings
  core/       no Qt, shared by app/ and api/: structure loading, slab
              generation, surface energies, Wulff construction, force-field
              backends, references, DFT dataset parsing + benchmark, cluster jobs
  examples/   Cu_POSCAR, PdZn_POSCAR, InPd_POSCAR
  tools/      self-tests, icon generator, portable-bundle builder
  cli.py      `mlcat` entry point: no command -> GUI, `mlcat run …` etc. -> api.cli
tests/        pytest suite (API, command line, GUI offscreen, UMA)
environment.yml  pyproject.toml  run_mlcat.bat  TUTORIAL.md  CHANGELOG.md
CITATION.cff     LICENSE
```

See **[TUTORIAL.md](TUTORIAL.md)** for a tab-by-tab guide, settings, GPU-memory
tips and troubleshooting.

## Citation

If you use mlcat, please cite the paper (see also [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{li_mlcat_surface_energy,
  author  = {Li, Jin and Sly, Gunnar and Janik, Michael J.},
  title   = {Leveraging Pretrained Machine Learning Models for Surface Energy
             Prediction and Wulff Construction of Intermetallic Nanoparticles},
  journal = {<journal — to be added at publication>},
  year    = {<year>},
  doi     = {<doi>}
}
```

Please also cite the force field you use (for UMA: Wood et al., *UMA: A Family
of Universal Models for Atoms*, arXiv:2506.23971) and ASE / pymatgen.

## License

mlcat is released under the [MIT License](LICENSE)
(© 2026 Jin Li, Gunnar Sly, Michael J. Janik). Dependencies keep their own
licenses; in particular the UMA model weights are governed by the FAIR Chemistry
License and are not part of this repository.

## Acknowledgements

Force fields: Meta FAIR Chemistry **fairchem / UMA** (and optionally MACE, xTB,
OCP). Structures and slabs: **pymatgen** and **ASE**. Reference data: the
**Materials Project**.
