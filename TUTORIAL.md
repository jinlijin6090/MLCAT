# mlcat — Tutorial

> **mlcat** is a desktop app (and a Python API / command line, see the
> [README](README.md#python-api-and-command-line-no-gui)) for surface-energy
> prediction and Wulff construction with pretrained machine-learning force
> fields (MLFFs). This tutorial covers the desktop app: one window,
> a left navigation sidebar and **two pages** that share one physics core:
>
> 1. **Surface Energy** — slab generation → MLFF relaxation → surface energy
>    (3 methods) → Wulff shape.
> 2. **DFT Dataset** — parse DFT calculations → ASE `.db` / `.aselmdb`, then
>    benchmark one or several force fields against DFT (energies, forces, parity).
>
> It implements the workflow of J. Li, G. Sly, M. J. Janik, *Leveraging
> Pretrained Machine Learning Models for Surface Energy Prediction and Wulff
> Construction of Intermetallic Nanoparticles* (Penn State). Calculations run
> locally on your machine (fairchem **UMA** by default).

## Contents
- [0. Requirements](#0-requirements)
- [1. Installing and starting](#1-installing-and-starting)
- [2. The interface at a glance](#2-the-interface-at-a-glance)
- [3. Surface Energy](#3-surface-energy)
- [4. DFT Dataset + benchmark](#4-dft-dataset--benchmark)
- [5. Settings & models](#5-settings--models)
- [6. GPU memory & performance tips](#6-gpu-memory--performance-tips)
- [7. Troubleshooting](#7-troubleshooting)
- [8. Self-tests & code layout](#8-self-tests--code-layout)

---

## 0. Requirements

| Item | Requirement |
|------|-------------|
| OS | Windows 10/11 or Linux, 64-bit |
| Python | 3.11–3.13 (tested 3.12) — `environment.yml` sets everything up |
| GPU | NVIDIA + recent driver recommended for UMA (tested: RTX 3070, 8 GB). CPU works, slowly. |
| Disk | ~10 GB for the Python environment; ~1.2 GB per small UMA checkpoint |
| Network | To install packages and (once) to download UMA weights from Hugging Face; Materials Project lookups are optional |

---

## 1. Installing and starting

```bash
conda env create -f environment.yml
conda activate mlcat
pip install -e ".[all]"
python -m mlcat            # or: mlcat
```

(For scripts and batch runs without the GUI, see
[Python API and command line](README.md#python-api-and-command-line-no-gui) in
the README: `import mlcat` / `mlcat run …`.)

* **UMA weights** are gated on Hugging Face (`facebook/UMA`, FAIR Chemistry
  License): request access, accept the license, run `hf auth login` (older
  versions: `huggingface-cli login`) once — or copy `<model>.pt` files into a
  folder and select it in *Settings → Models folder* / set `MLCAT_MODELS_DIR`.
  See the README for details.
* **Windows launcher**: `run_mlcat.bat` starts the app with a bundled runtime
  next to it (portable build, `miniforge3\envs\fairchem_UMA_NEW`) if present,
  otherwise with the `python` on `PATH`. It derives all paths from its own
  folder, keeps settings in `config\` there and uses
  `model_bundle\models\<model>.pt` there when that folder exists.
* **Installation check**: `python -m mlcat --selftest` builds the window and
  exits.

---

## 2. The interface at a glance

- **Left sidebar** — switch between *Surface Energy* and *DFT Dataset*.
- **Header bar** — page title + description; on the right a **model · device**
  chip (e.g. `uma-s-1p1 · AUTO`), a **theme toggle** (light/dark) and the
  **Settings gear ⚙**.
- **Content area** — parameters on the left, results / 3-D view on the right.
  Panels are separated by draggable splitters.
- **Status bar** — messages + a progress bar. Long jobs run on background
  threads, so the UI stays responsive and you can **Stop** at any time; a
  stopped calculation is never stored as a result.

The 3-D viewer uses VTK (OpenGL) when available — ball-and-stick /
space-filling / wireframe, colour by element / charge / force / height,
display supercell, labels, distance/angle measurement (📏), per-element colours
and sizes (🎨), CHGCAR/cube isosurfaces (📦), PNG export (📷); fixed atoms get
a translucent red shell. Without OpenGL (remote desktop, headless) a
matplotlib viewer is used instead (`MLCAT_NO_VTK=1` forces it).

---

## 3. Surface Energy

A tabbed 7-step workflow (sub-tabs ① → ⑦).

### ① Load — bulk structure
- **From file**: CIF / POSCAR / CONTCAR (examples: `mlcat/examples/InPd_POSCAR`,
  `Cu_POSCAR`, `PdZn_POSCAR`).
- **From Materials Project ID**: e.g. `mp-30` (needs an MP API key, see §5).
- **Paste CIF text**.

The structure is converted to its conventional standard cell; the right panel
shows it in 3-D with formula, space group, lattice parameters and atom count.

### ② Surfaces — slab terminations
- Mode: **Auto-enumerate** (symmetry-distinct Miller indices up to *max index*)
  or **Manual Miller list** (e.g. `1,0,0  1,1,1  1,1,0`).
- Parameters: `slab Å` (minimum thickness), **series:** (several thicknesses at
  once, e.g. `10, 14, 18, 22`), `vacuum Å`, `relax z Å` (thickness at *each*
  surface that is free to relax; the slab interior is fixed), *primitive*,
  *center*.
- **relax z along c (paper scripts)** — ticked by default: measures `relax z`
  along the slab's c vector (as the fraction z/|c| of the cell), which is what
  the slab scripts used for the paper did, so the defaults reproduce the
  published slab constraints. Untick it to measure `relax z` along the surface
  normal instead. Both rules agree when c is perpendicular to the surface; for
  facets with an oblique c (e.g. B2 InPd (1 1 1), where c·n̂/|c| ≈ 0.58) the c
  rule frees fewer atoms (only z·cos θ along the normal), so their relaxed slab
  energies, and γ, differ: for the InPd example (UMA `uma-s-1p1`/`oc20`,
  10–22 Å slabs, z = 4 Å) the (1 1 1) terminations come out 0.01–0.05 J/m² lower
  along the normal than with the c rule, while (1 1 0) and (1 0 0) are
  identical. That is enough to change a Wulff shape when facets are close in
  energy (there, the Method 1 shape: (1 1 1) area fraction 0.12 with the c rule
  vs 0.40 along the normal; the Method 2 shape, all (1 1 0), is the same).
- **Clear** removes the slabs, their relaxations and the surface energies
  computed from them (it asks first when relaxations or results would be lost).
  A slab generation or relaxation still running for them is stopped and its
  results are discarded. The manual surface energies of the Wulff tab are kept.
- Symmetric terminations are generated where they exist (both surfaces
  identical). The table lists Miller index, shift, termination index, symmetry,
  **top-layer element(s)** (the outermost atomic layer along the surface normal;
  a mixed layer shows as e.g. `In+Pd`), composition and atom count for every
  slab.
- **Method 3 needs a thickness series** of the same termination: tick
  **series:** (or generate the same face at 2–4 thicknesses).

### ③ Preview — 3-D view
Pick the bulk or any slab (relaxed ones are tagged `(relaxed)`). *Export
interactive HTML…* writes a Plotly view of the selected slab (`.html` is added
when the name has no extension).

### ④ Optimize — relax, write DFT inputs, or export a cluster job
- **Backend**:
  - **UMA (MLFF)** — choose the checkpoint (`uma-s-1p1` default, `uma-s-1p2`,
    `uma-m-1p1`) and the task (`oc20` for surfaces/catalysis, `omat` for bulk
    materials, `omol`, `odac`). Runs in-process on the GPU if available.
  - **EMT** — ASE's effective-medium potential (Cu, Ag, Au, Ni, Pd, Pt, Al): an
    instant, model-free test of the whole workflow.
  - **MACE / xTB / OCP checkpoint** — optional external backends in their own
    conda environments (README → *Optional backends*). OCP needs the path of a
    `.pt` checkpoint.
  - **DFT (VASP files)** — no calculation: writes POSCAR / INCAR / KPOINTS and a
    POTCAR note per slab into a zip. Each POSCAR lists every element once
    (alphabetically, e.g. `In Pd`), so one POTCAR — the element POTCARs
    concatenated in that order, as the note says — fits all slabs of a system.
    When some of the selected slabs have been
    relaxed, it asks whether to write their **relaxed geometries** (MLFF
    pre-optimisation before the DFT relaxation, which made most DFT relaxations
    faster in the paper) or the slabs as generated; every slab folder gets a
    `GEOMETRY.txt` that says which one it holds (and which force field relaxed
    it). Fixed atoms are written as
    *Selective dynamics* `F F F`. INCAR / KPOINTS are a generic PBE template
    (ENCUT 400 eV, Γ 3×3×1): adapt them to your DFT setup (the paper used RPBE,
    450 eV and an in-plane k-mesh of round(40/a) × round(40/b) × 1).
- The backend / model / task chosen here are the current ones for the whole
  app (header chip, References tab); *Settings* shows the same values. While a
  batch runs these controls are locked: the batch uses the values it was
  started with, and every result is labelled with them.
- Tick slabs (or *Select all*) → **Relax selected**. The table reports
  converged / energy / fmax / steps, the **force field** that relaxed the slab
  (backend, model and UMA task, e.g. `uma-s-1p1/oc20`; for xTB also the
  electronic temperature, `xtb:GFN2-xTB@1000K`; for OCP the checkpoint file
  plus a tag of its full path, `ocp:best_checkpoint.pt#1a2b3c` — hover for the
  path), and in the **note** column why a slab failed (hover for the full
  message) or that it was cancelled. When a batch ends with failures, a message
  box lists the reasons (e.g. missing UMA weights, an optional backend's
  environment not found, an element EMT does not cover). Convergence (`fmax`)
  and the step limit are set in *Settings*; a slab that stops at the step limit
  is marked ✗ and the status line counts it — its surface energies are flagged
  on ⑥ and left out of the Wulff shape.
- A relaxation that fails or is stopped never replaces a slab's earlier
  relaxation: the slab keeps it, and the *note* column says *last attempt (…)
  failed / cancelled; earlier result kept*. Relaxing slabs that already hold a
  relaxation from another force field asks first (a successful new relaxation
  replaces it).
- **Export job…** packages the selected slabs, a standalone `mlcat_job.py`
  (needs only ASE + the chosen backend) and a `submit.slurm` script for a
  cluster.

### ⑤ References — elemental μ° and formation energy
Methods 1 and 2 need the elemental reference energies μ° (eV/atom of the
stable elemental solid) and the bulk energy per formula unit (Method 1) or the
formation energy E<sub>form</sub> per atom (Method 2). **Where these references
come from matters more than anything else** (paper §3.2): UMA's `oc20` task
gives accurate slab energies, but its elemental and bulk energies are offset
from DFT, so references from the same model and task as the slabs (*full ML*)
give poor surface energies. Two schemes fix this:

- **Hybrid ML–DFT (recommended; the paper's reference workflow)** — slabs from
  UMA with task `oc20`, all references from DFT computed with the functional the
  model was trained on (RPBE for `oc20`). Type the DFT μ° into table A and click
  *Save μ° to session*; enter the DFT bulk energy per formula unit in B and
  click *Compute from value above*; then use **Method 2** on ⑥. In the paper this
  lowered the UMA surface-energy RMSE from 0.19 to 0.0029 eV/Å².
- **Mixed task (no DFT)** — slabs with task `oc20`, references with task `omat`:
  relax the slabs first, then switch the task to `omat` on ④ Optimize and use
  the buttons below (switch back to `oc20` before relaxing more slabs; slabs
  relaxed with `omat` by mistake are kept apart on ⑥ Energies, see *Slabs
  relaxed with*). The paper reports 0.020 eV/Å² for this pairing and
  0.0085 eV/Å² after a linear correction, which mlcat does **not** apply.

The buttons that relax references use the **current** backend, model and task
(with the slab settings unchanged that is the full-ML scheme):
- **A — elemental references**: *Detect elements from bulk*, then either type
  the values and *Save μ° to session*, or **Auto-compute via MP** (needs an MP
  key): the elemental ground-state structures are fetched from the Materials
  Project and relaxed (positions only) with the current backend. With
  *optimize ALL MP polymorphs* every pure-element polymorph is relaxed and the
  lowest energy is kept. If the force field cannot be used (e.g. no UMA
  weights) this is reported once; an element that fails is listed with its
  reason and the others are still computed.
- **B — bulk compound**: *Relax bulk + compute (current backend)* relaxes the
  loaded bulk and computes E<sub>form</sub> per atom; *Compute from value above*
  uses a bulk energy per formula unit that you enter (e.g. from DFT).
- **Where each reference came from** is recorded: table A has a *source*
  column (`typed`, or e.g. `relaxed, uma-s-1p1/omat (MP mp-…)`), and the
  E<sub>form</sub> line names the source of the bulk energy and of μ° (e.g.
  `[E_bulk typed; μ° typed]` for the hybrid scheme). The sources are saved with
  the project, shown again after reopening it, shown on ⑥ Energies
  (*References*), and written to the CSV; every Method 1/2 result also records
  the reference values and sources it was computed with (📐 Formulas, CSV).
- Loading another structure resets the stoichiometry, bulk energy and
  E<sub>form</sub> fields here and on the Energies tab; a stoichiometry that
  does not match the loaded bulk is refused with a message.

### ⑥ Energies — three surface-energy methods
- **Slabs relaxed with**: surface energies only ever combine slabs relaxed with
  **one** force field (backend, model and UMA task). When slabs were relaxed
  with several — e.g. some with task `oc20` and some with `omat`, or a quick
  EMT test before UMA — pick which ones to use here (default: the force field
  with the most relaxed slabs); the status line says how many slabs of other
  force fields were left out. The **force field** column of the results table,
  the 📐 Formulas window and the CSV name it for every result.
- **Method 1** (explicit decomposition) and **Method 2** (formation-energy
  reference; the method the paper uses throughout) are computed for every
  relaxed slab; the *note* column names the termination (top layer, slab
  composition, number of atoms N), marks a result *not converged* when its
  slab relaxation stopped at the step limit, and flags γ ≤ 0 (the Wulff shape
  cannot use it; for Methods 1/2 it usually means the references do not match
  the slab force field — e.g. a DFT bulk energy from another functional). The
  status line counts such results.
- Method 1 counts λ = a<sub>n</sub>/x<sub>n</sub> formula units of the bulk in
  the slab, with n the **last** element of *Bulk stoichiometry* (the note shows
  `n=…`); the other elements' excess is referenced to their μ°. For a
  non-stoichiometric slab γ therefore depends on n: e.g. for the In-rich
  InPd (1 0 0) slab, `In=1, Pd=1` (n = Pd) and `Pd=1, In=1` (n = In) give
  different values. Method 2 (the paper's method) needs no such choice.
- **Method 3** (reference-free linear fit E<sub>slab</sub> = a·N + b,
  γ = b/2A) is computed per termination from its thickness series; *Method 3
  min R²* sets the fit-quality threshold for a result to count as converged
  (all slabs of the series must also have converged relaxations).
  It needs slabs of fixed composition: symmetric terminations that are
  non-stoichiometric (e.g. In- or Pd-rich InPd (1 0 0)/(1 1 1) slabs) change
  composition with thickness. After *Compute Method 3* the status line
  summarises how many terminations were fitted and how many were not (and
  why), and one message lists every termination that was not fitted with its
  reason: composition changes with thickness (use Method 1 or 2 for it), or
  fewer than two relaxed thicknesses (make a series).
- **📐 Formulas** opens a live window with each method's formula evaluated
  term by term for your system.

### ⑦ Wulff — equilibrium crystal shape
Pick the energy source (Method 1 / 2 / 3, or **Manual**), the unit and a colour
scheme, then **Build / Refresh**: 3-D Wulff shape, a bar chart of γ per facet
annotated with its area fraction, and metrics (exposed facets, area-weighted γ,
anisotropy, shape factor A/V<sup>2/3</sup>). Only converged, positive surface
energies are used (converged: every slab relaxation behind the value reached
`fmax`, and for Method 3 the fit R² is at least the minimum); for each facet the
lowest-energy termination is taken. The status line says how many results were
left out: not converged, and γ ≤ 0 — naming each facet that is then missing
from the shape, or whose lower (γ ≤ 0) termination was skipped. It also names
facets taken from asymmetric slabs (γ = mean of the two surfaces).
The construction (pymatgen `WulffShape`) generates the equivalent facets with
the symmetry of the **lattice** (e.g. m-3m for every cubic crystal), so facets
related only by that symmetry — e.g. (1 1 1) and (−1 −1 −1) of a
non-centrosymmetric crystal, or (1 0 0) and (0 1 0) typed for a cubic one —
share one γ: when both are given, the lower γ is used and the status line says
which facet was merged into which.
Export the shape as PNG or as a Wavefront OBJ mesh.
- **Manual** opens a small editor: one facet per line, `h k l  γ` with γ in
  J/m² (e.g. `1 1 1  1.25`; `(1 1 1) 1.25` and `111 1.25` work too) — for
  example DFT surface energies to compare with the MLFF shape. The values are
  saved with the project (as shown in the editor, also before *Build /
  Refresh*) and are kept when the slabs are cleared. If a line cannot be read
  (e.g. a decimal comma, `1,60`), *File → Save project* lists it and asks:
  *No* cancels the save so you can fix it, *Yes* saves the values applied last.
- The tab updates itself when new surface energies are computed; its status
  message (e.g. *Wulff built from 3 facet(s) (uma-s-1p1/oc20)*) appears when
  you open the tab or click *Build / Refresh*.
- The polyhedron is built with the surface energies as plane distances, so its
  absolute size is arbitrary: surface area and volume are shown in arbitrary
  units (the shape factor is dimensionless), and the OBJ mesh has the same
  arbitrary scale.

> **Projects**: *File → Save project* (`.seproj`) stores the bulk, slabs,
> relaxations (with the force field of each), references (with their sources)
> and energies; *File → Export results CSV* dumps the references (`reference`
> rows: value and source), all relaxations and surface energies, with
> `force_field`, `task`, `model` (UMA checkpoint / OCP checkpoint path /
> backend) and `references` (the μ°, bulk energy and E<sub>form</sub> a Method
> 1/2 result used, with their sources) columns. Loading another structure, *New
> project* or *Open project* while a calculation of this page is running asks
> first: the calculation is then stopped and its results are discarded (they
> never land in the new project). A project file that cannot be read leaves the
> current session — and a running calculation — untouched.

---

## 4. DFT Dataset + benchmark

Compare force fields directly with your DFT data (the paper's MLFF-versus-DFT
comparison).

1. **DFT folder → database**: choose a folder containing VASP calculations
   (OUTCAR / vasprun.xml; `.traj` / `.extxyz` files are read too). *keep*:
   all ionic steps, geometry-converged final frames only, or SCF-converged but
   not geometry-converged frames; *converged fmax* defines "converged";
   *max frames/calc* subsamples long trajectories. **Parse and build database**
   writes `<name>.db` (ASE sqlite) and optionally `<name>.aselmdb`. The XC
   functional of every calculation is detected (e.g. PBE / RPBE) and can be
   used as a filter (*Rewrite DB* writes only the filtered structures).
2. **Benchmark model(s)**: tick one or more models (every UMA checkpoint, EMT,
   MACE, xTB, OCP) → **Run benchmark**. UMA models use the task set in
   *Settings* / on ④ Optimize, and their name says which (e.g.
   `UMA · uma-s-1p1 · oc20`), so benchmarks with different tasks stay
   distinguishable in the table, the model selector and the parity plot. Models
   run one after another (GPU memory is released in between). The comparison
   table reports per model the total
   energy MAE/RMSE per atom, the force-component MAE and the mean force-direction
   error; partial or failed runs are marked, and a **Problems** list under the
   table gives the reason (e.g. missing weights or environment) and how many
   structures failed. Slab frames stored with periodicity in only two
   directions (e.g. extxyz `pbc="T T F"`) are evaluated fully periodic by UMA,
   as in the VASP reference, when the cell leaves at least 6 Å of vacuum (the
   UMA cutoff) along the non-periodic axis; otherwise the frame is reported as
   failed with that reason. A literature table shows the accuracies published
   for foundation models on their *own* test sets (rough scale only).
3. **Parity plots (energy / force)…** overlays all models; switch between energy
   per atom and force components, show/hide models, save as PNG. Click a table
   row to view that structure.

> Energies are compared as **total** energies per atom, so a model and the DFT
> data must use compatible references (e.g. UMA `oc20` ↔ RPBE-level OC20 data,
> `omat` ↔ PBE/PBE+U materials data).

---

## 5. Settings & models

**Settings → Preferences** (or the header ⚙):

| Item | Notes |
|------|-------|
| Backend | `uma` / `emt` (in-process) · `mace` / `xtb` / `ocp` (external conda envs) |
| UMA model | `uma-s-1p1` (default; the model used in the paper) · `uma-s-1p2` · `uma-m-1p1` (large; needs a big GPU) |
| Task | `oc20` (surfaces / catalysis) · `omat` (bulk materials) · `omol` · `odac` |
| fmax / Max steps | Force convergence (eV/Å) and step limit of the LBFGS relaxation |
| Device | Torch device of the UMA model (and of OCP slab relaxations): `auto` (CUDA if available, else CPU) / `cuda` / `cpu`. `cpu` avoids GPU out-of-memory errors (slow). Shown in the header chip (with the MACE backend the chip shows the MACE device; EMT / xTB always run on the CPU). |
| MP API key | Optional; the `MLCAT_MP_API_KEY` environment variable takes precedence and is never written to disk. *Clear* + OK removes a stored key. |
| Models folder | Folder with local `<model>.pt` UMA checkpoints (else `MLCAT_MODELS_DIR`, else `<MLCAT_HOME>/model_bundle/models`) |
| MACE model / device / conda env | MACE-MP-0, -0b3, -MPA-0, -OMAT-0, MACE-OFF23 (`off-*`) or a local `.model` path |
| xTB method / elec. temp / max SCF iters / conda env | GFN1-xTB converges most metals; GFN2-xTB suits molecules |
| OCP conda env / checkpoint | fairchem 1.x environment and `.pt` checkpoint |

The *conda env* fields accept an environment **name** or a **full path** to
the environment folder or its python executable. Settings are stored in
`<MLCAT_HOME>/config/settings.json` (or the per-user config folder when
`MLCAT_HOME` is not set). Backend, UMA model and task are shared with the
Optimize tab: changing them in either place updates the other and the header
chip (a running batch keeps the values it started with). A settings file from
a pre-release build that names the archived `uma-s-1` checkpoint is switched to
`uma-s-1p1` on start (the status bar says so). A hand-edited `settings.json`
may be saved with or without a byte-order mark; a value of the wrong type falls
back to its default, and a file that cannot be read at all is renamed to
`settings.json.bak` (the status bar says so) instead of being overwritten.

**Model loading**: if `<Models folder>/<model>.pt` exists it is loaded directly
(offline); otherwise the checkpoint is downloaded from the gated `facebook/UMA`
Hugging Face repository (requires accepted license + `hf auth login`). If
neither works, a message explains what is missing.

---

## 6. GPU memory & performance tips

- `uma-s-1p1` runs comfortably on an 8 GB GPU for typical slabs; `uma-m-1p1`
  (~11 GB checkpoint) does not fit there.
- Slabs are relaxed one after another, so peak memory is that of a single
  structure. Keep slabs modest (thickness series of 10–22 Å, 15 Å vacuum).
- The first calculation with a model loads its weights (~10–30 s); afterwards
  the model is cached and reused by every tab.
- Without a GPU, UMA runs on the CPU (slow for large slabs); EMT is instant for
  quick tests of the workflow. If the GPU runs out of memory, use smaller slabs
  or set *Settings → Device* to `cpu` (slow but safe).
- External backends (MACE/xTB/OCP) start one subprocess per structure — fine for
  a few slabs, slow for large benchmark sets.

---

## 7. Troubleshooting

| Symptom | Fix |
|---------|-----|
| "Could not download UMA model … gated" / 401 / 403 | Request access to `facebook/UMA` on Hugging Face, accept the license, run `hf auth login`; or put `<model>.pt` in the models folder. |
| "Model … is not available" | The name is neither a local `<model>.pt` nor in your fairchem-core registry — pick a listed model or add the `.pt` file. |
| "The 'mace'/'xtb'/'ocp' backend runs in its own conda environment … not found" | Create that environment (README → *Optional backends*) or enter its name / full path in *Settings*. UMA and EMT need no extra environment. |
| xTB: "SCF did not converge" | Use GFN1-xTB and/or a higher electronic temperature for metals, or use UMA/MACE. (The temperature is part of the force-field name, e.g. `xtb:GFN2-xTB@2000K`: re-relax all slabs of a series with the same one.) |
| MP-ID load / auto references fail | Set a valid Materials Project API key (`MLCAT_MP_API_KEY` or Settings). |
| Method 3: "need ≥2 relaxed thicknesses" | Generate the same facet at several thicknesses (tick **series:**) and relax all of them. |
| Method 3: "composition changes with thickness" | Non-stoichiometric symmetric termination — use Method 1 or 2. |
| Energies: "… slab(s) relaxed with another force field … were not used" | Slabs were relaxed with more than one backend / model / UMA task. Choose the force field under *Slabs relaxed with*, or re-relax the slabs with the one you want. |
| Wulff: "No valid surface energies" | Only converged, positive γ values are used; compute a method first or relax further (for *Manual*: enter `h k l γ` lines and click Build / Refresh). |
| Wulff: "… result(s) with γ ≤ 0 left out ((h k l) missing from the shape)" / Energies note "(γ ≤ 0 …)" | For Methods 1/2 the references do not match the slab energies (e.g. a DFT bulk energy from another functional, or full-ML references with another task): check the sources on ⑤ References. For Method 3, check the relaxed thickness series. |
| Optimize note "last attempt (…) failed; earlier result kept" | The latest relaxation of that slab failed or was stopped; the slab keeps (and Methods 1–3 use) its earlier relaxation, named in the *force field* column. |
| Energies note "(not converged: … step limit)" | The slab relaxation stopped at *Max steps* before reaching `fmax`: raise *Max steps* in *Settings* and relax that slab again. |
| Surface energies far from DFT with UMA references | References from the same model and task as the slabs (full ML) are offset; use DFT references (hybrid) or task `omat` references — see ⑤ References. |
| "The bulk stoichiometry … does not match the loaded bulk" | The field still describes another structure — use the composition of the loaded bulk (e.g. `In=1, Pd=1`). |
| CUDA not used / very slow | Check `python -c "import torch; print(torch.cuda.is_available())"`; install the CUDA build of torch (see `environment.yml`) and a recent NVIDIA driver. |
| No window / black 3-D view (remote desktop) | Set `MLCAT_NO_VTK=1` to use the matplotlib viewer; start from a console to see error messages. |

---

## 8. Self-tests & code layout

```bash
python -m mlcat --selftest                    # build the window and exit
python -m mlcat.tools.integration_smoke       # both pages, EMT, CPU only
python -m mlcat.tools.dataset_selftest        # DFT-dataset benchmark + UI
python -m mlcat.tools.headless_test           # surface-energy run with UMA
```

(set `QT_QPA_PLATFORM=offscreen` to run them without a display).

```
mlcat/
  cli.py, __main__.py   entry point (python -m mlcat / mlcat): no command -> GUI,
                        info / slabs / run / vasp / wulff -> command line (api/cli.py)
  constants.py          default / offered UMA checkpoints, shared defaults
  api/                  Python API without GUI: workflow.py, calculators.py,
                        relax.py, references.py, methods.py, wulff.py, dft.py,
                        structures.py, cli.py
  app/
    main_window.py      shell: sidebar + pages + status/progress bar
    pages/              surface_page.py (7 tabs), dataset_page.py (+ parity dialog)
    tabs/               load, surfaces, preview, optimize, references, energies, wulff
    workers.py          background threads (slabs, relaxations, references,
                        dataset parsing, benchmarks)
    viz.py, viz3d.py    matplotlib and VTK viewers
    settings*.py, theme.py, state.py, formulas.py, batch_dialog.py
  core/
    structure_loader.py, surface_generator.py, surface_energy.py, wulff.py,
    optimizer.py (backends), reference_calculator.py, dataset.py,
    benchmark_refs.py, batch.py, volumetric.py
  examples/             Cu_POSCAR, PdZn_POSCAR, InPd_POSCAR
  tools/                self-tests, make_icon.py, build_portable.py
```

`python -m mlcat.tools.build_portable DEST` packs conda environments into a
relocatable folder with `run_mlcat.bat` / `run_mlcat.sh` (run it on the target
OS with the python of the app's environment, e.g. after `conda activate mlcat`;
needs `conda-pack`). By default it packs that environment plus `mlcat_mace` /
`mlcat_xtb` when they exist next to it; `--envs` and `--envs-root` choose others.
`DEST` must be a new or empty folder (or one an earlier run built — it holds a
`.mlcat-portable-build` marker) and must not contain the source checkout or a
conda environment to be packed; anything else is refused before a file is
touched. Model weights are only included with `--with-models` and remain
subject to the FAIR Chemistry License; rebuilding a folder without
`--with-models` removes a `model_bundle/` an earlier `--with-models` build left
there, and `README_PORTABLE.txt` and the marker say whether the folder holds
weights. The builder removes traces of the build
machine that conda-pack copies into the packed environments (the editable mlcat
install, `conda-meta/history`, pip launchers and scripts bound to an absolute
python path — also one left from an earlier location of a moved environment —
and `.pth` / `direct_url.json` records of local installs) and stops if a
shipped file still names the checkout, the conda root, the home folder or a
conda installation recorded in the environment's history, or still points at
an absolute local python or folder.

---

## Credits

Surface-energy and Wulff methodology: Jin Li, Gunnar Sly, Michael J. Janik
(Penn State), "Leveraging Pretrained Machine Learning Models for Surface Energy
Prediction and Wulff Construction of Intermetallic Nanoparticles". MIT License.
Force fields: Meta FAIR Chemistry **fairchem / UMA** (optional MACE, xTB, OCP).
Structures: **pymatgen**, **ASE**; reference data: **Materials Project**.
