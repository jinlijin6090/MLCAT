# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [1.0.0] — clean surface-energy release

First public release, scoped to the workflow of *"Leveraging Pretrained Machine
Learning Models for Surface Energy Prediction and Wulff Construction of
Intermetallic Nanoparticles"* (J. Li, G. Sly, M. J. Janik, Penn State).

### Included
- **Surface Energy** page, 7-step workflow: ① Load (file / Materials Project ID /
  pasted CIF) → ② Surfaces (symmetry-distinct Miller indices or manual list,
  thickness series) → ③ Preview → ④ Optimize (UMA / EMT / MACE / xTB / OCP
  relaxation, or VASP input generation, or a SLURM job package) → ⑤ References
  (elemental μ° and bulk formation energy) → ⑥ Energies (Methods 1, 2 and 3 with
  live worked-out formulas) → ⑦ Wulff (shape, area fractions, image/OBJ export).
- **DFT Dataset** page: parse VASP / trajectory outputs into an ASE database
  (+ optional LMDB) and benchmark one or several force fields directly against
  DFT (energy and force MAE/RMSE, force magnitude and direction, parity plots).
- Project save/load (`.seproj`) and CSV export.
- **Python API and command line without GUI dependencies** (`mlcat.api`, also
  `import mlcat; mlcat.SurfaceEnergyWorkflow(...)`; `mlcat info|slabs|run|vasp|wulff`):
  slab series, UMA / EMT / any-ASE-calculator relaxations, references (typed,
  Materials Project or ase.build.bulk), Methods 1/2/3, Wulff (PNG/OBJ), VASP
  inputs and DFT-energy import. Built on the same `mlcat.core` as the app and
  checked to give exactly the Energies/Wulff-tab numbers. `pip install .`
  installs only numpy/scipy/ASE/pymatgen; the desktop app is the `gui` extra
  (`pip install ".[gui]"`; `".[all]"` = GUI + UMA + Materials Project). `mlcat`
  with no command opens the GUI; `mlcat-gui` always does.
- pytest suite (`tests/`): API, command line, the app offscreen (its self-tests
  included) and real UMA runs when local weights are available.
- Example structures: `Cu_POSCAR`, `PdZn_POSCAR`, `InPd_POSCAR` (B2, a = 3.25 Å).
- Release files: `LICENSE` (MIT), `CITATION.cff`, `environment.yml`,
  `.gitignore`, this changelog.

### Changed
- Default UMA checkpoint is now **`uma-s-1p1`** (the model used in the paper's
  Methods). Selectable checkpoints: `uma-s-1p1`, `uma-s-1p2`, `uma-m-1p1`
  (the names in fairchem-core's model registry). The archived `uma-s-1` is no
  longer offered.
- A UMA download failure (gated Hugging Face repository, missing login, offline)
  now reports how to get access or point the app at local `<model>.pt` files.
- *Settings → Device* (`auto` / `cuda` / `cpu`) is applied to the in-process UMA
  model, so a GPU out-of-memory situation can be avoided by switching to `cpu`.
- Optional external backends (MACE / xTB / OCP) are located by conda-env name
  (next to the running Python, `$CONDA_EXE`'s root, `$MLCAT_HOME/miniforge3`,
  `~/miniforge3`, `~/mambaforge`, `~/miniconda3`, `~/anaconda3`) or by an explicit
  path to the env folder / its python; an absent env gives a clear message
  instead of an error.
- Method 3 explains when a termination series cannot be fitted because its
  composition changes with thickness (symmetric non-stoichiometric slabs) and
  points to Methods 1/2.
- `run_mlcat.bat` works both next to a bundled runtime and from a source
  checkout (falls back to `python` on `PATH`).
- `mlcat.tools.build_portable` requires an explicit destination, bundles only
  the release documents, copies model weights only with `--with-models`, and
  by default packs the conda environment it runs in (plus `mlcat_mace` /
  `mlcat_xtb` when present).
- Backend, UMA model and task are shared by *Settings*, the Optimize tab and
  the header chip (a change in one place shows everywhere). A settings file
  that still names the archived `uma-s-1` is switched to `uma-s-1p1` on start.
- The Settings dialog is grouped into sections and scrolls on small screens.
- Wulff tab: *Manual* source with an editor for `h k l γ` values (saved with
  the project); metrics show the dimensionless shape factor A/V<sup>2/3</sup>,
  and surface area / volume are labelled as arbitrary units (the shape is
  built with γ as plane distances); the matplotlib view has no Å axes.
- Python ≥ 3.11 is required (the tested dependency set needs it); the package
  version is read from `mlcat/__init__.py`.
- A relaxation batch, a reference calculation and a benchmark run with a copy
  of the settings taken when they start; the Optimize tab locks its backend /
  model / task controls (and *Export job…*) while a batch runs, so one batch
  never mixes force fields and every result is labelled with what computed it.
- *DFT (VASP files)* can write the MLFF-relaxed geometries of relaxed slabs
  (MLFF pre-optimisation before DFT) instead of the generated ones; each slab
  folder records its geometry source in `GEOMETRY.txt`.
- README and TUTORIAL describe the reference-energy schemes of the paper: the
  recommended hybrid ML–DFT workflow (UMA `oc20` slabs, DFT references), the
  DFT-free mixed-task scheme (`omat` references) and why full-ML references are
  inaccurate; the References tab shows a short hint. The formula window no
  longer labels Method 3 "recommended" (the paper uses Method 2 throughout).
- `environment.yml` also pins `pymatgen-core` (slab generation, symmetry, VASP
  I/O), `huggingface-hub` and `ase-db-backends`.
- `mlcat.tools.build_portable` builds only into a new or empty folder, or one
  an earlier run created (it holds a `.mlcat-portable-build` marker), and
  refuses a destination that contains the source checkout or a conda
  environment to be packed (e.g. the parent folder of a checkout named `mlcat`,
  or the folder holding the conda root) before touching any file; a packed
  environment is reused only when its own marker says the builder packed and
  cleaned it, and only environments packed in this run are cleaned. It removes
  the build-machine traces conda-pack copies (editable mlcat install,
  `conda-meta/history`, pip launchers and scripts bound to any absolute python
  path — including one left from an earlier location of a moved environment —
  and `.pth` / `direct_url.json` records of local installs) and refuses to
  finish if a shipped file still names the checkout, the conda root, the home
  folder or a conda installation recorded in the environment's history, or
  still points at an absolute local python or folder; the portable README gives
  a working Hugging Face login command. A rebuild without `--with-models` of a
  folder that an earlier `--with-models` build filled removes its
  `model_bundle/` (before, it kept shipping the weights while its README said
  they were not bundled); `README_PORTABLE.txt` is written from what the folder
  holds, the marker records the build options, and `--with-models` mirrors the
  source bundle.
- Cached UMA calculators are used by one thread at a time (tabs can run jobs
  concurrently without mixing up energies).
- New option for the free layer at each slab surface. By default `relax z Å` is
  still measured along the slab's c vector (z/|c| of fractional c), as in the
  scripts used for the paper and in earlier builds, so default results reproduce
  the published ones (*relax z along c (paper scripts)* on ② Surfaces is ticked).
  Unticking it measures `relax z` along the surface normal instead; for an
  oblique c the c rule frees only z·(c·n̂)/|c| Å along the normal (0.58·z for
  B2 (1 1 1)), so γ of oblique-c facets differs by up to a few 0.01 J/m² between
  the two (InPd (1 1 1) with UMA: 0.01–0.05 J/m²), which can change a Wulff shape
  when facets are close in energy (TUTORIAL ②).
- Every relaxation records the force field that computed it (backend, model,
  UMA task and the settings that change the energies — e.g. `uma-s-1p1/oc20`,
  `xtb:GFN2-xTB@1000K` with the electronic temperature, or
  `ocp:best_checkpoint.pt#1a2b3c` with a tag of the checkpoint's full path):
  the Optimize table has a *force field* column (the tooltip gives an OCP
  checkpoint's path), the project stores it, and the CSV has `force_field`,
  `task` and `model` (UMA checkpoint / OCP checkpoint path / backend) columns.
- References: where μ°, the bulk energy and E<sub>form</sub> come from
  (*typed*, or *relaxed* with which force field and Materials Project
  structure) is shown on ⑤ References (a *source* column, the E<sub>form</sub>
  line) and ⑥ Energies, saved with the project and shown again after reopening
  it. The CSV starts with `reference` rows (value and source), and every
  Method 1/2 result records the reference values and sources it was computed
  with (📐 Formulas, CSV `references` column).
- ④ Optimize: relaxing slabs that already hold a relaxation from another force
  field asks first (a successful new relaxation replaces it).
- ⑥ Energies: surface energies are computed from the slabs of **one** force
  field, chosen under *Slabs relaxed with* when slabs were relaxed with several;
  the status line says which slabs were left out, and the results table, the
  formula window and the Wulff status name the force field.
- Method 3 reports in one status line how many terminations it fitted and why
  the others were not (composition changes with thickness, or fewer than two
  relaxed thicknesses), and lists them with their reason in one message.
- DFT Dataset: UMA models are listed and reported with their task
  (`UMA · uma-s-1p1 · oc20`), the OCP entry with its checkpoint file, so
  benchmarks with different tasks or checkpoints stay distinguishable.
- *Surfaces → Clear* asks before it removes relaxations or surface energies; it
  keeps the Wulff tab's manual surface energies.
- `GEOMETRY.txt` of the VASP inputs says "MLFF" only for machine-learned force
  fields (EMT / xTB geometries are labelled with their backend); the header
  chip shows the MACE device when MACE is the backend.

### Fixed
- Termination labels (*top* column, Optimize *term/top*, CSV, Method 3
  grouping) are taken along the surface normal. For facets whose c vector is
  oblique (e.g. B2 InPd (1 1 1)) the label was taken from the cartesian z and
  could name the wrong element; mixed layers now show as e.g. `In+Pd`.
- Methods 1–3 combined every relaxed slab, whatever force field or UMA task had
  relaxed it (e.g. slabs relaxed with `omat` after computing mixed-task
  references and forgetting to switch back to `oc20`): Method 3 then fitted one
  line through energies of two force fields (R² = 1 for two points) and the
  result reached the Wulff shape without a warning. Slabs of different force
  fields are now never combined (see *Changed*); this also holds for two OCP
  checkpoints with the same file name (e.g. `best_checkpoint.pt` of two
  training runs) and for xTB at two electronic temperatures, which earlier
  pre-release labels named alike.
- A relaxation that failed (e.g. an optional backend's environment not
  created, UMA weights not available, a wrong OCP path) or was stopped replaced
  the slab's earlier relaxation, so one wrong backend choice wiped the energies
  of every selected slab from ⑥ Energies, the Wulff shape and the next project
  save. A slab now keeps its earlier relaxation; the *note* column, the batch
  status / failure message, the project and the CSV say that the last attempt
  failed or was cancelled.
- *Surfaces → Clear* did not stop a running slab generation or relaxation: the
  batch kept running for slabs that no longer existed and reported "Relaxation
  complete" although nothing was stored. Clear now asks, stops those jobs and
  discards their results (reference calculations keep running).
- *Surfaces → Clear* also removed the manual surface energies of the Wulff tab
  while its editor still showed them, so a saved project lost them; they are
  kept, and a project is saved with the values the editor shows (also before
  *Build / Refresh*). When the editor holds a line that cannot be read (e.g. a
  decimal comma, `1,60`), *File → Save project* lists it and asks — *No*
  cancels the save, *Yes* saves the values applied last — instead of silently
  saving the old values.
- Opening a damaged project file showed "Open failed" after half of the
  session had already been replaced (and running calculations stopped). The
  file is now read completely first; on an error the session and any running
  calculation are left as they were.
- DFT Dataset page at the minimum window size: the parameter panel covered the
  left edge of the results pane. It now scrolls horizontally when the window is
  too narrow and gets its full width back when there is room.
- The Wulff tab no longer overwrites the status message of the tab you are
  working on when it rebuilds in the background; its message appears when the
  tab is opened or *Build / Refresh* is clicked.
- Wulff bar chart: the γ / area-fraction labels no longer run into the title —
  the headroom above the bars is sized from the labels' rendered height and
  refitted when the chart is resized (also with the *Manual* editor shown and
  at the minimum window size); the progress bar shortens long slab labels so
  the count stays readable.
- The Wulff construction left out facets whose γ ≤ 0 (e.g. references from
  another functional than the slabs) without a word; its status line now names
  them (missing from the shape, or a skipped lower termination), the Energies
  *note* column flags γ ≤ 0 and the Method 1/2/3 status lines count them.
- The Wulff shape depended on the order of two facets that the construction
  (pymatgen `WulffShape`, which applies the lattice symmetry) treats as one
  family — e.g. (1 1 1) and (−1 −1 −1) of a non-centrosymmetric crystal: the
  first one listed silently won. The lower γ is now used, whatever the order,
  and the status line names the merged facet.
- Results from asymmetric slabs (facets without symmetric terminations, e.g.
  (1 1 1) of B20 PdGa) went into Methods 1–3 and the Wulff shape without a
  word, although ΔE/2A is then the mean of two different surfaces; the
  Energies note, the Method 1/2/3 status and the Wulff status now say so.
- The 📐 Formulas window was unreadable in the dark theme (light text on the
  light boxes of the worked-out values); its colours follow the theme.
- *Open structure*: the default file filter hid the bundled examples
  (`Cu_POSCAR`, `InPd_POSCAR`, `PdZn_POSCAR`); it matches POSCAR / CONTCAR
  anywhere in the name and lists `vasprun*.xml` (the `.xyz` entry, which
  pymatgen cannot read as a crystal, was dropped).
- Parity dialog: long failure reasons of benchmarked models no longer squeeze
  the plot (short reasons in a scrollable panel; the page's Problems list keeps
  them in full). *Export interactive HTML* adds a missing `.html` extension.
- The Optimize tab shows why a relaxation failed (status line, *note* column,
  one message box per batch); a stopped batch is reported as stopped and the
  interrupted slab as *cancelled*.
- Loading another structure resets the stoichiometry, bulk energy and
  E<sub>form</sub> inputs of the References and Energies tabs; a stoichiometry
  that does not match the loaded bulk is refused instead of producing wrong
  Method 1 / E<sub>form</sub> values.
- Energies table, formula window and CSV name the termination of every
  Method 1 / 2 / 3 result (top layer, composition, number of atoms), and for
  Method 1 its normalising element n — the last element of *Bulk
  stoichiometry*, on which γ of a non-stoichiometric slab depends (README,
  TUTORIAL ⑥ and the field's tooltip say so).
- DFT Dataset page: the parameter panel is as wide as its content (browse
  buttons and *Rewrite DB* were hidden), the results summary has its own
  scrollable pane, failure reasons are shown in full (also for partially
  failed models), and UMA evaluates slab frames stored with 2-D periodicity
  fully periodic instead of rejecting them — when their cell leaves at least
  6 Å of vacuum along the non-periodic axis; a frame without that gap is
  reported as failed (it would overlap its periodic image).
- Loading another structure, *New project* or *Open project* while a slab
  generation, relaxation or reference calculation is running asks first, stops
  it and discards its results; before, they could be attached to the slabs of
  the new project. Slab ids are unique for the whole session, and a project
  file's relaxations always stay with their slabs.
- Slab relaxations that stop at the step limit are flagged: the batch status
  counts them, Methods 1–3 mark their results *not converged* (Energies note,
  formula window, CSV) and the Wulff construction leaves them out (it says how
  many results it skipped).
- References tab: a force field that cannot be used (e.g. UMA weights not
  available) is reported in one line instead of a full traceback, before any
  Materials Project query; an element that fails is listed with its reason and
  the other elements are still computed.
- A `settings.json` saved with a byte-order mark (Notepad, PowerShell) is read
  correctly; a value of the wrong type falls back to its default, and an
  unreadable file is renamed to `settings.json.bak` instead of being silently
  replaced by the defaults (the status bar says so).
- Load tab: the input column scrolls at small window sizes instead of
  squeezing the Materials Project field and overlapping the CIF box.
- The light/dark toggle re-renders the plots of both pages; the Settings,
  parity and SLURM dialogs are freed after closing.
- Preview tab: a failed or cancelled relaxation is no longer shown as
  "(relaxed)".
- Optimize tab: the slab ticks survive the table refresh after every relaxed
  slab (they were cleared during a batch); a new bulk or project starts unticked.
- *DFT (VASP files)*: slabs that share a label (e.g. one facet generated at two
  thicknesses in separate runs) get separate folders in the zip instead of
  overwriting each other.
- *DFT (VASP files)*: the POSCAR of a slab whose layers alternate between
  elements (e.g. B2 InPd) listed a species block per layer (`In Pd In Pd …`),
  which the POTCAR note (`cat In Pd`) did not match. Each POSCAR now has one
  block per element (alphabetical order, fixed atoms kept fixed), and the
  POTCAR note names that order.
- File dialogs start in the folder of the last loaded/saved file (not at the
  file itself); *Export CSV* / *Generate VASP files* add a missing `.csv` /
  `.zip` extension.
- Surfaces tab parameters wrap onto two rows, so nothing is clipped at the
  minimum window size.
- With PySide6 6.12.0 the desktop app and the GUI self-tests could crash when
  the interpreter exited (segmentation fault or "pure virtual method called"),
  after all work had finished. PySide6 6.12.0 keeps some widgets marked as
  Python-owned after Qt re-parents them, and its exit-time cleanup then
  destroyed their windows twice. `mlcat` and the self-test tools now delete
  their windows before Python exits (`mlcat.app.release_widgets`).
- The plots inside the app no longer follow a `figure.dpi` set in the user's
  matplotlibrc (often 150–300 for notebooks or papers), which rendered their
  text at that scale and squeezed the layout (e.g. the Wulff tab's bar chart
  lost its title and axis labels). On-screen canvases use 100 dpi; HiDPI
  screens are still handled by Qt, and image exports keep their own dpi.
- A duplicate `"Pt"` key in the slab viewer's covalent-radius table, an
  annotation that referenced the lazily imported plotly module, and unused
  imports in the tests.

### Removed
- Adsorption-energy page (adsorbate building from SMILES, site detection,
  coverage tests, `E_ads`) and its core module.
- Transition-state / NEB page (path interpolation, CI-NEB) and its core modules.
- Fine-tune page (dataset splits, fairchem fine-tune bundle and cluster
  scripts) and its core modules / config templates.
- Their workers, viewer site-marker / binding-site overlays, formula panels,
  sidebar icons and the RDKit start-up warm-up.
- Dependencies `rdkit`, `surfgraph`, `geodesic-interpolate` and the unused
  `pandas`.
- Unused legacy OCP-checkpoint helpers (`relax_ocp_checkpoint`,
  `relax_bulk_ocp_checkpoint`) and the in-process `calculator_from_settings`;
  the OCP backend runs through the same external backend path as MACE and xTB.
- eSEN checkpoints from the DFT Dataset model list (they need their own tasks
  and Hugging Face repositories); the list offers the UMA checkpoints.
- The *Energy unit* setting, which had no effect (the Wulff tab has its own
  unit selector), and other unused GUI helpers.
- Unused helpers: the plotly Wulff figure builders, `structure_to_plotly_traces`
  and the public `get_calculator` (its only user was the NEB page).
