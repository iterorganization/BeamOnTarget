# BeamOnTarget

A high-performance Python application for simulating the interaction of
particle beams with complex 3D geometries.  It calculates the power
deposited on the surfaces of mesh objects (from `.stl` files) and is
optimised for parallel processing, memory efficiency, and batch-run
capabilities.

The primary workflow involves defining geometry and particle sources,
running the simulation, and analysing the detailed, ParaView-compatible
output files — all from a graphical interface or the command line.

---

## Key Features

- **Graphical User Interface** — Tkinter-based GUI (`beamontarget.gui.sim_gui`) for
  managing configurations, launching simulations, viewing results in an
  embedded 3D viewer (Open3D), and comparing CSV summaries with
  interactive bar-charts.
- **Built-in 3D Viewer** — GPU-accelerated Open3D renderer embedded
  inside the GUI with mouse-drag rotation, scroll-wheel zoom,
  right-click pan, orientation axis overlay, and jet colour-map with
  colour bar.
- **High-Performance Engine** — Uses `trimesh` with the `pyembree`
  ray-tracing backend for extremely fast intersection calculations.
- **Parallel Processing** — Leverages `joblib` to distribute work
  across multiple CPU cores.
- **Memory-Safe Design** — Handles billions of particles without
  storing them all in memory simultaneously.
- **Folder-Centric Geometry** — Organise `.stl` files into folders;
  apply scaling and mesh refinement to entire groups.
- **Geometry Caching** — Saves processed (refined) meshes to a cache,
  speeding up subsequent runs.
- **Batch Simulation** — Automatically finds and runs a simulation for
  every `.bl` file in the source directory.
- **Advanced Particle Sources** — Multiple beam models including
  `GaussianTwissBeam`.
- **Professional Output** — Saves results as ParaView-compatible `.vtp`
  files with cell data (Deposited Power, Power Density).
- **Automated Post-Processing** — Optional smoothing for clearer heat
  maps: a radius average, or an energy-conserving "physical" method that
  also reports a per-cell uncertainty.
- **VTP Data Extraction** — Extract cell data from `.vtp` files to CSV
  directly from the GUI.
- **CSV Result Comparison** — Side-by-side bar-charts of peak power
  density and deposited power across multiple simulation runs, with
  per-component labels, multipliers, and log-scale toggles.
- **Cross-Platform** — Runs on Linux and Windows (Python ≥ 3.10).

---

## File Structure

| File | Description |
|---|---|
| `src/beamontarget/gui/sim_gui.py` | Tkinter GUI — the main graphical entry point (`beamontarget` command). |
| `src/beamontarget/visualization/viewer.py` | Built-in 3D viewer (Open3D off-screen rendering in Tk canvas). |
| `src/beamontarget/workflows/run_simulation.py` | CLI entry point — handles arguments and orchestrates simulation runs. |
| `src/beamontarget/config.py` | Central configuration module; reads/writes `config.json`. |
| `config.json` | Default configuration — the simple cube-and-sphere example. |
| `config_beamline_example.json` | Second configuration — the neutral beam injector example. |
| `src/beamontarget/engine/engine.py` | Core computational engine — power deposition calculation. |
| `src/beamontarget/geometry/geometry.py` | Loading, processing, caching, and grouping of `.stl` meshes. |
| `src/beamontarget/particles/particles.py` | Particle source classes and `.bl` file loading. |
| `src/beamontarget/io/trajectory_export.py` | Records a sample of particle trajectories to `.vtp`. |
| `src/beamontarget/io/output.py` | File output — `.vtp` saving and summary `.csv` reports. |
| `src/beamontarget/io/smooth_results.py` | Core smoothing logic (library) and the smoothing CLI. |
| `src/beamontarget/io/physical_smooth.py` | Energy-conserving "physical" smoothing with error estimate. |
| `src/beamontarget/io/batch_smoother.py` | Applies smoothing to result `.vtp` files in a directory. |
| `src/beamontarget/workflows/post_smooth.py` | Additional post-processing / smoothing utilities. |
| `src/beamontarget/workflows/merge_results.py` | Cell-wise worst-case merge of scenarios (Merge tab). |
| `src/beamontarget/io/transform_results.py` | Coordinate transform and CSV / VTP export (Transform tab). |
| `src/beamontarget/io/generate_report.py` | Automated report generation from results. |
| `src/beamontarget/io/extract_mesh_data.py` | CLI tool for extracting mesh cell data from `.vtp` to CSV. |
| `pyproject.toml` | Modern Python packaging metadata (PEP 621). |
| `requirements.txt` | Pinned dependency list (legacy, kept for reference). |
| `install.sh` | One-step installer for **Linux**. |
| `install.bat` | One-step installer for **Windows**. |

---

## Installation

### Prerequisites

| Requirement | Notes |
|---|---|
| **Python ≥ 3.10** | Any CPython 3.10–3.12 build. |
| **Tkinter** | Usually bundled with Python. On Debian/Ubuntu: `apt install python3-tk`. |
| **C compiler** (Linux only) | Required to build `pyembree` / `embreex` from source. |

> **Running on an HPC cluster with environment modules?**
> BeamOnTarget makes no assumption about your site. If your cluster uses Lmod or
> Environment Modules, load a suitable Python and Tk before installing, e.g.
> `module load Python/3.11.5-GCCcore-13.2.0 Tkinter/3.11.5-GCCcore-13.2.0` —
> substitute the module names your site actually provides. Likewise,
> `PARAVIEW_PATH` in `config.json` defaults to `paraview` (resolved on `PATH`);
> set it to an absolute path, or set `PARAVIEW_MODULE` to the module the GUI
> should load, if that is how ParaView is provided at your site.

### Option A — Quick Install (recommended)

**Linux / macOS:**

```bash
git clone https://github.com/iterorganization/BeamOnTarget.git
cd BeamOnTarget
chmod +x install.sh
./install.sh            # creates ./venv and installs everything
source venv/bin/activate
beamontarget            # launch the GUI
```

**Windows:**

```batch
git clone https://github.com/iterorganization/BeamOnTarget.git
cd BeamOnTarget
install.bat             &:: creates .\venv and installs everything
venv\Scripts\activate
beamontarget            &:: launch the GUI
```

Both scripts accept an optional argument to specify a custom venv path:

```bash
./install.sh /opt/beamontarget/env    # Linux
install.bat  C:\bot\env               :: Windows
```

### Option B — Manual Install

```bash
python3 -m venv venv
source venv/bin/activate              # Windows: venv\Scripts\activate
pip install --upgrade pip setuptools wheel
pip install -e .                      # editable install from pyproject.toml
```

### Option C — pip install from requirements.txt (legacy)

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

> **Note on Windows:** `pyembree` and `embreex` may fail to compile.
> If so, install them via conda instead:
> ```
> conda install -c conda-forge pyembree embreex
> ```
> All other dependencies (Open3D, pyvista, matplotlib, …) have
> pre-built wheels for Windows.

---

## Quick Start

### 1. Launch the GUI

```bash
beamontarget              # if installed via pip install -e .
# or
python -m beamontarget.gui.sim_gui
```

The GUI has five tabs:

| Tab | Purpose |
|---|---|
| **General** | ParaView path, number of CPU cores, particles per beamlet, energy. |
| **Geometry** | Add / edit / remove geometry folders and their STL files. |
| **Particles** | Select particle source directory and `.bl` files. |
| **Output** | Output directory, save options, CSV result comparison charts, VTP data extraction. |
| **Run** | Save configuration, launch simulation, view live log output. |

### 2. The two shipped examples

The repository ships **two complete examples**, so a fresh checkout runs without
any input of your own.

| Config | Geometry | Beam | Runtime |
|---|---|---|---|
| `config.json` (default) | `GEOMETRY_EXAMPLE/` — a cube and a sphere | `BEAM_CONFIG_EXAMPLE/example_simple.bl` — 50 random beamlets, 50 kW | seconds |
| `config_beamline_example.json` | `NEU/`, `RID/`, `CAL/` — neutral beam injector components | `BEAM_CONFIG_BEAMLINE/example_bl_config.bl` — 1280 beamlets at 870 keV | minutes |

```bash
beamontarget-run                                      # the simple example
beamontarget-run -i config_beamline_example.json      # the beamline example
```

Run both from the repository root. Relative paths in a config are resolved
against the project folder, so launching from elsewhere will not find the
geometry.

#### The simple example

`GEOMETRY_EXAMPLE/` holds a 1 m cube and a sphere of radius 0.75 m, side by side
in y with a gap between them. 50 beamlets are scattered at random across a source
plane upstream and travel along +x, so roughly a third strike the cube, a third
the sphere, and a third pass between. The beam carries exactly 1 kW per beamlet,
50 kW in total, of which about 37 kW lands on the two bodies.

It finishes in a few seconds and is the fastest way to confirm your installation
works. See `GEOMETRY_EXAMPLE/README.md` and `BEAM_CONFIG_EXAMPLE/README.md`.

#### The beamline example

| Folder | Contents | Description |
|---|---|---|
| `NEU/` | `NEU1.stl` - `NEU5.stl` | Five rectangular slabs forming a channel, x = 1.900-4.900 m |
| `RID/` | `RID1.stl` - `RID5.stl` | Five rectangular slabs, x = 5.400-7.200 m |
| `CAL/` | `BENCHMARK.stl` | A single flat plane at x = 7.750 m, 0.800 x 1.700 m |

These are generic blocks and planes, not a model of any particular machine. The
beam is a nominal unsteered configuration of 1280 parallel beamlets on a 20 x 64
grid at 870 keV, 3 mrad core divergence, inclined 49.22 mrad downward. Each
folder has a `README.md` with dimensions and tessellation; note in particular
that the deflecting field region in `config_beamline_example.json` is aligned to
the RID panel extent.

### 3. Using your own geometry and beam

- Create folders (e.g. `MY_GEOMETRY/`, `TARGETS/`) and place `.stl` files
  inside. In the **Geometry** tab, add each folder and configure its scale and
  mesh refinement settings.
- Create a directory with one or more `.bl` files — space-separated text with
  columns:

  ```
  # CenterX CenterY CenterZ DirX DirY DirZ Mass_kg Charge_e CurrentDensity_A_m2 SigmaY_m DeltaY_rad SigmaZ_m DeltaZ_rad HaloFraction DeltaHY_rad DeltaHZ_rad
  0 0 0 1 0 0 1.67e-27 1 1.0 0.005 0.005 0.005 0.005 0.1 0.01 0.01
  ```

  Select it in the **Particles** tab, or set `PARTICLE_SOURCE_DIR`. Every `.bl`
  file in that directory becomes a separate simulation run.

  `BEAM_CONFIG_BEAMLINE/README.md` documents every column.

### 4. Run the Simulation

Click **▶ Run** in the **Run** tab, or from the command line:

```bash
python -m beamontarget.workflows.run_simulation
```

Results are saved as `.vtp` files in the output directory (default
`OUTPUT/`), organised by `.bl` filename.

### 5. View Results

- **Built-in viewer:** Use the 3D viewer buttons in the GUI
  (Geometry / Results / All / Sources).  The viewer supports rotation
  (left-drag), zoom (scroll), and pan (right-drag).
- **ParaView:** Open the `.vtp` files directly in
  [ParaView](https://www.paraview.org/), or use the GUI's ParaView
  integration buttons.
- **CSV comparison:** In the **Output** tab, load summary CSV files
  and compare peak power density / deposited power across runs with
  interactive bar charts.
- **Data extraction:** Use the **Extract results data** button to
  export VTP cell data (coordinates, area, power, power load) to CSV.

---

## Residual ion dump field (RID / ERID)

The `rid_ey` field component models a stack of five parallel plates normal to
y, held alternately at 0 V and `-v_rid_v`, so the four channels between them
see `|E| = v_rid_v / gap` with alternating sign, and nothing outside. Two
machines are built in, selected with `"device"`:

| `"device"` | Plate planes \|y\| [m] | Gap [m] | Notes |
|---|---|---|---|
| `"HNB"` (default) | 0.118, 0.240 | 0.108 | ITER HNB RID: pitch 0.118 m, plates 0.010 m thick |
| `"DNB"` | 0.120, 0.240 | 0.100 | ITER DNB ERID: pitch 0.120 m, plates 0.020 m thick |

Where the deflector sits along the beam is yours to set, with `x_min_m` and
`x_max_m` — those depend on where your beamline is cut and are not implied by
the device:

```json
"EXTERNAL_FIELD": {
  "type": "composite",
  "components": {
    "Ey": {"mode": "rid_ey", "device": "DNB", "v_rid_v": 8000.0,
           "x_min_m": 4.791, "x_max_m": 5.791}
  }
}
```

Omitting `"device"` keeps the HNB geometry, so configurations written before
this option are unchanged. The same key works on the standalone
`"type": "rid_segment_y"` provider. An unknown name is an error rather than a
silent fallback.

The device reaches all three EM engines — standard, fast (numba) and GPU
(Warp) — through the shared field tables, so a run gives the same field
whichever engine picks it up.

---

## GPU ray tracing (optional)

Ray mode can run on an NVIDIA GPU. The CPU engine stays the default and is
unchanged; the GPU engine is an option beside it.

| Option (GUI / config key) | Needs | Default |
|---|---|---|
| *Use GPU (ray tracing)* / `"GPU_RAY_TRACING": true` | NVIDIA GPU, `pip install -e .[gpu]` (warp-lang) | off |

One GPU thread per particle samples the particle from its beamlet's Twiss
parameters (the same formulas as `GaussianTwissBeam`), finds its first hit on
the mesh and adds its power to that triangle; only one total per triangle
comes back. Results agree with the CPU engine within Monte Carlo noise; they
are not bit-identical to it. Each particle draws its random numbers from its
own counter-based stream (a hash of the run seed, the particle index and the
draw number), so `np.random.seed(...)` before a run makes GPU runs repeatable.

The CPU engine runs instead, with a `WARNING` line in the log saying why,
when Warp or a CUDA GPU is missing, when a source is not a `GaussianTwissBeam`
(`.bl` files give `GaussianTwissBeam`), when impact records are requested, or
when anything fails on the GPU (compilation, GPU memory, a driver reset). The
`TIMING` line of each run names the engine that actually ran.

Trajectory export works: the trajectories come from a small separate sample,
selected as the CPU engine selects them and traced on the GPU mesh (their
power is not added).

### Validation and speed

Checked against existing CPU results on 27 beam scenarios of a production
neutral-beam case (1,280 beamlets, 1.28 billion particles each) on an NVIDIA
RTX A4000: on the component receiving 76–99 % of the beam, totals agree within
0.007 %; every component carrying at least 0.1 % of the beam agrees within
0.25 %, and the cell-by-cell differences equal those between two GPU runs.
Tracing one scenario took 9.5 s on the GPU against 37 min on one CPU core
(whole run, with geometry loading and output files: 43 s against 38 min).

`tests/test_gpu_ray.py` compares both engines on generated meshes (a distant
source, a source on a surface, two objects with an energy spread) and checks
the random streams and the fallback; it runs the GPU kernels on Warp's CPU
device, so it needs no GPU:
`BEAMONTARGET_WARP_DEVICE=cpu python -m pytest tests`.

To compare on your own cases, `tools/gpu_validation/validate_gpu.py`
(Windows: `run_validation.bat`) reruns configurations on the GPU twice, into a
separate folder, and compares them with your existing results (the A-vs-B gap
is the noise baseline); `tools/gpu_validation/benchmark.py`
(`run_benchmark.bat`) times the GPU and CPU engines on one case. Every run
prints `TIMING` lines with the time of each phase.

## GPU EM engine (optional)

An optional GPU engine for `TRACKING_MODE: "em_track_then_bvh"` sits beside
the standard EM engine, which is unchanged and stays the default. It runs the
standard engine instead, with a `WARNING` line saying why, whenever it cannot
run (Warp or the GPU missing, impact records requested, a 3D grid field file,
non-`GaussianTwissBeam` sources, or any failure during the run).

| Option (GUI / config key) | Needs | Default |
|---|---|---|
| *GPU EM engine* / `"EM_GPU_ENGINE": true` | NVIDIA GPU, `pip install -e .[gpu]` | off |

One GPU thread per particle covers sampling, fields (line profiles, RID),
beam-gas reactions, mesh hits and power sums. It reads the fields,
cross-sections and gas density from tables (`engine/em_tables.py`) and
follows the standard engine step for step (jitter, step limits, Boris push,
at most one reaction per step with the step cut at the reaction point). The standard engine also gains a memory check: it runs
as many batches at once as `NUM_CPU_CORES` and the free RAM allow.

On a full neutral-beam model (magnetic field profiles, RID electric field,
beam-gas reactions; 128 million particles, NVIDIA RTX A4000) the GPU EM engine
agreed with the standard engine within noise on both scenarios tested: 0.02 %
on the two components taking 99.5 % of the power, and cell by cell. A run took
2.5 min against about 2 h on 8 threads.

### Pusher and step length (optional settings)

`EM_PUSHER` chooses how the field enters a step: `"kd"` (default, the
original scheme) reads it at the step start, then moves the particle a full
step; `"dkd"` (drift-kick-drift) moves half a step, kicks with the field
there, then moves the other half. With steps of random length (the ±10 %
jitter), `"kd"` is first order in the step length; `"dkd"` is second order in
smooth fields, at the same cost per step, and first order where the field
jumps (the RID edges) and on steps cut by a reaction.

`EM_FINE_REGION_MIN_CORNER_M` / `EM_FINE_REGION_MAX_CORNER_M` /
`EM_FINE_STEP_LENGTH_M` give a box in which steps are short: any step whose
straight path touches the box uses the fine step. Use it around the RID,
with a margin that covers its edges. The adaptive limits
`EM_MAX_DEFLECTION_PER_STEP_DEG` and `EM_MAX_REACTION_PROB_PER_STEP` read the
field at the step start, so they do not shorten a long step that starts just
outside a strong-field region; the fine-step region does. Hits are found on
each step's straight chord, so with long, strongly bent steps a grazing hit on
an edge can move by the chord's sag.

How much this matters depends on the fields. `tools/gpu_validation/em_step_study.py`
(Windows: `run_em_step_study.bat`) measures it on your own case. It compares
your settings with a converged reference (`"dkd"`, 0.025 m, run twice for
the noise). Two examples, as power-weighted RMS deviation over the
components:

- On a full neutral-beam model (real magnetic field profiles, RID electric
  field, beam-gas reactions; 128 M particles, reference noise 0.02 %), the
  default `"kd"` at 0.1 m is already converged: 0.03 % (worst main
  component 0.04 %). `"dkd"` at 0.1 m gives 0.06 %, and `"dkd"` at 0.5 m
  with a 0.05 m step around the RID gives 0.04 %, about 10 % faster.
- On the beamline example with a deliberately strong synthetic RID field
  (20 kV) and test magnetic profiles (reference noise 0.08 %), `"kd"` at
  0.1 m is off by 1.9 % (3–5 % on some RID panels). `"dkd"` at 0.1 m gives
  0.1–0.3 %, and `"dkd"` at 0.5 m with a 0.05 m step around the RID gives
  0.2–0.3 %, about twice as fast as 0.1 m.

`tests/test_em_engines.py` compares the standard and GPU EM engines on generated meshes.

### Fast CPU EM engine (optional)

For machines without an NVIDIA GPU, `"EM_FAST_ENGINE": true` (GUI: *Fast EM
engine*; needs `pip install -e .[fast]`, numba) runs a compiled per-particle
push of the same tables, with Embree for the hits, in cache-sized chunks on
`NUM_CPU_CORES` threads. Off by default; it runs the standard engine instead,
with a `WARNING`, whenever it cannot (numba missing, impact records, 3D grid
fields, a failed run). If both optional EM engines are on, the GPU one is
used. On the beamline example with fields and reactions it ran about 2.8x
faster than the standard engine on the same 2 threads, with results within
noise (`tests/test_em_fast.py`). On a full neutral-beam model (magnetic
field profiles, RID electric field, beam-gas reactions; 128 M particles) it
agreed with the standard engine within noise (0.03 % on the two components
taking 99.5 % of the power, and cell by cell), and a run took 17 min against
about 2 h with the standard engine on the same machine.

---

## Command-Line Usage

```bash
# Run the default config.json (the simple cube-and-sphere example)
beamontarget-run

# Run a different configuration
beamontarget-run -i config_beamline_example.json

# Preview geometry and source positions (needs a display)
beamontarget-run --view-setup

# Preview geometry only
beamontarget-run --view-setup geo
```

`beamontarget-run` is equivalent to
`python -m beamontarget.workflows.run_simulation`. The only options are
`-i/--input-config` and `--view-setup`.

Run from the repository root: relative paths in a config are resolved against
the project folder, not the current directory.

Results are written to `<DETAILED_OUTPUT_DIR>/<beam file name>/`, so the two
shipped examples land in `OUTPUT/example_simple/` and
`OUTPUT/example_bl_config/` respectively.

### Running without geometry

Geometry is optional. If no `.stl` files are found, the run continues with an
empty scene and particles are tracked through free space -- nothing is struck, so
no power is deposited.

This is most useful with `"TRACKING_MODE": "em_track_then_bvh"`, where the
electromagnetic integration and the pre-run analysis (Larmor radius, reaction
evolution) are the point and targets are irrelevant. To study how a beam drifts
and disperses in a field before adding any hardware, point `GEOMETRY_FOLDERS` at
an empty folder and configure `EXTERNAL_FIELD` as usual.

### Adaptive EM step in strong magnetic fields

EM tracking uses a fixed step of `EM_STEP_LENGTH_M` (±10 % jitter). Where the
magnetic field is strong, one step can cover a large part of a gyro-orbit
(an 870 keV D⁺ in 2 T has a 9.5 cm Larmor radius, so a 5 cm step gives only
~12 steps per orbit) and the trajectory becomes inaccurate. Set
`EM_MIN_STEPS_PER_GYRO_ORBIT` (GUI: *Min steps per gyro-orbit*, e.g. 20) to
cap each particle's step so it turns by at most 360°/N about the local
field: `dt ≤ (2π/N) / (|q/m|·|B|)`. The step only shrinks where the field
requires it; neutrals and weak-field regions keep the full step. 0 (default)
turns it off. Shorter steps use up `EM_MAX_STEPS` sooner: the run reports how
many particles were still in flight when the step budget ran out.

### Trajectory export

With `TRAJECTORY_EXPORT_ENABLED` (Output tab: *Save particle trajectories*)
the tracks of `TRAJECTORY_EXPORT_MAX_PARTICLES` particles (default 200) are
written to `<run output>/TRAJECTORIES/trajectories.vtp`, one polyline per
particle, in both tracking modes. The sample is spread evenly over the beam
origins, so every beamlet is represented. In EM mode each polyline ends at
the particle's impact point (or where it left the bounding box); in ray mode
a track is a straight line to its hit, or past the scene if it misses.
Point arrays: `ParticleID`, `SourceIndex`, `ChargeState`, `KineticEnergy_eV`
(from the particle's velocity, so it follows acceleration in electric fields)
and `StepIndex`.

### Manual Smoothing

```bash
python -m beamontarget.io.batch_smoother -i OUTPUT/my_beam_run
python -m beamontarget.io.batch_smoother -i OUTPUT/my_beam_run -m physical
```

Two methods are available (`SMOOTHING_METHOD` in the config, or *Method* in
the Output tab):

- `radius` (default) — each cell gets `sum(P) / sum(A)` over the cells within
  `SMOOTHING_RADIUS` whose normals are within `SMOOTHING_NORMAL_THRESHOLD_DEG`.
  Only the density is changed; the total of `density × area` is not conserved.
- `physical` — estimates the density by conservative diffusion along the
  surface, so `sum(density × area)` equals the deposited power to solver
  precision. The bandwidth adapts per cell: it is widened only where the
  Monte Carlo counting error exceeds `SMOOTHING_TARGET_REL_ERROR` (default
  0.05), up to `SMOOTHING_MAX_BANDWIDTH_M` (default 0.04 m). Besides the
  smoothed `Power_Density_W_m2` and a consistent `Deposited_Power_W`, it writes
  `Power_Density_sigma_stat_W_m2` (1σ counting error, by bootstrap),
  `Power_Density_bias_W_m2` (smoothing error), `Power_Density_p95_W_m2`,
  `Smoothing_N_eff` and `Smoothing_bandwidth_m`. `smooth_log.txt` reports the
  conservation error and χ²/dof (≈ 1 means as much smoothing as the
  statistics support). It is slower than the radius method (minutes for a
  mesh with millions of cells) and needs triangle meshes.

### Worst-Case Merge (Merge tab)

The Merge tab combines several scenarios into a worst-case envelope. Add one
or more result folders (each holds one subfolder per scenario), choose raw or
smoothed files and, optionally, a comma-separated name filter, then click
*Load Scenarios*. Click a scenario to assign it to the active colour group;
Shift+click assigns a range, and double-clicking a colour renames the group
(the name is used as the output folder).

For every group, the files of the same component are merged cell by cell:
each cell takes all its arrays (totals, species, error arrays) from the
scenario with the highest `Power_Density_W_m2` there, or `Deposited_Power_W`
if selected. The *Merge plan* pane lists exactly which files go into which
output before anything is run; *Open in ParaView* opens the selection.
Results are written to

```
MERGED/<result folder>/<group>/merged_results_<component>[__smoothed].vtp
```

together with a `merge_sources.txt` per group folder, a `merge_log_<time>.csv`
per run, and a `merged_from` field array in every merged file. The summed
power of a merged file is an envelope, not a physical power.

### Coordinate Transform (Transform tab)

Exports raw, smoothed or merged result files from the beam-line frame to the
Tokamak frame, as CSV (one row per cell) and/or VTP. The transform rotates
about Z, then translates: `p' = R p + t`. The presets:

| Frame | Rotation about Z | Translation X, Y, Z |
|---|---|---|
| HNB1 → Tokamak | −79.543° | −0.57723, 32.385248, 1.453462 m |
| HNB2 → Tokamak | −59.543° | −11.618826, 30.234754, 1.453462 m |
| HNB3 → Tokamak | −39.543° | −21.25902, 24.437503, 1.453462 m |
| DNB → Tokamak | −116° | 11.410436, 26.617882, 0.920 m |

Editing a value switches the preset to *Custom*. Everything is in metres, as
in the simulation; a geometry in other units must be scaled in the geometry
setup. The CSV holds the cell centres `X, Y, Z` [m], `Area` [m²],
`Deposited_Power_W`, `Power_Density_W_m2` and `total_deposited_power_W` (sum
over all cells, before zero filtering). The *power factor* multiplies every
array that is linear in power, in the CSV and the VTP alike (totals,
species, sigma/bias/p95, standard errors; sums of squares by the factor
squared); ratios, `Smoothing_N_eff`, bandwidths and normals are unchanged,
and `Normals` are rotated with the mesh. *Ignore zero-valued rows* drops
cells whose selected power values are zero in the input file. Output goes to
`TRANSFORMED/<result folder>/<scenario>/<scenario>__<file>.csv|.vtp`, and
each VTP records the transform and factor in its field data.

### VTP Data Extraction (CLI)

```bash
python -m beamontarget.io.extract_mesh_data -i input.vtp -o output.csv -p Power_Density_W_m2 Deposited_Power_W area
```

---

## Dependencies

All dependencies are declared in `pyproject.toml` and installed
automatically.  Key packages:

| Package | Purpose |
|---|---|
| `numpy` | Numerical arrays |
| `trimesh` + `pyembree` / `embreex` | Mesh loading and ray tracing |
| `pyvista` | VTP file I/O |
| `open3d ≥ 0.17` | GPU-accelerated 3D rendering (off-screen) |
| `matplotlib` | Bar-chart plotting in GUI |
| `Pillow` | Image processing for viewer overlay |
| `pandas` | CSV / DataFrame handling |
| `scipy` | Smoothing algorithms |
| `joblib` | Parallel processing |
| `tqdm` | Progress bars |

---

## Authors and attribution

Copyright &copy; 2025-2026 ITER Organization,
Route de Vinon-sur-Verdon, CS 90 046, 13067 St Paul Lez Durance Cedex, France.

BeamOnTarget was developed at the ITER Organization by **Carlo Poggi**, with
contributions from **David Atteln** (HTWK Leipzig). See [AUTHORS](AUTHORS) for
the full list and a breakdown of contributions.

The views and opinions expressed herein do not necessarily reflect those of the
ITER Organization.

---

## Citing BeamOnTarget

If you use BeamOnTarget in published work, please cite it using the metadata in
[CITATION.cff](CITATION.cff). GitHub renders this as a **"Cite this repository"**
button in the sidebar.

---

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) before
opening an issue or a pull request.

---

## License

BeamOnTarget is free software: you can redistribute it and/or modify it under
the terms of the **GNU Lesser General Public License, version 3**
(`LGPL-3.0-only`) as published by the Free Software Foundation.

BeamOnTarget is distributed in the hope that it will be useful, but **WITHOUT
ANY WARRANTY**; without even the implied warranty of MERCHANTABILITY or FITNESS
FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License for more
details.

- [LICENSE](LICENSE) &mdash; the full text of the GNU LGPL v3.
- [GPLv3.txt](GPLv3.txt) &mdash; the full text of the GNU GPL v3, whose terms
  the LGPL v3 incorporates by reference.

The LGPL was chosen, rather than the GPL, so that BeamOnTarget can be used as a
component of larger integrated modelling frameworks released under other
licences.
