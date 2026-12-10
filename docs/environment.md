# Execution environment

## Lightweight examples

`foam.py` and `foam_2d.py` run without Firedrake. The numerical update in
`foam.py` uses NumPy; `foam_2d.py` additionally uses SciPy's sparse solvers.
Matplotlib and Pillow provide the plots and animation output.

The lightweight environment used while revising this repository on
9 December 2026 was:

| Component | Version |
|---|---|
| Python | 3.12.16 |
| NumPy | 2.3.5 |
| SciPy | 1.17.0 |
| Matplotlib | 3.10.8 |
| Pillow | 13.0.0 |

Install the requirements in a separate environment:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-light.txt
python -m unittest discover -s tests -v
```

Use the versions in `requirements-light.txt` to reproduce this lightweight setup.
CI installs the same lightweight environment through `requirements-ci.txt`;
the regression suite uses Python's standard-library `unittest` runner.
The table records a tested environment; it does not imply that every Python,
operating-system or BLAS combination has been tested. Measured execution and
verification results belong in [verification.md](verification.md).

## Firedrake examples

`inplane_fracture.py`, `fracture.py` and `hydraulic_fracture.py` require a working Firedrake
installation. Follow the [official installation guide](https://www.firedrakeproject.org/install.html)
for compatible system libraries, PETSc and Python packages. Installing the
lightweight requirements alone does not install this compiled stack.

Use real-valued PETSc with a working sparse direct solver. The hydraulic
example explicitly requests MUMPS. Check the Firedrake installation using
`firedrake-check` when its optional checking dependencies are installed.
These examples run in serial.

Preserve the dependency versions selected by the Firedrake installation;
do not force the lightweight NumPy/SciPy pins over its dependency constraints.
Install any missing plotting packages in that environment, then record the
resolved versions in the exported run metadata.

```sh
OMP_NUM_THREADS=1 python fracture.py --quick --no-render --output results/fracture_quick
OMP_NUM_THREADS=1 python hydraulic_fracture.py --quick --no-render --output results/hydraulic_quick
```

The Firedrake CI job for PR #1 ran both small coupled examples using the
official Linux image below. The local workflow pins that digest so a repeat
uses the same image even if the release tag moves. To reproduce the job on
a Linux x86-64 Docker runner, use the pull and run commands in the
[workflow](../.github/workflows/firedrake.yml). The job runs
`tests/firedrake_smoke.py` and archives the installed Python packages,
image inspection, numerical files and solver summary.
[Original job and log](https://github.com/AlkaiosX/fracture-mechanics-lab/actions/runs/48422962242/job/148728901920)

```text
firedrakeproject/firedrake-vanilla-default@sha256:b3f8026897fe982b345227e36085b89430f98b389fdd1152a4d24619aa598744
```

## Capturing a reproducible run

Each output directory contains `metadata.json` and numerical histories; the
spatial examples also export `fields.npz`. The metadata records the actual
configuration, so a `--quick` run can be distinguished from the defaults.

| Example and output filename | Contents |
|---|---|
| `foam.py`: `response.csv` | Volume strain, pressure in MPa, plastic volume strain and branch (`0` loading, `1` unloading) |
| `foam_2d.py`: `response.csv` | Downward displacement in mm and compressive reaction in N |
| `foam_2d.py`: `fields.npz` | Platen travel, force, deformed nodal coordinates, plastic volume compaction and cell connectivity |
| `inplane_fracture.py`: `response.csv` | Accepted grip travel, reactions in N, finite-gauge opening and sliding in mm, connected damage extent and residuals |
| `inplane_fracture.py`: `fields.npz` | Full-square `x_mm`, `y_mm`, accepted `travel_mm`, damage and in-plane `displacement_mm` ordered by load, y, x and (for displacement) component x/y |
| `fracture.py`: `at1_response.csv`, `at2_response.csv` | Accepted relative grip displacement, reaction and connected crack-front location for each law |
| `fracture.py`: `at1_diagnostics.csv`, `at2_diagnostics.csv` | Iteration and residual checks, energies, work and reaction balance |
| `fracture.py`: `fields.npz` | Dimensionless nodal coordinates `x` and `y`, AT1/AT2 damage fields and each law's displacement history |
| `hydraulic_fracture.py`: `response.csv` | Accepted time, inlet pressure, crack half-length, injected and stored fluid, balance error, maximum displacement, Biot-weighted skeleton dilation and pressure storage |
| `hydraulic_fracture.py`: `diagnostics.csv` | Accepted-step convergence, iteration counts, energy components and fluid-balance diagnostics |
| `hydraulic_fracture.py`: `fields.npz` | Quarter-panel node coordinates `x_mm` and `y_mm`, damage, pressure, accepted times and maximum displacement |

These names are relative to the selected output directory; for example,
`--output results/foam_2d` writes `results/foam_2d/response.csv`.
Run metadata also includes Git state, diagnostics and SHA-256 hashes of the
source files, CSVs and NPZ archive. A source archive retains its file hashes even inside
another Git checkout. For packages installed directly from version control,
the manifest includes the revision when the installer records it. When loaded,
PETSc reports its version, scalar and index types, and MUMPS availability.
MPI reports the library vendor and version.

The dry phase-field solver can subdivide increments separately for AT1 and
AT2. Compare the exported displacement coordinates when pairing states;
matching row indices need not represent the same applied displacement.
The hydraulic solver likewise records actual accepted times after adaptive
subdivision. Its energy components are diagnostics; they do not establish a
total-work identity for the hybrid formulation.

Dry damage arrays have axes `(load state, y, x)`. The seam lies at
`y = HEIGHT/2` in the reflected strip. The inlet lies at `(0, 0)` in the
hydraulic quarter panel, where pressure and damage have axes
`(time state, y_mm, x_mm)`. In both archives the first field is the prescribed
initial state. The first row of the diagnostics CSV is the first accepted
increment.

For results intended for a paper or benchmark, retain the following together:

- The Git commit and whether the working tree contained local changes.
- The exact command, parameter values, mesh and load/time discretisation.
- Python and dependency versions, platform and relevant solver configuration.
- CSV histories, field arrays and any solver diagnostics.
- The comparison criterion and tolerances used to assess the run.

Choose a new or empty directory for each run, for example
`--output results/foam_2d_repeat01`. Each writer reserves its directory
before publishing. The presence of `metadata.json` marks a completed numerical
export. Its `output_sha256` entries cover the CSV and NPZ files. Rendering
follows numerical export and produces a separate figure. If a process stops
and leaves `.run-pending` without a manifest, use a fresh directory for the retry.
