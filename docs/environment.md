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

`fracture.py` and `hydraulic_fracture.py` require a working Firedrake
installation. Follow the [official installation guide](https://www.firedrakeproject.org/install.html)
for compatible system libraries, PETSc and Python packages. Installing the
lightweight requirements alone does not install this compiled stack.

Use real-valued PETSc with a working sparse direct solver. The hydraulic
example explicitly requests MUMPS. Check the Firedrake installation using
`firedrake-check` when its optional checking dependencies are installed.
Both examples intentionally run in serial.

Preserve the dependency versions selected by the Firedrake installation;
do not force the lightweight NumPy/SciPy pins over its dependency constraints.
Install any missing plotting packages in that environment, then record the
resolved versions in the exported run metadata.

```sh
OMP_NUM_THREADS=1 python fracture.py --quick --no-render --output results/fracture_quick
OMP_NUM_THREADS=1 python hydraulic_fracture.py --quick --no-render --output results/hydraulic_quick
```

The revision environment did not contain Firedrake. The version table above
therefore applies to the lightweight examples, and does not specify a tested
Firedrake/PETSc/MUMPS combination. A successful Firedrake run should be recorded
with the exact code commit, Firedrake and PETSc versions, MUMPS availability,
platform, command and numerical outputs before a reference result is updated.

## Capturing a reproducible run

Each output directory contains `metadata.json` and numerical histories; the
spatial examples also export `fields.npz`. The metadata records the actual
configuration, so a `--quick` run can be distinguished from the defaults.

| Example and output filename | Contents |
|---|---|
| `foam.py`: `response.csv` | Volume strain, pressure in MPa, plastic volume strain and branch (`0` loading, `1` unloading) |
| `foam_2d.py`: `response.csv` | Downward displacement in mm and compressive reaction in N |
| `foam_2d.py`: `fields.npz` | Platen travel, force, deformed nodal coordinates, plastic volume compaction and cell connectivity |
| `fracture.py`: `at1_response.csv`, `at2_response.csv` | Accepted relative grip displacement, reaction and connected crack-front location for each law |
| `fracture.py`: `at1_diagnostics.csv`, `at2_diagnostics.csv` | Iteration and residual checks, energies, work and reaction balance |
| `fracture.py`: `fields.npz` | AT1/AT2 damage fields and their accepted displacement histories |
| `hydraulic_fracture.py`: `response.csv` | Accepted time, inlet pressure, crack half-length, injected and stored fluid, balance error, maximum displacement, Biot-weighted skeleton dilation and pressure storage |
| `hydraulic_fracture.py`: `diagnostics.csv` | Accepted-step convergence, iteration counts, energy components and fluid-balance diagnostics |
| `hydraulic_fracture.py`: `fields.npz` | Damage and pressure fields, accepted times and maximum displacement |

These names are relative to the selected output directory; for example,
`--output results/foam_2d` writes `results/foam_2d/response.csv`.
Run metadata also includes Git state, diagnostics and hashes of source files
and exported outputs so that numerical files can be checked against their
recorded provenance.

The dry phase-field solver can subdivide increments separately for AT1 and
AT2. Compare the exported displacement coordinates when pairing states;
matching row indices need not represent the same applied displacement.
The hydraulic solver likewise records actual accepted times after adaptive
subdivision. Its energy components are diagnostics; they do not establish a
total-work identity for the hybrid formulation.

For results intended for a paper or benchmark, retain the following together:

- The Git commit and whether the working tree contained local changes.
- The exact command, parameter values, mesh and load/time discretisation.
- Python and dependency versions, platform and relevant solver configuration.
- CSV histories, field arrays and any solver diagnostics.
- The comparison criterion and tolerances used to assess the run.

The requested output directory must be new or empty. The scripts reject a
nonempty directory before starting a solve, and the export helper checks it
again before writing. This also applies to the default `results/<example>`
paths. For a repeated run, choose a fresh name, for example
`--output results/foam_2d_repeat01`. Keeping one run per directory prevents a
previous figure from being mistaken for a newly exported numerical result.
