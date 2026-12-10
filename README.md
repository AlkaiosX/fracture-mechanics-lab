# Fracture Mechanics Lab

Python examples of brittle fracture, fluid–solid coupling and irreversible
foam compaction. Implementations use Firedrake and NumPy/SciPy, with animations
that connect field evolution to force, pressure and deformation histories.

The geometries and material constants are illustrative. 

| Example | Model and loading | Implementation | Scope |
|---|---|---|---|
| [inplane_fracture.py](inplane_fracture.py) | AT1/AT2 in Mode I opening and Mode II in-plane sliding | Firedrake, plane-strain vector displacement and bounded damage | Two loading directions on the same edge-seeded square |
| [fracture.py](fracture.py) | AT1/AT2 fracture in anti-plane shear (mode III) | Firedrake, scalar displacement and bounded damage | Crack growth along a weaker seam |
| [hydraulic_fracture.py](hydraulic_fracture.py) | Plane-strain Biot poroelasticity with hybrid AT2 damage | Firedrake, coupled displacement–pressure and bounded damage | Injection into a diffuse conductive flaw |
| [foam_2d.py](foam_2d.py) | Plane-strain compression with pressure-sensitive plasticity | NumPy/SciPy finite elements | Small-strain compaction with isotropic hardening |
| [foam.py](foam.py) | Hydrostatic loading and unloading | NumPy material-point update | Permanent volumetric compaction |

[Run the examples](#run-locally) · [Environment](docs/environment.md) ·
[Verification](docs/verification.md) · [Research roadmap](docs/roadmap.md)

## Opening and sliding an edge crack

![Mode I pulls the upper grip upwards and Mode II slides it to the right. Both square plates have a fixed lower edge and a horizontal diffuse seed extending halfway from the left edge.](figures/inplane_loading.svg)

The two in-plane benchmarks share a 1 mm square plate. A horizontal damaged
zone extends from the left edge to the centre. The lower grip is fixed. In
**Mode I**, the upper grip moves upwards and opens the flaw. In **Mode II**,
it moves to the right, sliding the upper material relative to the lower
material. The damage field can evolve across the full plate and a growing
crack can turn under shear. The mode names describe the applied loading.

```sh
OMP_NUM_THREADS=1 python inplane_fracture.py --mode I  --output results/mode_I
OMP_NUM_THREADS=1 python inplane_fracture.py --mode II --output results/mode_II
```

Both commands use AT2 by default. To compare fracture laws under the same
loading, repeat either command with `--law AT1` and a fresh output directory.

Each run pairs the damage map with the reaction along the loading direction.
The numerical output includes both displacement components, opening and
sliding across a 0.10 mm gauge spanning the flaw, and the furthest horizontal
reach of the connected damaged zone. Add `--intact` with a fresh output path
for the same loading on the undamaged plate, or `--quick --no-render` for two
small load increments. The benchmark geometry and loading draw on the
single-edge-notched examples in §§5.1–5.2 of Miehe, Hofacker and Welschinger.
The [verification record](docs/verification.md#in-plane-opening-and-sliding)
describes the diffuse seed, constitutive choices and comparison criteria.
[Original tension and shear benchmarks](https://doi.org/10.1016/j.cma.2010.04.011)

## A crack advancing in anti-plane shear

![AT1 and AT2 damage maps synchronised with grip reactions, alongside homogeneous shear stress–strain curves](figures/fracture.gif)

Two grips at the left end of a slit strip move out of the image plane in
opposite directions. Their relative displacement increases from zero. The
upper-right plot shows the reaction at the upper grip per unit thickness.
Filled markers follow the current load step. Open markers identify the highest
sampled reaction. All axes use normalised units.

On the left, bright pixels show damage spreading along a weaker mid-plane.
The front coordinate follows the connected region with damage of at least 0.8
on that line. The specimen can carry an almost constant force as the crack
advances. When the remaining ligament separates, the reaction drops sharply.
The nonzero residual stiffness leaves a small force after separation.

The **lower-right stress–strain curves** show what each fracture law predicts
in a separate, homogeneous material under steadily increasing shear. AT1
remains linear elastic up to a finite threshold and then softens. AT2 has the
same elastic tangent at zero strain and begins damaging at any positive strain.
Its stress rises smoothly to a peak and then falls. These analytical reference
curves use the toughness at the centre of the seam.

[fracture.py](fracture.py) uses displacement antisymmetry to solve half the
strip and reflect the damage map. The pre-cut faces are traction-free. Fracture
energy rises smoothly away from the seam towards four times its centre value
to represent tougher loading arms. At each step Firedrake alternates between
displacement equilibrium and a damage solve bounded below by the last
accepted field. The animation plays successive quasistatic states.

The material seam width, `SEAM_WIDTH`, is independent of the regularisation
length `ELL`. Hold the seam width fixed when studying mesh or length-scale
sensitivity. The seam and symmetry favour a prescribed crack direction, so
this example is not evidence of arbitrary crack-path prediction in a vertebra.

## Hydraulic fracture under constant-rate injection

![Pore pressure and phase-field damage during injection, beside the inlet pressure and crack half-length histories](figures/hydraulic_fracture.gif)

Fluid enters a short horizontal flaw at the centre of an 8 × 4 mm saturated
panel. The pressure map shows where the fluid pressurises the solid. The
damage map shows where the solid loses stiffness. The two curves track the
pressure at the injection point and the extent of the connected crack along
the midline. The white cross marks the inlet. Pressure is a change from the initial
saturated state. Blue lobes indicate local pressure decreases as the solid
deforms. Both colour scales stay fixed throughout the animation.

The committed reference animation shows an inlet-pressure peak followed by a
decrease as the measured crack half-length grows. Use the exported histories
from a new run to report numerical values for that run.

[hydraulic_fracture.py](hydraulic_fracture.py) solves plane-strain Biot
poroelasticity in Firedrake, coupled to a hybrid AT2 phase field. Injection
changes pore pressure, pressure deforms the skeleton, and tensile strain drives
damage. Damaged regions carry less effective stress and conduct fluid more
readily. Mobility increases with the fourth power of damage. This scalar
mobility represents preferential flow in a diffuse crack zone. The model
does not resolve a sharp fluid front or flow between individual crack faces.

Fluid storage is the bulk Biot expression, `STORAGE*p + BIOT*div(u)`.
There is no additional crack-aperture storage term, and the scalar mobility
does not implement a crack-opening-dependent lubrication law. Positive
principal strains drive damage while the full effective elastic stress is
degraded. This hybrid choice needs separate scrutiny for compression, contact
or energy-based interpretation.

At each time step the solver alternates between displacement–pressure
equilibrium and a damage update bounded by the last accepted state. The
exterior is traction-free and sealed. Reflection across the two symmetry
planes reconstructs the full panel. The code checks that injected fluid equals
the change in fluid content from pressure storage and skeleton dilation.
Crack half-length is measured from the inlet to the last connected midline
node with damage of at least 0.8, so the diagnostic advances in grid increments.

The geometry and parameters are illustrative. For the research context of
injecting fluid into pre-fractured poroelastic rock, see
[Ni et al. (2020)](https://doi.org/10.1007/s10596-020-09955-4).

## Compressing a 2D foam block

![Plastic compaction across the deformed foam block and the measured upper-platen reaction versus displacement](figures/foam_2d.gif)

[foam_2d.py](foam_2d.py) compresses a 12 × 10 mm block between frictionless
platens with free sides. The top moves down by 0.35 mm. A diagonal band has a
lower initial yield strength, so plastic compaction develops there first. The animation
shows the actual deformed outline and colours each triangle by its plastic
volume compaction at small strain. The right panel sums the vertical nodal
reactions at the upper platen and plots their compressive magnitude against
platen travel. Force is reported for a 1 mm out-of-plane thickness. The code
checks equilibrium and the balance of the two platen reactions before
accepting each state.

The example uses linear triangles in plane strain, an associated elliptical
yield surface and linear isotropic hardening. Its illustrative ellipse has
equivalent stress squared equal to twice Young’s modulus times the elastic
energy density. This fixes the shape of the yield ellipse and makes the local
stress correction radial. The block represents a foam continuum. Individual
cell walls and high-strain densification are outside the example's scope.

The yield surface is symmetric under stress reversal, so its initial uniaxial
tensile and compressive yield strengths have equal magnitudes. Hardening is
positive; the model has no damage, crack growth or constitutive softening.
Its compaction field describes plastic deformation, and the largest sampled
force is not automatically a failure load.

## Hydrostatic loading and unloading at one point

![Pressure versus volume compression during loading and unloading](figures/foam.png)

[foam.py](foam.py) follows a single material point under uniform pressure.
The foam first compresses elastically. Once pressure reaches the yield cap,
part of the volume change becomes permanent. Hardening raises the cap as the
foam compacts. Unloading follows the elastic slope down to zero pressure.
This example implements the hydrostatic compressive branch of a crushable-foam
law. Shear loading, tension and densification are outside its scope.

## Run locally

### Foam examples

Create an isolated Python environment and install the lightweight dependencies:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-light.txt
python foam.py --output results/foam
python foam_2d.py --output results/foam_2d
```

### Phase-field examples

Use a working Firedrake environment with real-valued PETSc and MUMPS support;
see the [environment guide](docs/environment.md). Run in serial from the
repository root:

```sh
OMP_NUM_THREADS=1 python fracture.py --output results/fracture
OMP_NUM_THREADS=1 python hydraulic_fracture.py --output results/hydraulic_fracture
```

### Short runs and numerical output

Use `--no-render` to save numerical results without making a figure. The
spatial examples also accept `--quick` for a reduced smoke run:

```sh
python foam_2d.py --quick --no-render --output results/foam_2d_quick
OMP_NUM_THREADS=1 python fracture.py --quick --no-render --output results/fracture_quick
OMP_NUM_THREADS=1 python hydraulic_fracture.py --quick --no-render --output results/hydraulic_quick
```

Quick runs check that the computation and output path work. They do not
establish convergence or reproduce the full animations. Run `python SCRIPT.py
--help` for each example's options.

Outputs include CSV response histories, a `fields.npz` array archive for the
spatial examples, and `metadata.json` with the run configuration and execution
environment. Figures are written to the selected output directory when
rendering is enabled. The output directory must be new or empty; use a new
`--output` path for each repeated run. Existing runs are preserved. Keep the
metadata beside the numerical results when
comparing runs. The committed files in `figures/` remain reference
illustrations; a new numerical run does not replace them automatically.

The constants at the top of each script define the default geometry, material
and loading. The single-point foam example needs only NumPy for its numerical
update and Matplotlib for its figure.

## Verification

Run the automated checks from the repository root:

```sh
python -m unittest discover -s tests -v
```

The lightweight checks cover material behaviour, the NumPy/SciPy examples
and alignment of exported fields with their coordinates and loading history.
The separate Firedrake job runs short coupled solves in a pinned container.
The [verification record](docs/verification.md) gives the measured reactions,
inlet pressure and fluid balance from the PR #1 run, and the remaining work
for quantitative crack-growth predictions.

## Models, references and citation

The fracture examples draw on variational and gradient-damage formulations:

- Bourdin, B., Francfort, G. A. and Marigo, J.-J. (2000).
  [Numerical experiments in revisited brittle fracture](https://doi.org/10.1016/S0022-5096(99)00028-9).
- Pham, K., Amor, H., Marigo, J.-J. and Maurini, C. (2011).
  [Gradient Damage Models and Their Use to Approximate Brittle Fracture](https://doi.org/10.1177/1056789510386852).
- Biot, M. A. (1941).
  [General Theory of Three-Dimensional Consolidation](https://doi.org/10.1063/1.1712886),
  for the underlying linear poroelastic coupling.

These are formulation references, not claims that the illustrative simulations
reproduce those papers' benchmarks. The particular radial-return foam law is
specified directly in [foam_2d.py](foam_2d.py); its ellipse is fixed by the
elastic compliance and is not a calibrated bone constitutive law.

For reuse in research, cite this repository using [CITATION.cff](CITATION.cff)
and record the commit used, together with the relevant formulation references.

Maintainer configuration is described in the
[repository settings checklist](docs/repository-settings.md).
