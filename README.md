# Fracture Mechanics Lab

Python examples of brittle fracture, fluid–solid coupling and irreversible
foam compaction. Implementations use Firedrake and NumPy/SciPy, with animations
that connect field evolution to force, pressure and deformation histories.

The geometries and material constants are illustrative. 

| Loading and results | What to look for | Implementation |
|---|---|---|
| [Mode I · opening](#mode-i-opening) | Damage and vertical grip reaction for AT1 and AT2 | [Firedrake · plane strain](inplane_fracture.py) |
| [Mode II · in-plane sliding](#mode-ii-in-plane-sliding) | Damage and horizontal grip reaction for both laws | [Firedrake · plane strain](inplane_fracture.py) |
| [Mode III · anti-plane shear](#a-crack-advancing-in-anti-plane-shear) | Crack advance along the seam and the force on the moving grip | [Firedrake · anti-plane](fracture.py) |
| [Hydraulic fracture](#hydraulic-fracture-under-constant-rate-injection) | Pore pressure, damage and crack half-length during injection | [Firedrake · Biot and AT2](hydraulic_fracture.py) |
| [Foam block](#compressing-a-2d-foam-block) | Where the block compacts and how much force the platen carries | [NumPy/SciPy · plane strain](foam_2d.py) |
| [Foam material point](#hydrostatic-loading-and-unloading-at-one-point) | How much volume change remains after unloading | [NumPy · hydrostatic update](foam.py) |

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

### Mode I opening

![Mode I opening. The AT1 and AT2 damage bands advance horizontally as the vertical grip reaction rises and drops.](figures/inplane_mode_i.gif)

The starter extends horizontally to the opposite edge. The highest sampled
vertical reactions are 624 N for AT1 and 596 N for AT2.

### Mode II in-plane sliding

![Mode II sliding. The AT1 and AT2 damage bands turn towards the lower-right corner as the horizontal grip reaction evolves.](figures/inplane_mode_ii.gif)

With the upper grip moving right, the band turns down towards the lower-right
corner. The highest sampled horizontal reactions are 492 N for AT1 and
476 N for AT2.

Each animation starts with the unloaded plate and shows all 36 accepted grip
increments. The markers follow the grip reaction at the displacement shown
in each frame. Both animations use the same damage scale, from 0 (intact) to 1
(fully damaged).
These are illustrative results on one 48 × 48 grid with a phase-field length
of 0.04 mm. [Firedrake run, fields and reaction histories](https://github.com/AlkaiosX/fracture-mechanics-lab/actions/runs/48532949995)

<details>
<summary>Reproduce the two in-plane GIFs</summary>

From the repository root, run the four histories in a Firedrake environment,
then render the exported data with Matplotlib and Pillow.
Each law uses the same grid and loading schedule as its counterpart.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for mode in I II; do
  for law in 1 2; do
    python inplane_fracture.py --mode "$mode" --law "AT$law" \
      --n 48 --steps 36 --max-stagger-iterations 1200 --no-render \
      --output "results/mode_$mode/at$law"
  done
done
python figures/render_inplane_results.py results results/figures
```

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

</details>

## A crack advancing in anti-plane shear

![Mode III loading on a slit strip. At the left end the upper grip moves towards the viewer and the lower grip moves away. The slit ends on a weaker horizontal seam.](figures/mode_iii_loading.svg)

The grips move out of the image plane in opposite directions. As their
separation increases, the animation tracks the damage along the seam and the
force on the upper grip, per unit thickness.

![AT1 and AT2 damage maps synchronised with grip reactions, alongside homogeneous shear stress–strain curves](figures/fracture.gif)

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

![A Gaussian fluid source feeds a short conductive flaw at the centre of a sealed, traction-free 8 by 4 mm panel. Symmetry gives a quarter-panel computational domain.](figures/hydraulic_loading.svg)

Fluid enters the flaw at a constant rate. The white cross in the animation
marks the injection point, where the inlet-pressure history is measured.

![Pore pressure and phase-field damage during injection, beside the inlet pressure and crack half-length histories](figures/hydraulic_fracture.gif)

The pressure map shows where the fluid pressurises the solid. The
damage map shows where the solid loses stiffness. The two curves track the
pressure at the injection point and the extent of the connected crack along
the midline. Pressure is a change from the initial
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

![A frictionless upper platen moves down onto a 12 by 10 mm foam block with a diagonal weak band. The sides are free and the base can slide horizontally except at one pin.](figures/foam_block_loading.svg)

As the upper platen descends by 0.35 mm, the diagonal band yields first.
The animation pairs the local plastic volume change with the total platen force.

![Plastic compaction across the deformed foam block and the measured upper-platen reaction versus displacement](figures/foam_2d.gif)

[foam_2d.py](foam_2d.py) compresses a 12 × 10 mm block between frictionless
platens with free sides. The animation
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

![Equal inward pressures compress a representative material point in all three directions. The volumetric strain increases to 4% before unloading to zero pressure.](figures/foam_point_loading.svg)

Follow the unloading branch down to zero pressure. Its intercept on the
horizontal axis gives the permanent volume compression.

![Pressure versus volume compression during loading and unloading](figures/foam.png)

[foam.py](foam.py) follows a single material point under uniform pressure.
The foam first compresses elastically. Once pressure reaches the yield cap,
part of the volume change becomes permanent. Hardening raises the cap as the
foam compacts. Unloading follows the elastic slope down to zero pressure.
This example implements the hydrostatic compressive branch of a crushable-foam
law. Shear loading, tension and densification are outside its scope.

## Run locally

The [TikZ sources](figures/tikz) share a style file for all five loading schematics.
With Tectonic and Poppler installed, run `python3 figures/tikz/render.py` from
the repository root to rebuild the SVGs.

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
