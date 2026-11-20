# Fracture Mechanics Lab

Compare a shear-driven crack, a fluid-driven crack and a foam block under
compression. The animations connect each loading history to the deformation.
All dimensions and material constants are illustrative.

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

## Hydraulic fracture under constant-rate injection

![Pore pressure and phase-field damage during injection, beside the inlet pressure and crack half-length histories](figures/hydraulic_fracture.gif)

Fluid enters a short horizontal flaw at the centre of an 8 × 4 mm saturated
panel. The pressure map shows where the fluid pressurises the solid. The
damage map shows where the solid loses stiffness. The two curves track the
pressure at the injection point and the extent of the connected crack along
the midline. The white cross marks the inlet. Pressure is a change from the initial
saturated state. Blue lobes indicate local pressure decreases as the solid
deforms. Both colour scales stay fixed throughout the animation.

In the default run the inlet pressure peaks at 1.040 MPa at 0.25 s and
falls to 0.440 MPa at 1.80 s while the measured half-length grows from
0.75 to 3.00 mm.

[hydraulic_fracture.py](hydraulic_fracture.py) solves plane-strain Biot
poroelasticity in Firedrake, coupled to a hybrid AT2 phase field. Injection
changes pore pressure, pressure deforms the skeleton, and tensile strain drives
damage. Damaged regions carry less effective stress and conduct fluid more
readily. Mobility increases with the fourth power of damage. This scalar
mobility represents preferential flow in a diffuse crack zone. The model
does not resolve a sharp fluid front or flow between individual crack faces.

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
platen travel. With a 1 mm out-of-plane thickness, the reaction reaches
6.133 N at 0.35 mm. The two platen reactions balance at all 29 states.

The example uses linear triangles in plane strain, an associated elliptical
yield surface and linear isotropic hardening. Its illustrative ellipse has
equivalent stress squared equal to twice Young’s modulus times the elastic
energy density. This fixes the shape of the yield ellipse and makes the local
stress correction radial. The block represents a foam continuum. Individual
cell walls and high-strain densification are outside the example's scope.

## Hydrostatic loading and unloading at one point

![Pressure versus volume compression during loading and unloading](figures/foam.png)

[foam.py](foam.py) follows a single material point under uniform pressure.
The foam first compresses elastically. Once pressure reaches the yield cap,
part of the volume change becomes permanent. Hardening raises the cap as the
foam compacts. Unloading follows the elastic slope down to zero pressure.
This example implements the hydrostatic compressive branch of a crushable-foam
law. Shear loading, tension and densification are outside its scope.

## Run locally

Use a Python environment with Firedrake, NumPy, SciPy, Matplotlib and Pillow.
From the repository root, run the examples in serial:

```sh
OMP_NUM_THREADS=1 python fracture.py
OMP_NUM_THREADS=1 python hydraulic_fracture.py
python foam_2d.py
python foam.py
```

Each script regenerates its figure in `figures/`. The single-point foam example only needs
NumPy and Matplotlib. The constants at the top of each script control the
geometry, material or loading.
