# Fracture and foam

Follow a crack as it advances across a strip, or compress a foam block between
sliding platens. Both examples track the boundary reaction as the specimen deforms.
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
python foam_2d.py
python foam.py
```

Each script regenerates its figure in `figures/`. The single-point example only needs
NumPy and Matplotlib. The constants at the top of each script control the
geometry, material or loading.
