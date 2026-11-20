# Fracture and foam

Follow a crack as it advances across a strip, or compress a foam block between
sliding platens. Both examples track the boundary reaction as the specimen deforms.
All dimensions and material constants are illustrative.

## A crack advancing in anti-plane shear

![AT1 and AT2 simulated crack growth in a strip and synchronised reaction force–displacement curves under a moving shear load](figures/fracture.gif)

The strip starts with a short slit in its left edge. Its displacement points
out of the plane of the image. A shear load applied at the outer boundary moves
to the right. Bright pixels mark material that has lost most of its shear
stiffness. The front coordinate above each panel is read from the connected
region with damage of at least 0.8 along the centreline.

The markers on the right track each frame. Displacement is the difference
in out-of-plane motion between the upper-left and lower-left corners. Reaction force is
the total out-of-plane reaction on the upper half of the outer boundary, per
unit thickness. Both axes use the model’s normalised units. The origin is the
unloaded slit. The first applied load is a finite step, so lines connect only
the subsequent computed states.

[fracture.py](fracture.py) compares AT1 and AT2 under the same boundary
displacement. AT1 pays a fracture energy proportional to local damage and
has a finite onset threshold in homogeneous material. AT2 uses a quadratic
local cost and develops a diffuse damage tail. Both include a damage-gradient
penalty. At each load step Firedrake alternates between displacement equilibrium
and a bounded damage solve. The previous step supplies the lower bound so the
crack cannot heal. Animation frames are successive load steps in a quasistatic
calculation. Their playback speed has no physical time scale.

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
