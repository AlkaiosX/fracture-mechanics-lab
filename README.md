# Fracture and foam

Two small mechanics examples you can run and inspect. One follows a crack as
it advances across a strip. The other compresses an idealised foam and measures
how much compaction remains after unloading. All dimensions and material
constants are illustrative.

## A crack advancing in anti-plane shear

![AT1 and AT2 simulated crack growth in a strip and synchronised force–displacement curves under a moving shear load](figures/fracture.gif)

The strip starts with a short slit in its left edge. Its displacement points
out of the plane of the image. A shear load applied at the outer boundary moves
to the right. Bright pixels mark material that has lost most of its shear
stiffness. The front coordinate above each panel is read from the connected
region with damage of at least 0.8 along the centreline.

The markers on the right track each frame. Displacement is the difference
in out-of-plane motion between the upper-left and lower-left corners. Force is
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

## A foam under hydrostatic compression

![Pressure versus volume compression during loading and unloading](figures/foam.png)

[foam.py](foam.py) follows a single material point under uniform pressure.
The foam first compresses elastically. Once pressure reaches the yield cap,
part of the volume change becomes permanent. Hardening raises the cap as the
foam compacts. Unloading follows the elastic slope down to zero pressure.
This example implements the hydrostatic compressive branch of a crushable-foam
law. Shear loading, tension and densification are outside its scope.

## Run locally

Use a Python environment with Firedrake, NumPy, Matplotlib and Pillow.
From the repository root, run the examples in serial:

```sh
OMP_NUM_THREADS=1 python fracture.py
python foam.py
```

Each script regenerates its figure in `figures/`. The foam example only needs
NumPy and Matplotlib. The constants at the top of each script control the
geometry, material or loading.
