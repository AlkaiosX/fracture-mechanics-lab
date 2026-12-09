# Verification and validation

These examples demonstrate numerical and constitutive behaviour with
illustrative inputs. A successful solve or an appealing animation alone does
not establish mesh convergence, an accurate fracture path or a validated
material law.

## Current evidence and boundaries

| Area | Evidence available in the implementation | Remaining evidence needed |
|---|---|---|
| Hydrostatic foam point | Elastic loading, cap hardening and unloading to zero pressure with permanent compaction | Calibration against material data for a named application |
| 2D foam | Free-degree-of-freedom equilibrium, opposing platen reactions and the analytical pre-yield plane-strain force | Mesh/load-step study and calibration; a different law for tensile–compressive asymmetry or fracture |
| Dry phase field | Bounded irreversible damage, force balance and independent homogeneous AT1/AT2 reference response | Executed Firedrake regression runs, mesh/load-step convergence and benchmark comparison |
| Poroelastic phase field | Bounded irreversible damage and global balance of injected fluid against bulk Biot content | Executed Firedrake regression runs, independent poroelastic benchmark, mesh/time-step study and physical validation |

The lightweight material and solver checks can run with the recorded
[NumPy/SciPy environment](environment.md). Firedrake was unavailable in the
environment used to prepare this revision; its finite-element solves have
not been rerun there. Existing GIFs were already present in the repository.
They should be treated as reference illustrations until their numerical data
and generating environment have been archived.

## Executed foam reference run

The full default `foam_2d.py` run was repeated on 9 December 2026 in the
recorded lightweight environment. It used a `24 × 20` rectangular grid,
960 triangular elements, 28 loading increments and a final platen travel
of `0.35 mm`.

| Diagnostic | Result |
|---|---|
| Final compressive reaction | `6.132950980417018 N` |
| Maximum accepted free-DOF force residual | `4.78031808581747e-10 N` |
| Maximum platen reaction imbalance | `2.6645352591003757e-15 N` |

This reproduces the previous rounded reference force of `6.133 N` at the
same discretisation. It establishes a regression and equilibrium check for
this example, rather than mesh convergence or experimental validation.

## Running checks

The 17 lightweight tests passed locally for this revision with the recorded
Python 3.12 environment. They include the default plastic-block regression,
material and equilibrium checks, projected-residual conditions, and refusal
to mix existing run outputs with new data. The separate Firedrake job must
report its own numerical results; these 17 checks do not execute Firedrake.

```sh
python -m unittest discover -s tests -v
python foam.py --no-render --output results/check_foam
python foam_2d.py --quick --no-render --output results/check_foam_2d
```

In a working Firedrake environment, also run:

```sh
OMP_NUM_THREADS=1 python fracture.py --quick --no-render --output results/check_fracture
OMP_NUM_THREADS=1 python hydraulic_fracture.py --quick --no-render --output results/check_hydraulic
```

Report which tests executed and which were skipped. Quick runs check
execution, admissibility and export; they are not full crack-propagation or
convergence benchmarks. The full examples should be run before replacing
their committed reference figures.

## What the checks mean

### Material-point and foam equilibrium checks

The hydrostatic update should recover the elastic slope before yield,
nondecreasing plastic compaction during monotonic compression, the hardening
cap during plastic loading and elastic unloading to a permanent strain.

For the 2D foam update, compare the algorithmic tangent with a finite-difference
derivative away from the yield switching point. Check yield consistency and
nondecreasing hardening history. Stress reversal is a useful diagnostic here:
the implemented symmetric ellipse predicts equal initial yield magnitudes
in tension and compression. That result verifies the stated law; it does not
validate the law for bone.

The free-sided elastic rectangle has the plane-strain reaction

$$
F = \frac{E}{1-\nu^2}\frac{\Delta}{H}W t,
$$

where `Delta` is the downward platen travel, `H` the height, `W` the width and
`t` the out-of-plane thickness. Agreement before first yield checks the
elastic response, dimensions and reaction sign. After yielding, require a
small residual on unconstrained degrees of freedom and balance of the two
platen reactions before committing plastic history.

### Phase-field checks

At every accepted state require finite fields, `0 <= d <= 1` and
irreversibility relative to the last accepted state. Staggered convergence
must be checked for the coupled fields, with the mechanics and damage states
consistent at acceptance. A small change in damage alone is insufficient to
demonstrate that every coupled equation is satisfied.

The independent homogeneous AT1/AT2 curves check local constitutive response;
they do not check the spatial crack solution. The crack-front diagnostic uses
the connected midline interval with `d >= 0.8`, so its location has grid and
threshold dependence. Report that definition with any measured crack length.

### Fluid balance

For the sealed quarter-panel and constant full-panel injection rate `RATE`,
the conserved content is

$$
4\int_{\Omega_q}\left(S p + \alpha\nabla\cdot u\right)\,dA
= \mathrm{RATE}\,t,
$$

relative to the initially zero pressure/displacement state. Units are volume
per out-of-plane thickness (`mm^2`). This identity checks the implemented
bulk storage, dilation and source normalisation. It does not establish a
separate aperture-volume balance because the formulation contains no
crack-aperture storage variable. Global conservation also does not by itself
establish an accurate pressure distribution or crack path.

## Before using a result quantitatively

1. Reproduce the full reference run and archive numerical outputs and metadata.
2. Refine the mesh at fixed physical parameters and fixed phase-field length.
3. Refine load or time increments separately from spatial refinement.
4. Vary `ELL` separately from the material seam width `SEAM_WIDTH`, and record
   the resolution relative to both scales.
5. Compare peak response, onset, dissipated/elastic quantities where applicable,
   and the entire response history. Assess crack location with the documented
   diagnostic and more than one threshold.
6. Compare against an independent analytical or published benchmark appropriate
   to the equations, then calibrate and validate against separate material data.

For the hybrid hydraulic formulation, an energy interpretation requires an
explicit derivation of the coupled model. Do not equate its staggered solve
or mass-balance check with a proof of global energy minimisation.
