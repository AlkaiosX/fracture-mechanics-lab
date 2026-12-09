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
| Dry phase field | Short AT1 and AT2 CI solves with bounded damage, coupled residual and reaction checks, plus a homogeneous material reference | Full propagation histories, mesh/load-step convergence and independent benchmark comparison |
| Poroelastic phase field | Short CI solve with global Biot fluid balance and a forced retry compared with two independent half steps | Full propagation history, independent poroelastic benchmark, mesh/time-step study and physical validation |

## Executed Firedrake smoke checks

The PR #1 job checked out `e6aa1d6ebeebc731b906cdb743a77f902cab6ce4`.
Both dry laws reached relative grip displacement 0.02 in two increments.
The final reactions per unit thickness were 0.00593712 (AT1) and 0.00534128
(AT2) in the example's normalised units. Both ended with the midline front at
0.5625. The hydraulic case reached 0.01 s with inlet pressure 0.104384 MPa
and maximum fluid-content imbalance of 4.066 × 10⁻²⁰ mm². After one
deliberately rejected step, the accepted hydraulic damage and pressure matched
the independent half-step history to the regression tolerances.
[Job log](https://github.com/AlkaiosX/fracture-mechanics-lab/actions/runs/48422962242/job/148728901920)

These short runs exercise solver execution, equilibrium, conservation and
rollback. The full crack-growth histories shown in the committed animations
still need archived data from a matching full run.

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

All 17 lightweight tests passed on GitHub at `98917cf`, including the default
plastic-block regression, material checks and export checks.
[Lightweight CI run](https://github.com/AlkaiosX/fracture-mechanics-lab/actions/runs/48423999083)

The additional export tests use synthetic accepted histories to exercise the
same CSV, NPZ and metadata writers as the simulation commands. They check
coordinate order and field alignment after adaptive subdivision, including
different displacement histories for the two dry laws. The tests also check
numerical output integrity after a write failure or two writers targeting the
same run directory.

On 10 December 2026 the local macOS arm64 checkout passed 25 of the 28
discovered tests with Python 3.13.3, NumPy 2.4.4 and SciPy 1.17.1. The three
foam tests that assemble and solve a global finite-element system were left
for CI. A separate hydrostatic material-point CLI run produced a readable PNG
and 112 CSV rows, returned to zero pressure on unloading and matched the CSV
hash in its manifest. The modified branch still needs a native Firedrake run.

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
