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
| In-plane Modes I and II | Separate opening and sliding load cases, tensile energy checks, seeded and intact CI cases | Mesh and load-step convergence of peak reaction, extent and path |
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
hash in its manifest. The subsequent PR #2 runs passed all 28 lightweight
tests and the existing shear and hydraulic Firedrake cases. [PR #2 checks](https://github.com/AlkaiosX/fracture-mechanics-lab/pull/2/checks)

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

### In-plane opening and sliding

The full 1 × 1 mm plate has a horizontal starter of length 0.5 mm at
mid-height. The lower edge is fixed in both directions. The upper edge has
prescribed displacement `(0, δ)` for Mode I and `(δ, 0)` for Mode II. Both
vertical sides are traction-free. The thickness is 1 mm, so summing the
loaded edge's nodal reactions gives force in N. The full-domain discretisation
allows the damage band to turn under in-plane shear.

The material has E = 210,000 MPa, ν = 0.3 and Gc = 2.7 N/mm. At distance
`r` from the starter segment the initial damage obstacle is
`exp(−r/ℓ)` for AT2 and `max(0, 1−r/(2ℓ))²` for AT1.
The default mesh uses 64 × 64 bilinear quadrilaterals, with ℓ = 0.04 mm
and an element edge of 0.015625 mm. At zero load the
solver relaxes damage with that profile as a lower bound. Subsequent steps
use the last accepted field as the lower bound. The hybrid law uses tensile
principal strains to drive damage and degrades the full elastic stress in
equilibrium. The geometry and material are based on the single-edge-notched
examples in §§5.1–5.2 of Miehe et al. The diffuse starter, hybrid stress law,
regularisation length and loading increments affect comparisons with their
published forces and paths. [Miehe et al., Figs. 6–10](https://doi.org/10.1016/j.cma.2010.04.011)

| Verification question | Evidence and scope |
|---|---|
| What motion is measured? | At x = 0.25 mm, subtract the displacement at y = 0.45 mm from that at y = 0.55 mm. The vertical difference measures opening over this gauge and the horizontal difference measures sliding. Both include deformation of the material within the gauge. |
| Does the intact plate respond elastically? | The native tests compare force, energy and work in matched damage-disabled plates. In Mode I the admissible intact stiffness lies between `E/(1−ν²)` and `λ+2μ`, each multiplied by thickness × width / height. In Mode II affine shear gives the upper bound `μ × thickness × width / height`. The clamps and free sides generally make the actual strain nonuniform. |
| Does the damage law distinguish loading states? | Homogeneous strain checks exercise the tensile driving energy. Integrating each law's analytical straight-crack profile against its fracture density recovers Gc per unit area. The native solver checks damage bounds and irreversibility at accepted states. A full unload/reload benchmark is open. |
| Do the accepted fields satisfy both equations? | Recompute equilibrium and the projected damage residual at the final displacement and damage. Check the horizontal and vertical grip reactions against their opposing reactions. Stored energies and trapezoidal work are diagnostics for the seeded hybrid problem. |
| How should propagation be compared? | Use the full damage field and the furthest x reached by its seed-connected component at d ≥ 0.8. This coordinate measures projected reach. Measure changes from the relaxed zero-load field. For a converged peak or path, vary mesh and load increments separately at fixed ℓ. |
| Can the runs be repeated? | Each run exports its physical grid, displacement, damage, accepted grip travel, reactions, solver diagnostics and software provenance. The two-step quick case checks the implementation at small load. Comparison with an independently measured crack path remains open. |

#### Histories shown in the README

The four plotted histories use 48 × 48 quadrilaterals, ℓ = 0.04 mm and 36
equal grip increments. Each contains the unloaded state and all 36 accepted
increments. The table gives the largest sampled reaction and the travel at
that sample. Mesh and step refinement would be needed to estimate a converged
peak or crack path. [Figure run and numerical exports](https://github.com/AlkaiosX/fracture-mechanics-lab/actions/runs/48532949995)

| Loading | Law | Highest sampled reaction (N) | Grip travel at that sample (µm) | Final travel (µm) |
|---|---|---:|---:|---:|
| Mode I | AT1 | 624.3 | 4.75 | 9 |
| Mode I | AT2 | 596.0 | 4.00 | 9 |
| Mode II | AT1 | 491.6 | 11.0 | 18 |
| Mode II | AT2 | 476.4 | 12.5 | 18 |

With the default limit of 160 staggered iterations, the four attempts on
this grid exhausted the step-bisection allowance near crack growth. The
gallery run raised the limit to 1,200 and retained the same acceptance
tolerances. Its most demanding increment used 841 iterations. The metadata
records the limit and the CSV gives the count for each accepted increment.
[Initial attempts](https://github.com/AlkaiosX/fracture-mechanics-lab/actions/runs/48532171650)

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
