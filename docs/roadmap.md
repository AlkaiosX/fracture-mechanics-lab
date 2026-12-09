# Research extension roadmap

The current repository contains small illustrative examples. A cortical–
trabecular–lesion study would be a separate research case with its own
parameters, verification record and experimental comparisons.

| Stage | Concrete work | Evidence required before progressing |
|---|---|---|
| 1. Reproducible baselines | Archive full dry, poroelastic and foam runs, including their parameters and numerical histories | Successful solver checks and independent mesh and load/time-step studies |
| 2. 2D material interface | Introduce trabecular and cortical regions with explicitly assigned stiffness and fracture energy; use an in-plane tensile or bending geometry | Elastic benchmark, resolved interfaces and a homogeneous-material recovery case |
| 3. Lesion representation | Compare a geometric void with a specified soft inclusion; distinguish bulk lesion properties from perilesional weakening | Documented modelling assumptions and sensitivity to lesion size, position and interface treatment |
| 4. Dry versus poroelastic comparison | Use matched geometry, drained skeleton parameters, fracture parameters and mechanical loading; vary drainage and loading time systematically | Independent poroelastic verification, fluid balance and convergence of both pressure and crack diagnostics |
| 5. Mechanism comparison | Compare tensile cracking with a separately verified asymmetric plasticity or damage–plasticity model for compressive collapse | Material-point tension, compression, hydrostatic and unloading checks, followed by specimen-scale benchmarks |
| 6. Anatomical application | Introduce vertebral anatomy, endplates, heterogeneous properties and relevant loading | Calibration on one dataset and validation on independent specimens, including failure location and mechanism |

For the 2D interface study, report force–displacement, onset location,
crack path, pressure histories and the fraction of damaged material in each
region. A change in global stiffness or peak force alone does not establish a
change in fracture trajectory.

The current mode III seam example provides a useful bounded-damage baseline,
but its displacement field and symmetry cannot directly represent in-plane
vertebral bending. The hydraulic injection example also uses a different
driving mechanism from mechanically loaded poroelastic bone. Each extension
therefore needs an explicit boundary-value problem rather than relabelling
the existing examples as bone models.

These stages describe planned investigations. No cortical–trabecular–lesion
or patient-specific model is implemented or validated by this revision.
