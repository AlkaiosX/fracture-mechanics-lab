"""Plane-strain, single-edge-seeded AT1/AT2 plate in opening or in-plane shear."""
from collections import deque

import numpy as np

from phase_checks import StepRejected, damage_residual, equilibrium_residual


E, NU = 210000., .3              # MPa, dimensionless
GC, KAPPA = 2.7, 1e-6            # N/mm, residual stiffness fraction
MU, LAMBDA = E / (2 * (1 + NU)), E * NU / ((1 + NU) * (1 - 2 * NU))
SIDE_MM, THICKNESS_MM = 1., 1.
SEED_MM = SIDE_MM / 2
STAGGER_TOL, VI_TOL, EQUILIBRIUM_TOL = 1e-5, 1e-6, 1e-8
BALANCE_TOL_N = 1e-7
MAX_ITERATIONS, MAX_HALVINGS = 160, 8


def tensile_energy_2d(exx, eyy, exy, *, maximum=np.maximum, sqrt=np.sqrt):
    """Positive spectral energy density in plane strain, with tensor shear exy."""
    trace = exx + eyy
    radius = sqrt(((exx - eyy) / 2)**2 + exy**2)
    return .5 * LAMBDA * maximum(trace, 0.)**2 + MU * (
        maximum(trace / 2 + radius, 0.)**2 + maximum(trace / 2 - radius, 0.)**2)


def crack_density(law, d, grad_sq, ell):
    """Fracture energy density in N/mm² for damage and its squared gradient."""
    if law == "AT1":
        return (3 / 8) * GC * (d / ell + ell * grad_sq)
    if law == "AT2":
        return .5 * GC * (d**2 / ell + ell * grad_sq)
    raise ValueError("law must be AT1 or AT2")


def seed_profile(law, distance, ell, *, maximum=np.maximum, exp=np.exp):
    """Equilibrium straight-crack profile at a nonnegative distance in mm."""
    if law == "AT1":
        return maximum(1 - distance / (2 * ell), 0.)**2
    if law == "AT2":
        return exp(-distance / ell)
    raise ValueError("law must be AT1 or AT2")


def _grid_order(coordinates, n):
    """Map the serial Q1 nodal data to rows of increasing y, then x."""
    scaled = coordinates * (n / SIDE_MM)
    ij = np.rint(scaled).astype(int)
    if not np.allclose(scaled, ij, rtol=0., atol=1e-8):
        raise ValueError("Unexpected Q1 nodal coordinates on the square grid")
    flat = ij[:, 1] * (n + 1) + ij[:, 0]
    order = np.argsort(flat)
    if (np.any(ij < 0) or np.any(ij > n)
            or not np.array_equal(flat[order], np.arange((n + 1)**2))):
        raise ValueError("Incomplete or duplicated nodes on the square grid")
    return order


def solve(mode, *, n, steps, stroke, ell, intact=False, law="AT2",
          max_stagger_iterations=MAX_ITERATIONS):
    """Return accepted fields, reactions and energies including the unloaded state.

    The seed is a diffuse damage obstacle in a continuous displacement mesh.
    In the intact control the entire damage field is held at zero.
    """
    if mode not in ("I", "II"):
        raise ValueError("mode must be I (opening) or II (in-plane shear)")
    if law not in ("AT1", "AT2"):
        raise ValueError("law must be AT1 or AT2")
    if not isinstance(n, (int, np.integer)) or n < 4 or n % 2:
        raise ValueError("n must be an even integer of at least four")
    if isinstance(steps, (bool, np.bool_)) or not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if (isinstance(max_stagger_iterations, (bool, np.bool_))
            or not isinstance(max_stagger_iterations, (int, np.integer)) or max_stagger_iterations < 1):
        raise ValueError("max_stagger_iterations must be a positive integer")
    if not all(np.isfinite(value) and value > 0 for value in (stroke, ell)):
        raise ValueError("stroke and ell must be finite and positive in mm")
    if not isinstance(intact, (bool, np.bool_)):
        raise ValueError("intact must be a boolean")

    import firedrake as fd
    from firedrake.exceptions import ConvergenceError

    mesh = fd.RectangleMesh(n, n, SIDE_MM, SIDE_MM, quadrilateral=True)
    if mesh.comm.size != 1:
        raise ValueError("Run the in-plane benchmarks in serial")
    quadrature_degree = 5
    dx = fd.dx(domain=mesh, degree=quadrature_degree)
    scalar = fd.FunctionSpace(mesh, "CG", 1)
    vector = fd.VectorFunctionSpace(mesh, "CG", 1)
    x, y = fd.SpatialCoordinate(mesh)
    scalar_xy = np.column_stack([fd.Function(scalar).interpolate(c).dat.data_ro for c in (x, y)])
    vector_xy = fd.Function(vector).interpolate(fd.as_vector((x, y))).dat.data_ro
    scalar_order = _grid_order(scalar_xy, n)
    vector_order = _grid_order(vector_xy, n)
    shape = (n + 1, n + 1)

    d, u = fd.Function(scalar), fd.Function(vector)
    if not intact:
        distance = fd.sqrt(fd.max_value(x - SEED_MM, 0.)**2 + (y - SIDE_MM / 2)**2)
        d.interpolate(seed_profile(law, distance, ell, maximum=fd.max_value, exp=fd.exp))
    lower = fd.Function(scalar).assign(d)
    upper = fd.Function(scalar).assign(1.)
    accepted_u = fd.Function(vector)
    seed = d.dat.data_ro[scalar_order].reshape(shape)
    g = KAPPA + (1 - KAPPA) * (1 - d)**2
    trial, test = fd.TrialFunction(vector), fd.TestFunction(vector)

    def strain(field):
        return fd.sym(fd.grad(field))

    def stress(field):
        return LAMBDA * fd.div(field) * fd.Identity(2) + 2 * MU * strain(field)

    grip = fd.Constant((0., 0.))
    bottom = fd.DirichletBC(vector, fd.Constant((0., 0.)), 3)
    top = fd.DirichletBC(vector, grip, 4)
    bcs = [bottom, top]
    stiffness = THICKNESS_MM * g * fd.inner(stress(trial), strain(test)) * dx
    rhs = fd.dot(fd.Constant((0., 0.)), test) * dx
    direct = {"mat_type": "aij", "ksp_type": "preonly", "pc_type": "lu",
              "pc_factor_mat_solver_type": "mumps"}
    mechanics = fd.LinearVariationalSolver(
        fd.LinearVariationalProblem(stiffness, rhs, u, bcs=bcs), solver_parameters=direct)
    force_form = fd.action(stiffness, u)
    e = strain(u)
    elastic = .5 * THICKNESS_MM * g * fd.inner(stress(u), e) * dx
    fracture = THICKNESS_MM * crack_density(law, d, fd.inner(fd.grad(d), fd.grad(d)), ell) * dx

    # The out-of-plane principal strain is zero. Only tensile strain energy
    # drives damage, while the equilibrium equation degrades the full stress.
    drive = tensile_energy_2d(e[0, 0], e[1, 1], e[0, 1], maximum=fd.max_value, sqrt=fd.sqrt)
    damage_form = fd.derivative(THICKNESS_MM * g * drive * dx + fracture, d, fd.TestFunction(scalar))
    jacobian = fd.derivative(damage_form, d)

    phase_options = {**direct, "snes_type": "vinewtonrsls", "snes_atol": 1e-11}
    initial_vi = 0.
    if not intact:
        phase = fd.NonlinearVariationalSolver(
            fd.NonlinearVariationalProblem(damage_form, d, J=jacobian),
            solver_parameters=phase_options)
        # Relax the obstacle before loading so its discrete equilibration is
        # already present in the reference image and initial fracture energy.
        phase.solve(bounds=(lower, upper))
        initial_vi = damage_residual(damage_form, jacobian, d, lower, upper)
        if (initial_vi > VI_TOL or np.min(d.dat.data_ro - lower.dat.data_ro) < -1e-8
                or np.max(d.dat.data_ro) > 1 + 1e-8):
            raise RuntimeError("The zero-load seed failed its bounded equilibrium check")
        lower.assign(d)

    history = {
        "travel_mm": [0.], "damage": [d.dat.data_ro[scalar_order].reshape(shape)],
        "displacement_mm": [u.dat.data_ro[vector_order].reshape(*shape, 2)],
        "top_reaction_n": [np.zeros(2)], "bottom_reaction_n": [np.zeros(2)],
        "iterations": [0], "projected_damage_residual": [initial_vi], "equilibrium_residual": [0.],
        "elastic_energy_nmm": [0.], "fracture_energy_nmm": [float(fd.assemble(fracture))],
        "external_work_nmm": [0.],
    }
    component = 1 if mode == "I" else 0
    direction = np.eye(2)[component]
    rejections = []
    pending = deque((travel, 0) for travel in np.linspace(0., stroke, steps + 1)[1:])
    while pending:
        travel, level = pending.popleft()
        previous = history["travel_mm"][-1]
        d.assign(lower)
        u.assign(accepted_u)
        grip.assign(direction * travel)
        try:
            for iteration in range(1, max_stagger_iterations + 1):
                mechanics.solve()
                projected = 0.
                if not intact:
                    old = d.dat.data_ro.copy()
                    phase.solve(bounds=(lower, upper))
                    if np.max(np.abs(d.dat.data_ro - old)) > STAGGER_TOL:
                        continue
                    mechanics.solve()
                    projected = damage_residual(damage_form, jacobian, d, lower, upper)
                equilibrium, _ = equilibrium_residual(force_form, bcs)
                if projected <= VI_TOL and equilibrium <= EQUILIBRIUM_TOL:
                    break
            else:
                raise StepRejected("Staggered residual checks did not converge")
            damage = d.dat.data_ro[scalar_order].reshape(shape)
            motion = u.dat.data_ro[vector_order].reshape(*shape, 2)
            if (not np.isfinite(damage).all() or not np.isfinite(motion).all()
                    or np.min(damage - history["damage"][-1]) < -1e-8 or damage.max() > 1. + 1e-8):
                raise StepRejected("Inadmissible displacement or irreversible damage field")
            force = fd.assemble(force_form).dat.data_ro
            top_force = force[top.nodes].sum(axis=0)
            bottom_force = force[bottom.nodes].sum(axis=0)
            if (not np.isfinite([top_force, bottom_force]).all()
                    or np.max(np.abs(top_force + bottom_force)) > BALANCE_TOL_N):
                raise StepRejected("Unbalanced grip reactions")
            elastic_energy = float(fd.assemble(elastic))
            fracture_energy = float(fd.assemble(fracture))
            if not np.isfinite([elastic_energy, fracture_energy]).all():
                raise StepRejected("Nonfinite energy component")
        except (StepRejected, ConvergenceError) as error:
            rejections.append({"target_mm": travel, "level": level, "reason": str(error)})
            midpoint = .5 * (previous + travel)
            if level >= MAX_HALVINGS or not previous < midpoint < travel:
                raise RuntimeError(f"Mode {mode} stopped at {previous:g} mm; trial {travel:g} mm: {error}") from error
            pending.appendleft((travel, level + 1))
            pending.appendleft((midpoint, level + 1))
            continue
        increment_work = .5 * (travel - previous) * (
            history["top_reaction_n"][-1][component] + top_force[component])
        history["external_work_nmm"].append(history["external_work_nmm"][-1] + increment_work)
        history["travel_mm"].append(travel)
        history["damage"].append(damage)
        history["displacement_mm"].append(motion)
        history["top_reaction_n"].append(top_force)
        history["bottom_reaction_n"].append(bottom_force)
        history["iterations"].append(iteration)
        history["projected_damage_residual"].append(projected)
        history["equilibrium_residual"].append(equilibrium)
        history["elastic_energy_nmm"].append(elastic_energy)
        history["fracture_energy_nmm"].append(fracture_energy)
        lower.assign(d)
        accepted_u.assign(u)

    coordinates = np.linspace(0., SIDE_MM, n + 1)
    return {
        **{key: np.asarray(values) for key, values in history.items()},
        "x_mm": coordinates, "y_mm": coordinates.copy(), "seed_damage": seed,
        "parameters": {"mode": mode, "law": law, "n": n, "steps": steps, "stroke_mm": stroke, "ell_mm": ell,
                       "intact": intact, "E_MPa": E, "nu": NU, "Gc_N_per_mm": GC,
                       "residual_stiffness": KAPPA, "thickness_mm": THICKNESS_MM,
                       "side_mm": SIDE_MM, "seed_length_mm": 0. if intact else SEED_MM,
                       "elements": "Q1 displacement and Q1 damage on quadrilaterals",
                       "quadrature_degree": quadrature_degree, "mechanics_solver": direct,
                       "damage_solver": None if intact else phase_options},
        "diagnostics": {"accepted_steps": len(history["travel_mm"]) - 1,
                        "rejected_attempts": len(rejections), "rejections": rejections,
                        "max_iterations": max_stagger_iterations, "max_halvings": MAX_HALVINGS,
                        "stagger_tolerance": STAGGER_TOL, "vi_tolerance": VI_TOL,
                        "equilibrium_tolerance": EQUILIBRIUM_TOL,
                        "reaction_balance_tolerance_n": BALANCE_TOL_N,
                        "initial_projected_damage_residual": initial_vi,
                        "initial_state_note": ("Damage held at zero for the intact control." if intact
                                               else f"Unloaded {law} field relaxed above the analytic seed."),
                        "energy_note": "Hybrid tensile driving and full-stress degradation. "
                                       "External work uses trapezoidal integration of the driven grip reaction."},
    }
