"""Fluid injection into a pre-cracked poroelastic panel. Units: mm, MPa, s."""
import argparse
from collections import deque
from pathlib import Path

import numpy as np

from phase_checks import StepRejected, damage_residual, equilibrium_residual
from run_utils import add_common_arguments, write_run

X, Y = 4., 2.                # Quarter-panel extents (mm).
NX, NY = 48, 24              # Quadrilateral elements per quarter.
SEED, ELL = .65, .16         # Seed half-length and AT2 length (mm).
E, NU = 1000., .25           # Drained Young's modulus (MPa) and Poisson ratio.
GC = .0015                   # Fracture energy (N/mm).
RESIDUAL = .002              # Fraction of shear and volumetric stiffness at d=1.
BIOT, STORAGE = .85, .0004   # Biot coefficient and fluid storage (1/MPa).
MATRIX, CHANNEL = .0001, .3  # Matrix and extra damaged-zone mobility (mm²/(MPa s)).
RATE = .024                  # Total injection into the full panel (mm²/s).
DT, STEPS = .05, 36          # Backward-Euler step (s) and number of increments.


def run(*, nx=NX, ny=NY, steps=STEPS, dt=DT, max_iterations=160,
        max_halvings=8, stagger_tolerance=1e-5, vi_tolerance=1e-6,
        equilibrium_tolerance=1e-8, return_diagnostics=False):
    """Solve a quarter panel, committing only equilibrated irreversible states.

    Failed increments are rolled back and bisected without changing the last
    accepted fluid content or damage bound. The legacy return is (fields,
    pressures). A third diagnostics dictionary, when requested, contains the
    actual accepted times, required for plotting adaptive or custom runs.
    """
    import firedrake as fd
    from firedrake.exceptions import ConvergenceError

    if any(not isinstance(n, (int, np.integer)) or n <= 0
           for n in (nx, ny, steps, max_iterations)):
        raise ValueError("Mesh sizes, steps and iterations must be positive integers")
    if not isinstance(max_halvings, (int, np.integer)) or max_halvings < 0:
        raise ValueError("max_halvings must be a nonnegative integer")
    if any(not np.isfinite(a) or a <= 0 for a in
           (dt, stagger_tolerance, vi_tolerance, equilibrium_tolerance)):
        raise ValueError("Time step and solver tolerances must be finite and positive")
    mesh = fd.RectangleMesh(nx, ny, X, Y, quadrilateral=True)
    if mesh.comm.size != 1:
        raise ValueError("Run the teaching example in serial.")
    x, y = fd.SpatialCoordinate(mesh)
    dx = fd.dx(domain=mesh, degree=5)
    scalar = fd.FunctionSpace(mesh, "CG", 1)
    mixed = fd.VectorFunctionSpace(mesh, "CG", 2) * scalar
    state, previous = fd.Function(mixed), fd.Function(mixed)
    u, p = fd.TrialFunctions(mixed)
    v, q = fd.TestFunctions(mixed)
    u0, p0 = fd.split(previous)
    displacement, pressure = state.subfunctions

    # The seed has a conductive core and a smooth tip. Reflection in both axes
    # gives the full central crack. Only the seed is prescribed.
    distance = fd.sqrt(fd.max_value(x - SEED, 0.)**2 + y**2)
    damage = fd.Function(scalar).interpolate(
        fd.exp(-fd.max_value(distance - .45 * ELL, 0.) / ELL))
    lower = fd.Function(scalar).assign(damage)
    upper = fd.Function(scalar).assign(1.)
    g = RESIDUAL + (1 - RESIDUAL) * (1 - damage)**2
    mu, lam = E/(2*(1+NU)), E*NU/((1+NU)*(1-2*NU))
    def strain(field):
        return fd.sym(fd.grad(field))
    def stress(field):
        return 2*mu*strain(field) + lam*fd.div(field)*fd.Identity(2)

    # The Gaussian source integrates to one quarter of the full pump rate.
    # Symmetry imposes zero normal displacement on the two symmetry planes.
    # The exterior is traction-free, and all edges are impermeable.
    port = fd.exp(-(x*x+y*y)/(.18**2))
    source = RATE * port / (4 * float(fd.assemble(port*dx)))
    mobility = MATRIX + CHANNEL * damage**4
    step_size = fd.Constant(dt)
    operator = (g * fd.inner(stress(u), strain(v)) - BIOT*p*fd.div(v)
                + (STORAGE*p + BIOT*fd.div(u))*q
                + step_size*mobility*fd.dot(fd.grad(p), fd.grad(q))) * dx
    load = (STORAGE*p0 + BIOT*fd.div(u0) + step_size*source)*q*dx
    constraints = [fd.DirichletBC(mixed.sub(0).sub(0), 0., 1),
                   fd.DirichletBC(mixed.sub(0).sub(1), 0., 3)]
    direct = {"mat_type": "aij", "ksp_type": "preonly", "pc_type": "lu",
              "pc_factor_mat_solver_type": "mumps"}
    coupled = fd.LinearVariationalSolver(
        fd.LinearVariationalProblem(operator, load, state, bcs=constraints),
        solver_parameters=direct)

    # Hybrid AT2: positive principal strains drive damage in plane strain.
    # The elastic equilibrium above degrades the full effective stress.
    e = strain(displacement)
    trace = fd.tr(e)
    spread = fd.sqrt(((e[0,0]-e[1,1])/2)**2 + e[0,1]**2)
    def positive(value):
        return fd.max_value(value, 0.)
    drive = (.5*lam*positive(trace)**2 + mu * (
        positive(trace/2+spread)**2 + positive(trace/2-spread)**2))
    crack_density = .5*GC*(damage**2/ELL + ELL*fd.inner(fd.grad(damage), fd.grad(damage)))
    energy = (g*drive + crack_density) * dx
    residual = fd.derivative(energy, damage, fd.TestFunction(scalar))
    jacobian = fd.derivative(residual, damage)
    phase = fd.NonlinearVariationalSolver(
        fd.NonlinearVariationalProblem(residual, damage, J=jacobian),
        solver_parameters={**direct, "snes_type": "vinewtonrsls", "snes_atol": 1e-11})

    # Record aligned nodal fields for the animation. Front = furthest point
    # in the connected d >= 0.8 interval adjoining the inlet on the midline.
    coords = np.column_stack([fd.Function(scalar).interpolate(c).dat.data_ro for c in (x,y)])
    order = np.lexsort((coords[:,0], coords[:,1]))
    def grid(field):
        return field.dat.data_ro[order].reshape(ny+1, nx+1).copy()
    fields, pressures = [grid(damage)], [grid(pressure)]
    times = [0.]
    columns = ["time_s", "increment_s", "iterations", "damage_change",
               "projected_damage_residual", "equilibrium_residual",
               "absolute_equilibrium_residual", "total_fluid_mm2", "injected_fluid_mm2",
               "fluid_balance_error_mm2", "skeleton_energy_per_thickness_n",
               "storage_energy_per_thickness_n", "fracture_energy_per_thickness_n",
               "max_displacement_mm", "skeleton_dilation_mm2", "pressure_storage_mm2"]
    records, rejections = [], []
    residual_up = fd.action(operator, state) - load
    max_balance_error = 0.
    pending = deque((float(value), 0) for value in dt*np.arange(1, steps+1))
    while pending:
        time, level = pending.popleft()
        previous_time = times[-1]
        increment = time - previous_time
        step_size.assign(increment)
        damage.assign(lower)
        state.assign(previous)
        try:
            for iteration in range(1, max_iterations+1):
                old = damage.dat.data_ro.copy()
                coupled.solve()
                phase.solve(bounds=(lower, upper))
                change = float(np.max(np.abs(damage.dat.data_ro - old)))
                if not np.isfinite(change):
                    raise StepRejected("Nonfinite damage update")
                if change <= stagger_tolerance:
                    # Re-evaluate the phase variational inequality after the
                    # final coupled solve, so both checks use the same state.
                    coupled.solve()
                    projected = damage_residual(residual, jacobian, damage, lower, upper)
                    equilibrium, absolute = equilibrium_residual(residual_up, constraints)
                    if projected <= vi_tolerance and equilibrium <= equilibrium_tolerance:
                        break
            else:
                raise StepRejected(f"Coupled residuals did not settle in {max_iterations} iterations")
            total = 4*float(fd.assemble((STORAGE*pressure + BIOT*fd.div(displacement))*dx))
            injected = time*RATE
            balance = abs(total - injected)
            if not np.isclose(total, injected, atol=1e-9, rtol=1e-7):
                raise StepRejected("Injected fluid and stored fluid content do not balance")
            current, pore = grid(damage), grid(pressure)
            if (not np.isfinite(current).all() or not np.isfinite(pore).all()
                    or (current-fields[-1]).min() < -1e-8 or current.max() > 1+1e-8):
                raise StepRejected("Inadmissible or healing solution")
            skeleton_energy = 4*float(fd.assemble(
                .5*g*fd.inner(stress(displacement), strain(displacement))*dx))
            storage_energy = 4*float(fd.assemble(.5*STORAGE*pressure**2*dx))
            fracture_energy = 4*float(fd.assemble(crack_density*dx))
            max_displacement = float(np.max(np.linalg.norm(displacement.dat.data_ro, axis=1)))
            skeleton_dilation = 4*float(fd.assemble(BIOT*fd.div(displacement)*dx))
            pressure_storage = 4*float(fd.assemble(STORAGE*pressure*dx))
            if not np.isfinite([skeleton_energy, storage_energy, fracture_energy,
                                max_displacement, skeleton_dilation, pressure_storage]).all():
                raise StepRejected("Nonfinite displacement, fluid content or energy component")
        except (ConvergenceError, StepRejected) as exc:
            damage.assign(lower)
            state.assign(previous)
            rejections.append({"target_time_s": time, "increment_s": increment,
                               "level": level, "reason": str(exc)})
            if level >= max_halvings:
                raise RuntimeError(
                    f"Rejected time {time:.8g} s after {max_halvings} halvings: {exc}"
                ) from exc
            midpoint = previous_time + increment/2
            if midpoint <= previous_time or midpoint >= time:
                raise RuntimeError("Time increment reached floating-point resolution") from exc
            pending.appendleft((time, level+1))
            pending.appendleft((midpoint, level+1))
            continue
        fields.append(current)
        pressures.append(pore)
        times.append(time)
        records.append([time, increment, iteration, change, projected, equilibrium,
                        absolute, total, injected, balance, skeleton_energy,
                        storage_energy, fracture_energy, max_displacement,
                        skeleton_dilation, pressure_storage])
        max_balance_error = max(max_balance_error, balance)
        lower.assign(damage)
        previous.assign(state)
        if (len(times)-1) % 5 == 0:
            print(f"Time {time:.4f} s: inlet {pore[0,0]:.4f} MPa, "
                  f"front {front(current):.3f} mm", flush=True)
    print(f"Maximum fluid balance error: {max_balance_error:.3e} mm²", flush=True)
    diagnostics = {"accepted_steps": len(times)-1, "rejected_attempts": len(rejections),
                   "rejections": rejections, "times": times, "history_columns": columns,
                   "history": records, "max_fluid_balance_error_mm2": max_balance_error,
                   "initial_state_solved": False,
                   "initial_state_note": "The prescribed seed and zero pressure/displacement are initial data; residual acceptance applies to subsequent increments.",
                   "stagger_tolerance": stagger_tolerance, "vi_tolerance": vi_tolerance,
                   "equilibrium_tolerance": equilibrium_tolerance,
                   "max_iterations": max_iterations, "max_halvings": max_halvings,
                   "energy_note": "Components are diagnostics; this hybrid formulation does not enforce a common variational energy balance."}
    result = np.asarray(fields), np.asarray(pressures)
    return (*result, diagnostics) if return_diagnostics else result


def front(field):
    nx = np.asarray(field).shape[1]-1
    below = np.flatnonzero(field[0] < .8)
    return (max(0, below[0]-1) if below.size else nx) * X / nx


def render(fields, pressures, *, times=None, output=None, validate_extension=True):
    """Show co-located pressure and damage together with inlet and tip histories."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.colors import Normalize, TwoSlopeNorm

    def reflect(quarter):
        half = np.concatenate((quarter[:, :0:-1], quarter), axis=1)
        return np.concatenate((half[:0:-1], half), axis=0)

    if times is None:
        if len(fields) != STEPS+1:
            raise ValueError("Pass actual times from run(return_diagnostics=True) for adaptive or custom runs")
        times = DT * np.arange(len(fields))
    times = np.asarray(times, dtype=float)
    if (times.shape != (len(fields),) or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)):
        raise ValueError("Animation times must match the fields and increase strictly")
    inlet = pressures[:, 0, 0]
    lengths = np.array([front(d) for d in fields])
    if validate_extension and lengths[-1] <= lengths[0] + ELL:
        raise RuntimeError("No resolved central crack extension on this run")
    if validate_extension and lengths[-1] >= X:
        raise RuntimeError("Crack reached the edge of the panel")

    fig = plt.figure(figsize=(10.4, 5.6), layout="constrained")
    gs = fig.add_gridspec(2, 3, width_ratios=(1.4, .045, 1))
    maps = [fig.add_subplot(gs[i, 0]) for i in range(2)]
    histories = [fig.add_subplot(gs[i, 2]) for i in range(2)]
    nx, ny = fields.shape[2]-1, fields.shape[1]-1
    xx = np.linspace(-X, X, 2*nx+1)
    yy = np.linspace(-Y, Y, 2*ny+1)
    pmin, pmax = pressures.min(), pressures.max()
    if pmin < -.01 * pmax:
        pressure_norm, palette = TwoSlopeNorm(vcenter=0., vmin=pmin, vmax=pmax), "RdBu_r"
    else:
        pressure_norm, palette = Normalize(vmin=pmin, vmax=pmax), "viridis"
    textures = []
    for i, (data, title, cmap, norm, unit) in enumerate([
            (pressures, "Pore pressure", palette, pressure_norm, "MPa"),
            (fields, "Irreversible fracture field", "magma", Normalize(0, 1), "Damage")]):
        ax = maps[i]
        surface = ax.pcolormesh(xx, yy, reflect(data[0]), cmap=cmap, norm=norm, shading="gouraud")
        textures.append(surface)
        ax.plot(0, 0, "+", color="white", ms=8, mew=1.2)
        ax.set(title=title, ylabel="y (mm)", aspect="equal")
        if i == 1:
            ax.set_xlabel("x (mm)")
        fig.colorbar(surface, cax=fig.add_subplot(gs[i, 1]), label=unit)
    traces = []
    for ax, values, title, ylabel, color in zip(
            histories, (inlet, lengths), ("Pressure at the injection port", "Advance of the right tip"),
            ("Pressure (MPa)", "Half-length (mm)"), ("#176677", "#a64b36")):
        ax.plot(times, values, color=color, alpha=.25)
        line, = ax.plot([], [], color=color, lw=2.1)
        point, = ax.plot([], [], "o", color=color, ms=5)
        ax.set(title=title, xlabel="Injection time (s)", ylabel=ylabel)
        ax.grid(axis="y", alpha=.2)
        traces.append((line, point, values))
    caption = fig.suptitle("")
    def draw(i):
        caption.set_text(f"Constant-rate injection   |   {times[i]:.2f} s")
        for texture, data in zip(textures, (pressures, fields)):
            texture.set_array(reflect(data[i]).ravel())
        for line, point, values in traces:
            line.set_data(times[:i+1], values[:i+1])
            point.set_data([times[i]], [values[i]])
    animation = FuncAnimation(fig, draw, frames=list(range(len(times))) + [len(times)-1]*5)
    destination = (Path(output) if output is not None else
                   Path(__file__).parent / "figures" / "hydraulic_fracture.gif")
    destination.parent.mkdir(parents=True, exist_ok=True)
    animation.save(destination, writer=PillowWriter(fps=6))
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, default_output="results/hydraulic_fracture")
    parser.add_argument("--quick", action="store_true", help="Short coarse infrastructure smoke run")
    parser.add_argument("--nx", type=int, help="Horizontal quarter-panel elements")
    parser.add_argument("--ny", type=int, help="Vertical quarter-panel elements")
    parser.add_argument("--steps", type=int, help="Nominal time increments")
    parser.add_argument("--dt", type=float, help="Nominal backward-Euler increment (s)")
    args = parser.parse_args(argv)
    parameters = {"nx": args.nx if args.nx is not None else (24 if args.quick else NX),
                  "ny": args.ny if args.ny is not None else (12 if args.quick else NY),
                  "steps": args.steps if args.steps is not None else (4 if args.quick else STEPS),
                  "dt": args.dt if args.dt is not None else (.005 if args.quick else DT)}
    fields, pressures, diagnostics = run(**parameters, return_diagnostics=True)
    times = np.asarray(diagnostics["times"])
    tips = np.asarray([front(field) for field in fields])
    default_case = (not args.quick and parameters ==
                    {"nx": NX, "ny": NY, "steps": STEPS, "dt": DT})
    # Apply the original full-demo checks even when rendering is disabled.
    if default_case and tips[-1] <= tips[0]+ELL:
        raise RuntimeError("No resolved central crack extension on this run")
    if default_case and tips[-1] >= X:
        raise RuntimeError("Crack reached the edge of the panel")
    records = np.asarray(diagnostics["history"])
    fluid = np.concatenate(([0.], records[:, 7]))
    balance = np.concatenate(([0.], records[:, 9]))
    max_displacement = np.concatenate(([0.], records[:, 13]))
    dilation = np.concatenate(([0.], records[:, 14]))
    storage = np.concatenate(([0.], records[:, 15]))
    response = np.column_stack((times, pressures[:, 0, 0], tips, fluid, times*RATE,
                                balance, max_displacement, dilation, storage))
    metadata = {**parameters, "quarter_width_mm": X, "quarter_height_mm": Y,
                "ell_mm": ELL, "seed_half_length_mm": SEED, "e_mpa": E, "nu": NU,
                "gc_n_per_mm": GC, "residual_stiffness": RESIDUAL,
                "biot": BIOT, "storage_per_mpa": STORAGE,
                "matrix_mobility": MATRIX, "channel_mobility": CHANNEL,
                "full_injection_rate_mm2_per_s": RATE, "quick": args.quick,
                "baseline_extension_check": default_case,
                "nodal_field_axes": ["time_s", "y_mm", "x_mm"],
                "units": "mm, MPa, s; fluid content and energies per unit out-of-plane thickness",
                "scope": "Sealed Biot poroelasticity with hybrid AT2 and diffuse damage-dependent mobility"}
    tables = {"response": (["time_s", "inlet_pressure_mpa", "crack_half_length_mm",
                             "total_fluid_mm2", "injected_fluid_mm2", "fluid_balance_error_mm2",
                             "max_displacement_mm", "skeleton_dilation_mm2", "pressure_storage_mm2"], response),
              "diagnostics": (diagnostics["history_columns"], diagnostics["history"])}
    write_run(args.output, "hydraulic_fracture", metadata, tables,
              fields={"damage": fields, "pressure": pressures, "time_s": times,
                      "x_mm": np.linspace(0, X, parameters["nx"] + 1),
                      "y_mm": np.linspace(0, Y, parameters["ny"] + 1),
                      "max_displacement_mm": max_displacement},
              diagnostics=diagnostics)
    if not args.no_render:
        render(fields, pressures, times=times, output=args.output / "hydraulic_fracture.gif",
               validate_extension=default_case)
    print(f"Accepted {diagnostics['accepted_steps']} increments with "
          f"{diagnostics['rejected_attempts']} retries; final time {times[-1]:.5g} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
