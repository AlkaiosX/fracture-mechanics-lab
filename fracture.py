"""Dimensionless 2D anti-plane shear fracture under displacement control."""
import argparse
from collections import deque
from pathlib import Path

import numpy as np

from phase_checks import StepRejected, damage_residual, equilibrium_residual
from run_utils import add_common_arguments, write_run

LENGTH, HEIGHT = 3., 1.2   # Strip dimensions in the chosen length unit.
NX, NY = 90, 36            # Rectangles across and through the strip, split into triangles.
ELL = .075                 # Diffuse crack length scale (same unit as LENGTH).
SEAM_WIDTH = .15           # Physical toughness-gradient width, independent of ELL.
MU = 1.                    # Shear modulus in normalised stress units.
GC = .01                   # Fracture energy in stress times length units.
KAPPA = 1e-5               # Residual fraction of shear stiffness at full damage.
SEED = .55                 # Initial edge slit length from the left boundary.
STROKE = 1.375               # Final relative out-of-plane motion of the grips.
STEPS = 88                 # Equal increments from the unloaded state.

def simulate(law, *, nx=NX, ny=NY, steps=STEPS, stroke=STROKE, ell=ELL,
             seam_width=SEAM_WIDTH, max_iterations=1000, max_halvings=8,
             stagger_tolerance=1e-4, vi_tolerance=1e-5,
             equilibrium_tolerance=1e-8, return_diagnostics=False):
    """Solve shear equilibrium and irreversible damage with checked acceptance.

    Failed trial increments are rolled back and bisected. Only accepted fields
    advance the irreversibility bound. The legacy return is (fields, response);
    with return_diagnostics=True, a third dictionary records actual increments,
    residuals, energies and rejected attempts.
    """
    if law not in ("AT1", "AT2"):
        raise ValueError("Choose AT1 or AT2")
    if any(not isinstance(n, (int, np.integer)) or n <= 0
           for n in (nx, ny, steps, max_iterations)) or ny % 2:
        raise ValueError("Mesh sizes, steps and iterations must be positive integers; ny must be even")
    if not isinstance(max_halvings, (int, np.integer)) or max_halvings < 0:
        raise ValueError("max_halvings must be a nonnegative integer")
    if any(not np.isfinite(a) or a <= 0 for a in
           (stroke, ell, seam_width, stagger_tolerance, vi_tolerance, equilibrium_tolerance)):
        raise ValueError("Lengths and solver tolerances must be finite and positive")
    import firedrake as fd
    from firedrake.exceptions import ConvergenceError

    weight, power = {"AT1": (3 / 8, 1), "AT2": (1 / 2, 2)}[law]
    mesh = fd.RectangleMesh(nx, ny // 2, LENGTH, HEIGHT / 2)
    if mesh.comm.size != 1:
        raise ValueError("Run this example in serial.")
    # Mode III displacement is antisymmetric across the slit. Solve the
    # upper half with a traction-free pre-cut face and zero displacement
    # on the intact ligament and its diffuse continuation. Reflect for the damage map.
    xx, yy = fd.SpatialCoordinate(mesh)
    facets = fd.FunctionSpace(mesh, "HDiv Trace", 0)
    ligament = fd.Function(facets).interpolate(fd.conditional(
        fd.And(yy < 1e-8, xx > SEED), 1., 0.))
    mesh = fd.RelabeledMesh(mesh, [ligament], [11])
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, mid = fd.SpatialCoordinate(mesh)
    # Initialise damage by distance from a straight slit. Later steps allow
    # damage to grow anywhere. The committed field prevents healing.
    distance = fd.sqrt(mid**2 + fd.max_value(x - SEED, 0.)**2)
    profile = (fd.exp(-distance / ell) if law == "AT2" else
               fd.max_value(1 - distance / (2 * ell), 0.)**2)
    d = fd.Function(space).interpolate(profile)
    lower = fd.Function(space).assign(d)
    upper = fd.Function(space).assign(1.)
    u = fd.Function(space)
    accepted_u = fd.Function(space)
    test = fd.TestFunction(space)
    trial = fd.TrialFunction(space)
    g = KAPPA + (1 - KAPPA) * (1 - d)**2

    # Move the upper and lower grips by equal and opposite amounts. In this
    # anti-plane problem displacement points perpendicular to the mesh.
    grip = fd.Constant(0.)
    top = fd.DirichletBC(space, grip, 1)
    symmetry = fd.DirichletBC(space, 0., 11)
    stiffness = MU * g * fd.inner(fd.grad(trial), fd.grad(test)) * fd.dx
    zero = fd.Constant(0.) * test * fd.dx
    linear = {"ksp_type": "preonly", "pc_type": "lu"}
    mechanics = fd.LinearVariationalSolver(
        fd.LinearVariationalProblem(stiffness, zero, u, bcs=[top, symmetry]), solver_parameters=linear)

    # Minimise elastic plus fracture energy over lower <= d <= 1, with
    # natural zero-flux damage boundaries. Both laws use the same loading.
    elastic = .5 * MU * fd.inner(fd.grad(u), fd.grad(u))
    # A weaker mid-plane represents a joined specimen. Tougher material in
    # the two loading arms keeps the example focused on fracture of the joint.
    toughness = GC * (1 + 3 * (1 - fd.exp(-(mid / seam_width)**2)))
    crack = weight * toughness * (d**power / ell + ell * fd.inner(fd.grad(d), fd.grad(d)))
    residual = fd.derivative((g * elastic + crack) * fd.dx, d, test)
    jacobian = fd.derivative(residual, d)
    damage = fd.NonlinearVariationalSolver(
        fd.NonlinearVariationalProblem(residual, d, J=jacobian),
        solver_parameters={**linear, "snes_type": "vinewtonrsls", "snes_atol": 1e-11})

    # Sample on the nodal grid. Read the front from the connected d >= 0.8
    # segment on the midline, starting at the slit mouth.
    coords = np.column_stack([fd.Function(space).interpolate(c).dat.data_ro for c in (x, mid)])
    ordering = np.lexsort((coords[:, 0], coords[:, 1]))
    def snapshot():
        half = d.dat.data_ro[ordering].reshape(ny // 2 + 1, nx + 1)
        return np.vstack((half[:0:-1], half)).copy()
    # With two uniformly displaced grips, the upper reaction per thickness
    # and the relative grip displacement are work-conjugate for the full strip.
    residual_u = MU * g * fd.inner(fd.grad(u), fd.grad(test)) * fd.dx
    fields = [snapshot()]
    response = [(0., 0.)]
    initial_fracture = 2 * float(fd.assemble(crack * fd.dx))
    columns = ["displacement", "increment", "iterations", "damage_change",
               "projected_damage_residual", "equilibrium_residual",
               "absolute_equilibrium_residual", "elastic_energy", "fracture_energy",
               "external_work", "reaction_balance_error"]
    records = [[0., 0., 0, 0., 0., 0., 0., 0., initial_fracture, 0., 0.]]
    rejections = []
    pending = deque((float(value), 0) for value in np.linspace(0., stroke, steps+1)[1:])
    while pending:
        travel, level = pending.popleft()
        previous_travel = response[-1][0]
        increment = travel - previous_travel
        # All trial solves start from the last accepted state. Neither the
        # history bound nor the saved displacement is mutated until acceptance.
        d.assign(lower)
        u.assign(accepted_u)
        grip.assign(travel/2)
        try:
            for iteration in range(1, max_iterations + 1):
                old = d.dat.data_ro.copy()
                mechanics.solve()
                damage.solve(bounds=(lower, upper))
                change = float(np.max(np.abs(d.dat.data_ro - old)))
                if not np.isfinite(change):
                    raise StepRejected("Nonfinite damage update")
                if change <= stagger_tolerance:
                    # Check both equations at the same final (u,d) state.
                    mechanics.solve()
                    projected = damage_residual(residual, jacobian, d, lower, upper)
                    equilibrium, absolute = equilibrium_residual(residual_u, [top, symmetry])
                    if projected <= vi_tolerance and equilibrium <= equilibrium_tolerance:
                        break
            else:
                raise StepRejected(f"Coupled residuals did not settle in {max_iterations} iterations")
            field = snapshot()
            if (not np.isfinite(field).all() or np.min(field-fields[-1]) < -1e-8
                    or field.max() > 1+1e-8):
                raise StepRejected("Invalid or healing damage field")
            # Read the force vector before Dirichlet elimination.
            reaction = fd.assemble(residual_u).dat.data_ro
            upper_force = float(reaction[top.nodes].sum())
            symmetry_force = float(reaction[symmetry.nodes].sum())
            balance = abs(upper_force + symmetry_force)
            if not np.isfinite([upper_force, symmetry_force]).all() or balance > 1e-8:
                raise StepRejected("Nonfinite or unbalanced grip reactions")
            elastic_energy = 2 * float(fd.assemble(g * elastic * fd.dx))
            fracture_energy = 2 * float(fd.assemble(crack * fd.dx))
            if not np.isfinite([elastic_energy, fracture_energy]).all():
                raise StepRejected("Nonfinite energy")
        except (ConvergenceError, StepRejected) as exc:
            d.assign(lower)
            u.assign(accepted_u)
            grip.assign(previous_travel/2)
            rejections.append({"target": travel, "increment": increment,
                               "level": level, "reason": str(exc)})
            if level >= max_halvings:
                raise RuntimeError(
                    f"{law}: rejected displacement {travel:.8g} after {max_halvings} halvings: {exc}"
                ) from exc
            midpoint = previous_travel + increment/2
            if midpoint <= previous_travel or midpoint >= travel:
                raise RuntimeError("Load increment reached floating-point resolution") from exc
            pending.appendleft((travel, level+1))
            pending.appendleft((midpoint, level+1))
            continue
        work = records[-1][9] + .5 * (response[-1][1] + upper_force) * increment
        records.append([travel, increment, iteration, change, projected, equilibrium,
                        absolute, elastic_energy, fracture_energy, work, balance])
        response.append((travel, upper_force))
        fields.append(field)
        lower.assign(d)
        accepted_u.assign(u)
    result = np.asarray(fields), np.asarray(response)
    diagnostics = {"accepted_steps": len(response)-1, "rejected_attempts": len(rejections),
                   "rejections": rejections, "history_columns": columns, "history": records[1:],
                   "initial_state_solved": False, "initial_fracture_energy": initial_fracture,
                   "initial_state_note": "The prescribed seed is recorded at zero load; residual acceptance applies to subsequent increments.",
                   "energy_note": "External work uses trapezoidal load integration; energies are diagnostics, not an asserted exact discrete work balance.",
                   "stagger_tolerance": stagger_tolerance, "vi_tolerance": vi_tolerance,
                   "equilibrium_tolerance": equilibrium_tolerance,
                   "max_iterations": max_iterations, "max_halvings": max_halvings}
    return (*result, diagnostics) if return_diagnostics else result


def front(field):
    ny, nx = np.asarray(field).shape[0]-1, np.asarray(field).shape[1]-1
    below = np.flatnonzero(field[ny // 2] < .8)
    tip_index = max(0, below[0] - 1) if below.size else nx
    return tip_index * LENGTH / nx


def uniform_shear(law, strain, *, ell=ELL):
    """Homogeneous material reference under monotonically increasing shear.

    At constant damage the gradient term vanishes. Minimising the local
    energy over 0 <= d <= 1 gives these two exact stress–strain curves.
    Use the seam toughness for this independent material-point example.
    """
    drive = (1 - KAPPA) * MU * strain**2
    if law == "AT1":
        onset = 3 * GC / (8 * ell)
        damage = 1 - onset / np.maximum(drive, onset)
    elif law == "AT2":
        damage = drive / (drive + GC / ell)
    else:
        raise ValueError("Choose AT1 or AT2.")
    return (KAPPA + (1 - KAPPA) * (1 - damage)**2) * MU * strain


def render(histories, *, output=None, ell=ELL):
    """Export a README animation of the actual load steps for both laws."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    fig = plt.figure(figsize=(10.6, 6.1), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1.45, 1))
    axes = [fig.add_subplot(grid[i, 0]) for i in range(2)]
    chart = fig.add_subplot(grid[0, 1])
    reference = fig.add_subplot(grid[1, 1])
    reference.set(title="Homogeneous material response", xlabel="Shear strain",
                  ylabel="Shear stress")
    reference.grid(alpha=.2)
    strain = np.linspace(0., 4 * np.sqrt(GC / (MU * ell)), 401)
    chart.set(title="Reaction force vs displacement",
              xlabel="Relative grip displacement",
              ylabel="Upper grip reaction per unit thickness")
    chart.grid(alpha=.2)
    curves, markers = [], []
    images, titles = [], []
    for ax, (law, (fields, response)), color, marker in zip(
            axes, histories.items(), ("#146578", "#a54627"), ("o", "s")):
        reference.plot(strain, uniform_shear(law, strain, ell=ell), color=color, lw=2, label=law)
        # The fine guide shows the full calculated history. The coloured
        # marker and trace show how much of that path has been traversed.
        chart.plot(*response.T, color=color, lw=1, alpha=.3)
        peak = np.argmax(response[:, 1])
        chart.plot(*response[peak], marker=marker, mfc="white", mec=color, ms=7)
        curve, = chart.plot([], [], lw=2, color=color, label=law)
        point, = chart.plot([], [], marker=marker, color=color, markersize=6)
        chart.update_datalim(response)
        curves.append(curve)
        markers.append(point)
        nx, ny = fields.shape[2]-1, fields.shape[1]-1
        image = ax.imshow(fields[0], origin="lower", extent=(-LENGTH/(2*nx),
                          LENGTH+LENGTH/(2*nx), -HEIGHT/(2*ny), HEIGHT+HEIGHT/(2*ny)),
                          cmap="magma", vmin=0, vmax=1, interpolation="nearest")
        ax.set(xlim=(0,LENGTH), ylim=(0,HEIGHT), ylabel="y")
        images.append(image)
        titles.append(ax.set_title(law, loc="left"))
    chart.autoscale_view()
    chart.legend(frameon=False, fontsize=9)
    reference.legend(frameon=False, fontsize=9)
    axes[-1].set_xlabel("x")
    fig.colorbar(images[0], ax=axes, label="Damage", shrink=.75)
    def draw(travel):
        for (law, (fields, response)), image, title, curve, point in zip(
                histories.items(), images, titles, curves, markers):
            # Each law can accept different substeps. Show its most recent
            # accepted state at this displacement; never fabricate a field.
            i = int(np.searchsorted(response[:, 0], travel, side="right") - 1)
            curve.set_data(response[:i+1, 0], response[:i+1, 1])
            point.set_data([response[i, 0]], [response[i, 1]])
            image.set_data(fields[i])
            title.set_text(f"{law}   |   Displacement {response[i, 0]:.4f}"
                           f"   |   Front x = {front(fields[i]):.2f}")
    frames = np.unique(np.concatenate([response[:, 0] for _, response in histories.values()])).tolist()
    anim = FuncAnimation(fig, draw, frames=frames + [frames[-1]] * 4)
    destination = Path(output) if output is not None else Path(__file__).parent / "figures" / "fracture.gif"
    destination.parent.mkdir(parents=True, exist_ok=True)
    anim.save(destination, writer=PillowWriter(fps=8))
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, default_output="results/fracture")
    parser.add_argument("--quick", action="store_true", help="Short coarse infrastructure smoke run")
    parser.add_argument("--nx", type=int, help="Horizontal mesh divisions")
    parser.add_argument("--ny", type=int, help="Full-height mesh divisions (even)")
    parser.add_argument("--steps", type=int, help="Nominal displacement increments")
    parser.add_argument("--stroke", type=float, help="Final relative grip displacement")
    parser.add_argument("--ell", type=float, default=ELL, help="Phase-field regularisation length")
    parser.add_argument("--seam-width", type=float, default=SEAM_WIDTH,
                        help="Physical toughness-gradient width, independent of ell")
    args = parser.parse_args(argv)
    parameters = {"nx": args.nx if args.nx is not None else (48 if args.quick else NX),
                  "ny": args.ny if args.ny is not None else (24 if args.quick else NY),
                  "steps": args.steps if args.steps is not None else (4 if args.quick else STEPS),
                  "stroke": args.stroke if args.stroke is not None else (.06 if args.quick else STROKE),
                  "ell": args.ell, "seam_width": args.seam_width}
    default_case = (not args.quick and parameters ==
                    {"nx": NX, "ny": NY, "steps": STEPS, "stroke": STROKE,
                     "ell": ELL, "seam_width": SEAM_WIDTH})
    histories = {}
    tables, arrays, checks = {}, {}, {}
    for law in ("AT1", "AT2"):
        fields, response, diagnostics = simulate(law, **parameters, return_diagnostics=True)
        histories[law] = fields, response
        tips = np.asarray([front(field) for field in fields])
        print(f"{law}: {len(response)-1} accepted increments, "
              f"{diagnostics['rejected_attempts']} retries, final front {tips[-1]:.4f}", flush=True)
        if default_case and tips[-1] - tips[0] < 2 * args.ell:
            raise RuntimeError(f"{law} crack did not advance appreciably.")
        key = law.lower()
        tables[key + "_response"] = (["displacement", "reaction", "crack_front"],
                                     np.column_stack((response, tips)))
        tables[key + "_diagnostics"] = (diagnostics["history_columns"], diagnostics["history"])
        arrays[key + "_damage"] = fields
        arrays[key + "_displacement"] = response[:, 0]
        checks[law] = diagnostics
    arrays["x"] = np.linspace(0., LENGTH, parameters["nx"] + 1)
    arrays["y"] = np.linspace(0., HEIGHT, parameters["ny"] + 1)
    metadata = {**parameters, "length": LENGTH, "height": HEIGHT, "mu": MU,
                "gc": GC, "residual_stiffness": KAPPA, "seed": SEED,
                "quick": args.quick, "units": "dimensionless",
                "nodal_field_axes": ["load_state", "y", "x"],
                "field_coordinates": "x starts at the slit mouth. y starts at the lower edge "
                                     "of the reflected strip, with the seam at height/2.",
                "load_state": "Each law's displacement array starts at the zero-load seed "
                              "and then lists the accepted states of that law.",
                "scope": "Mode-III anti-plane shear in a weak seam",
                "baseline_extension_check": default_case}
    write_run(args.output, "fracture", metadata, tables, fields=arrays, diagnostics=checks)
    if not args.no_render:
        render(histories, output=args.output / "fracture.gif", ell=args.ell)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
