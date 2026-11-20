"""Dimensionless 2D anti-plane shear fracture under displacement control."""
from pathlib import Path

import firedrake as fd
import numpy as np

LENGTH, HEIGHT = 3., 1.2   # Strip dimensions in the chosen length unit.
NX, NY = 90, 36            # Rectangles across and through the strip, split into triangles.
ELL = .075                 # Diffuse crack length scale (same unit as LENGTH).
MU = 1.                    # Shear modulus in normalised stress units.
GC = .01                   # Fracture energy in stress times length units.
KAPPA = 1e-5               # Residual fraction of shear stiffness at full damage.
SEED = .55                 # Initial edge slit length from the left boundary.
STROKE = 1.375               # Final relative out-of-plane motion of the grips.
STEPS = 88                 # Equal increments from the unloaded state.

def simulate(law):
    """Alternately solve shear equilibrium and bounded damage at each load."""
    weight, power = {"AT1": (3 / 8, 1), "AT2": (1 / 2, 2)}[law]
    mesh = fd.RectangleMesh(NX, NY // 2, LENGTH, HEIGHT / 2)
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
    profile = (fd.exp(-distance / ELL) if law == "AT2" else
               fd.max_value(1 - distance / (2 * ELL), 0.)**2)
    d = fd.Function(space).interpolate(profile)
    lower = fd.Function(space).assign(d)
    upper = fd.Function(space).assign(1.)
    u = fd.Function(space)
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
    toughness = GC * (1 + 3 * (1 - fd.exp(-(mid / (2 * ELL))**2)))
    crack = weight * toughness * (d**power / ELL + ELL * fd.inner(fd.grad(d), fd.grad(d)))
    residual = fd.derivative((g * elastic + crack) * fd.dx, d, test)
    damage = fd.NonlinearVariationalSolver(
        fd.NonlinearVariationalProblem(residual, d, J=fd.derivative(residual, d)),
        solver_parameters={**linear, "snes_type": "vinewtonrsls", "snes_atol": 1e-11})

    # Sample on the nodal grid. Read the front from the connected d >= 0.8
    # segment on the midline, starting at the slit mouth.
    coords = np.column_stack([fd.Function(space).interpolate(c).dat.data_ro for c in (x, mid)])
    ordering = np.lexsort((coords[:, 0], coords[:, 1]))
    def snapshot():
        half = d.dat.data_ro[ordering].reshape(NY // 2 + 1, NX + 1)
        return np.vstack((half[:0:-1], half))
    # With two uniformly displaced grips, the upper reaction per thickness
    # and the relative grip displacement are work-conjugate for the full strip.
    residual_u = MU * g * fd.inner(fd.grad(u), fd.grad(test)) * fd.dx
    fields = [snapshot()]
    response = [(0., 0.)]
    for travel in np.linspace(0., STROKE, STEPS+1)[1:]:
        grip.assign(travel/2)
        for iteration in range(1000):
            old = d.dat.data_ro.copy()
            mechanics.solve()
            damage.solve(bounds=(lower, upper))
            if np.max(np.abs(d.dat.data_ro - old)) < 1e-4:
                break
        else:
            raise RuntimeError(f"{law} failed to settle at grip displacement {travel:.3f}")
        field = snapshot()
        if not np.isfinite(field).all() or np.min(field-fields[-1]) < -1e-8 or field.max() > 1+1e-8:
            raise RuntimeError("Invalid damage field")
        # Read the force vector before Dirichlet elimination. Retain the
        # upper grip reaction after checking balance with the symmetry plane.
        mechanics.solve()
        reaction = fd.assemble(residual_u).dat.data_ro
        upper_force = float(reaction[top.nodes].sum())
        symmetry_force = float(reaction[symmetry.nodes].sum())
        if not np.isfinite([upper_force, symmetry_force]).all() or abs(upper_force + symmetry_force) > 1e-8:
            raise RuntimeError("Nonfinite or unbalanced grip reactions")
        response.append((travel, upper_force))
        fields.append(field)
        lower.assign(d)
    return np.asarray(fields), np.asarray(response)


def front(field):
    below = np.flatnonzero(field[NY // 2] < .8)
    tip_index = below[0] - 1 if below.size else NX
    return tip_index * LENGTH / NX


def uniform_shear(law, strain):
    """Homogeneous material reference under monotonically increasing shear.

    At constant damage the gradient term vanishes. Minimising the local
    energy over 0 <= d <= 1 gives these two exact stress–strain curves.
    Use the seam toughness for this independent material-point example.
    """
    drive = (1 - KAPPA) * MU * strain**2
    if law == "AT1":
        onset = 3 * GC / (8 * ELL)
        damage = 1 - onset / np.maximum(drive, onset)
    elif law == "AT2":
        damage = drive / (drive + GC / ELL)
    else:
        raise ValueError("Choose AT1 or AT2.")
    return (KAPPA + (1 - KAPPA) * (1 - damage)**2) * MU * strain


def render(histories):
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
    strain = np.linspace(0., 4 * np.sqrt(GC / (MU * ELL)), 401)
    chart.set(title="Reaction force vs displacement",
              xlabel="Relative grip displacement",
              ylabel="Upper grip reaction per unit thickness")
    chart.grid(alpha=.2)
    curves, markers = [], []
    images, titles = [], []
    for ax, (law, (fields, response)), color, marker in zip(
            axes, histories.items(), ("#146578", "#a54627"), ("o", "s")):
        reference.plot(strain, uniform_shear(law, strain), color=color, lw=2, label=law)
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
        image = ax.imshow(fields[0], origin="lower", extent=(-LENGTH/(2*NX),
                          LENGTH+LENGTH/(2*NX), -HEIGHT/(2*NY), HEIGHT+HEIGHT/(2*NY)),
                          cmap="magma", vmin=0, vmax=1, interpolation="nearest")
        ax.set(xlim=(0,LENGTH), ylim=(0,HEIGHT), ylabel="y")
        images.append(image)
        titles.append(ax.set_title(law, loc="left"))
    chart.autoscale_view()
    chart.legend(frameon=False, fontsize=9)
    reference.legend(frameon=False, fontsize=9)
    axes[-1].set_xlabel("x")
    fig.colorbar(images[0], ax=axes, label="Damage", shrink=.75)
    def draw(i):
        for (law, (fields, response)), image, title, curve, point in zip(
                histories.items(), images, titles, curves, markers):
            curve.set_data(response[:i+1, 0], response[:i+1, 1])
            point.set_data([response[i, 0]], [response[i, 1]])
            image.set_data(fields[i])
            title.set_text(f"{law}   |   {'Initial slit' if i == 0 else f'Load step {i:02d}'}"
                           f"   |   Front x = {front(fields[i]):.2f}")
    frames = list(range(len(next(iter(histories.values()))[0])))
    anim = FuncAnimation(fig, draw, frames=frames + [frames[-1]] * 4)
    anim.save(Path(__file__).parent / "figures" / "fracture.gif", writer=PillowWriter(fps=8))
    plt.close(fig)


if __name__ == "__main__":
    histories = {}
    for law in ("AT1", "AT2"):
        histories[law] = simulate(law)
        tips = [front(field) for field in histories[law][0]]
        print(law, "front positions:", np.round(tips, 3), flush=True)
        if tips[-1] - tips[0] < 2 * ELL:
            raise RuntimeError(f"{law} crack did not advance appreciably.")
    render(histories)
