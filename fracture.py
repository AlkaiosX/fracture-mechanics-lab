"""Dimensionless 2D anti-plane shear fracture with a travelling boundary load."""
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
DRIVE = 1.6                # Applied stress intensity / sqrt(2 * MU * GC).
BC_WIDTH = .035            # Smoothing width for the boundary displacement jump.

def simulate(law):
    """Alternately solve shear equilibrium and bounded damage at each load."""
    weight, power = {"AT1": (3 / 8, 1), "AT2": (1 / 2, 2)}[law]
    mesh = fd.RectangleMesh(NX, NY, LENGTH, HEIGHT)
    if mesh.comm.size != 1:
        raise ValueError("Run this example in serial.")
    space = fd.FunctionSpace(mesh, "CG", 1)
    x, y = fd.SpatialCoordinate(mesh)
    mid = y - HEIGHT / 2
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

    # A moving, smoothed mode-III displacement field loads the outer edges.
    # Only its centre is prescribed. The crack tip is found from solved damage.
    centre = fd.Constant(SEED)
    ahead = x - centre
    radius = fd.sqrt(ahead**2 + mid**2)
    amplitude = 2 * DRIVE * np.sqrt(GC / (np.pi * MU))
    boundary = amplitude * fd.tanh(mid / BC_WIDTH) * fd.sqrt(
        fd.max_value(radius - ahead, 0.) / 2)
    bc = fd.DirichletBC(space, boundary, "on_boundary")
    stiffness = MU * g * fd.inner(fd.grad(trial), fd.grad(test)) * fd.dx
    zero = fd.Constant(0.) * test * fd.dx
    linear = {"ksp_type": "preonly", "pc_type": "lu"}
    mechanics = fd.LinearVariationalSolver(
        fd.LinearVariationalProblem(stiffness, zero, u, bcs=bc), solver_parameters=linear)

    # Minimise elastic plus fracture energy over lower <= d <= 1, with
    # natural zero-flux damage boundaries. Both laws use the same loading.
    elastic = .5 * MU * fd.inner(fd.grad(u), fd.grad(u))
    crack = weight * GC * (d**power / ELL + ELL * fd.inner(fd.grad(d), fd.grad(d)))
    residual = fd.derivative((g * elastic + crack) * fd.dx, d, test)
    damage = fd.NonlinearVariationalSolver(
        fd.NonlinearVariationalProblem(residual, d, J=fd.derivative(residual, d)),
        solver_parameters={**linear, "snes_type": "vinewtonrsls", "snes_atol": 1e-11})

    # Sample on the nodal grid. Read the front from the connected d >= 0.8
    # segment on the midline, starting at the slit mouth.
    coords = np.column_stack([fd.Function(space).interpolate(c).dat.data_ro for c in (x,y)])
    ordering = np.lexsort((coords[:, 0], coords[:, 1]))
    def snapshot():
        return d.dat.data_ro[ordering].reshape(NY + 1, NX + 1).copy()
    # Boundary nodal residuals are support forces per unit thickness. Sum the
    # upper half of the perimeter, including the top corners once. Split the
    # two mid-height boundary nodes equally between the upper and lower halves.
    nodes = np.asarray(bc.nodes)
    side = coords[nodes, 1] - HEIGHT / 2
    weights = np.where(np.isclose(side, 0.), .5, (side > 0.).astype(float))
    residual_u = MU * g * fd.inner(fd.grad(u), fd.grad(test)) * fd.dx
    left = np.isclose(coords[:, 0], 0.)
    top_left = left & np.isclose(coords[:, 1], HEIGHT)
    bottom_left = left & np.isclose(coords[:, 1], 0.)
    fields = [snapshot()]
    response = [(0., 0.)]  # Unloaded initial slit before applying the boundary field.
    for position in np.linspace(SEED, 2.15, 17):
        centre.assign(position)
        for iteration in range(250):
            old = d.dat.data_ro.copy()
            mechanics.solve()
            damage.solve(bounds=(lower, upper))
            if np.max(np.abs(d.dat.data_ro - old)) < 1e-4:
                break
        else:
            raise RuntimeError(f"{law} failed to settle at load centre {position:.2f}")
        field = snapshot()
        if not np.isfinite(field).all() or np.min(field-fields[-1]) < -1e-8 or field.max() > 1+1e-8:
            raise RuntimeError("Invalid damage field")
        # Re-equilibrate displacement with the accepted damage before measuring
        # reaction and the relative out-of-plane displacement at the slit end.
        mechanics.solve()
        reaction = fd.assemble(residual_u).dat.data_ro[nodes]
        upper_force = float(weights @ reaction)
        opening = float(u.dat.data_ro[top_left].item() - u.dat.data_ro[bottom_left].item())
        if (not np.isfinite([upper_force, opening]).all()
                or abs(reaction.sum()) > 1e-8 * max(1., abs(upper_force))):
            raise RuntimeError("Nonfinite response or unbalanced boundary reactions")
        response.append((opening, upper_force))
        fields.append(field)
        lower.assign(d)
    return np.asarray(fields), np.asarray(response)


def front(field):
    below = np.flatnonzero(field[NY // 2] < .8)
    tip_index = below[0] - 1 if below.size else NX
    return tip_index * LENGTH / NX


def render(histories):
    """Export a README animation of the actual load steps for both laws."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    fig = plt.figure(figsize=(10, 5.2), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1.45, 1))
    axes = [fig.add_subplot(grid[i, 0]) for i in range(2)]
    chart = fig.add_subplot(grid[:, 1])
    chart.set(title="Reaction force vs displacement",
              xlabel="Relative displacement at left corners",
              ylabel="Upper-half reaction force / thickness")
    chart.grid(alpha=.2)
    curves, markers = [], []
    images, titles = [], []
    for ax, (law, (fields, response)), color, marker in zip(
            axes, histories.items(), ("#146578", "#a54627"), ("o", "s")):
        # The first load is applied in one jump. Connect only solved loaded
        # states, since the intermediate path to that first load is unknown.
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
    chart.legend(frameon=False)
    axes[-1].set_xlabel("x")
    fig.colorbar(images[0], ax=axes, label="Damage", shrink=.75)
    def draw(i):
        for (law, (fields, response)), image, title, curve, point in zip(
                histories.items(), images, titles, curves, markers):
            curve.set_data(response[1:i+1, 0], response[1:i+1, 1])
            point.set_data([response[i, 0]], [response[i, 1]])
            image.set_data(fields[i])
            title.set_text(f"{law}   |   {'Initial slit' if i == 0 else f'Load step {i:02d}'}"
                           f"   |   Front x = {front(fields[i]):.2f}")
    frames = list(range(len(next(iter(histories.values()))[0])))
    anim = FuncAnimation(fig, draw, frames=frames + [frames[-1]] * 4)
    anim.save(Path(__file__).parent / "figures" / "fracture.gif", writer=PillowWriter(fps=4))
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
