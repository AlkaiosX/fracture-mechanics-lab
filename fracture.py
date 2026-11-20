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
    fields = [snapshot()]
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
        fields.append(field)
        lower.assign(d)
    return np.asarray(fields)


def front(field):
    below = np.flatnonzero(field[NY // 2] < .8)
    tip_index = below[0] - 1 if below.size else NX
    return tip_index * LENGTH / NX


def render(histories):
    """Export a README animation of the actual load steps for both laws."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    fig, axes = plt.subplots(2, 1, figsize=(6.3, 5.5), layout="constrained")
    images, titles = [], []
    for ax, (law, fields) in zip(axes, histories.items()):
        image = ax.imshow(fields[0], origin="lower", extent=(-LENGTH/(2*NX),
                          LENGTH+LENGTH/(2*NX), -HEIGHT/(2*NY), HEIGHT+HEIGHT/(2*NY)),
                          cmap="magma", vmin=0, vmax=1, interpolation="nearest")
        ax.set(xlim=(0,LENGTH), ylim=(0,HEIGHT), ylabel="y")
        images.append(image)
        titles.append(ax.set_title(law, loc="left"))
    axes[-1].set_xlabel("x")
    fig.colorbar(images[0], ax=axes, label="Damage", shrink=.75)
    def draw(i):
        for (law, fields), image, title in zip(histories.items(), images, titles):
            image.set_data(fields[i])
            title.set_text(f"{law}   |   {'Initial slit' if i == 0 else f'Load step {i:02d}'}"
                           f"   |   Front x = {front(fields[i]):.2f}")
    frames = list(range(len(next(iter(histories.values())))))
    anim = FuncAnimation(fig, draw, frames=frames + [frames[-1]] * 4)
    anim.save(Path(__file__).parent / "figures" / "fracture.gif", writer=PillowWriter(fps=4))
    plt.close(fig)


if __name__ == "__main__":
    histories = {}
    for law in ("AT1", "AT2"):
        histories[law] = simulate(law)
        tips = [front(field) for field in histories[law]]
        print(law, "front positions:", np.round(tips, 3), flush=True)
        if tips[-1] - tips[0] < 2 * ELL:
            raise RuntimeError(f"{law} crack did not advance appreciably.")
    render(histories)
