"""Fluid injection into a pre-cracked poroelastic panel. Units: mm, MPa, s."""
from pathlib import Path

import firedrake as fd
import numpy as np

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


def run():
    """Solve displacement, pore pressure and irreversible damage on a quarter mesh."""
    mesh = fd.RectangleMesh(NX, NY, X, Y, quadrilateral=True)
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
    operator = (g * fd.inner(stress(u), strain(v)) - BIOT*p*fd.div(v)
                + (STORAGE*p + BIOT*fd.div(u))*q
                + DT*mobility*fd.dot(fd.grad(p), fd.grad(q))) * dx
    load = (STORAGE*p0 + BIOT*fd.div(u0) + DT*source)*q*dx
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
    energy = (g*drive + .5*GC*(damage**2/ELL +
              ELL*fd.inner(fd.grad(damage), fd.grad(damage)))) * dx
    residual = fd.derivative(energy, damage, fd.TestFunction(scalar))
    phase = fd.NonlinearVariationalSolver(
        fd.NonlinearVariationalProblem(residual, damage, J=fd.derivative(residual, damage)),
        solver_parameters={**direct, "snes_type": "vinewtonrsls", "snes_atol": 1e-11})

    # Record aligned nodal fields for the animation. Front = furthest point
    # in the connected d >= 0.8 interval adjoining the inlet on the midline.
    coords = np.column_stack([fd.Function(scalar).interpolate(c).dat.data_ro for c in (x,y)])
    order = np.lexsort((coords[:,0], coords[:,1]))
    def grid(field):
        return field.dat.data_ro[order].reshape(NY+1, NX+1).copy()
    fields, pressures = [grid(damage)], [grid(pressure)]
    max_balance_error = 0.
    for step in range(1, STEPS+1):
        for iteration in range(160):
            old = damage.dat.data_ro.copy()
            coupled.solve()
            phase.solve(bounds=(lower, upper))
            if np.max(np.abs(damage.dat.data_ro - old)) < 1e-5:
                break
        else:
            raise RuntimeError(f"Staggered iteration failed at step {step}")
        coupled.solve()
        total = 4*float(fd.assemble((STORAGE*pressure + BIOT*fd.div(displacement))*dx))
        max_balance_error = max(max_balance_error, abs(total - step*DT*RATE))
        if not np.isclose(total, step*DT*RATE, atol=1e-9, rtol=1e-7):
            raise RuntimeError(f"Fluid balance failed at step {step}")
        current, pore = grid(damage), grid(pressure)
        if (not np.isfinite(current).all() or not np.isfinite(pore).all()
                or (current-fields[-1]).min() < -1e-8 or current.max() > 1+1e-8):
            raise RuntimeError(f"Inadmissible solution at step {step}")
        fields.append(current)
        pressures.append(pore)
        lower.assign(damage)
        previous.assign(state)
        if step % 5 == 0:
            print(f"Step {step:2d}: inlet {pore[0,0]:.4f} MPa, front {front(current):.3f} mm", flush=True)
    print(f"Maximum fluid balance error: {max_balance_error:.3e} mm²", flush=True)
    return np.asarray(fields), np.asarray(pressures)


def front(field):
    below = np.flatnonzero(field[0] < .8)
    return (below[0]-1 if below.size else NX) * X / NX


def render(fields, pressures):
    """Show co-located pressure and damage together with inlet and tip histories."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.colors import Normalize, TwoSlopeNorm

    def reflect(quarter):
        half = np.concatenate((quarter[:, :0:-1], quarter), axis=1)
        return np.concatenate((half[:0:-1], half), axis=0)

    times = DT * np.arange(len(fields))
    inlet = pressures[:, 0, 0]
    lengths = np.array([front(d) for d in fields])
    if lengths[-1] <= lengths[0] + ELL:
        raise RuntimeError("No resolved central crack extension on this run")
    if lengths[-1] >= X:
        raise RuntimeError("Crack reached the edge of the panel")

    fig = plt.figure(figsize=(10.4, 5.6), layout="constrained")
    gs = fig.add_gridspec(2, 3, width_ratios=(1.4, .045, 1))
    maps = [fig.add_subplot(gs[i, 0]) for i in range(2)]
    histories = [fig.add_subplot(gs[i, 2]) for i in range(2)]
    xx = np.linspace(-X, X, 2*NX+1)
    yy = np.linspace(-Y, Y, 2*NY+1)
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
    animation.save(Path(__file__).parent / "figures" / "hydraulic_fracture.gif",
                   writer=PillowWriter(fps=6))
    plt.close(fig)


if __name__ == "__main__":
    render(*run())
