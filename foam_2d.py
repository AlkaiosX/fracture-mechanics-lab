"""Plane-strain compression of a crushable-foam block. Units are mm, MPa and N."""
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

WIDTH, HEIGHT = 12., 10.    # Specimen width and initial platen separation (mm).
THICKNESS = 1.              # Out-of-plane thickness used to report force (mm).
E, NU = 40., .16            # Young's modulus (MPa) and Poisson ratio.
YIELD = .42                 # Initial uniaxial yield strength outside the weak band (MPa).
HARDENING = 5.              # Increase in strength per equivalent plastic strain (MPa).
STROKE = .35                # Maximum downward platen travel (mm).

# Kelvin notation uses [xx, yy, zz, sqrt(2)*xy], preserving tensor inner products.
TRACE = np.array([1., 1., 1., 0.])
C = E / (1 + NU) * (np.eye(4) + NU / (1 - 2 * NU) * np.outer(TRACE, TRACE))


def material(strain, previous_plastic, previous_k, initial_yield):
    """Return stress, consistent tangent and candidate plastic history per element."""
    # Use an associated pressure-sensitive ellipse with equivalent stress
    # r² = E * sigma : compliance : sigma. This choice gives a radial return
    # and includes irreversible volume change when hydrostatic pressure acts.
    elastic = strain - previous_plastic
    trial = elastic @ C.T
    radius = np.sqrt(np.maximum(E * (trial * elastic).sum(axis=1), 0.))
    strength = initial_yield + HARDENING * previous_k
    increment = np.maximum(radius - strength, 0.) / (E + HARDENING)
    active = increment > 0.
    safe = np.where(active, radius, 1.)
    reduction = E * increment / safe
    stress = (1 - reduction[:, None]) * trial
    plastic = previous_plastic + reduction[:, None] * elastic

    # Differentiate the return at fixed previous history for global equilibrium.
    slope = np.where(active, E**2 / (E + HARDENING) * strength / safe**3, 0.)
    tangent = ((1 - reduction[:, None, None]) * C
               - slope[:, None, None] * trial[:, :, None] * trial[:, None, :])
    return stress, tangent, plastic, previous_k + increment


def geometry(nx, ny):
    """Split each rectangular grid cell into two linear triangles."""
    xx, yy = np.meshgrid(np.linspace(0, WIDTH, nx + 1), np.linspace(0, HEIGHT, ny + 1))
    nodes = np.column_stack((xx.ravel(), yy.ravel()))
    i = np.arange(len(nodes)).reshape(xx.shape)[:-1, :-1].ravel()
    cells = np.vstack((np.column_stack((i, i+1, i+nx+2)),
                       np.column_stack((i, i+nx+2, i+nx+1))))
    vertices = nodes[cells]
    # Gradients of the three linear shape functions and strain-displacement map.
    basis = np.concatenate((np.ones((*cells.shape, 1)), vertices), axis=2)
    gradients = np.linalg.inv(basis)[:, 1:, :]
    B = np.zeros((len(cells), 4, 6))
    B[:, 0, ::2] = gradients[:, 0]
    B[:, 1, 1::2] = gradients[:, 1]
    B[:, 3, ::2] = gradients[:, 1] / np.sqrt(2)
    B[:, 3, 1::2] = gradients[:, 0] / np.sqrt(2)
    dofs = (2 * cells[:, :, None] + np.arange(2)).reshape(-1, 6)
    return nodes, cells, B, dofs


def compress(nx=24, ny=20):
    nodes, cells, B, dofs = geometry(nx, ny)
    volume = WIDTH * HEIGHT * THICKNESS / len(cells)
    x, y = nodes[cells].mean(axis=1).T
    # An illustrative band yields earlier. All elements have the same elastic stiffness.
    strength = YIELD * (1 - .4 * np.exp(-((y - HEIGHT/2 - .25*(x-WIDTH/2)) / 1.)**2))
    bottom = 2 * np.flatnonzero(nodes[:, 1] == 0) + 1
    top = 2 * np.flatnonzero(nodes[:, 1] == HEIGHT) + 1
    # Vertical platen motion is prescribed. Both platens allow lateral slip,
    # and one horizontal pin removes rigid translation.
    u = np.zeros(2 * len(nodes))
    free = np.setdiff1d(np.arange(len(u)), np.r_[bottom, top, 0])
    rows = np.broadcast_to(dofs[:, :, None], (len(cells), 6, 6)).ravel()
    cols = np.broadcast_to(dofs[:, None, :], (len(cells), 6, 6)).ravel()
    plastic = np.zeros((len(cells), 4))
    k = np.zeros(len(cells))
    frames = []
    for travel in np.linspace(0, STROKE, 29):
        # Lift the platen increment through the block. The uniform elastic
        # solution is a good predictor and avoids a spurious top-row strain.
        previous_travel = frames[-1][0] if frames else 0.
        axial_increment = (travel - previous_travel) / HEIGHT
        u[1::2] -= axial_increment * nodes[:, 1]
        u[::2] += NU / (1 - NU) * axial_increment * nodes[:, 0]
        u[top] = -travel
        for iteration in range(30):
            strain = np.einsum("eij,ej->ei", B, u[dofs])
            stress, tangent, candidate, next_k = material(strain, plastic, k, strength)
            local = volume * np.einsum("eij,ei->ej", B, stress)
            force = np.bincount(dofs.ravel(), local.ravel(), minlength=len(u))
            if np.linalg.norm(force[free], np.inf) < 1e-9:
                break
            stiffness = volume * (B.transpose(0, 2, 1) @ tangent @ B)
            matrix = coo_matrix((stiffness.ravel(), (rows, cols)), shape=(len(u), len(u))).tocsr()
            u[free] -= spsolve(matrix[free][:, free], force[free])
        else:
            raise RuntimeError(f"Equilibrium failed at displacement {travel} mm")

        # Commit only equilibrated states. The top reaction is positive in
        # compression and must match the bottom support force in magnitude.
        reaction = -force[top].sum()
        if not np.isclose(reaction, force[bottom].sum(), atol=1e-7, rtol=1e-7):
            raise RuntimeError("Unbalanced platen reactions")
        # Before first yield the plane-strain free-sided rectangle admits an
        # exact uniform axial solution. Check the reaction and sign against it.
        if travel > 0 and not np.any(next_k):
            elastic_force = E / (1 - NU**2) * travel / HEIGHT * WIDTH * THICKNESS
            if not np.isclose(reaction, elastic_force, rtol=1e-8):
                raise RuntimeError("Elastic platen reaction failed the uniform-block check")
        plastic, k = candidate, next_k
        compaction = -plastic @ TRACE
        frames.append((travel, reaction, nodes + u.reshape(-1, 2), compaction))
    return cells, frames


def render(cells, frames):
    """Plot actual deformed geometry, plastic compaction and platen reaction."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.collections import PolyCollection

    fig, (block, chart) = plt.subplots(1, 2, figsize=(9, 4.2), layout="constrained")
    travel, force = np.array([(f[0], f[1]) for f in frames]).T
    vmax = max(np.max(f[3]) for f in frames) * 100
    mesh = PolyCollection(frames[0][2][cells], cmap="magma", edgecolors="face")
    mesh.set_clim(0, vmax)
    block.add_collection(mesh)
    fig.colorbar(mesh, ax=block, orientation="horizontal", shrink=.78,
                 label="Plastic volume compaction (%)")
    block.set(xlim=(-1, WIDTH+1), ylim=(-.6, HEIGHT+.6), aspect="equal",
              xlabel="Width (mm)", ylabel="Height (mm)", title="Foam between sliding platens")
    block.plot([-.6, WIDTH+.6], [0, 0], color="slategray", lw=4)
    platen, = block.plot([], [], color="slategray", lw=4)
    chart.set(xlim=(-.015, STROKE*1.06), ylim=(-.15, force.max()*1.12),
              xlabel="Downward platen displacement (mm)", ylabel="Compressive reaction force (N)",
              title="Reaction force vs displacement")
    chart.grid(alpha=.2)
    curve, = chart.plot([], [], color="#166675", lw=2.5)
    marker, = chart.plot([], [], "o", color="#166675")
    def draw(i):
        mesh.set_verts(frames[i][2][cells])
        mesh.set_array(100 * frames[i][3])
        platen.set_data([-.6, WIDTH+.6], [HEIGHT-travel[i]]*2)
        curve.set_data(travel[:i+1], force[:i+1])
        marker.set_data([travel[i]], [force[i]])
    anim = FuncAnimation(fig, draw, frames=list(range(len(frames))) + [len(frames)-1]*4)
    anim.save(Path(__file__).parent / "figures" / "foam_2d.gif", writer=PillowWriter(fps=6))
    plt.close(fig)


if __name__ == "__main__":
    cells, frames = compress()
    render(cells, frames)
    print(f"Final platen reaction: {frames[-1][1]:.5f} N at {frames[-1][0]:.3f} mm")
