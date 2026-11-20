"""Plane-strain compression of a crushable-foam block. Units are mm, MPa and N."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

WIDTH, HEIGHT = 12., 10.    # Specimen width and initial platen separation (mm).
THICKNESS = 1.              # Out-of-plane thickness used to report force (mm).
E, NU = 40., .16            # Young's modulus (MPa) and Poisson ratio.
YIELD = .42                 # Initial uniaxial yield strength outside the weak band (MPa).
HARDENING = 5.              # Increase in strength per equivalent plastic strain (MPa).
DAMAGE_START = .004        # Averaged equivalent plastic strain at damage onset.
DAMAGE_RATE = 38.          # Damage growth rate per unit equivalent plastic strain.
DAMAGE_LIMIT = .75         # Maximum fraction of effective stress lost.
AVERAGING_LENGTH = 2.0     # Gaussian standard deviation in the reference plane (mm).
STROKE = .35                # Maximum downward platen travel (mm).

# Kelvin notation uses [xx, yy, zz, sqrt(2)*xy], preserving tensor inner products.
TRACE = np.array([1., 1., 1., 0.])
C = E / (1 + NU) * (np.eye(4) + NU / (1 - 2 * NU) * np.outer(TRACE, TRACE))


@dataclass
class Frame:
    travel: float          # Downward platen travel (mm).
    force: float           # Compressive upper-platen reaction (N).
    nodes: np.ndarray      # Current nodal coordinates (mm).
    damage: np.ndarray     # Element-wise fraction of effective stress lost.
    probe_strain: float    # Compressive axial strain in the marked triangle.
    probe_stress: float    # Compressive axial Cauchy stress there (MPa).
    max_plastic: float     # Used to identify the onset of yielding.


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
    # Average the accumulated strain over a physical neighbourhood. The cells
    # have equal areas. Row normalisation preserves uniform fields at free edges.
    centres = np.column_stack((x, y))
    probe = np.argmin((x - WIDTH/2)**2 + (y - HEIGHT/2)**2)
    tree = cKDTree(centres)
    distances = tree.sparse_distance_matrix(tree, 3 * AVERAGING_LENGTH, output_type="coo_matrix")
    distances.data = np.exp(-.5 * (distances.data / AVERAGING_LENGTH)**2)
    average = distances.tocsr()
    average = average.multiply(1 / average.sum(axis=1).A).tocsr()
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
        previous_travel = frames[-1].travel if frames else 0.
        axial_increment = (travel - previous_travel) / HEIGHT
        u[1::2] -= axial_increment * nodes[:, 1]
        u[::2] += NU / (1 - NU) * axial_increment * nodes[:, 0]
        u[top] = -travel
        for iteration in range(150):
            strain = np.einsum("eij,ej->ei", B, u[dofs])
            stress, tangent, candidate, next_k = material(strain, plastic, k, strength)
            # Each iterate starts from the last accepted plastic history. Its
            # nonlocal damage reduces the stress used to enforce equilibrium.
            # Freeze damage in the iteration matrix and update it on every pass.
            excess = np.maximum(average @ next_k - DAMAGE_START, 0.)
            damage = -DAMAGE_LIMIT * np.expm1(-DAMAGE_RATE * excess)
            stress *= (1 - damage[:, None])
            tangent *= (1 - damage[:, None, None])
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
        if frames and np.any(damage < frames[-1].damage - 1e-12):
            raise RuntimeError("Damage decreased on the accepted loading path")
        frames.append(Frame(travel, reaction, nodes + u.reshape(-1, 2), damage,
                            -strain[probe, 1], -stress[probe, 1], float(np.max(k))))
    return cells, probe, frames


def render(cells, probe, frames):
    """Synchronise the material-point response and platen reaction with the damage map."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.collections import PolyCollection

    fig, (block, local, global_response) = plt.subplots(
        1, 3, figsize=(12.5, 4.1), layout="constrained")
    mesh = PolyCollection(frames[0].nodes[cells], cmap="magma", edgecolors="face")
    mesh.set_clim(0, 100 * max(f.damage.max() for f in frames))
    block.add_collection(mesh)
    fig.colorbar(mesh, ax=block, orientation="horizontal", shrink=.84,
                 label="Stiffness lost to damage (%)")
    block.set(xlim=(-1, WIDTH+1), ylim=(-.6, HEIGHT+.6), aspect="equal",
              xlabel="Width (mm)", ylabel="Height (mm)", title="Damage in the foam")
    block.plot([-.6, WIDTH+.6], [0, 0], color="slategray", lw=4)
    platen, = block.plot([], [], color="slategray", lw=4)
    probe_dot, = block.plot([], [], "o", mfc="none", mec="#59e6f0", mew=1.6, ms=8)

    # Plot the complete solved paths faintly for orientation. Each coloured
    # trace ends at the current load step. The ring on the specimen follows
    # the same triangle for the full material stress–strain history.
    paths = [
        (local, [100*f.probe_strain for f in frames], [f.probe_stress for f in frames],
         "Material at the ring", "Axial compression (%)", "Axial stress (MPa)"),
        (global_response, [f.travel for f in frames], [f.force for f in frames],
         "Reaction force vs displacement", "Platen displacement (mm)", "Reaction force (N)"),
    ]
    traces = []
    for ax, x, y, title, xlabel, ylabel in paths:
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel, ylim=(0, max(y)*1.2))
        ax.grid(alpha=.18)
        ax.plot(x, y, color="#bccbd1", lw=2)
        peak = np.argmax(y)
        ax.annotate("Peak", (x[peak], y[peak]), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=9)
        line, = ax.plot([], [], color="#166675", lw=2.5)
        marker, = ax.plot([], [], "o", color="#166675")
        traces.append((line, marker, x, y))

    peak_step = np.argmax([f.force for f in frames])
    status = fig.suptitle("Elastic loading")
    def draw(i):
        f = frames[i]
        mesh.set_verts(f.nodes[cells])
        mesh.set_array(100 * f.damage)
        point = f.nodes[cells[probe]].mean(axis=0)
        probe_dot.set_data([point[0]], [point[1]])
        platen.set_data([-.6, WIDTH+.6], [HEIGHT-f.travel]*2)
        for line, marker, x, y in traces:
            line.set_data(x[:i+1], y[:i+1])
            marker.set_data([x[i]], [y[i]])
        if f.max_plastic == 0:
            stage = "Elastic loading"
        elif i < peak_step:
            stage = "Progressive yielding"
        elif i == peak_step:
            stage = "Peak platen reaction"
        else:
            stage = "Post-peak softening"
        status.set_text(f"{stage}   |   Platen displacement {f.travel:.3f} mm")
    anim = FuncAnimation(fig, draw, frames=list(range(len(frames))) + [len(frames)-1]*6)
    anim.save(Path(__file__).parent / "figures" / "foam_2d.gif", writer=PillowWriter(fps=5))
    plt.close(fig)


if __name__ == "__main__":
    cells, probe, frames = compress()
    render(cells, probe, frames)
    peak = max(frames, key=lambda f: f.force)
    print(f"Peak reaction: {peak.force:.5f} N at {peak.travel:.4f} mm")
    print(f"Final reaction: {frames[-1].force:.5f} N at {frames[-1].travel:.3f} mm")
