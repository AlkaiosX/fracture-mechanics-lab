"""Plane-strain AT1 and AT2 benchmarks for an edge-seeded square under opening or sliding."""
import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator

from inplane_solver import MAX_ITERATIONS, solve
from run_utils import add_common_arguments, new_run_directory, positive_float, positive_int, write_run


GAUGE_X_MM = .25
GAUGE_Y_MM = (.45, .55)
FRONT_THRESHOLD = .8
LOAD_COMPONENT = {"I": 1, "II": 0}
DEFAULT_STROKE_MM = {"I": .009, "II": .018}


def gauge_motion(x_mm, y_mm, displacement_mm):
    """Upper minus lower displacement across the seed, in Cartesian (sliding, opening) order."""
    # Q1 interpolation keeps the physical endpoints fixed when mesh density changes.
    by_node = displacement_mm.transpose(1, 2, 0, 3)
    sample = RegularGridInterpolator((y_mm, x_mm), by_node)
    lower, upper = sample([(y, GAUGE_X_MM) for y in GAUGE_Y_MM])
    return upper - lower


def connected_front_x(x_mm, y_mm, damage):
    """Maximum x of the eight-neighbour d >= 0.8 component at the seed mouth."""
    row = np.argmin(np.abs(y_mm - .5))
    components, _ = ndimage.label(damage >= FRONT_THRESHOLD, structure=np.ones((3, 3)))
    mouth = components[row, 0]
    if mouth == 0:
        return 0.
    columns = np.flatnonzero(np.any(components == mouth, axis=0))
    return float(x_mm[columns[-1]])


def response_table(mode, run):
    top, bottom = run["top_reaction_n"], run["bottom_reaction_n"]
    motion = gauge_motion(run["x_mm"], run["y_mm"], run["displacement_mm"])
    columns = {
        "travel_mm": run["travel_mm"], "reaction_n": top[:, LOAD_COMPONENT[mode]],
        "top_rx_n": top[:, 0], "top_ry_n": top[:, 1],
        "bottom_rx_n": bottom[:, 0], "bottom_ry_n": bottom[:, 1],
        "force_imbalance_n": np.max(np.abs(top + bottom), axis=1),
        "opening_mm": motion[:, 1], "sliding_mm": motion[:, 0],
        "connected_front_x_mm": [connected_front_x(run["x_mm"], run["y_mm"], d)
                                 for d in run["damage"]],
    }
    for name in ("iterations", "equilibrium_residual", "projected_damage_residual",
                 "elastic_energy_nmm", "fracture_energy_nmm", "external_work_nmm"):
        columns[name] = run[name]
    return list(columns), np.column_stack(list(columns.values()))


def render(mode, run, output):
    """Animate each accepted damage field alongside its measured grip reaction."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    fig, (plate, chart) = plt.subplots(1, 2, figsize=(8.6, 3.9), layout="constrained")
    damage, travel = run["damage"], run["travel_mm"]
    reactions = run["top_reaction_n"][:, LOAD_COMPONENT[mode]]
    field = plate.pcolormesh(run["x_mm"], run["y_mm"], damage[0], shading="nearest",
                             vmin=0., vmax=1., cmap="magma")
    plate.set(aspect="equal", xlim=(0., 1.), ylim=(0., 1.), xlabel="x (mm)", ylabel="y (mm)")
    fig.colorbar(field, ax=plate, label="Damage")
    chart.plot(travel, reactions, color="#17717a", alpha=.35)
    curve, = chart.plot([], [], color="#17717a", lw=2)
    marker, = chart.plot([], [], "o", color="#17717a")
    chart.set(xlabel="Top grip travel (mm)", ylabel="Top reaction along loading (N)",
              title=f"{run['parameters']['law']} · Mode {mode} {'opening' if mode == 'I' else 'in-plane sliding'}")
    chart.grid(alpha=.2)

    def draw(i):
        field.set_array(damage[i].ravel())
        plate.set_title(f"Grip travel {travel[i]:.5f} mm")
        curve.set_data(travel[:i+1], reactions[:i+1])
        marker.set_data([travel[i]], [reactions[i]])

    try:
        movie = FuncAnimation(fig, draw, frames=len(travel))
        movie.save(output, writer=PillowWriter(fps=8))
    finally:
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.set_defaults(output=None)
    parser.add_argument("--mode", required=True, choices=("I", "II"), help="I: opening, II: in-plane sliding")
    parser.add_argument("--law", choices=("AT1", "AT2"), default="AT2", help="Fracture law (default AT2)")
    parser.add_argument("--quick", action="store_true", help="Short low-load run on a coarse grid")
    parser.add_argument("--intact", action="store_true", help="Use the matched elastic plate with damage fixed at zero")
    parser.add_argument("--n", type=positive_int, help="Even number of elements per side (minimum 4)")
    parser.add_argument("--steps", type=positive_int, help="Number of nominal load increments")
    parser.add_argument("--max-stagger-iterations", type=positive_int, default=MAX_ITERATIONS,
                        help="Maximum staggered iterations per attempted increment (default %(default)s)")
    parser.add_argument("--stroke", type=positive_float, help="Final top-grip travel in mm")
    parser.add_argument("--ell", type=positive_float, default=.04, help="Phase-field length scale in mm (default 0.04)")
    args = parser.parse_args(argv)
    n = args.n if args.n is not None else (16 if args.quick else 64)
    if n < 4 or n % 2:
        parser.error("--n must be even and at least 4 to resolve the midline seed")
    steps = args.steps if args.steps is not None else (2 if args.quick else 60)
    stroke = args.stroke if args.stroke is not None else (.0002 if args.quick else DEFAULT_STROKE_MM[args.mode])
    output = args.output
    if output is None:
        name = f"mode_{args.mode.lower()}" + ("_at1" if args.law == "AT1" else "")
        if args.intact:
            name += "_intact"
        try:
            output = new_run_directory(Path("results") / name)
        except argparse.ArgumentTypeError as error:
            parser.error(str(error))

    run = solve(args.mode, law=args.law, n=n, steps=steps, stroke=stroke, ell=args.ell, intact=args.intact,
                max_stagger_iterations=args.max_stagger_iterations)
    parameters = {
        **run["parameters"], "quick": args.quick, "element_edge_mm": 1. / n,
        "h_over_ell": 1. / (n * args.ell),
        "nodal_field_axes": ["load_state", "y_mm", "x_mm"],
        "displacement_components": ["x", "y"],
        "reaction_component": ("x", "y")[LOAD_COMPONENT[args.mode]],
        "force_imbalance_norm": "Maximum absolute component of top plus bottom reaction, N",
        "gauge_x_mm": GAUGE_X_MM, "gauge_y_mm": GAUGE_Y_MM,
        "gauge_measurement": "Upper minus lower Q1 displacement. Opening is y and sliding is x.",
        "front_threshold": FRONT_THRESHOLD,
        "front_measurement": "Maximum x of the eight-neighbour nodal component connected to the left seed mouth, zero if absent.",
    }
    fields = {name: run[name] for name in ("x_mm", "y_mm", "travel_mm", "damage", "displacement_mm", "seed_damage")}
    write_run(output, "inplane_fracture", parameters, {"response": response_table(args.mode, run)},
              fields=fields, diagnostics=run["diagnostics"])
    if not args.no_render:
        render(args.mode, run, output / f"mode_{args.mode.lower()}.gif")
    print(f"{args.law} Mode {args.mode}: {len(run['travel_mm'])-1} accepted increments. Results saved to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
