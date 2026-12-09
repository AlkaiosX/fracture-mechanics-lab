"""Hydrostatic compression and unloading of an idealised crushable foam."""
from pathlib import Path
import argparse

import numpy as np

from run_utils import add_common_arguments, write_run

BULK = 50.0       # Elastic bulk modulus (MPa).
YIELD = 0.4       # Initial hydrostatic yield pressure (MPa).
HARDENING = 2.0   # Increase in yield pressure per unit plastic volume strain (MPa).


def response(volume_strain, previous):
    """Return pressure (MPa) and plastic volume strain. Compression is positive."""
    # On the hydrostatic axis the compressive cap of an elliptical yield
    # surface reduces to p = YIELD + HARDENING * plastic_strain.
    trial = BULK * (volume_strain - previous)
    cap = YIELD + HARDENING * previous
    increment = max(trial - cap, 0.0) / (BULK + HARDENING)
    plastic = previous + increment
    return BULK * (volume_strain - plastic), plastic


def simulate():
    """Return loading/unloading history in strain, MPa and branch indices."""
    # Load to 4% volume compression and unload to zero external pressure.
    loading = np.linspace(0, .04, 81)
    plastic = 0.
    pressures, history = [], []
    for strain in loading:
        pressure, plastic = response(strain, plastic)
        pressures.append(pressure)
        history.append((strain, pressure, plastic, 0.))
    unloading = np.linspace(loading[-1], plastic, 31)
    recovery = [response(strain, plastic)[0] for strain in unloading]
    if abs(recovery[-1]) >= 1e-12:
        raise RuntimeError("Unloading did not return to zero pressure")
    history.extend((strain, pressure, plastic, 1.)
                   for strain, pressure in zip(unloading, recovery))
    return np.asarray(history)


def render(history, output_path=None):
    import matplotlib.pyplot as plt

    loading_rows = history[history[:, 3] == 0]
    unloading_rows = history[history[:, 3] == 1]
    loading, pressures = loading_rows[:, 0], loading_rows[:, 1]
    unloading, recovery = unloading_rows[:, 0], unloading_rows[:, 1]
    plastic = history[-1, 2]

    # The intercept of the unloading branch gives the permanent compaction.
    fig, ax = plt.subplots(figsize=(6.2, 3.4), layout="constrained")
    ax.plot(100 * loading, pressures, color="#156e73", lw=2.5, label="Loading")
    ax.plot(100 * unloading, recovery, "--", color="#b55429", lw=2, label="Unloading")
    ax.scatter(100 * plastic, 0, color="#b55429", zorder=3)
    ax.annotate(f"{100 * plastic:.2f}% permanent compaction", (100 * plastic, 0),
                xytext=(-8, 12), textcoords="offset points", ha="right")
    ax.set(xlabel="Volume compression (%)", ylabel="Pressure (MPa)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    destination = Path(output_path) if output_path is not None else Path(__file__).parent / "figures" / "foam.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, default_output="results/foam")
    args = parser.parse_args(argv)
    history = simulate()
    output = write_run(
        args.output, "foam",
        {"bulk_modulus_MPa": BULK, "yield_pressure_MPa": YIELD,
         "hardening_MPa": HARDENING, "maximum_volume_compression": .04,
         "loading_states": 81, "unloading_states": 31,
         "sign_convention": "compression positive", "branch_codes": {"loading": 0, "unloading": 1}},
        {"response": (["volume_strain", "pressure_MPa", "plastic_volume_strain", "branch"], history)},
        diagnostics={"final_pressure_MPa": float(history[-1, 1]),
                     "permanent_volume_compaction": float(history[-1, 2]),
                     "peak_pressure_MPa": float(history[:, 1].max())})
    if not args.no_render:
        render(history, output / "foam.png")
    print(f"Results saved to {output}")


if __name__ == "__main__":
    main()
