"""Hydrostatic compression and unloading of an idealised crushable foam."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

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


def main():
    # Load to 4% volume compression and unload to zero external pressure.
    loading = np.linspace(0, .04, 81)
    plastic = 0.
    pressures = []
    for strain in loading:
        pressure, plastic = response(strain, plastic)
        pressures.append(pressure)
    unloading = np.linspace(loading[-1], plastic, 31)
    recovery = [response(strain, plastic)[0] for strain in unloading]
    assert abs(recovery[-1]) < 1e-12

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
    fig.savefig(Path(__file__).parent / "figures" / "foam.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
