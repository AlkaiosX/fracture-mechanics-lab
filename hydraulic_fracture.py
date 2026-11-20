"""Constant-rate injection into a plane-strain crack in the toughness limit."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

E = 24_000.0           # Young's modulus of the infinite elastic solid (MPa).
NU = 0.25              # Poisson's ratio (dimensionless).
TOUGHNESS = 30.0       # Mode I fracture toughness (MPa sqrt(mm)).
INITIAL_HALF = 25.0    # Length from the injection point to either tip at t=0 (mm).
RATE = 0.05            # Injection into both wings per unit depth (mm²/s).
DURATION = 60.0        # Duration of constant-rate injection (s).


def history():
    """Return time, injected area, half-length and net pressure in mm–MPa units."""
    modulus = E / (1 - NU**2)
    # At onset, K_I = p sqrt(pi a) reaches toughness for the initial slit.
    onset_pressure = TOUGHNESS / np.sqrt(np.pi * INITIAL_HALF)
    onset_area = 2 * np.pi * onset_pressure * INITIAL_HALF**2 / modulus
    onset_time = onset_area / RATE
    times = np.linspace(0, DURATION, 61)
    if 0 < onset_time < DURATION:
        times = np.unique(np.append(times, onset_time))
    area = RATE * times

    # Before onset the tips stay fixed. During growth, impose the toughness
    # criterion together with fluid volume = area under the opening profile.
    half_length = np.maximum(INITIAL_HALF, (modulus * area /
                             (2 * np.sqrt(np.pi) * TOUGHNESS))**(2/3))
    pressure = modulus * area / (2 * np.pi * half_length**2)
    return times, area, half_length, pressure, onset_time


def opening_profile(a, pressure):
    """Position (mm) and full crack opening (mm), sampled more densely near the tips."""
    angle = np.linspace(0, np.pi, 501)
    x = -a * np.cos(angle)
    opening = 4 * (1 - NU**2) * pressure * a / E * np.sin(angle)
    opening[[0, -1]] = 0.
    return x, opening


def render():
    times, areas, lengths, pressures, onset = history()
    profiles = [opening_profile(a, p) for a, p in zip(lengths, pressures)]
    # Integrate the plotted profiles independently and check the propagation
    # criterion at every growing state before writing the animation.
    for (x, width), area in zip(profiles, areas):
        stored = np.sum(np.diff(x) * (width[1:] + width[:-1]) / 2)
        if not np.isclose(stored, area, rtol=1e-5, atol=1e-12):
            raise ValueError("Crack opening and injected fluid volume disagree")
    intensity = pressures * np.sqrt(np.pi * lengths)
    if np.any(intensity > TOUGHNESS * (1+1e-10)) or not np.allclose(
            intensity[times >= onset], TOUGHNESS):
        raise ValueError("Fracture toughness criterion failed")

    fig = plt.figure(figsize=(9.5, 5.8), layout="constrained")
    grid = fig.add_gridspec(2, 2)
    crack = fig.add_subplot(grid[0, :])
    pressure_ax = fig.add_subplot(grid[1, 0])
    length_ax = fig.add_subplot(grid[1, 1])
    # Positions are in mm and vertical offsets in micrometres so the very
    # slender opening can be read. Both limits stay fixed during playback.
    span = 1.10 * lengths[-1]
    height = 0.65 * max(w.max() for _, w in profiles) * 1000
    crack.set(xlim=(-span, span), ylim=(-height, height),
              xlabel="Distance from inlet (mm)", ylabel="Face offset (µm)")
    crack.axhline(0, lw=.7, color="#77858a")
    crack.plot([-INITIAL_HALF, INITIAL_HALF], [0, 0], "|", color="#445158",
               markersize=12, label="Initial tips")
    fluid = crack.fill([], [], color="#76ccda", ec="#086e82", lw=1.5)[0]
    crack.plot([0], [0], "o", color="#073f50", ms=5, label="Injection point")
    crack.legend(loc="upper left", frameon=False, ncol=2, fontsize=8)
    title = crack.set_title("")

    # The vertical guide marks the volume at first advance. The coloured
    # curves and dots track precisely the state shown in the opening profile.
    paths = []
    for ax, values, label, color in (
        (pressure_ax, pressures, "Net fluid pressure (MPa)", "#a24f32"),
        (length_ax, lengths, "Crack half-length (mm)", "#086e82"),
    ):
        ax.plot(areas, values, color=color, alpha=.22)
        if onset <= DURATION:
            ax.axvline(RATE * onset, color="#62717b", ls=":", lw=1)
        line, = ax.plot([], [], color=color, lw=2)
        point, = ax.plot([], [], "o", color=color, ms=5)
        ax.set(xlabel="Injected volume per unit depth (mm²)", ylabel=label, ylim=(0, 1.14*max(values)))
        ax.grid(axis="y", alpha=.18)
        paths.append((line, point, values))

    def draw(i):
        x, width = profiles[i]
        face = 500 * width  # Half the opening, converted from mm to µm.
        fluid.set_xy(np.column_stack((np.r_[x, x[::-1]], np.r_[face, -face[::-1]])))
        stage = "Opening the initial slit" if times[i] < onset else "Crack propagation"
        title.set_text(f"{stage}   |   {times[i]:.1f} s")
        for line, point, values in paths:
            line.set_data(areas[:i+1], values[:i+1])
            point.set_data([areas[i]], [values[i]])

    frames = list(range(len(times))) + [len(times)-1]*4
    animation = FuncAnimation(fig, draw, frames=frames)
    output = Path(__file__).parent / "figures" / "hydraulic_fracture.gif"
    animation.save(output, writer=PillowWriter(fps=8))
    plt.close(fig)
    print(f"Onset at {onset:.2f} s. Peak net pressure {pressures.max():.3f} MPa.")
    print(f"Final half-length {lengths[-1]:.2f} mm, pressure {pressures[-1]:.3f} MPa.")


if __name__ == "__main__":
    render()
