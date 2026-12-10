"""Animate the accepted Q1 damage fields and grip reactions for matched AT1 and AT2 runs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.interpolate import RegularGridInterpolator


LAWS = ("AT1", "AT2")
INK, PAPER = "#243b43", "#fbfaf7"
STYLES = {"AT1": ("#146b70", "-"), "AT2": ("#9e4f2e", "--")}
DAMAGE = LinearSegmentedColormap.from_list(
    "damage", ["#edf2f0", "#ecd5b4", "#d59865", "#b5613b", "#703920", "#38211b"])


def load_run(directory, mode, law):
    meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    params = meta["parameters"]
    if (meta["example"] != "inplane_fracture" or params["mode"] != mode
            or params["law"] != law or params["intact"]):
        raise ValueError(f"{directory} is not a seeded Mode {mode} {law} run")
    for name in ("fields.npz", "response.csv"):
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != meta["output_sha256"][name]:
            raise ValueError(f"{directory / name} differs from its export manifest")
    response = np.genfromtxt(directory / "response.csv", delimiter=",", names=True)
    with np.load(directory / "fields.npz", allow_pickle=False) as fields:
        np.testing.assert_array_equal(fields["travel_mm"], response["travel_mm"])
        x, y = fields["x_mm"], fields["y_mm"]
        damage = fields["damage"]
    if damage.shape != (len(response), len(y), len(x)):
        raise ValueError(f"{directory} damage does not align with the accepted states and spatial grid")
    return params, x, y, damage, response


def render(mode, root, output):
    runs = [load_run(root / f"mode_{mode}" / law.lower(), mode, law) for law in LAWS]
    a, b = [run[0] for run in runs]
    for key in ("n", "ell_mm", "seed_length_mm", "side_mm", "thickness_mm", "stroke_mm",
                "E_MPa", "nu", "Gc_N_per_mm", "residual_stiffness", "steps"):
        if a[key] != b[key]:
            raise ValueError(f"Mode {mode} runs differ in {key}")
    stroke = a["stroke_mm"]
    travel = runs[0][-1]["travel_mm"]
    if not np.array_equal(travel, runs[1][-1]["travel_mm"]):
        raise ValueError(f"Mode {mode} animations require identical accepted AT1 and AT2 grip travel")
    if (travel[0] != 0 or np.any(np.diff(travel) <= 0)
            or not np.isclose(travel[-1], stroke, rtol=1e-10, atol=1e-14)):
        raise ValueError(f"Mode {mode} grip travel must increase from zero to the prescribed stroke")
    travel_um = travel * 1000
    fig = plt.figure(figsize=(10.8, 4.05), layout="constrained", facecolor=PAPER)
    grid = fig.add_gridspec(2, 3, width_ratios=(1, 1, 1.37), height_ratios=(1, .06))
    maps = [fig.add_subplot(grid[0, i]) for i in range(2)]
    chart = fig.add_subplot(grid[0, 2])
    panels = []
    for ax, law, (_, x, y, damage, response) in zip(maps, LAWS, runs):
        # Q1 damage is bilinear on each rectangular element; sample within the true domain.
        xp = np.linspace(x[0], x[-1], 401)
        yp = np.linspace(y[0], y[-1], 401)
        xc, yc = .5 * (xp[1:] + xp[:-1]), .5 * (yp[1:] + yp[:-1])
        centres = np.stack(np.meshgrid(yc, xc, indexing="ij"), axis=-1)
        field = ax.imshow(damage[0], origin="lower", extent=[xp[0], xp[-1], yp[0], yp[-1]],
                          interpolation="nearest", cmap=DAMAGE, vmin=0, vmax=1, aspect="equal")
        ax.set(xlabel="x (mm)", xticks=[x[0], np.mean(x), x[-1]],
               yticks=[y[0], np.mean(y), y[-1]])
        ax.set_title(f"{law} damage", loc="left")
        colour, style = STYLES[law]
        reaction = response["reaction_n"]
        curve, = chart.plot(travel_um, reaction, linestyle=style, color=colour, label=law, linewidth=2.3)
        marker, = chart.plot([], [], "o", markersize=4, color=colour)
        panels.append((field, (y, x), damage, centres, curve, marker, reaction))
    maps[0].set_ylabel("y (mm)")
    maps[1].tick_params(labelleft=False)
    cbar = fig.colorbar(field, cax=fig.add_subplot(grid[1, :2]), orientation="horizontal",
                        ticks=[0, .25, .5, .75, 1])
    cbar.set_label("Damage, d")
    chart.set_title("Grip reaction", loc="left")
    component = "y" if mode == "I" else "x"
    chart.set(xlabel="Grip travel (µm)", ylabel=f"Top reaction $F_{component}$ (N)",
              xlim=(0, stroke * 1050))
    chart.set_ylim(bottom=min(0., chart.get_ylim()[0]) if chart.dataLim.ymin < 0 else 0.)
    chart.set_box_aspect(.78)
    chart.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    chart.grid(axis="y", color="#d5ddda", linewidth=.7)
    chart.spines[["top", "right"]].set_visible(False)
    chart.legend(frameon=False, loc="upper right")
    heading = "opening" if mode == "I" else "in-plane sliding"
    title = fig.suptitle(f"Mode {mode} {heading}   ·   Grip travel {travel_um[-1]:.2f} µm",
                         fontsize=17, fontweight="bold", color=INK)
    stem = f"inplane_mode_{mode.lower()}"
    try:
        # Freeze the axes positions before changing the title and traces between frames.
        fig.canvas.draw()
        fig.set_layout_engine("none")
        with TemporaryDirectory(dir=output) as temp:
            mp4 = Path(temp) / f"{stem}.mp4"
            writer = FFMpegWriter(fps=5, codec="libx264",
                                  extra_args=["-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
            with writer.saving(fig, mp4, dpi=120):
                for i, current in enumerate(travel_um):
                    title.set_text(f"Mode {mode} {heading}   ·   Grip travel {current:.2f} µm")
                    for field, grid, damage, centres, curve, marker, reaction in panels:
                        field.set_data(RegularGridInterpolator(grid, damage[i])(centres))
                        curve.set_data(travel_um[:i + 1], reaction[:i + 1])
                        marker.set_data([current], [reaction[i]])
                    writer.grab_frame()
            mp4.replace(output / mp4.name)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="Parent of mode_I/at1, mode_I/at2, etc.")
    parser.add_argument("output", type=Path, help="Destination for the MP4 videos")
    parser.add_argument("--mode", choices=["I", "II"], help="Render only the specified mode")
    args = parser.parse_args()
    plt.rcParams["animation.ffmpeg_path"] = os.environ.get("FFMPEG_BINARY", plt.rcParams["animation.ffmpeg_path"])
    if not FFMpegWriter.isAvailable():
        parser.error("FFmpeg is required. Install it on PATH or set FFMPEG_BINARY to the ffmpeg executable.")
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#637574",
        "axes.facecolor": PAPER, "xtick.color": INK, "ytick.color": INK,
        "legend.handlelength": 2.4, "axes.titlepad": 8})
    for mode in ([args.mode] if args.mode else ("I", "II")):
        render(mode, args.runs, args.output)


if __name__ == "__main__":
    main()
