"""Run small nonzero coupled solves in an existing Firedrake environment.

Run directly (not through lightweight unittest discovery):
    python3 tests/firedrake_smoke.py --output artifacts/firedrake

These are execution, equilibrium, irreversibility and conservation checks.
They do not measure convergence, crack-path accuracy, or experimental validity.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def run_example(script, output, arguments):
    subprocess.run(
        [sys.executable, str(ROOT / script), "--no-render", "--output", str(output), *arguments],
        cwd=ROOT, check=True, timeout=900,
    )
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    require(metadata["environment"]["packages"]["firedrake"] is not None,
            "The numerical manifest must identify the Firedrake version")
    require(metadata["environment"]["packages"]["petsc4py"] is not None,
            "The numerical manifest must identify the PETSc Python version")
    for filename, digest in metadata["output_sha256"].items():
        require(hashlib.sha256((output / filename).read_bytes()).hexdigest() == digest,
                f"Export checksum mismatch: {filename}")
    return metadata


def table(path):
    values = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))
    require(len(values) > 0, f"No data in {path.name}")
    for name in values.dtype.names:
        require(np.isfinite(values[name]).all(), f"Nonfinite {name} in {path.name}")
    return values


def check_damage(fields):
    require(np.isfinite(fields).all(), "Damage fields must be finite")
    require(fields.min() >= -1e-8 and fields.max() <= 1 + 1e-8,
            "Damage is outside its admissible bounds")
    require(np.min(np.diff(fields, axis=0)) >= -1e-8,
            "Damage healed between accepted increments")


def check_residuals(records, metadata):
    require(len(records) == metadata["accepted_steps"],
            "Diagnostics must cover every accepted increment")
    require(np.all(records["projected_damage_residual"] <= metadata["vi_tolerance"]),
            "An accepted increment fails the final-state damage residual check")
    require(np.all(records["equilibrium_residual"] <= metadata["equilibrium_tolerance"]),
            "An accepted increment fails equilibrium at its final damage field")
    require(np.all(records["iterations"] >= 1), "An accepted increment has no solver iteration")


def check_shear(output):
    metadata = run_example(
        "fracture.py", output,
        ["--nx", "48", "--ny", "24", "--steps", "2", "--stroke", "0.02"],
    )
    summary = {}
    with np.load(output / "fields.npz", allow_pickle=False) as fields:
        params = metadata["parameters"]
        np.testing.assert_allclose(fields["x"], np.linspace(0, params["length"], params["nx"] + 1))
        np.testing.assert_allclose(fields["y"], np.linspace(0, params["height"], params["ny"] + 1))
        for law in ("AT1", "AT2"):
            name = law.lower()
            response = table(output / (name + "_response.csv"))
            records = table(output / (name + "_diagnostics.csv"))
            check_residuals(records, metadata["diagnostics"][law])
            damage = fields[name + "_damage"]
            require(damage.shape[1:] == (len(fields["y"]), len(fields["x"])),
                    "Shear damage snapshots must match the reflected strip coordinates")
            check_damage(damage)
            require(len(damage) == len(response), "Shear field and response histories are misaligned")
            np.testing.assert_allclose(fields[name + "_displacement"], response["displacement"])
            require(np.all(np.diff(response["displacement"]) > 0), "Accepted displacements must increase")
            require(np.isclose(response["displacement"][-1], 0.02, atol=1e-13, rtol=0),
                    "Shear solve did not reach the requested nonzero displacement")
            require(response["reaction"][-1] > 0, "Nonzero shear loading must produce a positive grip reaction")
            require(np.max(records["reaction_balance_error"]) <= 1e-8,
                    "The two shear grip reactions do not balance")
            summary[law] = {
                "accepted_steps": metadata["diagnostics"][law]["accepted_steps"],
                "final_reaction": float(response["reaction"][-1]),
                "maximum_projected_residual": float(np.max(records["projected_damage_residual"])),
            }
    return summary


def check_poroelasticity(output):
    metadata = run_example(
        "hydraulic_fracture.py", output,
        ["--nx", "24", "--ny", "12", "--steps", "2", "--dt", "0.005"],
    )
    response = table(output / "response.csv")
    records = table(output / "diagnostics.csv")
    check_residuals(records, metadata["diagnostics"])
    require(np.all(np.diff(response["time_s"]) > 0), "Accepted times must increase")
    require(np.isclose(response["time_s"][-1], 0.01, atol=1e-13, rtol=0),
            "Poroelastic solve did not reach its requested nonzero end time")
    require(response["injected_fluid_mm2"][-1] > 0, "The smoke run must actually inject fluid")
    np.testing.assert_allclose(response["total_fluid_mm2"], response["injected_fluid_mm2"],
                               atol=1e-9, rtol=1e-7)
    np.testing.assert_allclose(
        response["skeleton_dilation_mm2"] + response["pressure_storage_mm2"],
        response["total_fluid_mm2"], atol=1e-10, rtol=1e-10,
    )
    require(response["max_displacement_mm"][-1] > 1e-12,
            "Poroelastic loading must produce a nonzero skeleton displacement")
    require(np.max(np.abs(response["skeleton_dilation_mm2"][1:])) > 1e-12,
            "The fluid balance must include a nonzero Biot dilation contribution")
    with np.load(output / "fields.npz", allow_pickle=False) as fields:
        params = metadata["parameters"]
        np.testing.assert_allclose(fields["x_mm"], np.linspace(0, params["quarter_width_mm"], params["nx"] + 1))
        np.testing.assert_allclose(fields["y_mm"], np.linspace(0, params["quarter_height_mm"], params["ny"] + 1))
        check_damage(fields["damage"])
        pressure = fields["pressure"]
        require(pressure.shape[1:] == (len(fields["y_mm"]), len(fields["x_mm"])),
                "Pressure snapshots must match the quarter-panel coordinates")
        require(np.isfinite(pressure).all(), "Pressure fields must be finite")
        require(np.max(pressure[-1]) > 1e-12,
                "Nonzero injection must produce a nonzero pressure field")
        require(pressure.shape == fields["damage"].shape,
                "Pressure and damage snapshots must use the same scalar grid")
        require(len(pressure) == len(response), "Poroelastic field and response histories are misaligned")
        np.testing.assert_allclose(fields["time_s"], response["time_s"])
        np.testing.assert_allclose(fields["max_displacement_mm"], response["max_displacement_mm"])
        np.testing.assert_allclose(pressure[:, 0, 0], response["inlet_pressure_mpa"])
    return {
        "accepted_steps": metadata["diagnostics"]["accepted_steps"],
        "final_inlet_pressure_mpa": float(response["inlet_pressure_mpa"][-1]),
        "final_maximum_displacement_mm": float(response["max_displacement_mm"][-1]),
        "maximum_mass_balance_error_mm2": float(np.max(response["fluid_balance_error_mm2"])),
        "maximum_projected_residual": float(np.max(records["projected_damage_residual"])),
    }


def check_seeded_plate(output, mode, law, n, stroke, metadata):
    """Verify exported fields and diagnostics for one coupled loading history."""
    axis = 1 if mode == "I" else 0
    parameters, limits = metadata["parameters"], metadata["diagnostics"]
    require(parameters["mode"] == mode and parameters["law"] == law and not parameters["intact"],
            "Incorrect seeded run configuration")
    response = table(output / "response.csv")
    check_residuals(response[1:], limits)
    travel = response["travel_mm"]
    require(travel[0] == 0 and np.all(np.diff(travel) > 0), "Accepted travel must increase from zero")
    np.testing.assert_allclose(travel[-1], stroke, rtol=0, atol=1e-14)
    top = np.column_stack((response["top_rx_n"], response["top_ry_n"]))
    bottom = np.column_stack((response["bottom_rx_n"], response["bottom_ry_n"]))
    np.testing.assert_allclose(response["reaction_n"], top[:, axis])
    require(np.all(top[1:, axis] > 0), "Loaded grip reaction must be positive along the applied travel")
    np.testing.assert_allclose(top + bottom, 0, atol=limits["reaction_balance_tolerance_n"])
    with np.load(output / "fields.npz", allow_pickle=False) as fields:
        x, y = fields["x_mm"], fields["y_mm"]
        nodes = np.linspace(0, 1, n + 1)
        np.testing.assert_allclose(x, nodes)
        np.testing.assert_allclose(y, nodes)
        np.testing.assert_allclose(fields["travel_mm"], travel)
        u, damage = fields["displacement_mm"], fields["damage"]
        require(u.shape == (len(travel), len(y), len(x), 2) and damage.shape == u.shape[:-1],
                "The full square must have a two-component displacement at each damage node")
        require(np.isfinite(u).all(), "In-plane displacements must be finite")
        np.testing.assert_allclose(u[0], 0, atol=1e-12)
        np.testing.assert_allclose(u[:, 0], 0, atol=1e-12)
        np.testing.assert_allclose(u[:, -1, :, 1-axis], 0, atol=1e-12)
        np.testing.assert_allclose(u[:, -1, :, axis], np.broadcast_to(travel[:, None], (len(travel), len(x))),
                                   rtol=0, atol=1e-12)
        # A horizontal half-edge seed, measured on the full square. The
        # zero-load relaxation may raise d above its prescribed obstacle.
        radius = np.hypot(np.maximum(x - 0.5, 0), y[:, None] - 0.5)
        ratio = radius / parameters["ell_mm"]
        obstacle = np.maximum(1 - ratio / 2, 0.)**2 if law == "AT1" else np.exp(-ratio)
        np.testing.assert_allclose(fields["seed_damage"], obstacle)
        require(np.min(damage[0] - obstacle) >= -1e-8, "Initial field violates the notch obstacle")
        check_damage(damage)
        advance = float(np.max(damage[-1] - damage[0]))
        if law == "AT2":
            require(advance > 1e-8, "AT2 loading must evolve damage beyond its relaxed seed state")

        # x=0.25 mm is a mesh line. Interpolate each displacement profile
        # independently of the exporter at the two gauge points.
        for component, column in enumerate(("sliding_mm", "opening_mm")):
            profile = u[:, :, n // 4, component]
            gauge = [np.interp(.55, y, row) - np.interp(.45, y, row) for row in profile]
            np.testing.assert_allclose(response[column], gauge, rtol=1e-10, atol=1e-12)
    gauge = np.array([response["sliding_mm"][-1], response["opening_mm"][-1]])
    require(gauge[axis] > abs(gauge[1-axis]), "Expected positive, mode-dominant motion across the seed")
    return {"accepted_steps": len(response) - 1, "final_reaction_n": float(top[-1, axis]),
            "opening_mm": float(gauge[1]), "sliding_mm": float(gauge[0]),
            "max_damage_increase_from_relaxed_seed": advance}


def check_inplane(output, mode):
    """Compare both fracture laws with one matched, undamaged elastic plate."""
    n, stroke = 16, 0.0002
    arguments = ["--mode", mode, "--quick", "--n", str(n), "--steps", "2", "--stroke", str(stroke)]
    intact_meta = run_example("inplane_fracture.py", output / "intact", arguments + ["--intact"])
    require(intact_meta["parameters"]["intact"] and intact_meta["parameters"]["mode"] == mode,
            "Control must disable phase evolution for the selected loading mode")
    intact = table(output / "intact" / "response.csv")
    with np.load(output / "intact" / "fields.npz", allow_pickle=False) as fields:
        np.testing.assert_array_equal(fields["damage"], 0)
    np.testing.assert_allclose(intact["travel_mm"][-1], stroke, rtol=0, atol=1e-14)
    # Linear elasticity under proportional displacement control gives U = Fδ/2.
    energy = 0.5 * intact["reaction_n"] * intact["travel_mm"]
    np.testing.assert_allclose(intact["elastic_energy_nmm"], energy, rtol=1e-7, atol=1e-11)
    np.testing.assert_allclose(intact["external_work_nmm"], energy, rtol=1e-7, atol=1e-11)
    stiffness = intact["reaction_n"][-1] / stroke
    np.testing.assert_allclose(intact["reaction_n"], stiffness * intact["travel_mm"], atol=1e-9)
    # Bounds for a 1 x 1 mm plane-strain square of unit thickness. The affine
    # grip field gives an upper energy bound. In tension, minimising over the
    # lateral strain gives the free-lateral-contraction lower bound.
    young, nu = 210000.0, 0.3
    shear = young / (2 * (1 + nu))
    if mode == "I":
        lower = young / (1 - nu**2)
        upper = young * (1 - nu) / ((1 + nu) * (1 - 2*nu))
        require(lower * (1 - 1e-8) <= stiffness <= upper * (1 + 1e-8), "Intact tensile stiffness outside bounds")
    else:
        require(0 < stiffness <= shear * (1 + 1e-8), "Intact shear stiffness exceeds the affine bound")
    control_force = float(intact["reaction_n"][-1])
    summary = {"intact": {"accepted_steps": len(intact) - 1, "final_reaction_n": control_force,
                          "stiffness_n_per_mm": float(stiffness)}}
    for law in ("AT1", "AT2"):
        directory = output / law.lower()
        metadata = run_example("inplane_fracture.py", directory, arguments + ["--law", law])
        case = check_seeded_plate(directory, mode, law, n, stroke, metadata)
        require(0 < case["final_reaction_n"] < control_force,
                f"Mode {mode} {law} seed should reduce the grip reaction")
        summary[law] = case
    return summary


def check_homogeneous_shear():
    # Import only in the Firedrake integration process; light CI stays independent.
    sys.path.insert(0, str(ROOT))
    import fracture

    onset = np.sqrt(3 * fracture.GC / (8 * fracture.ELL * (1 - fracture.KAPPA) * fracture.MU))
    below_onset = np.array([0.0, onset / 2, onset])
    np.testing.assert_allclose(fracture.uniform_shear("AT1", below_onset),
                               fracture.MU * below_onset, rtol=1e-12, atol=1e-14)
    require(fracture.uniform_shear("AT1", np.array([2 * onset]))[0] < fracture.MU * 2 * onset,
            "AT1 must soften beyond its finite damage threshold")
    require(0 < fracture.uniform_shear("AT2", np.array([onset]))[0] < fracture.MU * onset,
            "AT2 must already damage at positive homogeneous strain")


def check_hydraulic_rollback():
    # Force exactly one failed candidate and compare its accepted solution with
    # an independent run that starts with the same two half-sized increments.
    # This detects fluid/history being committed before the acceptance checks.
    sys.path.insert(0, str(ROOT))
    import hydraulic_fracture as hydro
    from phase_checks import StepRejected

    parameters = {"nx": 12, "ny": 6, "return_diagnostics": True}
    reference_damage, reference_pressure, reference = hydro.run(steps=2, dt=0.005, **parameters)
    actual_diagnostic = hydro.damage_residual
    injected = False

    def reject_first_candidate(*args, **kwargs):
        nonlocal injected
        residual = actual_diagnostic(*args, **kwargs)
        if not injected:
            injected = True
            raise StepRejected("Intentional first-candidate rejection for the rollback regression")
        return residual

    with patch.object(hydro, "damage_residual", side_effect=reject_first_candidate):
        damage, pressure, retried = hydro.run(steps=1, dt=0.01, **parameters)
    require(injected, "Rollback regression did not reach a candidate acceptance")
    require(reference["rejected_attempts"] == 0, "The half-step rollback reference itself failed")
    require(retried["rejected_attempts"] == 1, "Expected exactly the one injected rejection")
    np.testing.assert_allclose(retried["times"], reference["times"], atol=1e-14, rtol=0)
    check_damage(damage)
    np.testing.assert_allclose(damage, reference_damage, atol=1e-8, rtol=1e-7)
    np.testing.assert_allclose(pressure, reference_pressure, atol=1e-8, rtol=1e-7)
    return {"forced_rejections": retried["rejected_attempts"],
            "accepted_steps": retried["accepted_steps"],
            "final_time_s": retried["times"][-1],
            "matches_independent_half_step_run": True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "firedrake")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary = {"scope": "Small nonzero execution and conservation checks; no convergence or experimental validation"}
    summary["shear"] = check_shear(output / "shear")
    summary["poroelasticity"] = check_poroelasticity(output / "poroelasticity")
    check_homogeneous_shear()
    summary["homogeneous_shear"] = "AT1 threshold and AT2 early damage checks passed"
    summary["hydraulic_rollback"] = check_hydraulic_rollback()
    for mode in ("I", "II"):
        summary["mode_" + mode] = check_inplane(output / ("mode_" + mode), mode)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
