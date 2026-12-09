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
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
