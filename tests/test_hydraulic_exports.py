"""Exercise the hydraulic CLI writer with synthetic accepted solver states."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import hydraulic_fracture as hydro


class HydraulicExportTests(unittest.TestCase):
    def test_midline_front_is_connected_to_inlet(self):
        regimes = [
            ([.79, 1., 1., 1., 1.], 0.),
            ([1., .8, .79, 1., 1.], hydro.X / 4),
            ([.8, .8, .8, .8, .8], hydro.X),
        ]
        for midline, expected in regimes:
            with self.subTest(midline=midline):
                field = np.array([midline, np.ones(5)])
                self.assertEqual(hydro.front(field), expected)

    def test_quarter_panel_coordinates_and_adaptive_history(self):
        # Two nominal increments with the first split into two accepted halves.
        times = np.array([0., .05, .1, .2])
        x = np.arange(5, dtype=float)
        y = np.arange(3, dtype=float)
        pressures = times[:, None, None] * (1 + x + 3*y[:, None])
        damage = np.zeros_like(pressures)
        for field, tip_index in zip(damage, (0, 1, 1, 2)):
            field[0, :tip_index+1] = .8
            field[0, -1] = 1.  # Disconnected, so it must not advance the front.
        injected = times[1:] * hydro.RATE
        total = injected + np.array([1e-12, -2e-12, 3e-12])
        storage, dilation = .25 * total, .75 * total
        displacements = [.001, .003, .005]
        iterations = [3, 5, 2]
        columns = ["time_s", "increment_s", "iterations", "damage_change",
                   "projected_damage_residual", "equilibrium_residual",
                   "absolute_equilibrium_residual", "total_fluid_mm2", "injected_fluid_mm2",
                   "fluid_balance_error_mm2", "skeleton_energy_per_thickness_n",
                   "storage_energy_per_thickness_n", "fracture_energy_per_thickness_n",
                   "max_displacement_mm", "skeleton_dilation_mm2", "pressure_storage_mm2"]
        rows = np.zeros((3, len(columns)))
        for name, values in {
            "time_s": times[1:], "increment_s": np.diff(times), "iterations": iterations,
            "total_fluid_mm2": total, "injected_fluid_mm2": injected,
            "fluid_balance_error_mm2": np.abs(total-injected),
            "max_displacement_mm": displacements, "skeleton_dilation_mm2": dilation,
            "pressure_storage_mm2": storage,
        }.items():
            rows[:, columns.index(name)] = values
        diagnostics = {"times": times, "history": rows, "history_columns": columns,
                       "accepted_steps": 3, "rejected_attempts": 1}

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "panel"
            with patch.object(hydro, "run", return_value=(damage, pressures, diagnostics)) as solve:
                status = hydro.main(["--nx", "4", "--ny", "2", "--steps", "2", "--dt", ".1",
                                     "--no-render", "--output", str(output)])
            self.assertEqual(status, 0)
            solve.assert_called_once_with(nx=4, ny=2, steps=2, dt=.1, return_diagnostics=True)
            self.assertFalse((output / "hydraulic_fracture.gif").exists())
            response = np.genfromtxt(output / "response.csv", delimiter=",", names=True)
            steps = np.genfromtxt(output / "diagnostics.csv", delimiter=",", names=True)
            metadata = json.loads((output / "metadata.json").read_text())
            self.assertEqual(metadata["parameters"]["nodal_field_axes"], ["time_s", "y_mm", "x_mm"])
            with np.load(output / "fields.npz", allow_pickle=False) as fields:
                np.testing.assert_array_equal(fields["x_mm"], x)
                np.testing.assert_array_equal(fields["y_mm"], y)
                np.testing.assert_array_equal(fields["time_s"], times)
                np.testing.assert_array_equal(fields["damage"], damage)
                np.testing.assert_array_equal(fields["pressure"], pressures)
                np.testing.assert_array_equal(response["inlet_pressure_mpa"], fields["pressure"][:, 0, 0])
                np.testing.assert_array_equal(response["max_displacement_mm"], fields["max_displacement_mm"])
            np.testing.assert_array_equal(response["time_s"], times)
            np.testing.assert_array_equal(response["crack_half_length_mm"], [0., 1., 1., 2.])
            np.testing.assert_array_equal(steps["iterations"], iterations)
            np.testing.assert_array_equal(steps["increment_s"], np.diff(times))
            for name in ("time_s", "total_fluid_mm2", "injected_fluid_mm2", "fluid_balance_error_mm2",
                         "skeleton_dilation_mm2", "pressure_storage_mm2", "max_displacement_mm"):
                self.assertEqual(response[name][0], 0.)
                np.testing.assert_array_equal(response[name][1:], steps[name])
            np.testing.assert_allclose(response["total_fluid_mm2"],
                                       response["skeleton_dilation_mm2"] + response["pressure_storage_mm2"])
            np.testing.assert_array_equal(response["fluid_balance_error_mm2"],
                                          np.abs(response["total_fluid_mm2"] - response["injected_fluid_mm2"]))


if __name__ == "__main__":
    unittest.main()
