import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import fracture


class DryFractureTests(unittest.TestCase):
    def test_front_counts_only_threshold_nodes_connected_to_the_mouth(self):
        field = np.ones((3, 5))
        for midline, expected in [
                ([0., 1., 1., 1., 1.], 0.),
                ([1., .8, .79, 1., 1.], fracture.LENGTH / 4),
                ([1., 1., 1., 1., .8], fracture.LENGTH)]:
            with self.subTest(midline=midline):
                field[1] = midline
                self.assertEqual(fracture.front(field), expected)

    def test_homogeneous_stress_matches_local_energy_minimum(self):
        # Sample damage independently of the closed-form minimiser in uniform_shear.
        damage = np.linspace(0., 1., 20001)
        stiffness = fracture.MU * (fracture.KAPPA + (1 - fracture.KAPPA) * (1 - damage)**2)
        ell = .09
        strain = np.array([0., .05, .2, .5])
        for law, surface in [("AT1", 3 * damage / 8), ("AT2", damage**2 / 2)]:
            with self.subTest(law=law):
                energy = .5 * strain[:, None]**2 * stiffness + fracture.GC * surface / ell
                expected = stiffness[energy.argmin(axis=1)] * strain
                np.testing.assert_allclose(fracture.uniform_shear(law, strain, ell=ell),
                                           expected, rtol=0., atol=3e-5)

    def test_export_preserves_each_laws_accepted_grid(self):
        loads = {"AT1": [0., .02, .04], "AT2": [0., .01, .02, .04]}
        tip_indices = {"AT1": [0, 1, 3], "AT2": [0, 1, 2, 4]}

        def synthetic_history(law, *, nx, ny, **parameters):
            travel = np.array(loads[law])
            fields = np.zeros((len(travel), ny + 1, nx + 1))
            for step, tip in enumerate(tip_indices[law]):
                fields[step, ny // 2, :tip + 1] = .9
            response = np.column_stack((travel, 2 * travel))
            diagnostics = {"rejected_attempts": int(law == "AT2"),
                           "history_columns": ["displacement"], "history": travel[1:, None]}
            return fields, response, diagnostics

        with tempfile.TemporaryDirectory() as tmp, patch.object(
                fracture, "simulate", side_effect=synthetic_history):
            output = Path(tmp) / "run"
            fracture.main(["--nx", "4", "--ny", "2", "--stroke", ".04", "--steps", "2",
                           "--output", str(output), "--no-render"])
            with np.load(output / "fields.npz", allow_pickle=False) as archive:
                np.testing.assert_allclose(archive["x"], np.arange(5) * fracture.LENGTH / 4)
                np.testing.assert_allclose(archive["y"], [0., fracture.HEIGHT / 2, fracture.HEIGHT])
                for law, travel in loads.items():
                    key = law.lower()
                    response = np.genfromtxt(output / f"{key}_response.csv", delimiter=",",
                                             names=True)
                    diagnostics = np.genfromtxt(output / f"{key}_diagnostics.csv", delimiter=",",
                                                names=True)
                    np.testing.assert_equal(archive[f"{key}_displacement"], travel)
                    np.testing.assert_equal(diagnostics["displacement"], travel[1:])
                    np.testing.assert_equal(response["displacement"], travel)
                    np.testing.assert_allclose(response["reaction"], 2 * np.array(travel))
                    np.testing.assert_equal(response["crack_front"], archive["x"][tip_indices[law]])
                    damage = archive[f"{key}_damage"]
                    self.assertEqual(damage.shape, (len(travel), len(archive["y"]), len(archive["x"])))
                    for step, tip in enumerate(tip_indices[law]):
                        np.testing.assert_equal(damage[step, 1] >= .8, np.arange(5) <= tip)
            parameters = json.loads((output / "metadata.json").read_text())["parameters"]
            self.assertEqual(parameters["nodal_field_axes"], ["load_state", "y", "x"])
            self.assertEqual(parameters["units"], "dimensionless")
            self.assertFalse((output / "fracture.gif").exists())
