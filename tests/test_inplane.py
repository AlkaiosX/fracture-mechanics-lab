import contextlib
import io
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import inplane_fracture as bench


def synthetic_response(mode, *, law, n, steps, stroke, ell, intact, max_stagger_iterations):
    x = y = np.linspace(0., 1., n + 1)
    travel = np.array([0., stroke / 4, stroke / 2, stroke])
    motion = np.broadcast_to(travel[:, None, None] * y[None, :, None], (len(travel), n + 1, n + 1))
    displacement = np.zeros((len(travel), n + 1, n + 1, 2))
    direction = bench.LOAD_COMPONENT[mode]
    displacement[..., direction] = motion
    damage = np.zeros_like(motion)
    if not intact:
        damage[:, n // 2, :n // 2 + 1] = 1.
    force = np.zeros((len(travel), 2))
    force[:, direction] = 100. * travel
    return {
        "parameters": {"mode": mode, "law": law, "n": n, "ell_mm": ell, "steps": steps,
                       "stroke_mm": stroke, "intact": intact},
        "diagnostics": {"accepted_steps": 3, "rejected_attempts": 1, "max_iterations": max_stagger_iterations},
        "x_mm": x, "y_mm": y, "travel_mm": travel,
        "displacement_mm": displacement, "damage": damage, "seed_damage": damage[0],
        "top_reaction_n": force, "bottom_reaction_n": -force,
        "iterations": [0, 3, 5, 2], "equilibrium_residual": np.zeros_like(travel),
        "projected_damage_residual": np.zeros_like(travel), "elastic_energy_nmm": 50. * travel**2,
        "fracture_energy_nmm": np.ones_like(travel), "external_work_nmm": 50. * travel**2,
    }


class InplaneTests(unittest.TestCase):
    def test_fixed_gauge_on_two_grids_with_rigid_translation(self):
        for n in (6, 14):
            with self.subTest(n=n):
                x = y = np.linspace(0., 1., n + 1)
                xx, yy = np.meshgrid(x, y)
                # Q1 reproduces the bilinear field and the rigid offsets cancel.
                u = np.stack((4. + yy + xx * yy, 2. - yy + xx * yy), axis=-1)
                fields = np.stack((u, 2 * u))
                np.testing.assert_allclose(bench.gauge_motion(x, y, fields),
                                           [[.125, -.075], [.25, -.15]], atol=1e-14)

    def test_front_follows_kink_and_excludes_detached_island(self):
        x = y = np.linspace(0., 1., 9)
        d = np.zeros((9, 9))
        d[4, :5] = .8
        d[3, 5] = d[2, 6] = .9
        d[4, 8] = 1.
        self.assertEqual(bench.connected_front_x(x, y, d), .75)
        d[4, 0] = .79
        self.assertEqual(bench.connected_front_x(x, y, d), 0.)

    def test_both_modes_export_accepted_loads_gauges_and_reactions(self):
        for mode, gauge, cross in (("I", "opening_mm", "sliding_mm"),
                                   ("II", "sliding_mm", "opening_mm")):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / mode
                with patch.object(bench, "solve", side_effect=synthetic_response) as solve:
                    bench.main(["--mode", mode, "--quick", "--no-render", "--output", str(output)])
                solve.assert_called_once_with(mode, law="AT2", n=16, steps=2, stroke=.0002, ell=.04, intact=False,
                                              max_stagger_iterations=160)
                response = np.genfromtxt(output / "response.csv", delimiter=",", names=True)
                expected = np.array([0., .00005, .0001, .0002])
                with np.load(output / "fields.npz", allow_pickle=False) as fields:
                    np.testing.assert_equal(fields["travel_mm"], expected)
                    np.testing.assert_equal(fields["travel_mm"], response["travel_mm"])
                    np.testing.assert_equal(fields["damage"][0], fields["seed_damage"])
                    self.assertEqual(fields["displacement_mm"].shape, (4, 17, 17, 2))
                np.testing.assert_allclose(response[gauge], .1 * expected)
                np.testing.assert_equal(response[cross], 0.)
                np.testing.assert_equal(response["force_imbalance_n"], 0.)
                np.testing.assert_equal(response["reaction_n"], 100. * expected)
                np.testing.assert_equal(response["connected_front_x_mm"], .5)
                np.testing.assert_equal(response["iterations"], [0, 3, 5, 2])
                self.assertFalse(any(output.glob("*.gif")))
                manifest = json.loads((output / "metadata.json").read_text())
                self.assertEqual(manifest["parameters"]["mode"], mode)
                self.assertEqual(manifest["diagnostics"]["accepted_steps"], 3)

    def test_selected_laws_use_distinct_default_paths(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp), \
                patch.object(bench, "solve", side_effect=synthetic_response) as solve:
            for mode, law in product(("I", "II"), ("AT1", "AT2")):
                with self.subTest(mode=mode, law=law):
                    bench.main(["--mode", mode, "--law", law, "--quick", "--no-render",
                                "--max-stagger-iterations", "1200"])
                    solve.assert_called_with(mode, law=law, n=16, steps=2, stroke=.0002, ell=.04, intact=False,
                                             max_stagger_iterations=1200)
                    name = f"mode_{mode.lower()}" + ("_at1" if law == "AT1" else "")
                    manifest = json.loads((Path("results") / name / "metadata.json").read_text())
                    self.assertEqual(manifest["parameters"]["law"], law)
                    self.assertEqual(manifest["parameters"]["mode"], mode)
                    self.assertEqual(manifest["diagnostics"]["max_iterations"], 1200)

    def test_invalid_stagger_limit_rejected_at_both_entry_points(self):
        with patch.object(bench, "solve") as solve, contextlib.redirect_stderr(io.StringIO()):
            for value in ("0", "-1", "1.5"):
                with self.subTest(value=value), self.assertRaises(SystemExit):
                    bench.main(["--mode", "I", "--max-stagger-iterations", value])
            solve.assert_not_called()
        for value in (0, -1, 1.5, True):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "max_stagger_iterations"):
                bench.solve("I", n=16, steps=2, stroke=.0002, ell=.04, max_stagger_iterations=value)

    def test_invalid_mesh_rejected_before_solving(self):
        with patch.object(bench, "solve") as solve, contextlib.redirect_stderr(io.StringIO()):
            for n in (2, 7):
                with self.subTest(n=n), self.assertRaises(SystemExit):
                    bench.main(["--mode", "I", "--n", str(n)])
            solve.assert_not_called()
