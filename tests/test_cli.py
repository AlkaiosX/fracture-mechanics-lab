"""CLI regression checks for numerical exports, units, and source provenance."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import foam
import foam_2d


ROOT = Path(__file__).resolve().parents[1]


class CommandLineTests(unittest.TestCase):
    def run_example(self, script, output, *arguments):
        # A foreign working directory also checks that the scripts do not rely
        # on being invoked from the repository root.
        env = dict(os.environ, MPLBACKEND="Agg", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        result = subprocess.run(
            [sys.executable, str(ROOT / script), "--no-render", "--output", str(output), *arguments],
            cwd=output.parent, env=env, text=True, capture_output=True, timeout=90,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["schema_version"], 1)
        self.assertEqual(metadata["example"], Path(script).stem)
        self.assertEqual(metadata["environment"]["packages"]["numpy"], np.__version__)
        for filename in (script, "run_utils.py"):
            digest = hashlib.sha256((ROOT / filename).read_bytes()).hexdigest()
            self.assertEqual(metadata["source"]["sha256"][filename], digest)
        # A source archive has hashes but may legitimately lack Git history.
        if metadata["source"]["git_commit"] is not None:
            self.assertRegex(metadata["source"]["git_commit"], r"^[0-9a-f]{40}$")
        for filename, digest in metadata["output_sha256"].items():
            self.assertEqual(hashlib.sha256((output / filename).read_bytes()).hexdigest(), digest)
        self.assertFalse(any(path.suffix.lower() in {".png", ".gif", ".svg", ".mp4"}
                             for path in output.iterdir()))
        for filename, history in metadata["histories"].items():
            values = np.atleast_1d(np.genfromtxt(output / filename, delimiter=",", names=True))
            self.assertEqual(list(values.dtype.names), history["columns"])
            self.assertEqual(len(values), history["rows"])
        return metadata

    def test_existing_run_and_figure_are_preserved_when_output_is_reused(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "existing_run"
            self.run_example("foam.py", output)
            (output / "old_figure.png").write_bytes(b"previous run figure")
            before = {path.name: path.read_bytes() for path in output.iterdir()}
            result = subprocess.run(
                [sys.executable, str(ROOT / "foam.py"), "--no-render", "--output", str(output)],
                cwd=output.parent, text=True, capture_output=True, timeout=90,
            )
            self.assertNotEqual(result.returncode, 0, "Reusing an existing run must fail before overwrite")
            after = {path.name: path.read_bytes() for path in output.iterdir()}
            self.assertEqual(after, before, "A rejected output directory must retain every original byte")

    def test_hydrostatic_export_retains_elastic_unloading_and_permanent_strain(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "hydrostatic"
            self.run_example("foam.py", output)
            values = np.genfromtxt(output / "response.csv", delimiter=",", names=True)
            loading = values[values["branch"] == 0]
            unloading = values[values["branch"] == 1]
            self.assertGreater(len(loading), 1)
            self.assertGreater(len(unloading), 1)
            peak_strain = loading["volume_strain"][-1]
            permanent = (foam.BULK * peak_strain - foam.YIELD) / (foam.BULK + foam.HARDENING)
            self.assertAlmostEqual(unloading["volume_strain"][-1], permanent, places=12)
            self.assertAlmostEqual(unloading["pressure_MPa"][-1], 0.0, places=12)
            np.testing.assert_allclose(unloading["plastic_volume_strain"], permanent, atol=1e-13)
            np.testing.assert_allclose(
                unloading["pressure_MPa"], foam.BULK * (unloading["volume_strain"] - permanent),
                rtol=1e-11, atol=1e-13,
            )
            self.assertTrue(np.all(np.diff(loading["plastic_volume_strain"]) >= -1e-13))

    def test_compression_export_has_correct_force_units_and_matching_fields(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "compression"
            metadata = self.run_example(
                "foam_2d.py", output, "--nx", "4", "--ny", "3", "--steps", "2", "--stroke", "0.01",
            )
            history = np.genfromtxt(output / "response.csv", delimiter=",", names=True)
            self.assertEqual(len(history), 3)
            self.assertAlmostEqual(history["displacement_mm"][-1], 0.01)
            expected_force = (
                foam_2d.E / (1 - foam_2d.NU**2)
                * history["displacement_mm"] / foam_2d.HEIGHT
                * foam_2d.WIDTH * foam_2d.THICKNESS
            )
            np.testing.assert_allclose(history["reaction_N"], expected_force, atol=1e-10)
            with np.load(output / "fields.npz", allow_pickle=False) as fields:
                np.testing.assert_allclose(fields["travel_mm"], history["displacement_mm"])
                np.testing.assert_allclose(fields["force_N"], history["reaction_N"])
                np.testing.assert_allclose(fields["plastic_volume_compaction"], 0.0, atol=1e-13)
                self.assertEqual(fields["nodes_deformed_mm"].shape, (3, 20, 2))
                self.assertEqual(fields["cells"].shape, (24, 3))
                for name in fields.files:
                    self.assertEqual(list(fields[name].shape), metadata["fields"][name]["shape"])


if __name__ == "__main__":
    unittest.main()
