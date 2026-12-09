"""Numerical output must remain one complete run after failures or concurrent retries."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

import run_utils


def publish(output, sample):
    return run_utils.write_run(
        output, "sample", {"sample": sample},
        {"history": (["value"], [[sample]])},
        fields={"field": np.array([sample])},
    )


class PublicationTests(unittest.TestCase):
    def test_two_writers_publish_one_consistent_run(self):
        both_started = threading.Barrier(2)

        def synchronised_environment():
            both_started.wait(timeout=10)
            return {}

        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "run"
            output.mkdir()
            with (patch.object(run_utils, "environment_metadata", synchronised_environment),
                  ThreadPoolExecutor(2) as pool):
                attempts = {sample: pool.submit(publish, output, sample) for sample in (101, 202)}
            winners = [sample for sample, task in attempts.items() if task.exception() is None]
            self.assertEqual(len(winners), 1)
            winner = winners[0]
            loser = next(task for sample, task in attempts.items() if sample != winner)
            self.assertIsInstance(loser.exception(), OSError)
            metadata = json.loads((output / "metadata.json").read_text())
            self.assertEqual(metadata["parameters"]["sample"], winner)
            self.assertEqual(np.loadtxt(output / "history.csv", skiprows=1), winner)
            with np.load(output / "fields.npz", allow_pickle=False) as fields:
                np.testing.assert_array_equal(fields["field"], [winner])
            for name in ("history.csv", "fields.npz"):
                self.assertEqual(hashlib.sha256((output / name).read_bytes()).hexdigest(),
                                 metadata["output_sha256"][name])
            self.assertEqual(list(Path(root).iterdir()), [output])

    def test_failed_manifest_write_preserves_destination_and_allows_retry(self):
        for existing in (False, True):
            with self.subTest(existing=existing), tempfile.TemporaryDirectory() as root:
                output = Path(root) / "run"
                if existing:
                    output.mkdir()
                with patch.object(Path, "write_text", side_effect=OSError("disk full")):
                    with self.assertRaisesRegex(OSError, "disk full"):
                        publish(output, 1)
                self.assertEqual(list(Path(root).iterdir()), [output] if existing else [])
                if existing:
                    self.assertEqual(list(output.iterdir()), [])
                self.assertEqual(publish(output, 2), output)
                self.assertEqual(np.loadtxt(output / "history.csv", skiprows=1), 2)

    def test_failure_after_data_publication_rolls_back_only_this_run(self):
        rename = os.rename
        for existing in (False, True):
            with self.subTest(existing=existing), tempfile.TemporaryDirectory() as root:
                output = Path(root) / "run"
                if existing:
                    output.mkdir()

                def fail_before_manifest(source, destination):
                    if destination.name == "metadata.json":
                        self.assertTrue((output / "history.csv").is_file())
                        self.assertTrue((output / "fields.npz").is_file())
                        raise OSError("manifest rename failed")
                    rename(source, destination)

                with patch.object(os, "rename", fail_before_manifest):
                    with self.assertRaisesRegex(OSError, "manifest rename failed"):
                        publish(output, 1)
                self.assertEqual(output.exists(), existing)
                if existing:
                    self.assertEqual(list(output.iterdir()), [])
                publish(output, 2)

    def test_cli_can_publish_in_current_directory_preserving_identity_and_mode(self):
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "existing"
            output.mkdir(mode=0o750)
            before = output.stat()
            script = Path(run_utils.__file__).with_name("foam.py")
            result = subprocess.run(
                [sys.executable, "-B", str(script), "--no-render", "--output", "."],
                cwd=output, text=True, capture_output=True, timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(os.path.samestat(before, output.stat()))
            self.assertEqual(stat.S_IMODE(output.stat().st_mode), stat.S_IMODE(before.st_mode))
            self.assertTrue((output / "metadata.json").is_file())


if __name__ == "__main__":
    unittest.main()
