"""Verify the source and build identifiers recorded alongside a run."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from run_utils import environment_metadata, source_metadata


class ProvenanceTests(unittest.TestCase):
    def test_source_archive_inside_an_unrelated_checkout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            subprocess.run(["git", "-C", str(root), "-c", "user.name=Test",
                            "-c", "user.email=test@example.invalid", "commit",
                            "--allow-empty", "-qm", "Outer repository"], check=True)
            archive = root / "example"
            archive.mkdir()
            source = archive / "foam.py"
            source.write_bytes(b"# unpacked example\n")
            outer = source_metadata(root)
            self.assertRegex(outer["git_commit"], r"^[0-9a-f]{40,64}$")
            self.assertTrue(outer["git_dirty"])
            captured = source_metadata(archive)
            self.assertIsNone(captured["git_commit"])
            self.assertIsNone(captured["git_dirty"])
            self.assertEqual(captured["sha256"]["foam.py"], hashlib.sha256(source.read_bytes()).hexdigest())

    def test_build_configuration_and_direct_install_revision(self):
        direct = json.dumps({"url": "file:///private/path", "vcs_info": {"commit_id": "a" * 40}})
        installed = SimpleNamespace(version="0.dev0", read_text=lambda name: direct)
        wheel = SimpleNamespace(version="1.0", read_text=lambda name: None)
        petsc = SimpleNamespace(
            Sys=SimpleNamespace(getVersion=lambda: (3, 23, 0), hasExternalPackage=lambda p: p == "mumps"),
            ScalarType=np.float64, IntType=np.int32)
        mpi = SimpleNamespace(get_vendor=lambda: ("Open MPI", (5, 0, 7)))
        with patch("run_utils.importlib.metadata.distribution",
                   side_effect=lambda name: installed if name == "firedrake" else wheel), \
                patch.dict(sys.modules, {"petsc4py.PETSc": petsc, "mpi4py.MPI": mpi}):
            captured = environment_metadata()
        self.assertEqual(captured["package_source_commits"], {"firedrake": "a" * 40})
        self.assertEqual(captured["petsc"], {"version": [3, 23, 0], "mumps_available": True,
                                            "scalar_dtype": "float64", "index_dtype": "int32"})
        self.assertEqual(captured["mpi"], {"vendor": "Open MPI", "version": [5, 0, 7]})
        self.assertNotIn("file:///private/path", json.dumps(captured))
