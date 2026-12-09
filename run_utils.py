"""Small, dependency-light helpers for reproducible example outputs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile

import numpy as np


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def positive_float(value):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return value


def new_run_directory(value):
    """Reject existing results before starting an expensive solve."""
    path = Path(value)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise argparse.ArgumentTypeError(
            f"Output directory is not empty: {path}. Choose a new --output directory for this run.")
    return path


def add_common_arguments(parser, default_output="results"):
    """Add output options shared by the standalone examples."""
    parser.add_argument("--output", type=new_run_directory, default=str(default_output),
                        help="directory for numerical data, metadata and figures")
    parser.add_argument("--no-render", action="store_true",
                        help="save numerical results without generating a figure")
    return parser


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _git(root, *args):
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), *args], text=True,
            stderr=subprocess.DEVNULL, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def environment_metadata():
    """Report installed software, including PETSc when already loaded."""
    versions = {}
    for package in ("numpy", "scipy", "matplotlib", "Pillow", "firedrake",
                    "petsc4py", "mpi4py"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    result = {"python": platform.python_version(), "platform": platform.system(),
              "machine": platform.machine(), "packages": versions}
    petsc = sys.modules.get("petsc4py.PETSc")
    if petsc is not None:
        result["petsc"] = {
            "version": list(petsc.Sys.getVersion()),
            "mumps_available": bool(petsc.Sys.hasExternalPackage("mumps")),
            "scalar_dtype": np.dtype(petsc.ScalarType).name,
        }
    return result


def source_metadata():
    root = Path(__file__).resolve().parent
    status = _git(root, "status", "--porcelain", "--untracked-files=normal")
    sources = sorted(root.glob("*.py")) + sorted(root.glob("requirements*.txt"))
    return {
        "git_commit": _git(root, "rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "sha256": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in sources},
    }


def write_run(output, example, parameters, histories, fields=None, diagnostics=None):
    """Save numerical data in an empty directory, writing the manifest last.

    ``histories`` maps a simple filename stem to ``(column_names, 2D array)``.
    All arrays must be numeric and finite. Each run needs a fresh output
    directory to prevent mixing new numerical data with an older figure.
    Source hashes identify local edits even before a commit exists.
    """
    output = Path(output)
    new_run_directory(output)
    name_pattern = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*\Z")
    arrays = {}
    for name, (columns, values) in histories.items():
        if not name_pattern.fullmatch(name):
            raise ValueError(f"Invalid history name: {name!r}")
        values = np.asarray(values, dtype=float)
        if values.ndim != 2 or values.shape[1] != len(columns) or not len(values):
            raise ValueError(f"History {name!r} must have one column per header and at least one row")
        if any(not isinstance(col, str) or any(c in col for c in ",\r\n") for col in columns):
            raise ValueError("History headers must be simple CSV column names")
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite history: {name}")
        arrays[name] = (list(columns), values)
    field_arrays = {}
    for name, values in (fields or {}).items():
        if not name_pattern.fullmatch(name):
            raise ValueError(f"Invalid field name: {name!r}")
        values = np.asarray(values)
        if values.dtype.kind not in "biuf" or not np.isfinite(values).all():
            raise ValueError(f"Field {name!r} must contain finite real numerical data")
        field_arrays[name] = values
    manifest = {
        "schema_version": 1,
        "example": example,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "parameters": _jsonable(parameters),
        "diagnostics": _jsonable(diagnostics or {}),
        "environment": environment_metadata(),
        "source": source_metadata(),
        "command": sys.argv,
        "histories": {name + ".csv": {"columns": columns, "rows": len(values)}
                      for name, (columns, values) in arrays.items()},
        "fields": {name: {"shape": list(values.shape), "dtype": str(values.dtype)}
                   for name, values in field_arrays.items()},
    }
    # Validate metadata before creating any output files.
    json.dumps(manifest, allow_nan=False)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "metadata.json"
    with tempfile.TemporaryDirectory(prefix=".run-", dir=output) as temporary:
        staging = Path(temporary)
        for name, (columns, values) in arrays.items():
            np.savetxt(staging / (name + ".csv"), values, delimiter=",",
                       header=",".join(columns), comments="", fmt="%.17g")
        if field_arrays:
            np.savez_compressed(staging / "fields.npz", **field_arrays)
        data_files = sorted(staging.iterdir())
        manifest["output_sha256"] = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in data_files}
        for path in data_files:
            os.replace(path, output / path.name)
        (staging / "metadata.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(staging / "metadata.json", manifest_path)
    return output
