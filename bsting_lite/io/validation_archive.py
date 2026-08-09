"""Metadata snapshot helper for the validation-run archive.

See tests/validation_runs/README.md for the full archive convention. This
just captures the "what code/versions produced this result" half
(git commit, package versions, timestamp, pass/fail) -- config/job
script/logs/outputs are copied into the run directory by whatever script
drives a given validation.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


def _git_commit(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _package_versions() -> dict[str, str]:
    versions = {}
    for pkg in ("jax", "diffrax", "equinox", "numpy", "xarray"):
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[pkg] = "not installed"
    return versions


def write_metadata(
    run_dir: Path,
    passed: bool,
    timestamp: str,
    extra: dict[str, Any] | None = None,
    repo_root: Path | None = None,
) -> Path:
    """Write metadata.json into `run_dir`. `timestamp` is caller-supplied
    (e.g. an sbatch job's submit time) since this code must not call
    datetime.now() in any context that could be replayed/retraced."""
    repo_root = repo_root or Path(__file__).resolve().parent.parent.parent
    metadata = {
        "passed": passed,
        "timestamp": timestamp,
        "git_commit": _git_commit(repo_root),
        "package_versions": _package_versions(),
        **(extra or {}),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = run_dir / "metadata.json"
    out_path.write_text(json.dumps(metadata, indent=2))
    return out_path
