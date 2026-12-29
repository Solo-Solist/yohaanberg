"""Run manifests: the identity of a run (spec section 1.1 "Determinism", ticket P0-05).

``run_manifest.json`` holds only what determines the result: code version, config hash,
data release, seeds, package versions, parameters and output hashes. It contains no
wall-clock time and no random id, so two identical runs write byte-identical manifests.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from bt.common.errors import BTError
from bt.common.hashing import canonical_json, hash_object, sha256_file

MANIFEST_NAME = "run_manifest.json"
SCHEMA_VERSION = 2  # 2: added `inputs` (P1-01)
_MAX_SEED = 2**32 - 1


class ManifestError(BTError):
    """The run's identity cannot be established (for example the code version)."""


class RunManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int = SCHEMA_VERSION
    run_kind: str
    git_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    git_dirty: bool
    config_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    release_id: str | None  # data snapshot id (ticket P1-19); None only before data exists
    seeds: dict[str, int]
    params: dict[str, Any]
    python: str
    platform: str
    packages: dict[str, str]
    # Content-addressed inputs read by the run, e.g. RAW documents: storage key -> sha256.
    inputs: dict[str, str] = Field(default_factory=dict)
    outputs: dict[str, str]  # relative posix path -> sha256

    @property
    def manifest_hash(self) -> str:
        return hash_object(self.model_dump(mode="json"))

    def to_bytes(self) -> bytes:
        """Stable, human-readable bytes: sorted keys, two-space indent, trailing newline."""
        normalised = json.loads(canonical_json(self.model_dump(mode="json")))
        return (
            json.dumps(normalised, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
        ).encode()


def git_state(repo: Path) -> tuple[str, bool]:
    """``(sha, dirty)`` from git, else from ``BT_GIT_SHA`` (set at image build). Never guessed."""
    try:
        sha = _git(repo, "rev-parse", "HEAD")
        dirty = bool(_git(repo, "status", "--porcelain"))
    except (OSError, subprocess.CalledProcessError):
        env_sha = os.environ.get("BT_GIT_SHA", "")
        if len(env_sha) == 40:
            return env_sha, os.environ.get("BT_GIT_DIRTY", "0") == "1"
        raise ManifestError(
            f"cannot determine code version: {repo} is not a git checkout and BT_GIT_SHA is unset"
        ) from None
    else:
        return sha, dirty


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(  # noqa: S603 - fixed argv, no shell
        ["git", "-C", str(repo), *args],  # noqa: S607
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return result.stdout.strip()


def package_versions() -> dict[str, str]:
    """Every installed distribution, name-normalised and sorted."""
    versions: dict[str, str] = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if name:
            versions[name.lower().replace("_", "-")] = dist.version
    return dict(sorted(versions.items()))


def derive_seed(master_seed: int, label: str) -> int:
    """A stable 32-bit child seed for ``label``; independent of call order."""
    digest = hashlib.sha256(f"{master_seed}:{label}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def seed_everything(seed: int) -> None:
    """Seed the stdlib RNG and, when installed, numpy's legacy global RNG."""
    if not 0 <= seed <= _MAX_SEED:
        raise ValueError(f"seed must be in [0, {_MAX_SEED}]")
    random.seed(seed)
    try:
        import numpy as np  # type: ignore[import-not-found,unused-ignore]
    except ImportError:
        return
    np.random.seed(seed)  # pragma: no cover - numpy arrives with the research core


def hash_outputs(run_dir: Path, files: list[Path]) -> dict[str, str]:
    """sha256 of each output, keyed by its path relative to ``run_dir``."""
    out: dict[str, str] = {}
    for file in sorted(files):
        rel = file.resolve().relative_to(run_dir.resolve()).as_posix()
        if rel == MANIFEST_NAME:
            raise ManifestError("the manifest cannot list itself as an output")
        out[rel] = sha256_file(file)
    return out


def build_manifest(
    *,
    run_kind: str,
    repo: Path,
    config_hash: str,
    release_id: str | None,
    seeds: dict[str, int],
    params: dict[str, Any],
    run_dir: Path,
    output_files: list[Path],
    inputs: dict[str, str] | None = None,
) -> RunManifest:
    sha, dirty = git_state(repo)
    canonical_json(params)  # fail early if params cannot be hashed deterministically
    return RunManifest(
        run_kind=run_kind,
        git_sha=sha,
        git_dirty=dirty,
        config_hash=config_hash,
        release_id=release_id,
        seeds=dict(sorted(seeds.items())),
        params=params,
        python=platform.python_version(),
        platform=f"{platform.system()}-{platform.machine()}",
        packages=package_versions(),
        inputs=dict(sorted((inputs or {}).items())),
        outputs=hash_outputs(run_dir, output_files),
    )


def write_manifest(run_dir: Path, manifest: RunManifest) -> Path:
    path = run_dir / MANIFEST_NAME
    path.write_bytes(manifest.to_bytes())
    return path


def read_manifest(run_dir: Path) -> RunManifest:
    return RunManifest.model_validate_json((run_dir / MANIFEST_NAME).read_bytes())
