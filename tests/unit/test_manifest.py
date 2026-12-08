from __future__ import annotations

import json
import random
import subprocess
from pathlib import Path

import pytest

from bt.common import manifest as m
from bt.common.config import load_config
from tests.conftest import CONFIG_DIR, REPO

SHA = "a" * 40


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> None:
        subprocess.run(
            ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
             "-c", "commit.gpgsign=false", *args],
            check=True, capture_output=True,
        )  # fmt: skip

    git("init", "-q")
    (repo / "a.txt").write_text("a")
    git("add", "-A")
    git("commit", "-q", "-m", "init")
    return repo


def _run(repo: Path, run_dir: Path, seed: int = 7) -> m.RunManifest:
    """A stand-in for a deterministic job: seeded output, then a manifest."""
    run_dir.mkdir(parents=True)
    m.seed_everything(seed)
    out = run_dir / "result.json"
    out.write_text(json.dumps([random.random() for _ in range(5)]))
    manifest = m.build_manifest(
        run_kind="unit-test",
        repo=repo,
        config_hash=load_config(CONFIG_DIR).config_hash,
        release_id=None,
        seeds={"master": seed, "cv": m.derive_seed(seed, "cv")},
        params={"horizon": 21, "universe": "NIFTY500"},
        run_dir=run_dir,
        output_files=[out],
    )
    m.write_manifest(run_dir, manifest)
    return manifest


def test_two_identical_runs_give_identical_manifests_and_outputs(
    git_repo: Path, tmp_path: Path
) -> None:
    first = _run(git_repo, tmp_path / "run1")
    second = _run(git_repo, tmp_path / "run2")
    assert first == second
    assert first.manifest_hash == second.manifest_hash
    assert (tmp_path / "run1" / m.MANIFEST_NAME).read_bytes() == (
        tmp_path / "run2" / m.MANIFEST_NAME
    ).read_bytes()
    assert first.outputs == second.outputs
    assert list(first.outputs) == ["result.json"]
    assert m.read_manifest(tmp_path / "run1") == first


def test_any_change_in_inputs_changes_the_manifest(git_repo: Path, tmp_path: Path) -> None:
    base = _run(git_repo, tmp_path / "run1")
    other_seed = _run(git_repo, tmp_path / "run2", seed=8)
    assert other_seed.manifest_hash != base.manifest_hash
    assert other_seed.outputs != base.outputs

    (git_repo / "a.txt").write_text("changed")
    dirty = _run(git_repo, tmp_path / "run3")
    assert dirty.git_dirty
    assert not base.git_dirty
    assert dirty.manifest_hash != base.manifest_hash


def test_manifest_contents(git_repo: Path, tmp_path: Path) -> None:
    manifest = _run(git_repo, tmp_path / "run")
    assert len(manifest.git_sha) == 40
    assert manifest.packages["pydantic"]
    assert list(manifest.packages) == sorted(manifest.packages)
    assert manifest.python.startswith("3.12")
    text = (tmp_path / "run" / m.MANIFEST_NAME).read_text()
    assert text.endswith("\n")
    assert json.loads(text)["schema_version"] == m.SCHEMA_VERSION
    # No wall-clock or random identity may leak into the manifest.
    assert not {"timestamp", "started_at", "run_id", "hostname"} & set(json.loads(text))


def test_git_state_falls_back_to_env_then_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    monkeypatch.delenv("BT_GIT_SHA", raising=False)
    with pytest.raises(m.ManifestError, match="cannot determine code version"):
        m.git_state(tmp_path)
    monkeypatch.setenv("BT_GIT_SHA", SHA)
    assert m.git_state(tmp_path) == (SHA, False)
    monkeypatch.setenv("BT_GIT_DIRTY", "1")
    assert m.git_state(tmp_path) == (SHA, True)
    monkeypatch.setenv("BT_GIT_SHA", "short")
    with pytest.raises(m.ManifestError):
        m.git_state(tmp_path)


def test_git_state_on_this_repo() -> None:
    sha, _dirty = m.git_state(REPO)
    assert len(sha) == 40


def test_derive_seed_is_stable_and_label_dependent() -> None:
    assert m.derive_seed(7, "cv") == m.derive_seed(7, "cv")
    assert m.derive_seed(7, "cv") != m.derive_seed(7, "model")
    assert m.derive_seed(7, "cv") != m.derive_seed(8, "cv")
    assert m.derive_seed(7, "cv") == 1083174165  # sha256('7:cv')[:4], computed with sha256sum
    assert 0 <= m.derive_seed(123456789, "x") < 2**32


def test_seed_everything_bounds_and_effect() -> None:
    m.seed_everything(1)
    a = random.random()
    m.seed_everything(1)
    assert random.random() == a
    for bad in (-1, 2**32):
        with pytest.raises(ValueError, match="seed must be in"):
            m.seed_everything(bad)


def test_bad_outputs_and_params(git_repo: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / m.MANIFEST_NAME).write_text("{}")
    with pytest.raises(m.ManifestError, match="cannot list itself"):
        m.hash_outputs(run_dir, [run_dir / m.MANIFEST_NAME])
    outside = tmp_path / "elsewhere.txt"
    outside.write_text("x")
    with pytest.raises(ValueError, match="is not in the subpath"):
        m.hash_outputs(run_dir, [outside])
    with pytest.raises(ValueError, match="NaN"):
        m.build_manifest(
            run_kind="x", repo=git_repo, config_hash="0" * 64, release_id=None, seeds={},
            params={"bad": float("nan")}, run_dir=run_dir, output_files=[],
        )  # fmt: skip
