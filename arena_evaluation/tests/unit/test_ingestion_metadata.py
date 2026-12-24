"""Unit tests for arena_evaluation.ingestion.metadata (IngestionMetadata)."""

from __future__ import annotations

import subprocess

import pytest

from arena_evaluation.ingestion.metadata import IngestionMetadata
from arena_evaluation.storage.manifest import MetadataWriter


def _base_kwargs(tmp_path, **overrides) -> dict:
    """Keyword args for a deterministic create_episode_metadata call.

    workspace_dir points at a non-repo tmp dir so the git probes deterministically
    return None/False without extra mocking.
    """
    kwargs = dict(
        benchmark_id="bench_1",
        planner="contest-teb-mpc",
        stage="stage_1",
        map_name="hospital_1",
        episode_id=3,
        robot_model="jackal",
        workspace_dir=str(tmp_path),
    )
    kwargs.update(overrides)
    return kwargs


# create_episode_metadata


def test_create_episode_metadata_none_planner_is_rejected(tmp_path):
    # Suspected bug in metadata.py: split_planner_name(None) is supported, but
    # the raw `planner` argument is passed straight into RunMetadata, where
    # pydantic rejects None for the non-optional `planner` field.
    # Asserting the actual behavior so a future fix is noticed.
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        IngestionMetadata.create_episode_metadata(**_base_kwargs(tmp_path, planner=None))


# get_git_sha / is_git_dirty


def test_git_state_is_read_once_per_checkout(tmp_path):
    repo = tmp_path / "src" / "Arena"
    repo.mkdir(parents=True)
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    (repo / "a.txt").write_text("a")
    subprocess.run([*git, "add", "a.txt"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "a"], check=True)
    sha = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()

    assert IngestionMetadata.known_git_state(str(tmp_path)) is None
    assert IngestionMetadata.git_state(str(tmp_path)) == (sha, False)
    (repo / "a.txt").write_text("b")
    assert IngestionMetadata.known_git_state(str(tmp_path)) == (sha, False)
    assert IngestionMetadata.create_episode_metadata(**_base_kwargs(tmp_path)).arena_git_dirty is False


def test_episode_metadata_records_a_git_state_not_yet_read_as_unknown(tmp_path):
    meta = IngestionMetadata.create_episode_metadata(**_base_kwargs(tmp_path), git=(None, None))
    dest = tmp_path / "episode_000.yaml"
    MetadataWriter.write(meta, dest)
    loaded = MetadataWriter.read(dest)

    assert loaded.arena_git_sha is None
    assert loaded.arena_git_dirty is None


# YAML round-trip (the per-episode episode_XXX.yaml lifecycle)


def test_episode_metadata_roundtrip_through_metadata_writer(tmp_path):
    meta = IngestionMetadata.create_episode_metadata(**_base_kwargs(tmp_path))
    dest = tmp_path / "episode_000.yaml"
    MetadataWriter.write(meta, dest)
    loaded = MetadataWriter.read(dest)

    assert loaded.benchmark_id == meta.benchmark_id
    assert loaded.planner == "contest-teb-mpc"
    assert loaded.robot_model == ["jackal"]
    assert loaded.map == "hospital_1"
    assert loaded.stage == "stage_1"
    assert loaded.episode_id == 3
    assert loaded.local_planner == "teb"
    assert loaded.inter_planner == "mpc"
    assert loaded.recording_started_at == meta.recording_started_at
    assert loaded.python_version == meta.python_version
