from __future__ import annotations

import datetime
import json
import pathlib

import polars as pl
import yaml
from arena_evaluation.storage.attempts import counted_episodes, step_key, superseded_episodes, unrecorded_steps
from arena_evaluation.storage.folder_manager import FolderManager
from arena_evaluation.storage.registry.dimensions import DimEpisodes
from arena_evaluation.storage.star_schema import episode_directories, scan_dimensions

_FIRST = datetime.datetime(2026, 12, 13, 19, 43, tzinfo=datetime.UTC).timestamp()
_SECOND = datetime.datetime(2026, 12, 13, 19, 56, tzinfo=datetime.UTC).timestamp()


def _episode(run: pathlib.Path, number: int, started: str, *, stage: str = "overtake", **fields: object) -> None:
    directory = run / "episodes" / f"episode_{number:03d}"
    directory.mkdir(parents=True)
    metadata = {
        "benchmark_id": run.name,
        "planner": "mppi",
        "map": "w30",
        "stage": stage,
        "recording_started_at": started,
        "python_version": "3.12",
        "ros_distro": "jazzy",
        "modes": {},
        "params": {"stage": "nested"},
        **fields,
    }
    (directory / f"{directory.name}.yaml").write_text(yaml.safe_dump(metadata, sort_keys=False))


def _state(run: pathlib.Path, name: str = ".benchmark_state.json", **steps: tuple[str, float]) -> None:
    run.mkdir(parents=True, exist_ok=True)
    (run / name).write_text(json.dumps({"steps": {f"mppi/{stage}": {"status": status, "started_at": started} for stage, (status, started) in steps.items()}}))


def _names(paths: tuple[pathlib.Path, ...]) -> list[str]:
    return [path.name for path in paths]


def _rerun(tmp_path: pathlib.Path) -> pathlib.Path:
    run = tmp_path / "run"
    _state(run, overtake=("ok", _SECOND), follow=("ok", _FIRST))
    _episode(run, 0, "2026-12-13T19:44:00+00:00")
    _episode(run, 1, "2026-12-13T19:45:00+00:00", stage="follow")
    _episode(run, 2, "2026-12-13T19:57:00+00:00")
    return run


def test_only_the_last_attempt_of_a_step_is_counted(tmp_path: pathlib.Path) -> None:
    run = _rerun(tmp_path)
    assert _names(superseded_episodes(run)) == ["episode_000"]
    assert _names(episode_directories(run)) == ["episode_001", "episode_002"]
    assert [episode.episode_id for episode in FolderManager(tmp_path).discover_episodes("run")] == [1, 2]
    assert (run / "episodes" / "episode_000" / "episode_000.yaml").is_file()


def test_stored_dimension_rows_of_an_earlier_attempt_are_not_read(tmp_path: pathlib.Path) -> None:
    run = _rerun(tmp_path)
    schema = DimEpisodes.polars_schema()
    pl.DataFrame({name: pl.Series([0, 1, 2] if name == "episode_id" else [None] * 3, dtype=dtype) for name, dtype in schema.items()}).write_parquet(run / DimEpisodes.relative_path())
    assert scan_dimensions(run)["dim_episodes"].collect()["episode_id"].to_list() == [1, 2]


def test_a_lane_that_finished_a_step_outranks_a_later_start_of_another(tmp_path: pathlib.Path) -> None:
    run = tmp_path / "run"
    _state(run, ".benchmark_state.l1.json", overtake=("ok", _FIRST))
    _state(run, ".benchmark_state.l2.json", overtake=("failed", _SECOND))
    _episode(run, 0, "2026-12-13T19:44:00+00:00")
    assert superseded_episodes(run) == ()


def test_episodes_without_a_recorded_step_stay_counted(tmp_path: pathlib.Path) -> None:
    run = tmp_path / "run"
    _episode(run, 0, "2026-12-13T19:44:00+00:00")
    assert _names(counted_episodes(run)) == ["episode_000"]
    _state(run, follow=("ok", _SECOND))
    assert _names(counted_episodes(run)) == ["episode_000"]


def test_reference_steps_are_told_apart_from_their_contestant(tmp_path: pathlib.Path) -> None:
    run = tmp_path / "run"
    _state(run, overtake=("ok", _SECOND))
    _episode(run, 0, "2026-12-13T19:44:00+00:00", is_reference=True, reference_type="unhindered")
    assert superseded_episodes(run) == ()
    assert step_key("mppi", "overtake", "unhindered") == "mppi_unhindered/overtake"
    assert step_key("mppi_unhindered", "overtake", "unhindered") == "mppi_unhindered/overtake"


def test_a_step_is_missing_when_its_only_recording_predates_the_attempt_that_counts(tmp_path: pathlib.Path) -> None:
    run = tmp_path / "run"
    _state(run, overtake=("failed", _SECOND), follow=("ok", _FIRST), corner=("ok", _FIRST))
    _episode(run, 0, "2026-12-13T19:44:00+00:00")
    _episode(run, 1, "2026-12-13T19:45:00+00:00", stage="follow")
    assert unrecorded_steps(run) == ("mppi/corner", "mppi/overtake")
    assert unrecorded_steps(_rerun(tmp_path / "other")) == ()
