from __future__ import annotations

import pathlib

import polars as pl

from arena_evaluation.processing.recording_gaps import recording_gaps


def _stream(benchmark_dir: pathlib.Path, episode: str, stream: str, stamps_s: list[float], robot_id: str | None = "env_0_jackal") -> None:
    topics = benchmark_dir / "episodes" / episode / "topics"
    topics.mkdir(parents=True, exist_ok=True)
    frame = pl.DataFrame({"t_ns": [round(stamp * 1e9) for stamp in stamps_s]}, schema={"t_ns": pl.Int64})
    if robot_id is not None:
        frame = frame.with_columns(robot_id=pl.lit(robot_id))
    frame.write_parquet(topics / f"{stream}.parquet")


def test_a_long_gap_is_named_with_its_episode_stream_and_length(tmp_path: pathlib.Path) -> None:
    _stream(tmp_path, "episode_000", "robot_task_pose", [0.0, 0.1, 0.2, 1.2])
    _stream(tmp_path, "episode_001", "robot_task_pose", [5.0, 5.1, 12.8, 12.9, 14.0])
    _stream(tmp_path, "episode_001", "pedestrian_arena_peds", [5.0, 5.0, 5.1, 7.6], robot_id=None)

    lines = [gap.describe() for gap in recording_gaps(tmp_path)]

    assert lines == [
        "Warning: episode_001 has no robot_task_pose of env_0_jackal for 7.7 s from sim time 5.1 s, its metrics miss what happened there",
        "Warning: episode_001 has no pedestrian_arena_peds for 2.5 s from sim time 5.1 s, its metrics miss what happened there",
    ]


def test_robots_that_alternate_hide_no_gap(tmp_path: pathlib.Path) -> None:
    topics = tmp_path / "episodes" / "episode_000" / "topics"
    topics.mkdir(parents=True)
    pl.DataFrame({"t_ns": [0, 10**9, 2 * 10**9, 3 * 10**9], "robot_id": ["a", "b", "a", "b"]}).write_parquet(topics / "robot_task_pose.parquet")

    assert [(gap.robot_id, gap.gap_s) for gap in recording_gaps(tmp_path)] == [("a", 2.0), ("b", 2.0)]
