"""Stretches of sim time in which a recording holds no sample of a stream its metrics read."""

from __future__ import annotations

import dataclasses
import pathlib
from typing import Final

import polars as pl

from arena_evaluation.storage.attempts import counted_episodes

RECORDING_GAP_S: Final[float] = 1.0
_STREAMS: Final[tuple[str, ...]] = ("robot_task_pose", "robot_collision_events", "robot_scan_summary", "pedestrian_arena_peds")
_NS_PER_S: Final[float] = 1e9


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class RecordingGap:
    """The longest gap of one stream of an episode."""

    episode: str
    stream: str
    robot_id: str | None
    gap_s: float
    start_s: float

    def describe(self) -> str:
        """One warning line naming the episode, the stream and the gap."""
        owner = "" if self.robot_id is None else f" of {self.robot_id}"
        return f"Warning: {self.episode} has no {self.stream}{owner} for {self.gap_s:.1f} s from sim time {self.start_s:.1f} s, its metrics miss what happened there"


def recording_gaps(benchmark_dir: pathlib.Path) -> list[RecordingGap]:
    """The longest gap over RECORDING_GAP_S of every periodic stream, by episode, stream and robot."""
    return [gap for path in counted_episodes(benchmark_dir) for stream in _STREAMS for gap in _stream_gaps(path, stream)]


def _stream_gaps(episode_dir: pathlib.Path, stream: str) -> list[RecordingGap]:
    path = episode_dir / "topics" / f"{stream}.parquet"
    if not path.is_file():
        return []
    frame = pl.read_parquet(path)
    robot = pl.col("robot_id") if "robot_id" in frame.columns else pl.lit(None, dtype=pl.String).alias("robot_id")
    gaps = (
        frame.select(robot, pl.col("t_ns").cast(pl.Int64))
        .unique()
        .sort("robot_id", "t_ns")
        .with_columns(gap_ns=pl.col("t_ns").shift(-1).over("robot_id") - pl.col("t_ns"))
        .filter(pl.col("gap_ns") > RECORDING_GAP_S * _NS_PER_S)
        .sort("gap_ns", descending=True)
        .unique("robot_id", keep="first", maintain_order=True)
        .sort("robot_id")
    )
    return [RecordingGap(episode=episode_dir.name, stream=stream, robot_id=row["robot_id"], gap_s=row["gap_ns"] / _NS_PER_S, start_s=row["t_ns"] / _NS_PER_S) for row in gaps.iter_rows(named=True)]
