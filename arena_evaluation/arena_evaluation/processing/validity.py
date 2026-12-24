"""Ranking validity of one evaluated episode."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Final

import numpy as np
import polars as pl

from arena_evaluation.processing.pose_segments import MAX_SPEED_MPS, MIN_JUMP_M, RIDE_ARRIVAL_TOLERANCE_NS, ride_arrival_times
from arena_evaluation.storage.registry import INVALID_EPISODE_REASONS, NullReason

__all__ = [
    "ROBOT_TRACKS_TOPIC",
    "UNJUDGED_GAP_LIMIT_S",
    "UNJUDGED_TOTAL_LIMIT_S",
    "episode_validity",
    "invalid_episode",
    "teleport_reason",
]

ROBOT_TRACKS_TOPIC: Final[str] = "robot_tracks"

#: ``arena_runtime_msgs/EpisodeRecord`` terminal states: 2 SUCCESS, 3 FAILED, 4 SKIPPED, 5 FATAL.
RANKABLE_OUTCOME_STATES: Final[frozenset[int]] = frozenset({2, 3})
FATAL_OUTCOME_STATE: Final[int] = 5

#: Unjudged sim time of one episode, in total and in its largest gap, above which it is unrankable, below both it stays rankable and flagged.
UNJUDGED_TOTAL_LIMIT_S: Final[float] = 1.0
UNJUDGED_GAP_LIMIT_S: Final[float] = 0.5

#: The integrity reason ``arena_runtime``'s env node records for the ticks no sample covered.
_UNJUDGED_REASON: Final[re.Pattern[str]] = re.compile(r"^unjudged (?P<total>[0-9.]+) s in [0-9]+ gaps, largest (?P<largest>[0-9.]+) s$")

#: The integrity reason ``arena_runtime``'s env node records for a robot whose planner ticked without an input it was owed, flagged and never ranked on.
_MISSED_INPUTS_REASON: Final[re.Pattern[str]] = re.compile(r"^robot '[^']+': planner ticks without inputs: [^ ]+ [0-9]+(, [^ ]+ [0-9]+)*$")

#: The integrity reason ``arena_runtime``'s env node records for a hard lockstep channel whose registration went unanswered, flagged and never ranked on.
_UNCONFIRMED_CHANNEL_REASON: Final[re.Pattern[str]] = re.compile(r"^lockstep channel unconfirmed: [^ ]+$")


def invalid_episode(why: str) -> str:
    """``invalid_episode:<why>`` token, rejected when ``why`` is outside the declared vocabulary."""
    base = why.partition(":")[0]
    if why not in INVALID_EPISODE_REASONS and f"{base}:<topic>" not in INVALID_EPISODE_REASONS:
        raise ValueError(f"unknown invalid_episode reason {why!r}; declare it in INVALID_EPISODE_REASONS")
    return f"{NullReason.INVALID_EPISODE.value}:{why}"


def teleport_reason(tracks: pl.DataFrame | None, ride_arrivals_ns: np.ndarray | None = None) -> str | None:
    """``invalid_episode:pose_teleport`` for a jump faster than any robot, away from a ride arrival."""
    if tracks is None or not {"t_ns", "x", "y"} <= set(tracks.columns):
        return None
    rows = tracks.select("t_ns", "x", "y").drop_nulls().sort("t_ns")
    if len(rows) < 2:
        return None
    steps_m = np.hypot(
        np.diff(rows["x"].to_numpy().astype(np.float64)),
        np.diff(rows["y"].to_numpy().astype(np.float64)),
    )
    step_s = np.diff(rows["t_ns"].to_numpy().astype(np.float64)) / 1e9
    speed_mps = np.divide(steps_m, step_s, out=np.full_like(steps_m, np.inf), where=step_s > 0)
    jumps = np.flatnonzero((steps_m > MIN_JUMP_M) & (speed_mps > MAX_SPEED_MPS))
    if len(jumps) and ride_arrivals_ns is not None and len(ride_arrivals_ns):
        landing_ns = rows["t_ns"].to_numpy().astype(np.int64)[jumps + 1]
        nearest_ns = np.min(np.abs(landing_ns[:, None] - np.asarray(ride_arrivals_ns, dtype=np.int64)[None, :]), axis=1)
        jumps = jumps[nearest_ns > RIDE_ARRIVAL_TOLERANCE_NS]
    return invalid_episode("pose_teleport") if len(jumps) else None


def _env_ride_arrivals(snapshot: pl.DataFrame | None, tracks: pl.DataFrame) -> np.ndarray:
    """Ride arrival times of the semantic snapshot in the env of the robot's track."""
    if snapshot is None or "env_id" not in snapshot.columns or "env_id" not in tracks.columns:
        return ride_arrival_times(snapshot)
    return ride_arrival_times(snapshot.filter(pl.col("env_id").is_in(tracks.get_column("env_id").unique().to_list())))


def episode_validity(
    *,
    robot_tracks: pl.DataFrame | None,
    outcome_state: int | None,
    integrity: Sequence[str],
    semantic_snapshot: pl.DataFrame | None = None,
) -> tuple[bool, str | None]:
    """``(is_valid_for_ranking, invalid_reason)``: every defect found, None when the episode is rankable."""
    defects: dict[str, None] = {}
    if robot_tracks is None or robot_tracks.is_empty():
        defects[invalid_episode(f"missing_stream:{ROBOT_TRACKS_TOPIC}")] = None
    elif (jump := teleport_reason(robot_tracks, _env_ride_arrivals(semantic_snapshot, robot_tracks))) is not None:
        defects[jump] = None
    if outcome_state not in RANKABLE_OUTCOME_STATES:
        why = "simulator_error" if outcome_state == FATAL_OUTCOME_STATE else "incomplete_recording"
        defects[invalid_episode(why)] = None
    unjudged = [match for reason in integrity if (match := _UNJUDGED_REASON.match(reason)) is not None]
    missed = [reason for reason in integrity if _MISSED_INPUTS_REASON.match(reason) or _UNCONFIRMED_CHANNEL_REASON.match(reason)]
    if len(unjudged) + len(missed) < len(integrity):
        defects[invalid_episode("incomplete_recording")] = None
    if any(float(match["total"]) > UNJUDGED_TOTAL_LIMIT_S or float(match["largest"]) > UNJUDGED_GAP_LIMIT_S for match in unjudged):
        defects[invalid_episode("unjudged_ticks")] = None
    reason = ";".join(defects) or None
    return not reason, reason
