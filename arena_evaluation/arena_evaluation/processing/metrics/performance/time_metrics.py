"""Episode duration, the robot's time to its goal, and idling dwell."""

from __future__ import annotations

import typing

import numpy as np
import polars as pl

from arena_evaluation.processing.metrics.base import (
    NULL_REASON_SUFFIX,
    BaseMetricCalculator,
    Direction,
)
from arena_evaluation.processing.metrics.common.routes import GOAL_TOLERANCE_M
from arena_evaluation.processing.metrics.performance.motion_metrics import (
    episode_speed_mps,
)
from arena_evaluation.processing.outcome import UNRESOLVED, outcome_verdict
from arena_evaluation.storage.registry import MetricScope, NullReason, define_metric
from arena_evaluation.storage.schemas import AlignedEpisodeBundle

NANOSECONDS_PER_SECOND: typing.Final[float] = 1e9
IDLE_SPEED_MPS: typing.Final[float] = 0.01

TIME_DIFF = define_metric(
    "time_diff",
    pl.Int64,
    scopes=(MetricScope.EPISODE,),
    unit="ns",
    description="Recorded episode duration in nanoseconds, the span of the aligned clock.",
    null_reason=True,
)
TIME_TO_GOAL = define_metric(
    "time_to_goal",
    pl.Float64,
    scopes=(MetricScope.ROBOT,),
    unit="s",
    description="Seconds from the episode start until this robot's ground-truth track comes within 1 m of its last goal after visiting its earlier goals in order. NULL when it never does, when the runtime failed the episode, and when the last goto was never sent to a planner.",
    null_reason=True,
)
IDLING_TIME = define_metric(
    "idling_time",
    pl.Float64,
    scopes=(MetricScope.ROBOT,),
    unit="s",
    description="Time spent with speed below 0.01 m/s; NULL when the filtered speed track has no sample per episode clock step.",
    null_reason=True,
)


def _mission_goals(phases: typing.Mapping[str, typing.Any] | None) -> list[tuple[typing.Sequence[float], float] | None]:
    """Position and arrival radius of each recorded goto, None for one no planner was sent."""
    if not phases:
        return []
    legs = [(phase, pose) for phase, pose in zip(phases["phases"], phases["map_poses"], strict=True) if pose is not None]
    goals: list[tuple[typing.Sequence[float], float] | None] = [None if phase.get("dispatch") is False else (pose[:2], max(GOAL_TOLERANCE_M, phase.get("tolerance_radius") or 0.0)) for phase, pose in legs]
    if goals and goals[-1] is not None:
        goals[-1] = (goals[-1][0], GOAL_TOLERANCE_M)
    return goals


class TimeMetricsCalculator(BaseMetricCalculator):
    """Episode span, the robot's time to goal, and idling time."""

    NAME = "time_metrics"
    CATEGORY = "performance"
    DEPENDS_ON = ["motion_metrics"]
    REQUIRED_TOPICS = ["robot_tracks"]

    OUTPUTS = (TIME_DIFF, TIME_TO_GOAL, IDLING_TIME)
    DIRECTIONS = {"time_to_goal": Direction.LOWER, "idling_time": Direction.LOWER}
    PRIMARY_OUTPUTS = ["time_to_goal", "idling_time"]

    def _time_to_goal(self, episode: AlignedEpisodeBundle, start_ns: int) -> tuple[float | None, str | None]:
        """Seconds from the episode start to the arrival at the last goal, with a reason when none."""
        result, success = outcome_verdict(episode.outcome_state, episode.outcome_info)
        if not success and result != UNRESOLVED:
            return None, NullReason.NOT_APPLICABLE.value
        goals = _mission_goals(episode.phases) or [(episode.goal_pos[:2], GOAL_TOLERANCE_M)]
        if goals[-1] is None:
            return None, NullReason.NOT_APPLICABLE.value
        if len(episode.goal_pos) < 2:
            return None, NullReason.REFERENCE_MISSING.value
        track = self.resolve_robot_frame(episode)
        if track is None:
            return None, f"{NullReason.TOPIC_MISSING.value}:robot_tracks"
        x, y = track["x"].to_numpy(), track["y"].to_numpy()
        arrival = 0
        for goal in goals:
            if goal is None:
                continue
            (goal_x, goal_y), radius_m = goal
            inside = np.flatnonzero((x[arrival:] - goal_x) ** 2 + (y[arrival:] - goal_y) ** 2 <= radius_m**2)
            if len(inside) == 0:
                return None, NullReason.NO_SAMPLES.value
            arrival += int(inside[0])
        return float(track["t_ns"][arrival] - start_ns) / NANOSECONDS_PER_SECOND, None

    def calculate(self, episode: AlignedEpisodeBundle, prior_results: dict[str, typing.Any]) -> dict[str, typing.Any]:
        del prior_results
        if episode.data is None or len(episode.data) == 0:
            return dict.fromkeys(("time_diff", "time_to_goal", "idling_time"))

        t_ns = episode.data["t_ns"].to_numpy()
        if len(t_ns) < 2:
            return dict.fromkeys(("time_diff", "time_to_goal", "idling_time"))

        duration_ns = int(t_ns[-1] - t_ns[0])
        goal_s, goal_reason = self._time_to_goal(episode, int(t_ns[0]))
        speed_mps, _speed_time_ns = episode_speed_mps(self, episode)
        idling_time_s: float | None = None
        if len(speed_mps) == len(t_ns):
            dt_s = np.diff(t_ns) / NANOSECONDS_PER_SECOND
            idling_time_s = float(np.sum(dt_s[speed_mps[:-1] < IDLE_SPEED_MPS]))
        return {
            "time_diff": duration_ns,
            "time_to_goal": goal_s,
            f"time_to_goal{NULL_REASON_SUFFIX}": goal_reason,
            "idling_time": idling_time_s,
        }
