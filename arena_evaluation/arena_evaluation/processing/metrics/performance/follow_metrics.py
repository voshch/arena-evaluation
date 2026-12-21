from __future__ import annotations

import math
import typing

import attrs
import numpy as np
import polars as pl
from arena_simulation_setup.shared.judge import PhaseMonitor
from arena_simulation_setup.shared.task import FollowPhase, TaskPhase

from arena_evaluation.processing.metrics.base import BaseMetricCalculator, Direction
from arena_evaluation.processing.metrics.common.context import EvalContext
from arena_evaluation.processing.metrics.common.events import reconstruct_events
from arena_evaluation.processing.metrics.common.rosters import strip_env
from arena_evaluation.processing.metrics.ecological.condition_metrics import bare_robot_name
from arena_evaluation.processing.metrics.performance.task_metrics import _active_phase_spans, _robot_events, _zones_for_world, replay_context
from arena_evaluation.processing.pose_segments import teleport_free
from arena_evaluation.storage.registry import Metric, MetricScope, define_metric
from arena_evaluation.storage.schemas import AlignedEpisodeBundle

SEC_NS: typing.Final[int] = 1_000_000_000
MAX_DT_S: typing.Final[float] = 0.1
CLOSE_PASS_CLEARANCE_M: typing.Final[float] = 0.5
STALL_WINDOW_S: typing.Final[float] = 3.0
STALL_MIN_S: typing.Final[float] = 1.0
STALL_SPEED_MPS: typing.Final[float] = 0.05
STALL_GOAL_DISTANCE_M: typing.Final[float] = 0.5
TURN_AWAY_WINDOW_S: typing.Final[float] = 2.0
TURN_AWAY_RAD: typing.Final[float] = math.pi / 2


@attrs.define
class _Ticks:
    phase: FollowPhase
    t: np.ndarray
    distance: np.ndarray
    seen: list[bool | None]
    radius: float | None


def _define(name: str, dtype: type[pl.DataType], unit: str, description: str) -> Metric:
    return define_metric(name, dtype, scopes=(MetricScope.ROBOT,), unit=unit, description=description, null_reason=True)


FOLLOW_DIST_ERR_MEAN = _define("follow_dist_err_mean", pl.Float64, "m", "Mean of |robot-person distance - phase follow distance| over the judged ticks of the follow phases where the person has a recorded position.")
FOLLOW_DIST_ERR_P95 = _define("follow_dist_err_p95", pl.Float64, "m", "95th percentile (linear) of |robot-person distance - phase follow distance| over the judged ticks of the follow phases where the person has a recorded position.")
FOLLOW_TIME_UNSEEN_S = _define("follow_time_unseen_s", pl.Float64, "s", "Summed judge-tick time of the follow-phase ticks where the shared judge does not see the person, each step clipped to 0..0.1 s.")
FOLLOW_LOSSES = _define("follow_losses", pl.Int64, "", "Number of maximal runs of consecutive follow-phase ticks where the shared judge does not see the person.")
FOLLOW_RECOVERED = _define("follow_recovered", pl.Int64, "", "Number of not-seen runs that end in a tick where the person is seen again.")
FOLLOW_RECOVERED_SHARE = _define("follow_recovered_share", pl.Float64, "1", "follow_recovered over follow_losses, NULL without a loss.")
FOLLOW_TIME_TO_RECOVER_MEAN_S = _define("follow_time_to_recover_mean_s", pl.Float64, "s", "Mean seconds from the first not-seen tick of a recovered run to the first seen tick after it.")
FOLLOW_GOAL_RATE_HZ = _define("follow_goal_rate_hz", pl.Float64, "Hz", "Recorded goal_pose messages inside the follow phases per follow-phase second, NULL without recorded goals.")
FOLLOW_MIN_CLEARANCE_M = _define("follow_min_clearance_m", pl.Float64, "m", "Smallest robot-person distance minus the robot radius and the followed person's disc radius.")
FOLLOW_CLOSE_PASSES = _define("follow_close_passes", pl.Int64, "", "Number of maximal runs of follow-phase ticks with a clearance below 0.5 m.")
FOLLOW_STALLS = _define("follow_stalls", pl.Int64, "", "Recorded goals inside the follow phases after which the robot stood still for 1 s, more than 0.5 m from the goal, within 3 s.")
FOLLOW_TURN_AWAYS = _define("follow_turn_aways", pl.Int64, "", "Recorded goals inside the follow phases, sent from more than 0.5 m away, after which the robot, staying more than 0.5 m from the goal for 2 s, turned its heading error up by more than 90 degrees.")


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (first, last) indices of the maximal runs of True."""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def _wrap(angle: np.ndarray | float) -> np.ndarray | float:
    return (angle + np.pi) % (2 * np.pi) - np.pi


class FollowMetricsCalculator(BaseMetricCalculator):
    """How well the robot followed its person, replayed with the shared judge over the follow phases and the recorded goals."""

    NAME = "follow_metrics"
    CATEGORY = "performance"
    REQUIRES_PEDSIM = False
    DEPENDS_ON = []
    REQUIRED_TOPICS = ["robot_task_pose"]

    OUTPUTS = (
        FOLLOW_DIST_ERR_MEAN,
        FOLLOW_DIST_ERR_P95,
        FOLLOW_TIME_UNSEEN_S,
        FOLLOW_LOSSES,
        FOLLOW_RECOVERED,
        FOLLOW_RECOVERED_SHARE,
        FOLLOW_TIME_TO_RECOVER_MEAN_S,
        FOLLOW_GOAL_RATE_HZ,
        FOLLOW_MIN_CLEARANCE_M,
        FOLLOW_CLOSE_PASSES,
        FOLLOW_STALLS,
        FOLLOW_TURN_AWAYS,
    )
    DIRECTIONS = {
        "follow_dist_err_mean": Direction.LOWER,
        "follow_dist_err_p95": Direction.LOWER,
        "follow_time_unseen_s": Direction.LOWER,
        "follow_losses": Direction.LOWER,
        "follow_recovered_share": Direction.HIGHER,
        "follow_time_to_recover_mean_s": Direction.LOWER,
        "follow_min_clearance_m": Direction.HIGHER,
        "follow_close_passes": Direction.LOWER,
        "follow_stalls": Direction.LOWER,
        "follow_turn_aways": Direction.LOWER,
    }
    PRIMARY_OUTPUTS = ["follow_dist_err_mean", "follow_time_unseen_s", "follow_recovered_share"]

    def calculate(self, episode: AlignedEpisodeBundle, prior_results: dict[str, typing.Any]) -> dict[str, typing.Any]:
        del prior_results
        results: dict[str, typing.Any] = dict.fromkeys(self.output_keys())
        spec = episode.phases
        topics = self.native_topics(episode)
        poses = topics.get("robot_task_pose")
        if not spec or not spec.get("phases") or poses is None or poses.height == 0 or not {"t_ns", "pos_x", "pos_y", "yaw"} <= set(poses.columns):
            return results
        phases = [TaskPhase.parse(p) for p in spec["phases"]]
        follows = {index: phase for index, phase in enumerate(phases) if isinstance(phase, FollowPhase)}
        if not follows:
            return results
        events = reconstruct_events(episode.semantic_snapshot)
        poses = poses.sort("t_ns")
        t_ns = poses["t_ns"].to_numpy()
        spans = _active_phase_spans(_robot_events(events, episode.robot_name or ""), int(t_ns[-1]) + 1)
        zones = _zones_for_world(self.world) or []
        ctx = replay_context(self, episode, events, poses, zones, bare_robot_name(episode.robot_name or ""))
        ticks = [self._replay(phase, spans[index], ctx, t_ns, episode) for index, phase in follows.items() if index in spans]
        ticks = [tick for tick in ticks if tick is not None]
        if not ticks:
            return results
        results.update(self._distance(ticks))
        results.update(self._loss(ticks))
        results.update(self._clearance(ticks))
        results.update(self._goals(topics.get("robot_goal_pose"), [spans[i] for i in follows if i in spans], episode))
        return results

    def _replay(self, phase: FollowPhase, span: tuple[int, int], ctx: EvalContext, t_ns: np.ndarray, episode: AlignedEpisodeBundle) -> _Ticks | None:
        lo = int(np.searchsorted(t_ns, span[0], side="left"))
        hi = int(np.searchsorted(t_ns, span[1], side="right"))
        if hi <= lo:
            return None
        monitor = PhaseMonitor(phase, "robot")
        t: list[float] = []
        distance: list[float] = []
        seen: list[bool | None] = []
        for i in range(lo, hi):
            sample = ctx.sample(i)
            if monitor.step(sample, ctx.polygons):
                break
            robot = sample.robots.get("robot")
            ped = sample.peds.get(phase.target)
            t.append(sample.t)
            distance.append(math.nan if robot is None or ped is None else math.hypot(robot[0] - ped[0], robot[1] - ped[1]))
            seen.append(monitor.seen)
            if monitor.lost:
                break
        if not t:
            return None
        return _Ticks(phase, np.array(t), np.array(distance), seen, self._ped_radius(episode, phase.target))

    @staticmethod
    def _distance(ticks: list[_Ticks]) -> dict[str, typing.Any]:
        error = np.concatenate([np.abs(tick.distance - tick.phase.distance) for tick in ticks])
        error = error[~np.isnan(error)]
        if len(error) == 0:
            return {}
        return {"follow_dist_err_mean": float(np.mean(error)), "follow_dist_err_p95": float(np.percentile(error, 95))}

    @staticmethod
    def _loss(ticks: list[_Ticks]) -> dict[str, typing.Any]:
        unseen_time = 0.0
        losses = 0
        recoveries: list[float] = []
        for tick in ticks:
            unseen = np.array([flag is False for flag in tick.seen])
            dt = np.zeros(len(tick.t))
            dt[:-1] = np.clip(np.diff(tick.t), 0.0, MAX_DT_S)
            unseen_time += float(np.sum(dt[unseen]))
            runs = _runs(unseen)
            losses += len(runs)
            recoveries.extend(tick.t[last + 1] - tick.t[first] for first, last in runs if last + 1 < len(tick.t) and tick.seen[last + 1] is True)
        return {
            "follow_time_unseen_s": unseen_time,
            "follow_losses": losses,
            "follow_recovered": len(recoveries),
            "follow_recovered_share": len(recoveries) / losses if losses else None,
            "follow_time_to_recover_mean_s": float(np.mean(recoveries)) if recoveries else None,
        }

    def _clearance(self, ticks: list[_Ticks]) -> dict[str, typing.Any]:
        runs = 0
        lowest: list[float] = []
        for tick in ticks:
            if tick.radius is None:
                continue
            distance = tick.distance[~np.isnan(tick.distance)]
            if len(distance) == 0:
                continue
            clearance = distance - self.robot_params.robot_radius - tick.radius
            lowest.append(float(np.min(clearance)))
            runs += len(_runs(clearance < CLOSE_PASS_CLEARANCE_M))
        if not lowest:
            return {}
        return {"follow_min_clearance_m": min(lowest), "follow_close_passes": runs}

    def _ped_radius(self, episode: AlignedEpisodeBundle, target: str) -> float | None:
        peds = self.native_ped_frame(episode)
        if peds is None or "radius_m" not in peds.columns:
            return None
        bare = peds["ped_name"].map_elements(strip_env, return_dtype=pl.String)
        radii = peds.filter((bare == target) | bare.str.starts_with(f"{target}/"))["radius_m"].drop_nulls().drop_nans()
        return float(radii[0]) if len(radii) else None

    def _goals(self, goals: pl.DataFrame | None, spans: list[tuple[int, int]], episode: AlignedEpisodeBundle) -> dict[str, typing.Any]:
        if goals is None or not {"t_ns", "pos_x", "pos_y"} <= set(goals.columns):
            return {}
        inside = pl.lit(False)
        for start, end in spans:
            inside = inside | ((pl.col("t_ns") >= start) & (pl.col("t_ns") < end))
        rows = goals.drop_nulls(["pos_x", "pos_y"]).filter(inside).sort("t_ns")
        if rows.height == 0:
            return {}
        seconds = sum((end - start) / SEC_NS for start, end in spans)
        results: dict[str, typing.Any] = {"follow_goal_rate_hz": rows.height / seconds if seconds > 0 else None}
        results.update(self._motion(episode, rows))
        return results

    def _motion(self, episode: AlignedEpisodeBundle, rows: pl.DataFrame) -> dict[str, typing.Any]:
        x, y, yaw, t_ns = self.resolve_native_pose(episode)
        if len(t_ns) < 2:
            return {}
        stalls = turn_aways = 0
        seconds = (t_ns - t_ns[0]) / SEC_NS
        driven_x, driven_y = teleport_free(t_ns, x, y)
        step = np.hypot(np.diff(driven_x), np.diff(driven_y)) / np.maximum(np.diff(seconds), 1e-9)
        for t0_ns, gx, gy in rows.select("t_ns", "pos_x", "pos_y").iter_rows():
            t0 = (t0_ns - t_ns[0]) / SEC_NS
            stalls += self._stalled(t0, seconds, step, x, y, gx, gy)
            turn_aways += self._turned_away(t0, seconds, x, y, yaw, gx, gy)
        return {"follow_stalls": stalls, "follow_turn_aways": turn_aways}

    @staticmethod
    def _stalled(t0: float, seconds: np.ndarray, step: np.ndarray, x: np.ndarray, y: np.ndarray, gx: float, gy: float) -> int:
        """1 if one of the segments to the poses of [t0, t0 + 3] chain into a >= 1 s stand-still away from the goal."""
        index = np.flatnonzero((seconds >= t0) & (seconds <= t0 + STALL_WINDOW_S))
        index = index[index > 0]
        still = (step[index - 1] < STALL_SPEED_MPS) & (np.hypot(x[index] - gx, y[index] - gy) > STALL_GOAL_DISTANCE_M)
        for first, last in _runs(still):
            start = max(seconds[index[first] - 1], t0)
            if seconds[index[last]] - start >= STALL_MIN_S:
                return 1
        return 0

    @staticmethod
    def _turned_away(t0: float, seconds: np.ndarray, x: np.ndarray, y: np.ndarray, yaw: np.ndarray, gx: float, gy: float) -> int:
        """1 if the robot stays > 0.5 m from the goal from t0 to t0 + 2 s and its heading error grows by more than 90 degrees."""
        start = max(int(np.searchsorted(seconds, t0, side="right")) - 1, 0)
        window = (seconds >= t0) & (seconds <= t0 + TURN_AWAY_WINDOW_S)
        window[start] = True
        if np.any(np.hypot(x[window] - gx, y[window] - gy) <= STALL_GOAL_DISTANCE_M):
            return 0
        error = np.abs(_wrap(np.arctan2(gy - y, gx - x) - yaw))
        return int(bool(np.any(error[window] - error[start] > TURN_AWAY_RAD)))


__all__ = ["FollowMetricsCalculator"]
