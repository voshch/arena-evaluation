from __future__ import annotations

import math
import typing

import numpy as np
import polars as pl

from arena_evaluation.processing.metrics.base import BaseMetricCalculator, Direction
from arena_evaluation.processing.metrics.common.rosters import strip_env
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


def _define(name: str, dtype: type[pl.DataType], unit: str, description: str) -> Metric:
    return define_metric(name, dtype, scopes=(MetricScope.ROBOT,), unit=unit, description=description, null_reason=True)


FOLLOW_DIST_ERR_MEAN = _define("follow_dist_err_mean", pl.Float64, "m", "Mean of |distance - follow distance| over the follow status rows with a distance.")
FOLLOW_DIST_ERR_P95 = _define("follow_dist_err_p95", pl.Float64, "m", "95th percentile (linear) of |distance - follow distance| over the follow status rows with a distance.")
FOLLOW_TIME_UNSEEN_S = _define("follow_time_unseen_s", pl.Float64, "s", "Summed status time of the rows where the person was not seen, each step clipped to 0..0.1 s.")
FOLLOW_LOSSES = _define("follow_losses", pl.Int64, "", "Number of maximal runs of consecutive not-seen follow status rows.")
FOLLOW_RECOVERED = _define("follow_recovered", pl.Int64, "", "Number of not-seen runs that end in a seen row.")
FOLLOW_RECOVERED_SHARE = _define("follow_recovered_share", pl.Float64, "1", "follow_recovered over follow_losses, NULL without a loss.")
FOLLOW_TIME_TO_RECOVER_MEAN_S = _define("follow_time_to_recover_mean_s", pl.Float64, "s", "Mean seconds from the first not-seen row of a recovered run to the first seen row after it.")
FOLLOW_GOAL_RATE_HZ = _define("follow_goal_rate_hz", pl.Float64, "Hz", "Follow goals sent per status second.")
FOLLOW_UPDATES = _define("follow_updates", pl.Int64, "", "Follow goals sent as an update of the running goal.")
FOLLOW_RESENDS = _define("follow_resends", pl.Int64, "", "Follow goals sent as a resend of a new goal.")
FOLLOW_MIN_CLEARANCE_M = _define("follow_min_clearance_m", pl.Float64, "m", "Smallest robot-person distance minus the robot radius and the followed person's disc radius.")
FOLLOW_CLOSE_PASSES = _define("follow_close_passes", pl.Int64, "", "Number of maximal runs of status rows with a clearance below 0.5 m.")
FOLLOW_STALLS = _define("follow_stalls", pl.Int64, "", "Follow goals after which the robot stood still for 1 s, more than 0.5 m from the goal, within 3 s.")
FOLLOW_TURN_AWAYS = _define("follow_turn_aways", pl.Int64, "", "Follow goals sent from more than 0.5 m away after which the robot, staying more than 0.5 m from the goal for 2 s, turned its heading error up by more than 90 degrees.")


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
    """How well the robot followed its person, from the follow status rows and the robot track."""

    NAME = "follow_metrics"
    CATEGORY = "performance"
    REQUIRES_PEDSIM = False
    DEPENDS_ON = []
    REQUIRED_TOPICS = ["robot_follow_status"]

    OUTPUTS = (
        FOLLOW_DIST_ERR_MEAN,
        FOLLOW_DIST_ERR_P95,
        FOLLOW_TIME_UNSEEN_S,
        FOLLOW_LOSSES,
        FOLLOW_RECOVERED,
        FOLLOW_RECOVERED_SHARE,
        FOLLOW_TIME_TO_RECOVER_MEAN_S,
        FOLLOW_GOAL_RATE_HZ,
        FOLLOW_UPDATES,
        FOLLOW_RESENDS,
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
        status = self.native_topics(episode).get("robot_follow_status")
        if status is None or status.height == 0:
            return results
        rows = status.sort("t_ns").filter(pl.col("t").is_not_null())
        if rows.height == 0:
            return results
        t = rows["t"].to_numpy().astype(np.float64)
        seen = rows["seen"].to_list()
        results.update(self._distance(rows))
        results.update(self._loss(t, seen))
        results.update(self._goals(rows, t))
        results.update(self._clearance(episode, rows))
        results.update(self._motion(episode, rows))
        return results

    @staticmethod
    def _distance(rows: pl.DataFrame) -> dict[str, typing.Any]:
        error = np.abs(rows["distance_error"].drop_nulls().to_numpy().astype(np.float64))
        if len(error) == 0:
            return {}
        return {"follow_dist_err_mean": float(np.mean(error)), "follow_dist_err_p95": float(np.percentile(error, 95))}

    @staticmethod
    def _loss(t: np.ndarray, seen: list[bool | None]) -> dict[str, typing.Any]:
        unseen = np.array([flag is False for flag in seen])
        dt = np.zeros(len(t))
        dt[:-1] = np.clip(np.diff(t), 0.0, MAX_DT_S)
        runs = _runs(unseen)
        recoveries = [t[last + 1] - t[first] for first, last in runs if last + 1 < len(t) and seen[last + 1] is True]
        return {
            "follow_time_unseen_s": float(np.sum(dt[unseen])),
            "follow_losses": len(runs),
            "follow_recovered": len(recoveries),
            "follow_recovered_share": len(recoveries) / len(runs) if runs else None,
            "follow_time_to_recover_mean_s": float(np.mean(recoveries)) if recoveries else None,
        }

    @staticmethod
    def _goals(rows: pl.DataFrame, t: np.ndarray) -> dict[str, typing.Any]:
        sent = rows.filter(pl.col("goal_sent"))
        span = float(t[-1] - t[0])
        return {
            "follow_goal_rate_hz": sent.height / span if span > 0 else None,
            "follow_updates": int(sent.filter(pl.col("method") == "update").height),
            "follow_resends": int(sent.filter(pl.col("method") == "resend").height),
        }

    def _clearance(self, episode: AlignedEpisodeBundle, rows: pl.DataFrame) -> dict[str, typing.Any]:
        radii = {target: self._ped_radius(episode, target) for target in rows["target"].drop_nulls().unique().to_list()}
        ped_radius = np.array([np.nan if radii.get(target) is None else radii[target] for target in rows["target"].to_list()], dtype=np.float64)
        distance = rows["distance"].to_numpy().astype(np.float64)
        valid = ~np.isnan(distance) & ~np.isnan(ped_radius)
        if not valid.any():
            return {}
        clearance = distance[valid] - self.robot_params.robot_radius - ped_radius[valid]
        return {
            "follow_min_clearance_m": float(np.min(clearance)),
            "follow_close_passes": len(_runs(clearance < CLOSE_PASS_CLEARANCE_M)),
        }

    def _ped_radius(self, episode: AlignedEpisodeBundle, target: str) -> float | None:
        peds = self.native_ped_frame(episode)
        if peds is None or "radius_m" not in peds.columns:
            return None
        bare = peds["ped_name"].map_elements(strip_env, return_dtype=pl.String)
        radii = peds.filter((bare == target) | bare.str.starts_with(f"{target}/"))["radius_m"].drop_nulls().drop_nans()
        return float(radii[0]) if len(radii) else None

    def _motion(self, episode: AlignedEpisodeBundle, rows: pl.DataFrame) -> dict[str, typing.Any]:
        x, y, yaw, t_ns = self.resolve_native_pose(episode)
        goals = rows.filter(pl.col("goal_sent") & pl.col("goal_x").is_not_null() & pl.col("goal_y").is_not_null())
        if len(t_ns) < 2:
            return {}
        stalls = turn_aways = 0
        seconds = (t_ns - t_ns[0]) / SEC_NS
        step = np.hypot(np.diff(x), np.diff(y)) / np.maximum(np.diff(seconds), 1e-9)
        for t0_ns, gx, gy in goals.select("t_ns", "goal_x", "goal_y").iter_rows():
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
