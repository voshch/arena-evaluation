import math

import polars as pl
import pytest
from flat_peds import flat_peds
from robot_params_factory import make_robot_params

from arena_evaluation.processing.metrics.performance.follow_metrics import FollowMetricsCalculator
from arena_evaluation.processing.metrics.registry import MetricRegistry
from arena_evaluation.storage.schemas import AlignedEpisodeBundle

SEC = 1_000_000_000
ROBOT_RADIUS = 0.25
PED_RADIUS = 0.3
BYSTANDER_RADIUS = 0.9


def status(times, seen, distance=None, error=None, sent=None, method=None, goals=None):
    n = len(times)
    goals = goals or [None] * n
    return pl.DataFrame(
        {
            "t_ns": [round(t * SEC) for t in times],
            "t": [float(t) for t in times],
            "target": ["nurse"] * n,
            "seen": seen,
            "distance": distance or [None] * n,
            "distance_error": error or [None] * n,
            "goal_sent": sent or [False] * n,
            "method": method or [None] * n,
            "goal_x": [g[0] if g else None for g in goals],
            "goal_y": [g[1] if g else None for g in goals],
        },
        schema_overrides={"target": pl.String, "distance": pl.Float64, "distance_error": pl.Float64, "method": pl.String, "goal_x": pl.Float64, "goal_y": pl.Float64},
    )


def episode(rows, tracks=None, ped_radius=PED_RADIUS):
    topics = {"robot_follow_status": rows}
    if tracks is not None:
        topics["robot_tracks"] = pl.DataFrame({"t_ns": [round(t * SEC) for t, *_ in tracks], "x": [p[1] for p in tracks], "y": [p[2] for p in tracks], "yaw": [p[3] for p in tracks]})
    if ped_radius is not None:
        peds = flat_peds([(0, [{"x": 0.0, "y": 0.0, "ped_name": "env_0/bystander"}, {"x": 0.0, "y": 0.0, "ped_name": "env_0/nurse"}])])
        peds = peds.with_columns(radius_m=pl.Series([BYSTANDER_RADIUS, ped_radius], dtype=pl.Float64))
        topics["pedestrian_arena_peds"] = peds
    return AlignedEpisodeBundle(episode_id=1, data=pl.DataFrame({"t_ns": [0]}), start_pos=[0.0, 0.0, 0.0], goal_pos=[1.0, 0.0], topics=topics)


def run(ep):
    return FollowMetricsCalculator(make_robot_params(robot_radius=ROBOT_RADIUS)).calculate(ep, {})


TIMES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.6]
SEEN = [True, False, False, True, False, False, False, False]
DISTANCE = [2.0, 1.2, 0.9, None, 0.8, 1.5, 0.6, 2.0]
ERROR = [0.1, -0.3, 0.2, None, 0.4, -0.1, 0.0, 0.3]
SENT = [True, False, False, True, False, False, True, False]
METHOD = ["update", None, None, "resend", None, None, "update", None]


@pytest.fixture
def result():
    return run(episode(status(TIMES, SEEN, DISTANCE, ERROR, SENT, METHOD)))


def test_distance_error_mean_and_p95(result):
    assert result["follow_dist_err_mean"] == pytest.approx(0.2)
    assert result["follow_dist_err_p95"] == pytest.approx(0.37)


def test_unseen_time_clips_each_step_and_ignores_the_last_row(result):
    assert result["follow_time_unseen_s"] == pytest.approx(0.5)


def test_losses_recoveries_and_time_to_recover(result):
    assert result["follow_losses"] == 2
    assert result["follow_recovered"] == 1
    assert result["follow_recovered_share"] == pytest.approx(0.5)
    assert result["follow_time_to_recover_mean_s"] == pytest.approx(0.2)


def test_goal_rate_updates_and_resends(result):
    assert result["follow_goal_rate_hz"] == pytest.approx(3 / 1.6)
    assert (result["follow_updates"], result["follow_resends"]) == (2, 1)


def test_clearance_subtracts_the_robot_and_target_radii_and_counts_close_passes(result):
    assert result["follow_min_clearance_m"] == pytest.approx(0.05)
    assert result["follow_close_passes"] == 2


def test_clearance_is_null_without_a_recorded_pedestrian_radius():
    res = run(episode(status(TIMES, SEEN, DISTANCE, ERROR, SENT, METHOD), ped_radius=None))
    assert res["follow_min_clearance_m"] is None and res["follow_close_passes"] is None
    assert res["follow_dist_err_mean"] == pytest.approx(0.2)


def test_no_loss_has_no_share_or_recovery_time():
    res = run(episode(status([0.0, 0.1], [True, True])))
    assert (res["follow_losses"], res["follow_recovered"]) == (0, 0)
    assert res["follow_recovered_share"] is None and res["follow_time_to_recover_mean_s"] is None
    assert res["follow_time_unseen_s"] == 0.0


def test_empty_status_yields_only_nulls():
    res = run(episode(status([], [])))
    assert all(value is None for value in res.values())


def _track(t):
    x = 0.0 if t <= 3.0 else t - 3.0
    yaw = 0.0 if t <= 7.0 else min(math.pi, (t - 7.0) * math.pi)
    return (t, x, 0.0, yaw)


def test_stalls_and_turn_aways_count_each_goal_once():
    goals = [(10.0, 0.0)] * 3
    rows = status([0.0, 4.0, 7.0], [True] * 3, sent=[True] * 3, method=["update"] * 3, goals=goals)
    res = run(episode(rows, tracks=[_track(k * 0.5) for k in range(21)]))
    assert res["follow_stalls"] == 1
    assert res["follow_turn_aways"] == 1


def test_driving_through_a_goal_close_by_is_not_a_turn_away():
    rows = status([0.0], [True], sent=[True], method=["update"], goals=[(5.3, 0.0)])
    tracks = [(k * 0.5, 4.0 + k * 0.5, 0.0, 0.0 if k < 2 else math.pi) for k in range(6)]
    assert run(episode(rows, tracks=tracks))["follow_turn_aways"] == 0


def test_motion_metrics_are_null_without_a_robot_track():
    res = run(episode(status([0.0], [True], sent=[True], method=["update"], goals=[(1.0, 1.0)])))
    assert res["follow_stalls"] is None and res["follow_turn_aways"] is None


def test_registry_registers_follow_metrics():
    registry = MetricRegistry(make_robot_params())
    assert isinstance(registry.calculators["follow_metrics"], FollowMetricsCalculator)
