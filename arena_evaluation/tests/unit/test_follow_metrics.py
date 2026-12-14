import math

import polars as pl
import pytest
from flat_peds import flat_peds
from robot_params_factory import make_robot_params

pytest.importorskip("arena_simulation_setup.shared.judge")

import shapely
from arena_simulation_setup.shared.judge import WallGrid
from arena_simulation_setup.tree.World import Level, Zone
from arena_simulation_setup.utils.geometry import Position

from arena_evaluation.processing.metrics.common.caching import world_cache
from arena_evaluation.processing.metrics.common.zones import ZoneGeometry
from arena_evaluation.processing.metrics.ecological.condition_metrics import _wall_cache
from arena_evaluation.processing.metrics.performance.follow_metrics import FollowMetricsCalculator
from arena_evaluation.processing.metrics.registry import MetricRegistry
from arena_evaluation.storage.schemas import AlignedEpisodeBundle

SEC = 1_000_000_000
ROBOT_RADIUS = 0.25
PED_RADIUS = 0.3
BYSTANDER_RADIUS = 0.9
WORLD = "synthetic_follow"
ENTITY = "env_0/jackal_0"


def _open_room():
    corners = [Position(-5, -5), Position(15, -5), Position(15, 15), Position(-5, 15)]
    return WallGrid.of_level(Level(zones=[Zone(name="room", polygon=corners)], walls=[]))


def _calc():
    calc = FollowMetricsCalculator(make_robot_params(robot_radius=ROBOT_RADIUS))
    calc.world = WORLD
    world_cache[WORLD] = [ZoneGeometry(name="pharmacy", polygon=shapely.box(100, 100, 104, 104), max_speed=None, quiet=False, restricted=False)]
    _wall_cache[(WORLD, None)] = _open_room()
    return calc


def _snapshot():
    rows = [(0, "phase", "0"), (0, "met", ""), (0, "failed", ""), (0, "dropped", ""), (0, "violated", "")]
    return pl.DataFrame(
        {
            "t_ns": [t for t, *_ in rows],
            "entity_name": [ENTITY] * len(rows),
            "kind": ["robot"] * len(rows),
            "field_name": [field for _, field, _ in rows],
            "field_kind": ["discrete"] * len(rows),
            "value_str": [value for *_, value in rows],
            "value_num": [None] * len(rows),
            "value_bool": [None] * len(rows),
        }
    )


def _peds(frames):
    """(time_s, nurse distance from the origin or None) -> peds frame, the bystander listed first in every frame."""
    rows = []
    for t, distance in frames:
        pedestrians = [{"x": 50.0, "y": 50.0, "ped_name": "env_0/bystander"}]
        if distance is not None:
            pedestrians.append({"x": distance, "y": 0.0, "ped_name": "env_0/nurse"})
        rows.append((round(t * SEC), pedestrians))
    peds = flat_peds(rows)
    radius = pl.when(pl.col("ped_name") == "env_0/nurse").then(PED_RADIUS).otherwise(BYSTANDER_RADIUS)
    return peds.with_columns(radius_m=radius)


def _episode(frames, goals=None, tracks=None, lost_after=10.0, follows=True):
    poses = pl.DataFrame({"t_ns": [round(t * SEC) for t, _ in frames], "pos_x": [0.0] * len(frames), "pos_y": [0.0] * len(frames), "yaw": [0.0] * len(frames)})
    topics = {"robot_task_pose": poses, "pedestrian_arena_peds": _peds(frames)}
    if goals is not None:
        topics["robot_goal_pose"] = pl.DataFrame({"t_ns": [round(t * SEC) for t, *_ in goals], "pos_x": [g[1] for g in goals], "pos_y": [g[2] for g in goals], "yaw": [0.0] * len(goals)})
    if tracks is not None:
        topics["robot_tracks"] = pl.DataFrame({"t_ns": [round(t * SEC) for t, *_ in tracks], "x": [p[1] for p in tracks], "y": [p[2] for p in tracks], "yaw": [p[3] for p in tracks]})
    phase = {"follow": "nurse", "distance": 1.0, "lost_after": lost_after, "until": "nurse in pharmacy for 2"} if follows else {"goto": "pharmacy"}
    return AlignedEpisodeBundle(
        episode_id=1,
        data=pl.DataFrame({"t_ns": [0]}),
        start_pos=[0.0, 0.0, 0.0],
        goal_pos=[1.0, 0.0],
        robot_name="env_0_jackal_0",
        semantic_snapshot=_snapshot(),
        phases={"phases": [phase]},
        topics=topics,
    )


def run(ep):
    return _calc().calculate(ep, {})


FRAMES = [(0.0, 0.9), (0.1, None), (0.2, None), (0.3, 1.2), (0.4, None), (0.5, None), (0.6, 0.6), (0.7, None), (0.8, None)]
GOALS = [(0.0, 3.0, 0.0), (0.35, 3.0, 0.0), (0.6, 3.0, 0.0), (5.0, 3.0, 0.0)]


@pytest.fixture
def result():
    return run(_episode(FRAMES, goals=GOALS))


def test_distance_error_is_measured_against_the_phase_distance(result):
    assert result["follow_dist_err_mean"] == pytest.approx(0.1 / 3 + 0.2 / 3 + 0.4 / 3)
    assert result["follow_dist_err_p95"] == pytest.approx(0.38)


def test_unseen_time_clips_each_step_and_ignores_the_last_tick(result):
    assert result["follow_time_unseen_s"] == pytest.approx(0.5)


def test_losses_recoveries_and_time_to_recover(result):
    assert result["follow_losses"] == 3
    assert result["follow_recovered"] == 2
    assert result["follow_recovered_share"] == pytest.approx(2 / 3)
    assert result["follow_time_to_recover_mean_s"] == pytest.approx(0.2)


def test_clearance_uses_the_target_radius_not_the_bystander_listed_first(result):
    assert result["follow_min_clearance_m"] == pytest.approx(0.6 - ROBOT_RADIUS - PED_RADIUS)
    assert result["follow_close_passes"] == 2


def test_goal_rate_counts_goals_inside_the_follow_span_only(result):
    assert result["follow_goal_rate_hz"] == pytest.approx(3 / 0.8, rel=1e-6)


def test_losing_the_person_for_lost_after_ends_the_replay():
    frames = [(k / 10, 1.0 if k == 0 else None) for k in range(9)]
    res = run(_episode(frames, lost_after=0.25))
    assert res["follow_losses"] == 1
    assert res["follow_recovered"] == 0
    assert res["follow_recovered_share"] == 0.0
    assert res["follow_time_unseen_s"] == pytest.approx(0.3)
    assert res["follow_time_to_recover_mean_s"] is None


def test_no_loss_has_no_share_or_recovery_time():
    res = run(_episode([(0.0, 2.0), (0.1, 2.0)]))
    assert (res["follow_losses"], res["follow_recovered"]) == (0, 0)
    assert res["follow_recovered_share"] is None and res["follow_time_to_recover_mean_s"] is None
    assert res["follow_time_unseen_s"] == 0.0


def test_clearance_is_null_without_a_recorded_pedestrian_radius():
    ep = _episode(FRAMES, goals=GOALS)
    ep.topics["pedestrian_arena_peds"] = ep.topics["pedestrian_arena_peds"].drop("radius_m")
    res = run(ep)
    assert res["follow_min_clearance_m"] is None and res["follow_close_passes"] is None
    assert res["follow_dist_err_mean"] == pytest.approx(0.2333333)


def test_goal_metrics_are_null_without_recorded_goals():
    res = run(_episode(FRAMES))
    assert res["follow_goal_rate_hz"] is None
    assert res["follow_stalls"] is None and res["follow_turn_aways"] is None
    assert res["follow_losses"] == 3


def test_episode_without_a_follow_phase_yields_only_nulls():
    res = run(_episode(FRAMES, goals=GOALS, follows=False))
    assert all(value is None for value in res.values())


def test_episode_without_task_poses_yields_only_nulls():
    ep = _episode(FRAMES)
    del ep.topics["robot_task_pose"]
    assert all(value is None for value in run(ep).values())


def _track(t):
    x = 0.0 if t <= 3.0 else t - 3.0
    yaw = 0.0 if t <= 7.0 else min(math.pi, (t - 7.0) * math.pi)
    return (t, x, 0.0, yaw)


def test_stalls_and_turn_aways_count_each_goal_once():
    frames = [(k * 0.5, 2.0) for k in range(21)]
    goals = [(0.0, 10.0, 0.0), (4.0, 10.0, 0.0), (7.0, 10.0, 0.0)]
    res = run(_episode(frames, goals=goals, tracks=[_track(k * 0.5) for k in range(21)]))
    assert res["follow_stalls"] == 1
    assert res["follow_turn_aways"] == 1


def test_driving_through_a_goal_close_by_is_not_a_turn_away():
    frames = [(k * 0.5, 2.0) for k in range(6)]
    tracks = [(k * 0.5, 4.0 + k * 0.5, 0.0, 0.0 if k < 2 else math.pi) for k in range(6)]
    assert run(_episode(frames, goals=[(0.0, 5.3, 0.0)], tracks=tracks))["follow_turn_aways"] == 0


def test_motion_metrics_are_null_without_a_robot_track():
    res = run(_episode([(0.0, 2.0), (0.5, 2.0)], goals=[(0.0, 1.0, 1.0)]))
    assert res["follow_goal_rate_hz"] is not None
    assert res["follow_stalls"] is None and res["follow_turn_aways"] is None


def test_registry_registers_follow_metrics():
    registry = MetricRegistry(make_robot_params())
    assert isinstance(registry.calculators["follow_metrics"], FollowMetricsCalculator)
