from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from arena_evaluation.processing.metrics.base import BaseMetricCalculator
from arena_evaluation.processing.metrics.performance.path_metrics import PathMetricsCalculator
from arena_evaluation.processing.pose_segments import consistent_segment, teleport_free, teleport_jumps
from arena_evaluation.processing.telemetry.tracks import Pose3, _ground_truth_track
from arena_evaluation.storage.schemas import AlignedEpisodeBundle
from robot_params_factory import make_robot_params


from arena_evaluation.processing.pose_segments import ride_arrival_times


def test_ride_arrival_times_are_rising_edges_per_entity():
    snapshot = pl.DataFrame(
        {
            "kind": ["elevator"] * 9,
            "field_name": ["just_arrived"] * 9,
            "value_bool": [False, True, True, False, True, None, True, True, True],
            "entity_name": ["lift"] * 7 + ["door"] * 2,
            "t_ns": [1, 2, 3, 4, 5, 6, 7, 3, 4],
        },
        schema_overrides={"value_bool": pl.Boolean},
    )

    assert list(ride_arrival_times(snapshot)) == [2, 3, 5, 7]


def test_sparse_ground_truth_is_one_segment():
    # 1 m/s robot sampled every 1.5 s: 1.5 m steps, no teleport
    t = np.arange(0, 30, 1.5)
    x = t * 1.0
    y = np.zeros_like(x)
    assert teleport_jumps(x, y, (t * 1e9).astype(np.int64)).size == 0


def test_reset_teleport_is_a_jump():
    t = np.arange(0, 10, 0.05)
    x = t * 1.0
    x[100:] += 20.0  # robot restaged 20 m away within one sample
    y = np.zeros_like(x)
    assert list(teleport_jumps(x, y, (t * 1e9).astype(np.int64))) == [99]


def test_distance_rule_without_time():
    x = np.array([0.0, 0.2, 0.4, 3.0, 3.2])
    y = np.zeros_like(x)
    assert list(teleport_jumps(x, y)) == [2]


TICK_NS = 100_000_000


def test_teleport_jumps_exempt_elevator_arrivals():
    from arena_evaluation.processing.pose_segments import ride_arrival_times

    x = np.array([0.0, 0.5, 1.0, 101.0, 101.5])
    y = np.zeros(5)
    log_t = (np.arange(5) * 1e9).astype(np.int64)
    assert list(teleport_jumps(x, y, log_t)) == [2]
    assert list(teleport_jumps(x, y, log_t, exempt_ns=np.array([3_500_000_000]), exempt_t_ns=log_t)) == []
    assert list(teleport_jumps(x, y, log_t, exempt_ns=np.array([9_000_000_000]), exempt_t_ns=log_t)) == [2]
    assert list(teleport_jumps(x, y, exempt_ns=np.array([3_000_000_000]), exempt_t_ns=log_t)) == []
    assert list(teleport_jumps(x, y, exempt_ns=np.array([3_000_000_000]))) == [2]

    snap = pl.DataFrame(
        {
            "t_ns": [0, 2, 3, 5, 0],
            "entity_name": ["env_0/e/0"] * 4 + ["env_0/f/0"],
            "kind": ["elevator"] * 5,
            "field_name": ["just_arrived"] * 5,
            "value_bool": [False, True, True, False, True],
        }
    )
    assert list(ride_arrival_times(snap)) == [0, 2]
    assert list(ride_arrival_times(None)) == []
    assert list(ride_arrival_times(pl.DataFrame({"t_ns": [1]}))) == []


def test_stair_crossings_are_ride_arrivals():
    import polars as pl

    from arena_evaluation.processing.pose_segments import ride_arrival_times

    snap = pl.DataFrame(
        {
            "t_ns": [0, 4, 6, 1, 3, 2, 7, 5],
            "entity_name": ["env_0/0/stairs_low"] * 3 + ["env_0/0/esc_up_low"] * 2 + ["env_0/1/lift"] + ["env_0/0/stairs_low", "env_0/0/door"],
            "kind": ["stairs"] * 3 + ["escalator"] * 2 + ["elevator", "stairs", "door"],
            "field_name": ["just_crossed"] * 5 + ["just_arrived", "running", "just_crossed"],
            "value_bool": [False, True, False, True, True, True, True, True],
        }
    )
    assert list(ride_arrival_times(snap)) == [1, 2, 4]


def test_stair_crossing_keeps_the_track_whole():
    import polars as pl

    from arena_evaluation.processing.pose_segments import ride_arrival_times

    x = np.array([9.0, 10.0, 11.0, 32.9, 33.9, 34.9])
    y = np.full(6, 2.0)
    log_t = (np.arange(6) * 1e9).astype(np.int64)
    crossing = pl.DataFrame({"t_ns": [0, 3_100_000_000], "entity_name": ["env_0/0/stairs_low"] * 2, "kind": ["stairs"] * 2, "field_name": ["just_crossed"] * 2, "value_bool": [False, True]})
    assert list(teleport_jumps(x, y, log_t)) == [2]
    assert list(teleport_jumps(x, y, log_t, exempt_ns=ride_arrival_times(crossing), exempt_t_ns=log_t)) == []


def test_the_longest_piece_survives_a_teleport():
    x = np.array([0.0, 0.5, 1.0, 50.0, 50.5, 51.0, 51.5, 52.0])
    y = np.zeros_like(x)
    t = (np.arange(len(x)) * 1e9).astype(np.int64)
    assert consistent_segment(x, y, t) == (3, 8)


def test_a_track_without_a_teleport_is_kept_whole():
    x = np.array([0.0, 0.5, 1.0])
    assert consistent_segment(x, np.zeros(3), (np.arange(3) * 1e9).astype(np.int64)) == (0, 3)


def test_no_piece_of_at_least_the_minimum_length_keeps_the_whole_track():
    x = np.array([0.0, 0.01, 50.0, 50.01])
    y = np.zeros_like(x)
    t = (np.arange(len(x)) * 1e9).astype(np.int64)
    assert consistent_segment(x, y, t) == (0, 4)


def _ride() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1 m driven at 1 m/s, a 17 m ride within one tick, 1 m driven at 1 m/s."""
    y = np.concatenate((np.linspace(0.0, 1.0, 11), np.linspace(18.0, 19.0, 11)))
    return np.arange(len(y), dtype=np.int64) * TICK_NS, np.zeros_like(y), y


def test_a_ride_leaves_only_the_driven_motion():
    t_ns, x, y = _ride()
    driven_x, driven_y = teleport_free(t_ns, x, y)
    assert np.sum(np.hypot(np.diff(driven_x), np.diff(driven_y))) == pytest.approx(2.0)


def test_a_recording_gap_keeps_the_distance_driven_in_it():
    t_ns = np.array([0, 1, 101], dtype=np.int64) * TICK_NS
    y = np.array([0.0, 0.1, 10.1])
    assert teleport_free(t_ns, np.zeros(3), y)[1] is y
    speed = BaseMetricCalculator.speed_from_pose(np.zeros(3), y, t_ns)
    assert speed[1:] == pytest.approx([1.0, 1.0])


def test_the_recorded_track_has_no_ride_speed():
    t_ns, x, y = _ride()
    track = _ground_truth_track([(int(t), Pose3(float(a), float(b), 0.0, 0.0)) for t, a, b in zip(t_ns, x, y, strict=True)])
    assert track.y.tolist() == y.tolist()
    assert np.max(np.hypot(track.vx, track.vy)) == pytest.approx(1.0)


def test_a_ride_is_no_driven_path():
    t_ns, x, y = _ride()
    data = pl.DataFrame({"t_ns": t_ns, "x": x, "y": y, "yaw": np.zeros_like(x)})
    calculator = PathMetricsCalculator(make_robot_params(robot_radius=0.2))
    episode = AlignedEpisodeBundle(episode_id=1, data=data, start_pos=[], goal_pos=[])
    assert calculator.calculate(episode, {})["path_length_m"] == pytest.approx(2.0)
    assert calculator.series_table(episode, run_id="run", robot_id="jackal_0")["y_m"].to_list() == y.tolist()
