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


def test_the_longest_piece_survives_a_teleport():
    x = np.array([0.0, 0.5, 1.0, 50.0, 50.5, 51.0, 51.5, 52.0])
    y = np.zeros_like(x)
    t = (np.arange(len(x)) * 1e9).astype(np.int64)
    assert consistent_segment(x, y, t) == (3, 8)


def test_a_track_without_a_teleport_is_kept_whole():
    x = np.array([0.0, 0.5, 1.0])
    assert consistent_segment(x, np.zeros(3), (np.arange(3) * 1e9).astype(np.int64)) == (0, 3)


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
