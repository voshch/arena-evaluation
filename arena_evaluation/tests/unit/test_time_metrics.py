"""Time aggregates: the episode span, the robot's first goal arrival, and idling from the speed track."""

from __future__ import annotations

import dataclasses

import polars as pl
import pytest

from arena_evaluation.processing.metrics.base import NULL_REASON_SUFFIX
from arena_evaluation.processing.metrics.performance.motion_metrics import (
    SERIES_SCHEMA as MOTION_SERIES_SCHEMA,
)
from arena_evaluation.processing.metrics.performance.path_metrics import (
    SERIES_SCHEMA as PATH_SERIES_SCHEMA,
)
from arena_evaluation.processing.metrics.performance.time_metrics import (
    TimeMetricsCalculator,
)
from arena_evaluation.storage.schemas import AlignedEpisodeBundle
from robot_params_factory import make_robot_params

SEC = 1_000_000_000


def _calculator() -> TimeMetricsCalculator:
    return TimeMetricsCalculator(make_robot_params(robot_radius=0.2))


def _episode(
    t_ns: list[int],
    speed_mps: list[float | None] | None = None,
    goal: list[float] | None = None,
) -> AlignedEpisodeBundle:
    columns: dict[str, pl.Series] = {"t_ns": pl.Series("t_ns", t_ns, dtype=pl.Int64)}
    if speed_mps is not None:
        columns["speed_mps"] = pl.Series("speed_mps", speed_mps, dtype=pl.Float64)
    return AlignedEpisodeBundle(episode_id=1, data=pl.DataFrame(columns), start_pos=[], goal_pos=goal or [])


def _ground_truth_episode(xs: list[float], times_s: list[float], goal: list[float]) -> AlignedEpisodeBundle:
    t_ns = [int(t * SEC) for t in times_s]
    data = pl.DataFrame(
        {
            "t_ns": pl.Series("t_ns", t_ns, dtype=pl.Int64),
            "x": pl.Series("x", xs, dtype=pl.Float64),
            "y": pl.Series("y", [0.0] * len(xs), dtype=pl.Float64),
            "yaw": pl.Series("yaw", [0.0] * len(xs), dtype=pl.Float64),
        }
    )
    return AlignedEpisodeBundle(episode_id=1, data=data, start_pos=[0.0, 0.0, 0.0], goal_pos=goal)


def test_output_keys_do_not_carry_the_sample_clock():
    expected = ["time_diff", "time_to_goal", "idling_time"]

    assert TimeMetricsCalculator.output_keys() == expected
    assert "time" not in TimeMetricsCalculator.output_keys()
    assert {metric.name for metric in TimeMetricsCalculator.OUTPUTS} == set(expected)


def test_the_span_and_idling_come_from_the_recorded_speed_track():
    episode = _episode([1 * SEC, 2 * SEC, 3 * SEC, 4 * SEC], speed_mps=[0.5, 0.0, 0.0, 0.5])

    results = _calculator().calculate(episode, {})

    assert results["time_diff"] == 3 * SEC
    assert results["idling_time"] == pytest.approx(2.0)


def test_the_robot_reaches_its_goal_at_the_first_sample_within_one_metre():
    episode = _ground_truth_episode(xs=[0.0, 1.0, 2.0, 3.0], times_s=[1.0, 2.0, 3.0, 4.0], goal=[3.0, 0.0])

    results = _calculator().calculate(episode, {})

    # x = 2.0 is the first sample 1 m from the goal at x = 3.0, two seconds after the first sample.
    assert results["time_to_goal"] == pytest.approx(2.0)


def test_a_track_that_never_comes_within_one_metre_of_the_goal_has_no_time_to_goal():
    episode = _ground_truth_episode(xs=[0.0, 1.0, 2.0, 3.0], times_s=[1.0, 2.0, 3.0, 4.0], goal=[9.0, 0.0])

    results = _calculator().calculate(episode, {})

    assert results["time_to_goal"] is None
    assert results[f"time_to_goal{NULL_REASON_SUFFIX}"] == "no_samples"


def test_without_a_mission_goal_the_time_to_goal_is_null_with_its_reason():
    episode = _ground_truth_episode(xs=[0.0, 1.0], times_s=[1.0, 2.0], goal=[])

    results = _calculator().calculate(episode, {})

    assert results["time_to_goal"] is None
    assert results[f"time_to_goal{NULL_REASON_SUFFIX}"] == "reference_missing"


def _mission(*phases: dict, poses: list[list[float] | None]) -> dict:
    return {"phases": list(phases), "map_poses": poses}


_LOOP_XS = [0.0, 1.5, 3.0, 4.5, 3.0, 1.5, 0.0]
_LOOP_TIMES = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]


def test_a_tour_that_ends_where_it_starts_is_timed_at_its_return():
    episode = _ground_truth_episode(xs=_LOOP_XS, times_s=_LOOP_TIMES, goal=[0.0, 0.0])
    phases = _mission({"goto": [4.5, 0.0, 0.0]}, {"goto": [0.0, 0.0, 0.0]}, poses=[[4.5, 0.0, 0.0], [0.0, 0.0, 0.0]])

    results = _calculator().calculate(dataclasses.replace(episode, phases=phases, outcome_state=2), {})

    assert results["time_to_goal"] == 6.0


def test_a_tour_whose_first_goal_was_missed_has_no_time_to_goal():
    episode = _ground_truth_episode(xs=_LOOP_XS, times_s=_LOOP_TIMES, goal=[0.0, 0.0])
    phases = _mission({"goto": [9.0, 0.0, 0.0]}, {"goto": [0.0, 0.0, 0.0]}, poses=[[9.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

    results = _calculator().calculate(dataclasses.replace(episode, phases=phases, outcome_state=2), {})

    assert results["time_to_goal"] is None
    assert results[f"time_to_goal{NULL_REASON_SUFFIX}"] == "no_samples"


def test_an_earlier_goal_counts_as_visited_inside_its_own_tolerance():
    episode = _ground_truth_episode(xs=_LOOP_XS, times_s=_LOOP_TIMES, goal=[0.0, 0.0])
    phases = _mission({"goto": [6.4, 0.0, 0.0], "tolerance_radius": 2.0}, {"goto": [0.0, 0.0, 0.0], "tolerance_radius": 3.0}, poses=[[6.4, 0.0, 0.0], [0.0, 0.0, 0.0]])

    results = _calculator().calculate(dataclasses.replace(episode, phases=phases, outcome_state=2), {})

    assert results["time_to_goal"] == 6.0


def test_a_search_whose_pose_no_planner_was_sent_to_has_no_time_to_goal():
    episode = _ground_truth_episode(xs=_LOOP_XS, times_s=_LOOP_TIMES, goal=[0.0, 0.0])
    phases = _mission({"until": "robot sees caller within 1.0", "goto": "caller", "pose": [0.0, 0.0, 0.0], "dispatch": False}, poses=[[0.0, 0.0, 0.0]])

    results = _calculator().calculate(dataclasses.replace(episode, phases=phases, outcome_state=2), {})

    assert results["time_to_goal"] is None
    assert results[f"time_to_goal{NULL_REASON_SUFFIX}"] == "not_applicable"


@pytest.mark.parametrize(("state", "info"), [(3, "timeout"), (2, "collision"), (5, "")])
def test_an_episode_the_runtime_failed_has_no_time_to_goal(state: int, info: str):
    episode = _ground_truth_episode(xs=[0.0, 1.0, 2.0, 3.0], times_s=[1.0, 2.0, 3.0, 4.0], goal=[3.0, 0.0])

    assert _calculator().calculate(dataclasses.replace(episode, outcome_state=2), {})["time_to_goal"] == 2.0
    results = _calculator().calculate(dataclasses.replace(episode, outcome_state=state, outcome_info=info), {})

    assert results["time_to_goal"] is None
    assert results[f"time_to_goal{NULL_REASON_SUFFIX}"] == "not_applicable"


def test_a_single_sample_episode_has_no_duration_and_no_idling():
    results = _calculator().calculate(_episode([SEC]), {})

    assert results == dict.fromkeys(TimeMetricsCalculator.output_keys())


def test_without_a_speed_track_idling_is_null_and_the_span_survives():
    results = _calculator().calculate(_episode([0, SEC, 2 * SEC]), {})

    assert results["time_diff"] == 2 * SEC
    assert results["idling_time"] is None


def test_without_an_aligned_frame_every_time_output_is_absent():
    episode = AlignedEpisodeBundle(episode_id=1, data=None, start_pos=[], goal_pos=[])

    assert _calculator().calculate(episode, {}) == dict.fromkeys(TimeMetricsCalculator.output_keys())


def test_the_retired_clock_is_the_t_ns_column_of_the_series_tables():
    """Every 1NF series table already carries the sample clock as ``t_ns``, so ``time`` needs no table of its own."""
    assert "t_ns" in MOTION_SERIES_SCHEMA
    assert "t_ns" in PATH_SERIES_SCHEMA


def test_a_goal_without_a_recorded_goal_pose_has_no_time_to_goal():
    episode = _ground_truth_episode(xs=_LOOP_XS, times_s=_LOOP_TIMES, goal=[])
    phases = _mission({"goto": [0.0, 0.0, 0.0]}, poses=[[0.0, 0.0, 0.0]])

    results = _calculator().calculate(dataclasses.replace(episode, phases=phases, outcome_state=2), {})

    assert results[f"time_to_goal{NULL_REASON_SUFFIX}"] == "reference_missing"


def test_an_episode_without_a_ground_truth_track_has_no_time_to_goal():
    results = _calculator().calculate(dataclasses.replace(_episode([SEC, 2 * SEC], goal=[1.0, 0.0]), outcome_state=2), {})

    assert results[f"time_to_goal{NULL_REASON_SUFFIX}"] == "topic_missing:robot_tracks"


def test_a_goal_no_planner_was_sent_to_is_skipped_on_the_way_to_the_last():
    episode = _ground_truth_episode(xs=_LOOP_XS, times_s=_LOOP_TIMES, goal=[0.0, 0.0])
    phases = _mission({"goto": [9.0, 0.0, 0.0], "dispatch": False}, {"goto": [4.5, 0.0, 0.0]}, poses=[[9.0, 0.0, 0.0], [4.5, 0.0, 0.0]])

    results = _calculator().calculate(dataclasses.replace(episode, phases=phases, outcome_state=2), {})

    assert results["time_to_goal"] == 3.0
