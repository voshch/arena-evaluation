"""Perception metrics and occlusion on small hand-made frames."""

from __future__ import annotations

import math
import pathlib

import numpy as np
import pytest

pytest.importorskip("trackers")

from arena_evaluation.perception.metrics import Frame, Person, detection_metrics, match, person_kind, tracking_metrics
from arena_evaluation.perception.occlusion import Grid, occlusion
from arena_evaluation.perception.report import latest_episode_dirs

ROBOT = (0.0, 0.0, 0.0)  # at the origin, facing +x


def _frame(stamp: float, truth: list[Person], estimate: list[Person]) -> Frame:
    return Frame(stamp=stamp, latency=0.03, robot=ROBOT, truth=truth, estimate=estimate)


def test_a_close_estimate_finds_the_person_and_its_errors_are_measured():
    frame = _frame(0.0, [Person(1, 3.0, 0.0, 1.0, 0.0)], [Person(7, 3.1, 0.0, 0.8, 0.0)])

    metrics = detection_metrics([frame])

    assert metrics["recall"] == 1.0 and metrics["precision"] == 1.0
    assert metrics["position_error_m"]["mean"] == pytest.approx(0.1)
    assert metrics["velocity_error_mps"]["mean"] == pytest.approx(0.2)
    assert metrics["latency_ms"]["median"] == pytest.approx(30.0)


def test_an_estimate_beyond_the_gate_is_a_miss_and_a_false_alarm():
    frame = _frame(0.0, [Person(1, 3.0, 0.0, 0.0, 0.0)], [Person(7, 3.7, 0.0, 0.0, 0.0)])

    metrics = detection_metrics([frame])

    assert metrics["recall"] == 0.0 and metrics["precision"] == 0.0


def test_matching_pairs_each_person_with_one_estimate():
    frame = _frame(0.0, [Person(1, 2.0, 0.0, 0, 0), Person(2, 2.0, 0.6, 0, 0)], [Person(7, 2.0, 0.3, 0, 0)])

    assert len(match(frame)) == 1


def test_recall_is_split_by_distance_and_direction():
    truth = [Person(1, 1.0, 0.0, 0, 0), Person(2, -5.0, 0.0, 0, 0)]  # near in front, far behind
    frame = _frame(0.0, truth, [Person(7, 1.0, 0.0, 0, 0)])

    metrics = detection_metrics([frame])

    assert metrics["by_distance_m"]["0-2"]["recall"] == 1.0
    assert metrics["by_distance_m"]["4-6"]["recall"] == 0.0
    assert metrics["by_direction"]["front"]["recall"] == 1.0
    assert metrics["by_direction"]["side or rear"]["recall"] == 0.0


def test_a_new_estimate_id_for_the_same_person_is_an_id_switch():
    frames = [_frame(t, [Person(1, 3.0, 0.0, 0, 0)], [Person(7 if t < 5 else 8, 3.0, 0.0, 0, 0)]) for t in range(10)]

    metrics = tracking_metrics(frames)

    assert metrics["id_switches"] == 1
    assert metrics["MOTA"] == pytest.approx(0.9)


def test_perfect_tracking_scores_one():
    frames = [_frame(t, [Person(1, 3.0, 0.0, 0, 0)], [Person(7, 3.0, 0.0, 0, 0)]) for t in range(10)]

    metrics = tracking_metrics(frames)

    assert metrics["HOTA"] == pytest.approx(1.0) and metrics["IDF1"] == pytest.approx(1.0)


def test_a_person_behind_another_is_hidden():
    assert occlusion((0.0, 0.0), (4.0, 0.0), 0.25, others=[(2.0, 0.0)], grid=None) == 1.0


def test_a_person_beside_the_view_line_is_not_hidden():
    assert occlusion((0.0, 0.0), (4.0, 0.0), 0.25, others=[(2.0, 1.5)], grid=None) == 0.0


def test_a_wall_between_robot_and_person_hides_them():
    occupied = np.zeros((100, 100), dtype=bool)
    occupied[:, 20] = True  # a wall along x = 2 m
    grid = Grid(occupied, resolution=0.1, origin_x=0.0, origin_y=-5.0)

    assert occlusion((0.5, 0.0), (4.0, 0.0), 0.25, others=[], grid=grid) == 1.0
    assert occlusion((0.5, 0.0), (1.5, 0.0), 0.25, others=[], grid=grid) == 0.0
    assert math.isclose(occlusion((0.5, 0.0), (4.0, 0.0), 0.25, others=[], grid=None), 0.0)


def test_the_kind_of_a_person_comes_from_the_humansim_agent_type():
    assert person_kind("wheelchair_electric") == "wheelchair"
    assert person_kind("blind_white_cane") == "cane"
    assert person_kind("elder_rollator") == "walker"
    assert person_kind("patient_walking_frame") == "walker"
    assert person_kind("./grouper.yaml") == "on foot"


def test_recall_is_split_by_kind_speed_and_robot_turn():
    wheelchair = Person(1, 2.0, 0.0, 0.0, 0.0, kind="wheelchair")
    runner = Person(2, 4.0, 1.0, 2.0, 0.0)
    turning = Frame(stamp=0.0, latency=0.03, robot=ROBOT, truth=[wheelchair, runner], estimate=[Person(7, 4.0, 1.0, 2.0, 0.0)], robot_turn_rate=0.8)

    metrics = detection_metrics([turning])

    assert metrics["by_kind"]["wheelchair"]["recall"] == 0.0
    assert metrics["by_kind"]["on foot"]["recall"] == 1.0
    assert metrics["by_speed"]["standing"]["recall"] == 0.0 and metrics["by_speed"]["fast"]["recall"] == 1.0
    assert metrics["by_robot_turn"]["turning"]["recall"] == 0.5
    assert metrics["by_robot_turn"]["driving straight"]["people"] == 0


def _episode(benchmark_dir: pathlib.Path, name: str, episode_id: int, started: str) -> None:
    episode_dir = benchmark_dir / "episodes" / name
    episode_dir.mkdir(parents=True)
    meta = f"stage: s\nplanner: p\ntask_generator_episode_id: {episode_id}\nrecording_started_at: '{started}'\n"
    (episode_dir / f"{name}.yaml").write_text(meta)


def test_only_the_last_attempt_of_a_retried_episode_is_scored(tmp_path: pathlib.Path):
    _episode(tmp_path, "episode_000", 1, "2026-12-14T10:00:00")  # failed attempt
    _episode(tmp_path, "episode_001", 2, "2026-12-14T10:01:00")
    _episode(tmp_path, "episode_002", 1, "2026-12-14T11:00:00")  # the retry that counted

    names = [episode_dir.name for episode_dir in latest_episode_dirs(tmp_path)]

    assert names == ["episode_001", "episode_002"]
