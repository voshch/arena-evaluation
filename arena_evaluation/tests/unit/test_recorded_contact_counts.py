"""Collision counts and contact rows of recorded flatsim episodes come from one detector."""

from __future__ import annotations

import pathlib

import polars as pl
import pytest

from arena_evaluation.processing.scoped_evaluator import EvaluatedEpisode, ScopedEvaluator
from arena_evaluation.storage.schemas import AlignedEpisodeBundle
from robot_params_factory import make_robot_params

FIXTURES = pathlib.Path(__file__).parent.parent / "fixtures" / "contact_count"
JACKAL_RADIUS_M = 0.3338


def _evaluated(name: str) -> EvaluatedEpisode:
    topics = {path.stem: pl.read_parquet(path) for path in sorted((FIXTURES / name).glob("*.parquet"))}
    episode = AlignedEpisodeBundle(
        episode_id=0,
        data=pl.DataFrame(),
        start_pos=[0.0, 0.0],
        goal_pos=[10.0, 0.0],
        robot_name="env_0_jackal",
        topics=topics,
        outcome_state=2,
        outcome_info="finished",
    )
    return ScopedEvaluator(make_robot_params(robot_radius=JACKAL_RADIUS_M)).evaluate(
        episode,
        run_id="run",
        episode_id=0,
        world=None,
        episode_context={},
        pedsim_available=True,
        available_topics=set(topics),
    )


@pytest.mark.parametrize(
    ("name", "contacts", "pedestrian", "static"),
    [("near_miss", 0, 0, 0), ("dropped_tick", 2, 2, 0), ("two_targets", 10, 9, 1)],
)
def test_the_collision_amount_of_a_recorded_episode_matches_its_contact_rows(name: str, contacts: int, pedestrian: int, static: int) -> None:
    result = _evaluated(name)

    robot = result.facts.robots.row(0, named=True)
    rows = result.facts.contacts
    kinds = dict(rows.group_by("collider_kind").len().iter_rows())
    assert robot["collision_amount"] == len(rows) == contacts
    assert robot["collision_amount_pedestrian"] == kinds.get("pedestrian", 0) == pedestrian
    assert robot["collision_amount_static"] == kinds.get("static", 0) == static
    assert robot["collision_amount_wall"] == kinds.get("wall", 0) == 0
    assert rows.get_column("collision_amount").to_list() == [1] * contacts
    assert result.episode_metrics["contact_count"] == contacts


def test_a_recorded_near_miss_of_the_circumscribed_disc_is_a_success() -> None:
    robot = _evaluated("near_miss").facts.robots.row(0, named=True)

    assert robot["success"] is True
