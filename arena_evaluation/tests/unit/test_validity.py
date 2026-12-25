"""Ranking validity of one evaluated episode: the defects that exclude it, and none for a clean one."""

from __future__ import annotations

import polars as pl
import pytest

from arena_evaluation.processing.validity import (
    episode_validity,
    invalid_episode,
    teleport_reason,
)
from arena_evaluation.processing.pose_segments import MIN_JUMP_M

NS_PER_TICK = 100_000_000
RANKABLE_OUTCOME = 2
FATAL_OUTCOME = 5
SKIPPED_OUTCOME = 4


def _tracks(xs: list[float], ys: list[float] | None = None) -> pl.DataFrame:
    ys = [0.0] * len(xs) if ys is None else ys
    return pl.DataFrame({"t_ns": [i * NS_PER_TICK for i in range(len(xs))], "x": xs, "y": ys})


def test_a_clean_recording_is_rankable_with_no_reason() -> None:
    assert episode_validity(
        robot_tracks=_tracks([0.0, 0.1, 0.2]),
        outcome_state=RANKABLE_OUTCOME,
        integrity=(),
    ) == (True, None)


def test_a_missing_robot_stream_is_refused_with_its_reason() -> None:
    assert episode_validity(robot_tracks=None, outcome_state=RANKABLE_OUTCOME, integrity=()) == (
        False,
        invalid_episode("missing_stream:robot_tracks"),
    )


@pytest.mark.parametrize(
    ("outcome_state", "why"),
    [
        (FATAL_OUTCOME, "simulator_error"),
        (SKIPPED_OUTCOME, "incomplete_recording"),
        (None, "incomplete_recording"),
    ],
)
def test_an_outcome_that_is_not_terminal_and_rankable_is_refused(outcome_state: int | None, why: str) -> None:
    assert episode_validity(robot_tracks=_tracks([0.0, 0.1]), outcome_state=outcome_state, integrity=()) == (False, invalid_episode(why))


def test_lost_sections_in_the_recording_are_refused() -> None:
    assert episode_validity(
        robot_tracks=_tracks([0.0, 0.1]),
        outcome_state=RANKABLE_OUTCOME,
        integrity=("gap",),
    ) == (
        False,
        invalid_episode("incomplete_recording"),
    )


def test_every_defect_is_listed_once() -> None:
    _, reason = episode_validity(robot_tracks=None, outcome_state=None, integrity=("gap",))

    assert reason == ";".join(
        dict.fromkeys(
            [
                invalid_episode("missing_stream:robot_tracks"),
                invalid_episode("incomplete_recording"),
            ]
        )
    )


@pytest.mark.parametrize(
    ("step_m", "teleports"),
    [
        (MIN_JUMP_M - 0.01, False),
        (MIN_JUMP_M, False),
        (MIN_JUMP_M + 0.01, True),
    ],
)
def test_a_pose_jump_is_a_teleport_only_beyond_the_declared_step(step_m: float, teleports: bool) -> None:
    reason = teleport_reason(_tracks([0.0, step_m]))

    assert (reason == invalid_episode("pose_teleport")) is teleports


@pytest.mark.parametrize(
    ("reason", "why"),
    [
        ("unjudged 0.90 s in 3 gaps, largest 0.40 s", None),
        ("unjudged 1.20 s in 4 gaps, largest 0.40 s", "unjudged_ticks"),
        ("unjudged 0.60 s in 1 gaps, largest 0.60 s", "unjudged_ticks"),
    ],
)
def test_unjudged_sim_time_ranks_an_episode_out_only_above_its_limits(reason: str, why: str | None) -> None:
    assert episode_validity(robot_tracks=_tracks([0.0, 0.1]), outcome_state=RANKABLE_OUTCOME, integrity=(reason,)) == (why is None, None if why is None else invalid_episode(why))


def test_an_unjudged_reason_beside_another_reason_keeps_both_defects() -> None:
    _, reason = episode_validity(robot_tracks=_tracks([0.0, 0.1]), outcome_state=RANKABLE_OUTCOME, integrity=("robot moved by hand", "unjudged 2.00 s in 1 gaps, largest 2.00 s"))

    assert reason == f"{invalid_episode('incomplete_recording')};{invalid_episode('unjudged_ticks')}"


def test_ticks_without_planner_inputs_and_unconfirmed_channels_keep_the_episode_rankable() -> None:
    integrity = ("robot 'jackal': planner ticks without inputs: laser_scan 1, pedestrians 19", "lockstep channel unconfirmed: engine")
    assert episode_validity(robot_tracks=_tracks([0.0, 0.1]), outcome_state=RANKABLE_OUTCOME, integrity=integrity) == (True, None)


def test_ticks_without_planner_inputs_beside_another_reason_rank_out_for_that_reason_alone() -> None:
    integrity = ("robot moved by hand", "robot 'jackal': planner ticks without inputs: pedestrians 3")
    assert episode_validity(robot_tracks=_tracks([0.0, 0.1]), outcome_state=RANKABLE_OUTCOME, integrity=integrity) == (False, invalid_episode("incomplete_recording"))


def test_a_short_track_has_no_teleport() -> None:
    assert teleport_reason(_tracks([0.0])) is None


def test_an_undeclared_reason_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown invalid_episode reason"):
        invalid_episode("not_declared")


def _elevator_arrival(t_ns: int, env_id: str = "env_0") -> pl.DataFrame:
    return pl.DataFrame(
        {
            "t_ns": [t_ns - NS_PER_TICK, t_ns],
            "env_id": [env_id, env_id],
            "entity_name": [f"{env_id}/elevator_top/1"] * 2,
            "kind": ["elevator", "elevator"],
            "field_name": ["just_arrived", "just_arrived"],
            "value_bool": [False, True],
        }
    )


def _level_change(env_id: str = "env_0") -> pl.DataFrame:
    return _tracks([10.0, 10.0, 10.0, 10.0], [-1.5, -1.5, -40.6, -40.6]).with_columns(env_id=pl.lit(env_id))


def test_a_recorded_elevator_arrival_makes_the_level_change_no_teleport() -> None:
    assert episode_validity(robot_tracks=_level_change(), outcome_state=RANKABLE_OUTCOME, integrity=(), semantic_snapshot=_elevator_arrival(2 * NS_PER_TICK)) == (True, None)


def test_a_jump_away_from_an_arrival_or_in_another_env_stays_a_teleport() -> None:
    teleport = invalid_episode("pose_teleport")

    assert episode_validity(robot_tracks=_level_change(), outcome_state=RANKABLE_OUTCOME, integrity=())[1] == teleport
    assert episode_validity(robot_tracks=_level_change(), outcome_state=RANKABLE_OUTCOME, integrity=(), semantic_snapshot=_elevator_arrival(60 * 10 * NS_PER_TICK))[1] == teleport
    assert episode_validity(robot_tracks=_level_change(), outcome_state=RANKABLE_OUTCOME, integrity=(), semantic_snapshot=_elevator_arrival(2 * NS_PER_TICK, "env_1"))[1] == teleport


def test_a_recording_gap_is_no_teleport_but_the_same_step_in_one_sample_is() -> None:
    gap = pl.DataFrame({"t_ns": [0, NS_PER_TICK, 93 * NS_PER_TICK, 94 * NS_PER_TICK], "x": [8.57, 8.57, 5.35, 5.35], "y": [8.47, 8.47, 9.08, 9.08]})

    assert teleport_reason(gap) is None
    assert teleport_reason(_tracks([8.57, 8.57, 5.35, 5.35], [8.47, 8.47, 9.08, 9.08])) == invalid_episode("pose_teleport")
