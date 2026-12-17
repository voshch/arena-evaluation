from __future__ import annotations

import pytest

from arena_evaluation.benchmark import runner_plan
from arena_evaluation.benchmark.config import Contest


def test_preflight_refuses_a_scripted_mobile_mapping() -> None:
    contest = Contest.parse("c", [{"name": "replay", "mobile": {"driver": "scripted"}}])
    problems = runner_plan._preflight_contest(contest)
    assert problems == ["replay: mobile driver 'scripted' replays a task reference and cannot be a contestant, pick a planner or controller (nav2, drl, rosnav_rl, external, ...)"]


def test_preflight_refuses_a_scripted_flat_mobile_arg() -> None:
    contest = Contest.parse("c", [{"name": "replay", "robot.mobile": "scripted"}])
    assert [p.split(":", 1)[0] for p in runner_plan._preflight_contest(contest)] == ["replay"]


@pytest.mark.parametrize("cap", ["arm", "gripper", "lift"])
@pytest.mark.parametrize("form", ["flat", "bare", "mapping"])
def test_preflight_refuses_a_scripted_non_mobile_cap(cap: str, form: str) -> None:
    entry = {
        "flat": {f"robot.{cap}": "scripted"},
        "bare": {cap: "scripted"},
        "mapping": {cap: {"driver": "scripted"}},
    }[form]
    contest = Contest.parse("c", [{"name": "replay", **entry}])
    assert runner_plan._preflight_contest(contest) == [f"replay: {cap} driver 'scripted' replays a task reference and cannot be a contestant, pick a planner or controller"]


def test_preflight_names_only_the_scripted_contestants() -> None:
    contest = Contest.parse("c", [{"name": "replay", "mobile": "scripted"}, {"name": "dwb", "mobile": {"driver": "external"}}])
    assert [p.split(":", 1)[0] for p in runner_plan._preflight_contest(contest)] == ["replay"]


def test_preflight_passes_planner_contestants_without_nav2() -> None:
    contest = Contest.parse("c", [{"name": "ext", "mobile": {"driver": "external"}}, {"name": "drlvo", "mobile": "drl", "planner": "drlvo"}])
    assert runner_plan._preflight_contest(contest) == []


@pytest.mark.parametrize("entry", [{"robot.mobile_adapter": "scripted"}, {"mobile_adapter": "scripted"}, {"mobile": {"adapter": "scripted"}}, {"robot": "jackal[mobile.adapter=scripted]"}])
def test_preflight_refuses_every_spelling_of_a_scripted_adapter(entry: dict) -> None:
    contest = Contest.parse("c", [{"name": "replay", **entry}])
    assert [p.split(":", 1)[0] for p in runner_plan._preflight_contest(contest)] == ["replay"]


def test_preflight_refuses_scripted_launch_arguments_of_the_run() -> None:
    contest = Contest.parse("c", [{"name": "dwb", "mobile": {"driver": "external"}}])
    assert [p.split(":", 1)[0] for p in runner_plan._preflight_contest(contest, passthrough={"robot.arm": "scripted"})] == ["launch arguments"]


def test_preflight_refuses_a_robot_setup_it_cannot_read() -> None:
    contest = Contest.parse("c", [{"name": "replay", "robot": "absent_setup.yaml"}])
    (problem,) = runner_plan._preflight_contest(contest)
    assert problem.startswith("replay: the adapters of its robot cannot be read")


@pytest.mark.parametrize("key", ["controller", "local_planner"])
def test_preflight_refuses_an_unknown_nav2_controller(key: str) -> None:
    pytest.importorskip("arena_robots")
    contest = Contest.parse("c", [{"name": "bad", "mobile": {"driver": "nav2", key: "nope_planner"}}])

    (problem,) = runner_plan._preflight_contest(contest)

    assert problem.startswith("bad: controller 'nope_planner' has no ")
