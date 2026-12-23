from __future__ import annotations

import pytest

pytest.importorskip("rclpy")

from arena_evaluation.benchmark.runner_plan import recorder_args, recording_problems, with_recorded_args
from arena_evaluation.benchmark.state import Manifest

RULES = "^[*Image],**/jackal*/{scan,odom}"


def _manifest(launch_args: dict[str, str]) -> Manifest:
    return Manifest(
        run_id="run",
        created_at="",
        arena_git_sha=None,
        arena_git_dirty=False,
        cli_args=[],
        env_n=1,
        headless=True,
        config_hash="",
        simulator="flatsim",
        scale_episodes=1.0,
        suite_name="suite",
        contest_name="contest",
        suite={},
        contest=[],
        steps=[],
        launch_args=launch_args,
    )


def test_the_recorder_gets_the_record_arguments_as_typed_parameters() -> None:
    assert recorder_args({"record.mode": "hybrid", "record.mcap_on_failure": "True", "record.topics": RULES, "sim": "flatsim"}) == [
        "-p",
        'record.mode:="hybrid"',
        "-p",
        "record.mcap_on_failure:=true",
        "-p",
        f'record.topics:="{RULES}"',
    ]
    assert recorder_args({"sim": "flatsim"}) == []


def test_a_resumed_run_records_as_its_manifest_says() -> None:
    stored = {"record.topics": RULES, "record.mode": "parquet", "sim": "gazebo"}
    given = {"record.topics": "metrics", "record.mcap_on_failure": "true", "sim": "flatsim"}
    assert with_recorded_args(given, _manifest(stored)) == {"sim": "flatsim", "record.topics": RULES, "record.mode": "parquet"}
    assert with_recorded_args(given, _manifest({})) == {"sim": "flatsim"}


@pytest.mark.parametrize(
    ("launch_args", "named"),
    [
        ({}, ""),
        ({"record.topics": "^[*Image]"}, ""),
        ({"record.topics": "metrics", "record.mode": "parquet", "record.mcap_on_failure": "true"}, ""),
        ({"record.topics": "^scan"}, "jackal/scan"),
        ({"record.topics": "cmd_*"}, "jackal/scan"),
        ({"record.topics": "{scan"}, "position 1"),
        ({"record.mode": "csv"}, "csv"),
        ({"record.mcap_on_failure": "maybe"}, "maybe"),
    ],
)
def test_a_benchmark_refuses_arguments_that_break_its_metrics(launch_args: dict[str, str], named: str) -> None:
    problems = recording_problems(launch_args, ["jackal", "jackal"])
    assert (len(problems) == 1 and named in problems[0]) if named else problems == []
