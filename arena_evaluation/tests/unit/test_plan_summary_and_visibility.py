"""Contract tests for robot_plan_summary and visibility metadata parity."""

from __future__ import annotations

import pathlib
from types import SimpleNamespace

import polars as pl
import pytest
import yaml

from arena_evaluation.processing.dimension_rows import episode_dimensions
from arena_evaluation.processing.pipeline import _recorded_robots_visible, _with_robots_visible
from arena_evaluation.processing.telemetry.context import PlanRecorder
from arena_evaluation.processing.telemetry.messages import Envelope, RobotRef
from arena_evaluation.processing.telemetry.writer import ROBOT_TABLES, TableSink
from arena_evaluation.storage.registry.telemetry import RobotPlanSummary
from arena_evaluation.storage.schemas import RunMetadata, TopicBundle


def _pose_stamped(x: float, y: float) -> SimpleNamespace:
    return SimpleNamespace(
        pose=SimpleNamespace(
            position=SimpleNamespace(x=x, y=y, z=0.0),
            orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
        )
    )


def _metadata(planner: str = "dwb", human_robots_visible: bool | None = None) -> RunMetadata:
    return RunMetadata(
        benchmark_id="run_test",
        planner=planner,
        map="sbend_corridor",
        stage="sbend_1",
        recording_started_at="2026-12-14T00:00:00+00:00",
        python_version="3.12",
        ros_distro="jazzy",
        modes={},
        params={},
        human_robots_visible=human_robots_visible,
    )


def test_plan_recorder_emits_summary_rows(tmp_path) -> None:
    assert "robot_plan_summary" in ROBOT_TABLES
    assert RobotPlanSummary.row_key == ("env_id", "robot_id", "t_ns", "plan_id")

    sink = TableSink(tmp_path)
    recorder = PlanRecorder(sink)
    ref = RobotRef(env_id="env_0", robot_id="env_0_jackal")

    # First plan: (0,0) -> (3,0) -> (3,4), len = 7.0, straight = 5.0
    env1 = Envelope(
        t_ns=1_000_000_000,
        ref=ref,
        schema=SimpleNamespace(name="nav_msgs/msg/Path"),
        body=SimpleNamespace(poses=[_pose_stamped(0.0, 0.0), _pose_stamped(3.0, 0.0), _pose_stamped(3.0, 4.0)]),
    )
    # Second plan: (0,0) -> (0,5), len = 5.0, straight = 5.0, delta = -2.0
    env2 = Envelope(
        t_ns=2_000_000_000,
        ref=ref,
        schema=SimpleNamespace(name="nav_msgs/msg/Path"),
        body=SimpleNamespace(poses=[_pose_stamped(0.0, 0.0), _pose_stamped(0.0, 5.0)]),
    )
    recorder.record(env1)
    recorder.record(env2)
    sink.close()

    summary = pl.read_parquet(tmp_path / "robot_plan_summary.parquet").sort("t_ns")
    assert summary.height == 2
    assert summary["plan_id"].to_list() == [0, 1]
    assert summary["plan_n_pts"].to_list() == [3, 2]
    assert summary["plan_len_m"][0] == pytest.approx(7.0, abs=1e-6)
    assert summary["plan_straight_m"][0] == pytest.approx(5.0, abs=1e-6)
    assert summary["plan_tortuosity"][0] == pytest.approx(7.0 / 5.0, abs=1e-6)
    assert summary["plan_len_delta_m"][0] is None
    assert summary["plan_len_m"][1] == pytest.approx(5.0, abs=1e-6)
    assert summary["plan_len_delta_m"][1] == pytest.approx(-2.0, abs=1e-6)


def test_visibility_metadata_parity_on_dim_episodes() -> None:
    meta = _metadata(human_robots_visible=False)
    bundle = TopicBundle(
        robot_descriptor=pl.DataFrame({"env_id": ["env_0"], "robot_id": ["env_0_jackal"], "model": ["jackal"]}),
        pedestrian_agent_states=pl.DataFrame(
            {
                "t_ns": [1_000_000_000],
                "env_id": ["env_0"],
                "ped_id": ["Pedestrian_1"],
                "ped_name": ["1"],
                "x": [1.0],
                "y": [2.0],
                "yaw": [0.0],
                "desired_speed": [1.2],
                "radius_m": [0.3],
                "policy": ["sfm"],
                "agent_type": ["adult"],
                "robot_range_offset": [0.0],
                "robot_fov_offset": [0.0],
                "robot_repulsion_gain": [1.0],
                "robot_reaction_gain": [1.0],
                "robot_blind": [False],
            }
        ),
    )
    dims = episode_dimensions(run_id="run_test", episode_id=0, metadata=meta, bundles={"env_0_jackal": bundle})
    assert dims["dim_episodes"]["human_robots_visible"].to_list() == [False]
    assert dims["dim_pedestrians"]["robot_blind"].to_list() == [True]


def test_a_plan_without_a_segment_has_no_tortuosity(tmp_path: pathlib.Path) -> None:
    sink = TableSink(tmp_path)
    PlanRecorder(sink).record(
        Envelope(
            t_ns=1_000_000_000,
            ref=RobotRef(env_id="env_0", robot_id="env_0_jackal"),
            schema=SimpleNamespace(name="nav_msgs/msg/Path"),
            body=SimpleNamespace(poses=[]),
        )
    )
    sink.close()

    summary = pl.read_parquet(tmp_path / "robot_plan_summary.parquet")
    assert summary["plan_n_pts"].to_list() == [0]
    assert summary["plan_tortuosity"].to_list() == [None]


@pytest.mark.parametrize(
    ("launch_args", "expected"),
    [
        ({}, {"aware": True, "blind": False, "unset": None}),
        ({"human.robots.visible": "False"}, {"aware": False, "blind": False, "unset": False}),
    ],
    ids=["per_contestant", "run_wide_wins"],
)
def test_visibility_comes_from_the_run_or_the_contestant_of_the_episode(tmp_path: pathlib.Path, launch_args: dict[str, str], expected: dict[str, bool | None]) -> None:
    contestants = {"aware": {"human.robots.visible": "true"}, "blind": {"human.robots.visible": False}, "unset": {}}
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(yaml.safe_dump({"launch_args": launch_args, "steps": [{"contestant": {"name": name, "args": args}} for name, args in contestants.items()]}))

    recorded = _recorded_robots_visible(manifest)

    assert {name: _with_robots_visible(_metadata(name), recorded).human_robots_visible for name in contestants} == expected
    assert _with_robots_visible(_metadata("blind", human_robots_visible=True), recorded).human_robots_visible is True
