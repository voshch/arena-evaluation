import json
import math
import pathlib

import pytest
from mcap_ros2.writer import Writer

from arena_evaluation.processing.mcap_reader import MCAPReader

S = 1_000_000_000


def _read(tmp_path: pathlib.Path, records: list[tuple[str, dict, int]]):
    bag = tmp_path / "run.mcap"
    with bag.open("wb") as fh:
        writer = Writer(fh)
        schema = writer.register_msgdef("std_msgs/msg/String", "string data")
        for topic, payload, log_time in records:
            writer.write_message(topic, schema, {"data": json.dumps(payload)}, log_time=log_time)
        writer.finish()
    return MCAPReader(bag).read(tmp_path / "topics")


def test_the_reader_files_ref_messages_into_robot_ref(tmp_path: pathlib.Path) -> None:
    ref = {"mobile": {"speed": 0.75}}
    task = {"yaw_tolerance": 0.2}
    bundles = _read(
        tmp_path,
        [
            ("/env_0/jackal_0/ref", {"episode": 3, "phase": 0, "kind": "goto_pose", "goal": [25.875, 73.516, -1.571], "ref": ref, "task": task, "world": "w", "scenario": "s"}, 2 * S),
            ("/env_0/jackal_0/ref", {"episode": 3, "phase": -1, "kind": "", "goal": None, "ref": None, "task": None, "world": "w", "scenario": "s"}, 5 * S),
        ],
    )

    frame = bundles["env_0_jackal_0"].robot_ref.collect().sort("t_ns")
    assert frame["t_ns"].to_list() == [2 * S, 5 * S]
    assert frame["episode"].to_list() == [3, 3]
    assert frame["phase"].to_list() == [0, -1]
    assert frame["kind"].to_list() == ["goto_pose", ""]
    assert frame["goal_x"].to_list() == [25.875, None]
    assert frame["goal_y"].to_list() == [73.516, None]
    assert frame["goal_yaw"].to_list() == [-1.571, None]
    assert [json.loads(text) for text in frame["ref_json"]] == [ref, None]
    assert [json.loads(text) for text in frame["task_json"]] == [task, None]


PHASE = """string episode
int32 phase
string kind
string target
string instance
float64 yaw_tolerance
bool has_goal
geometry_msgs/Pose goal
string ref
arena_runtime_msgs/PhaseObject[] objects
================================================================================
MSG: geometry_msgs/Pose
geometry_msgs/Point position
geometry_msgs/Quaternion orientation
================================================================================
MSG: geometry_msgs/Point
float64 x
float64 y
float64 z
================================================================================
MSG: geometry_msgs/Quaternion
float64 x
float64 y
float64 z
float64 w
================================================================================
MSG: arena_runtime_msgs/PhaseObject
string key
string name"""


def _phase(phase: int, kind: str = "", goal: tuple[float, float, float] | None = None, ref: dict | None = None, objects: tuple[str, ...] = (), **hints: object) -> dict:
    x, y, yaw = goal or (0.0, 0.0, 0.0)
    return {
        "episode": "3",
        "phase": phase,
        "kind": kind,
        "target": "",
        "instance": "",
        "yaw_tolerance": math.nan,
        "has_goal": goal is not None,
        "goal": {"position": {"x": x, "y": y, "z": 0.0}, "orientation": {"x": 0.0, "y": 0.0, "z": math.sin(yaw / 2), "w": math.cos(yaw / 2)}},
        "ref": "" if ref is None else json.dumps(ref),
        "objects": [{"key": "subject", "name": name} for name in objects],
        **hints,
    }


def test_the_reader_files_task_phases_into_the_same_robot_ref_rows_as_ref_messages(tmp_path: pathlib.Path) -> None:
    ref = {"mobile": {"speed": 0.75}}
    goal = (25.875, 73.516, -1.571)
    phases = [
        (_phase(-1), {"goal": None, "ref": None, "task": None}),
        (_phase(0, "goto_pose", goal, ref, yaw_tolerance=0.2), {"goal": list(goal), "ref": ref, "task": {"yaw_tolerance": 0.2}}),
        (_phase(0, "goto_pose", goal, ref, ("mug",), yaw_tolerance=0.2), None),
        (_phase(1, "goto_pose", None, target="nurse", yaw_tolerance=0.26), {"goal": None, "ref": None, "task": {"follow": "nurse", "yaw_tolerance": 0.26}}),
        (_phase(1, "goto_pose", goal, target="nurse", yaw_tolerance=0.26), {"goal": list(goal), "ref": None, "task": {"follow": "nurse", "yaw_tolerance": 0.26}}),
        (_phase(2, "hold"), {"goal": None, "ref": None, "task": {"yaw_tolerance": None}}),
        (_phase(3, "reach_pose", target="home", instance="left"), {"goal": None, "ref": None, "task": {"named": "home", "instance": "left"}}),
        (_phase(4, "reach_pose"), {"goal": None, "ref": None, "task": {"named": None, "instance": ""}}),
        (_phase(5, "play_gesture", target="wave"), {"goal": None, "ref": None, "task": {"gesture": "wave", "instance": ""}}),
        (_phase(6, "grasp"), {"goal": None, "ref": None, "task": {}}),
        (_phase(-1), {"goal": None, "ref": None, "task": None}),
        (_phase(-1), {"goal": None, "ref": None, "task": None}),
    ]
    bag = tmp_path / "run.mcap"
    with bag.open("wb") as fh:
        writer = Writer(fh)
        schema = writer.register_msgdef("arena_runtime_msgs/msg/TaskPhase", PHASE)
        for i, (message, _) in enumerate(phases):
            writer.write_message("/env_0/jackal_0/task_phase", schema, message, log_time=i * S)
        writer.finish()
    new = MCAPReader(bag).read(tmp_path / "new")["env_0_jackal_0"].robot_ref.collect().sort("t_ns")

    legacy = [("/env_0/jackal_0/ref", {"episode": 3, "phase": message["phase"], "kind": message["kind"], **row}, i * S) for i, (message, row) in enumerate(phases) if row is not None]
    (tmp_path / "legacy").mkdir()
    old = _read(tmp_path / "legacy", legacy)["env_0_jackal_0"].robot_ref.collect().sort("t_ns")

    assert new.schema == old.schema
    assert new.drop("goal_yaw").rows() == old.drop("goal_yaw").rows()
    assert new["goal_yaw"].to_list() == [None if yaw is None else pytest.approx(yaw) for yaw in old["goal_yaw"]]


def test_the_reader_files_driver_status_of_every_cap_and_mount(tmp_path: pathlib.Path) -> None:
    status = {"episode": 3, "phase": 1, "state": "active", "progress": 0.42, "clock": 1.7, "fired": [{"t": 12.3, "index": 0, "text": "robot within 1.0 of ped_0"}], "error": ""}
    bundles = _read(
        tmp_path,
        [
            ("/env_0/tiago_0/script/arm/left/status", {**status, "cap": "arm", "instance": "left"}, 2 * S),
            ("/env_0/tiago_0/script/arm/right/status", {**status, "cap": "arm", "instance": "right", "state": "failed", "error": "unknown named pose"}, 3 * S),
            ("/env_0/tiago_0/script/lift/status", {**status, "cap": "lift", "instance": "", "state": "done", "progress": 1.0, "default": True, "unresolved": ["a", "b"]}, 4 * S),
            ("/env_0/jackal_0/script/mobile/status", {**status, "cap": "mobile", "instance": ""}, 5 * S),
        ],
    )

    tiago = bundles["env_0_tiago_0"].robot_script_status.collect().sort("t_ns")
    assert tiago["cap"].to_list() == ["arm", "arm", "lift"]
    assert tiago["instance"].to_list() == ["left", "right", ""]
    assert tiago["state"].to_list() == ["active", "failed", "done"]
    assert tiago["error"].to_list() == ["", "unknown named pose", ""]
    assert tiago["progress"].to_list() == [0.42, 0.42, 1.0]
    assert tiago["clock"].to_list() == [1.7, 1.7, 1.7]
    assert tiago["fired_n"].to_list() == [1, 1, 1]
    assert tiago["unresolved_n"].to_list() == [0, 0, 2]
    assert tiago["default"].to_list() == [False, False, True]
    assert tiago["episode"].to_list() == [3, 3, 3]
    assert tiago["phase"].to_list() == [1, 1, 1]
    jackal = bundles["env_0_jackal_0"].robot_script_status.collect()
    assert jackal["cap"].to_list() == ["mobile"]
