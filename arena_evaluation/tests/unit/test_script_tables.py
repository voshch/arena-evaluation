import json
import pathlib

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
