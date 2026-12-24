"""read_episode turns a recorded mcap (truth, estimate, robot TF) into perception frames."""

from __future__ import annotations

import pathlib

import pytest

rosbag2_py = pytest.importorskip("rosbag2_py")
pytest.importorskip("trackers")

from arena_people_msgs.msg import PedestrianFrame
from geometry_msgs.msg import TransformStamped
from rclpy.serialization import serialize_message
from tf2_msgs.msg import TFMessage

from arena_evaluation.perception.episodes import base_frame_of, perceived_topics, read_episode
from arena_evaluation.perception.metrics import detection_metrics

pytestmark = pytest.mark.ros

ROBOT_NS = "arena/env_0/arena_env_node/jackal"
SEC = 1_000_000_000


def _pedestrians(stamp: float, people: list[tuple[int, float, float]]) -> PedestrianFrame:
    msg = PedestrianFrame()
    msg.header.frame_id = "map"
    msg.header.stamp.sec = int(stamp)
    msg.header.stamp.nanosec = int(round((stamp - int(stamp)) * SEC))
    position = []
    linear = []
    for _, x, vx in people:
        position.extend([x, 0.0, 0.0])
        linear.extend([vx, 0.0, 0.0])
    msg.id = [pid for pid, _, _ in people]
    msg.position = position
    msg.linear = linear
    msg.radius = [0.25] * len(people)
    msg.agent_type = [""] * len(people)
    return msg


def _robot_at_origin(stamp: float) -> TFMessage:
    transform = TransformStamped()
    transform.header.frame_id = "map"
    transform.header.stamp = _pedestrians(stamp, []).header.stamp
    transform.child_frame_id = "env_0/jackal/base_link"
    transform.transform.rotation.w = 1.0
    return TFMessage(transforms=[transform])


def _record(path: pathlib.Path) -> pathlib.Path:
    """2 s of one person walking at 1 m/s, an estimate 5 cm off with the same id, and a phantom."""
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"), rosbag2_py.ConverterOptions("cdr", "cdr"))
    for name, type_name in (("tf", "tf2_msgs/msg/TFMessage"), ("arena/env_0/arena_peds", "arena_people_msgs/msg/PedestrianFrame"), (f"{ROBOT_NS}/perceived_peds", "arena_people_msgs/msg/PedestrianFrame")):
        writer.create_topic(rosbag2_py.TopicMetadata(id=0, name=name, type=type_name, serialization_format="cdr"))
    for k in range(21):
        t = 1.0 + 0.1 * k
        writer.write("tf", serialize_message(_robot_at_origin(t)), int(t * SEC))
        writer.write("arena/env_0/arena_peds", serialize_message(_pedestrians(t, [(4, 3.0 + (t - 1.0), 1.0)])), int(t * SEC))
        estimate = _pedestrians(t, [(1, 3.05 + (t - 1.0), 1.0), (2, 6.0, 0.0)])
        writer.write(f"{ROBOT_NS}/perceived_peds", serialize_message(estimate), int((t + 0.03) * SEC))
    del writer
    return next(path.glob("*.mcap"))


def test_a_recorded_episode_becomes_scored_frames(tmp_path: pathlib.Path) -> None:
    mcap = _record(tmp_path / "episode")
    topics = perceived_topics(mcap)
    frames = read_episode(mcap, 3, topics[0])

    metrics = detection_metrics(frames)

    assert topics == [f"{ROBOT_NS}/perceived_peds"]
    assert len(frames) == 21
    assert frames[0].truth[0].id == 3_000_004 and frames[0].robot == pytest.approx((0.0, 0.0, 0.0))
    assert metrics["recall"] == 1.0 and metrics["precision"] == 0.5
    assert metrics["position_error_m"]["median"] == pytest.approx(0.05)
    assert metrics["latency_ms"]["median"] == pytest.approx(30.0, abs=1.0)


def test_the_base_frame_is_the_one_the_robot_was_recorded_with() -> None:
    topic = f"{ROBOT_NS}/perceived_peds"
    frames = {"env_0/jackal/lidar_link", "env_0/jackal/robot_base_footprint", "env_0/other/robot_base_footprint"}

    assert base_frame_of(topic, frames, frozenset({"robot_base_footprint"})) == "env_0/jackal/robot_base_footprint"
    assert base_frame_of(topic, frames, frozenset({"base_link"})) is None
