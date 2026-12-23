from __future__ import annotations

import pathlib
import time
from collections.abc import Callable, Iterator

import pytest

pytest.importorskip("rosbag2_py")
rclpy = pytest.importorskip("rclpy")

from arena_people_msgs.msg import PedestrianFrame
from arena_runtime_msgs.msg import RobotFleet, RobotState
from nav_msgs.msg import Path
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import Image, LaserScan

from arena_evaluation.ingestion.recorder import DataRecorderNode
from arena_evaluation.storage.manifest import MetadataWriter

ENV = "/arena/env_3/arena_env_node"


@pytest.fixture
def recorder(tmp_path: pathlib.Path) -> Iterator[Callable[[str], DataRecorderNode]]:
    nodes = []

    def build(rules: str) -> DataRecorderNode:
        nodes.append(
            DataRecorderNode(
                namespace=ENV.strip("/"),
                parameter_overrides=[
                    Parameter("record_data_dir", value=str(tmp_path / "run" / "episodes")),
                    Parameter("record.topics", value=rules),
                ],
            )
        )
        return nodes[-1]

    yield build
    for node in nodes:
        node.destroy_node()


def _fleet(*names: str) -> RobotFleet:
    fleet = RobotFleet()
    for name in names:
        state = RobotState()
        state.descriptor.ns = f"{ENV.strip('/')}/{name}"
        state.descriptor.model = "jackal"
        fleet.robots.append(state)
    return fleet


def _subscribed(node: DataRecorderNode) -> set[str]:
    return {sub.topic_name for sub in node.subs}


def _log(tmp_path: pathlib.Path) -> str:
    return (tmp_path / "run" / "recorder.log").read_text()


def test_a_topic_no_rule_includes_is_not_subscribed(recorder: Callable[[str], DataRecorderNode]) -> None:
    node = recorder("**/jackal*/{scan,odom}")
    node.robots_fleet_callback(_fleet("jackal_0"))
    node.robots_fleet_callback(_fleet("jackal_0", "jackal_1", "burger_0"))

    control = {f"{ENV}/state/{name}" for name in ("episode", "robots", "recorded_topics")}
    assert _subscribed(node) - control == {f"{ENV}/{robot}/{name}" for robot in ("jackal_0", "jackal_1") for name in ("scan", "odom")}


def test_followed_topics_are_not_written_when_no_rule_includes_them(recorder: Callable[[str], DataRecorderNode], tmp_path: pathlib.Path) -> None:
    node = recorder("scan")
    node.current_time = 1
    node._begin_episode(0, source="runner")
    node.robots_fleet_callback(_fleet("jackal_0"))
    node._write_to_bag_at(f"{ENV}/jackal_0/scan", LaserScan(), 2)
    node._stop_episode(0, outcome_state=2)

    metadata = MetadataWriter.read(tmp_path / "run" / "episodes" / "episode_000" / "episode_000.yaml")
    assert metadata.recorded_topics == [f"{ENV}/jackal_0/scan".strip("/")]
    assert metadata.record_topics == "scan"


@pytest.mark.parametrize("durability", [QoSDurabilityPolicy.VOLATILE, QoSDurabilityPolicy.TRANSIENT_LOCAL])
@pytest.mark.parametrize("reliability", [QoSReliabilityPolicy.RELIABLE, QoSReliabilityPolicy.BEST_EFFORT])
def test_a_plain_rule_adds_a_topic_of_the_graph(
    recorder: Callable[[str], DataRecorderNode],
    durability: QoSDurabilityPolicy,
    reliability: QoSReliabilityPolicy,
) -> None:
    publisher_node = rclpy.create_node("camera_of_test")
    image = f"{ENV}/jackal_0/front/image_raw"
    publisher = publisher_node.create_publisher(Image, image, QoSProfile(depth=1, durability=durability, reliability=reliability))
    node = recorder("^[*Image],**/jackal*/**[*Image]")
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        deadline = time.monotonic() + 15.0
        while (image not in _subscribed(node) or not publisher.get_subscription_count()) and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.1)
        assert publisher.get_subscription_count() == 1
        assert image in _subscribed(node)
        assert "/tf" in _subscribed(node)
    finally:
        executor.shutdown()
        publisher_node.destroy_publisher(publisher)
        publisher_node.destroy_node()


def test_a_rule_that_matched_nothing_is_named_after_the_first_episode(recorder: Callable[[str], DataRecorderNode], tmp_path: pathlib.Path) -> None:
    node = recorder("^**/debug/**,**/arena_peds,**/interactions")
    publisher = node.create_publisher(PedestrianFrame, "/arena/env_3/arena_peds", 1)
    node.current_time = 1
    node._begin_episode(0, source="runner")
    node._stop_episode(0, outcome_state=2)
    node.destroy_publisher(publisher)

    warnings = [line for line in _log(tmp_path).splitlines() if "matched no topic" in line]
    assert [rule for rule in ("^**/debug/**", "**/arena_peds", "**/interactions") if any(rule in line for line in warnings)] == ["^**/debug/**", "**/interactions"]


def test_a_rule_that_excludes_a_metric_topic_stops_the_recorder(recorder: Callable[[str], DataRecorderNode]) -> None:
    with pytest.raises(ValueError, match="excludes /tf, which the metrics read"):
        recorder("^/tf")


def test_a_late_robot_keeps_a_metric_topic_a_rule_excludes(recorder: Callable[[str], DataRecorderNode], tmp_path: pathlib.Path) -> None:
    node = recorder("^**/jackal_1/scan")
    node.robots_fleet_callback(_fleet("jackal_0", "jackal_1"))

    assert f"{ENV}/jackal_1/scan" in _subscribed(node)
    assert "recorded all the same" in _log(tmp_path)


def test_a_robot_joining_late_takes_over_its_discovered_topics(recorder: Callable[[str], DataRecorderNode]) -> None:
    publisher_node = rclpy.create_node("robot_of_test")
    plan = f"{ENV}/jackal_0/plan"
    publisher = publisher_node.create_publisher(Path, plan, 1)
    node = recorder("**/jackal*/**")
    try:
        deadline = time.monotonic() + 15.0
        while plan not in _subscribed(node) and time.monotonic() < deadline:
            node.discover_topics()
            time.sleep(0.1)
        discovered = next(sub for sub in node.subs if sub.topic_name == plan)
        node.robots_fleet_callback(_fleet("jackal_0"))
        taken_over = [sub for sub in node.subs if sub.topic_name == plan]
        assert len(taken_over) == 1
        assert taken_over[0] is not discovered
    finally:
        publisher_node.destroy_publisher(publisher)
        publisher_node.destroy_node()
