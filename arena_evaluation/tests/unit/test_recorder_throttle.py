"""Unit tests for the recorder rate gate, config contract, tf stamping and initial-pose attribution."""

from __future__ import annotations

import math
import pathlib
from collections.abc import Callable

import pytest

pytest.importorskip("rosbag2_py")
pytest.importorskip("rclpy")

import rosbag2_py
from arena_runtime_msgs.msg import RobotFleet, RobotState
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped, TwistStamped
from mcap.reader import make_reader
from rclpy.parameter import Parameter
from rclpy.serialization import deserialize_message, serialize_message
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage

from arena_evaluation.ingestion.recorder import DataRecorderNode, RateGate, header_stamp_ns, leads_with_header, min_interval_ns
from arena_evaluation.processing.telemetry.messages import robot_id_of, topic_parts

_CONVERTER = rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr")


@pytest.fixture
def make_node(tmp_path_factory):
    nodes = []

    def build(
        *,
        record_rates_hz: dict[str, float] | None = None,
        current_time: int | None = None,
    ) -> DataRecorderNode:
        root = tmp_path_factory.mktemp("recorder")
        node = DataRecorderNode(
            namespace="env_0",
            parameter_overrides=[
                Parameter("record_data_dir", value=str(root / "episodes")),
                Parameter("record.mode", value="mcap"),
            ],
        )
        nodes.append(node)
        node.current_time = current_time
        node.record_rates_hz = record_rates_hz if record_rates_hz is not None else {}
        node.tf_frames = []
        return node

    yield build
    for node in nodes:
        node.destroy_node()


def _mcap_rows(path: pathlib.Path) -> list[tuple[str, bytes, int]]:
    with path.open("rb") as f:
        return [(channel.topic, message.data, message.log_time) for _, channel, message in make_reader(f).iter_messages()]


def _bag(node: DataRecorderNode, uri: pathlib.Path) -> Callable[[], list[tuple[str, bytes, int]]]:
    """Point the node at a real writer on uri, returning a closure that closes it and reads the bag back."""
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(uri), storage_id="mcap"), _CONVERTER)
    node.writer = writer

    def read() -> list[tuple[str, bytes, int]]:
        if node.writer is not None:
            node.writer.close()
            node.writer = None
        return [row for path in sorted(uri.glob("*.mcap")) for row in _mcap_rows(path)]

    return read


def _strings(rows: list[tuple[str, bytes, int]]) -> list[tuple[int, str]]:
    return [(ts, deserialize_message(data, String).data) for _, data, ts in rows]


def _transform(frame_id: str, child_frame_id: str, x: float, stamp_ns: int) -> TransformStamped:
    tf = TransformStamped()
    tf.header.frame_id = frame_id
    tf.child_frame_id = child_frame_id
    tf.header.stamp.sec = stamp_ns // 1_000_000_000
    tf.header.stamp.nanosec = stamp_ns % 1_000_000_000
    tf.transform.translation.x = x
    return tf


def _tf_message(*pairs: tuple[str, str, float, int]) -> bytes:
    return serialize_message(TFMessage(transforms=[_transform(*pair) for pair in pairs]))


def _tf_writes(
    rows: list[tuple[str, bytes, int]],
) -> list[tuple[int, dict[str, float]]]:
    """(timestamp, {child_frame: x}) for every /tf message in the bag."""
    return [
        (
            ts,
            {transform.child_frame_id: transform.transform.translation.x for transform in deserialize_message(data, TFMessage).transforms},
        )
        for topic, data, ts in rows
        if topic == "tf"
    ]


def _initial_pose(frame_id: str) -> PoseWithCovarianceStamped:
    msg = PoseWithCovarianceStamped()
    msg.header.frame_id = frame_id
    return msg


def _fleet(*robots: tuple[str, str]) -> RobotFleet:
    fleet = RobotFleet()
    fleet.robots = [_robot_state(ns, model) for ns, model in robots]
    return fleet


def _robot_state(namespace: str, model: str) -> RobotState:
    state = RobotState()
    state.descriptor.ns = namespace
    state.descriptor.model = model
    return state


def _config_node(make_node: Callable[..., DataRecorderNode], tmp_path: pathlib.Path, text: str) -> DataRecorderNode:
    config_dir = tmp_path / "share" / "config"
    config_dir.mkdir(parents=True)
    (config_dir / "data_recorder_config.yaml").write_text(text)
    node = make_node()
    node.base_dir = str(tmp_path / "share")
    return node


@pytest.fixture
def env_node(tmp_path: pathlib.Path):
    node = DataRecorderNode(
        namespace="env_0",
        parameter_overrides=[
            Parameter("record_data_dir", value=str(tmp_path / "episodes")),
            Parameter("record.mode", value="mcap"),
        ],
    )
    yield node
    node.destroy_node()


def test_initialpose_is_written_under_the_robot_its_frame_names(
    env_node: DataRecorderNode,
):
    env_node.current_time = 5_000
    env_node._begin_episode(0)
    env_node.initialpose_callback(_initial_pose("env_0/jackal/base_link"))
    env_node._close_current_writer()

    rows = _mcap_rows(env_node.episodes_root / "episode_000" / "episode_000.mcap")
    assert [(topic, ts) for topic, _, ts in rows] == [("env_0/jackal/initialpose", 5_000)]
    assert robot_id_of(topic_parts("env_0/jackal/initialpose"), "env_0") == "env_0_jackal"


def test_initialpose_without_a_robot_frame_stays_at_the_environment(
    env_node: DataRecorderNode,
):
    env_node.current_time = 7_000
    env_node._begin_episode(0)
    env_node.initialpose_callback(_initial_pose("map"))
    env_node._close_current_writer()

    rows = _mcap_rows(env_node.episodes_root / "episode_000" / "episode_000.mcap")
    assert [(topic, ts) for topic, _, ts in rows] == [("env_0/initialpose", 7_000)]


def test_a_config_still_carrying_record_frequencies_is_refused_with_the_hint(
    make_node,
    tmp_path: pathlib.Path,
):
    node = _config_node(make_node, tmp_path, "record_frequencies:\n  default: 20.0\n")
    with pytest.raises(ValueError, match="record_rates_hz"):
        node.read_config()


def test_a_negative_record_rate_is_refused(make_node, tmp_path: pathlib.Path):
    node = _config_node(make_node, tmp_path, 'record_rates_hz:\n  "/env_0/jackal/scan": -1.0\n')
    with pytest.raises(ValueError, match="record_rates_hz"):
        node.read_config()


def test_a_rate_of_zero_passes_every_message(make_node, tmp_path: pathlib.Path):
    node = make_node(record_rates_hz={"/cmd_vel": 0.0})
    read = _bag(node, tmp_path / "bag")
    node._register_topic("/cmd_vel", String)
    callback = node._create_throttled_callback("/cmd_vel", String)

    for t_ns in (0, 0, 1, 2):
        node.current_time = t_ns
        callback(String(data=str(t_ns)))

    assert [ts for ts, _ in _strings(read())] == [0, 0, 1, 2]


def _twist(stamp_ns: int, vx: float) -> bytes:
    msg = TwistStamped()
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp_ns, 1_000_000_000)
    msg.twist.linear.x = vx
    return serialize_message(msg)


def test_a_stamped_stream_is_gated_on_its_header_stamp_not_on_its_arrival(make_node, tmp_path: pathlib.Path):
    node = make_node()
    read = _bag(node, tmp_path / "bag")
    node._register_topic("/odom", TwistStamped)
    callback = node._create_throttled_callback("/odom", TwistStamped, rate_hz=50.0)
    node.current_time = 0
    for stamp_ns in (0, _CLOCK_TICK_NS, 2 * _CLOCK_TICK_NS):
        callback(_twist(stamp_ns, stamp_ns / 1e9))

    assert len(read()) == 3


def test_the_header_stamp_is_read_from_the_serialized_message():
    assert header_stamp_ns(_twist(5 * _CLOCK_TICK_NS, 0.2)) == 5 * _CLOCK_TICK_NS
    assert leads_with_header(TwistStamped) and not leads_with_header(String)


_CLOCK_TICK_NS = 33_300_000


@pytest.mark.parametrize(
    ("published_hz", "configured_hz", "recorded_hz"),
    [(10, 10, 10), (15, 10, 10), (40, 10, 10), (10, 20, 10), (20, 20, 20), (30, 20, 20), (50, 50, 30)],
)
def test_a_stream_stamped_by_a_coarse_clock_is_recorded_at_its_configured_rate(published_hz: int, configured_hz: int, recorded_hz: int):
    seconds = 60
    arrivals = [math.ceil(index * 1e9 / published_hz / _CLOCK_TICK_NS) * _CLOCK_TICK_NS for index in range(published_hz * seconds)]
    gate = RateGate(min_interval_ns(configured_hz))

    accepted = [t_ns for t_ns in arrivals if gate.accept(t_ns)]

    assert len(accepted) / seconds == pytest.approx(recorded_hz, rel=0.02)
    assert len(set(accepted)) == len(accepted)


def test_a_gap_in_a_stream_is_not_made_up_for():
    gate = RateGate(100)

    assert [t_ns for t_ns in (0, 100, 1000, 1010, 1020, 1100, 1110, 1200) if gate.accept(t_ns)] == [0, 100, 1000, 1010, 1110]
