from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
import pytest

if TYPE_CHECKING:
    from geometry_msgs.msg import Twist
    from sensor_msgs.msg import LaserScan

    from arena_evaluation.storage.schemas import RunMetadata

EPISODE = "episode_000"
CMD_TOPIC = "/arena/env_0/arena_env_node/jackal/cmd_vel"
SCAN_TOPIC = "/arena/env_0/arena_env_node/jackal/scan"


def _metadata(episode_id: int = 0) -> RunMetadata:
    from arena_evaluation.ingestion.metadata import IngestionMetadata

    return IngestionMetadata.create_episode_metadata(
        benchmark_id="run",
        planner="teb",
        stage="stage",
        map_name="unknown",
        episode_id=episode_id,
        robot_model="jackal",
    )


def _scan_msg(ranges: list[float], range_min: float = 0.1, range_max: float = 5.0) -> LaserScan:
    from sensor_msgs.msg import LaserScan

    msg = LaserScan()
    msg.header.frame_id = "env_0/jackal/lidar"
    msg.range_min = range_min
    msg.range_max = range_max
    msg.ranges = ranges
    return msg


def _twist_msg(vx: float) -> Twist:
    from geometry_msgs.msg import Twist

    msg = Twist()
    msg.linear.x = vx
    return msg


def _mcap_topics(path: Path) -> set[str]:
    from mcap.reader import NonSeekingReader

    with path.open("rb") as handle:
        return {channel.topic for _schema, channel, _msg in NonSeekingReader(handle).iter_messages()}


def test_parquet_mode_matches_mcap_reader_and_drops_raw_scan_rays(tmp_path: Path) -> None:
    pytest.importorskip("rosbag2_py")
    pytest.importorskip("rclpy")
    from geometry_msgs.msg import Twist
    from rclpy.serialization import serialize_message
    from sensor_msgs.msg import LaserScan

    from arena_evaluation.ingestion.episode_writer import EpisodeWriter
    from arena_evaluation.processing.mcap_reader import MCAPReader, load_bundles

    speeds = [0.2, 0.4, 0.6]
    ranges = [0.05, 0.75, 2.5, float("inf"), 6.0]

    parquet_ep = tmp_path / "parquet_run" / "episodes" / EPISODE
    parquet_writer = EpisodeWriter(mode="parquet")
    parquet_writer.open_episode(parquet_ep, _metadata())
    for idx, vx in enumerate(speeds):
        ts = idx * 100_000_000
        parquet_writer.write_message(CMD_TOPIC, Twist, serialize_message(_twist_msg(vx)), ts)
        parquet_writer.write_message(SCAN_TOPIC, LaserScan, serialize_message(_scan_msg(ranges)), ts)
    parquet_writer.close_episode(outcome_state=2)

    mcap_ep = tmp_path / "mcap_run" / "episodes" / EPISODE
    mcap_writer = EpisodeWriter(mode="mcap")
    mcap_writer.open_episode(mcap_ep, _metadata())
    for idx, vx in enumerate(speeds):
        ts = idx * 100_000_000
        mcap_writer.write_message(CMD_TOPIC, Twist, serialize_message(_twist_msg(vx)), ts)
        mcap_writer.write_message(SCAN_TOPIC, LaserScan, serialize_message(_scan_msg(ranges)), ts)
    mcap_writer.close_episode(outcome_state=2)

    assert not (parquet_ep / f"{EPISODE}.mcap").exists()
    assert not (parquet_ep / f"{EPISODE}.pending").exists()
    assert (parquet_ep / f"{EPISODE}.yaml").exists()
    assert (mcap_ep / f"{EPISODE}.mcap").exists()
    assert list(mcap_ep.glob("*.parquet")) == []

    ref_dir = tmp_path / "ref_tables"
    MCAPReader(mcap_ep / f"{EPISODE}.mcap").read(ref_dir)

    live_bundles = load_bundles(parquet_ep)
    ref_bundles = load_bundles(ref_dir)
    assert "env_0_jackal" in live_bundles
    assert live_bundles["env_0_jackal"].robot_cmd_vel.collect().equals(ref_bundles["env_0_jackal"].robot_cmd_vel.collect())

    scan_df = pl.read_parquet(parquet_ep / "robot_scan_summary.parquet")
    ref_scan_df = pl.read_parquet(ref_dir / "robot_scan_summary.parquet")
    assert scan_df.schema == ref_scan_df.schema
    assert scan_df.height == len(speeds)
    assert "ranges" not in scan_df.columns
    assert scan_df["n_valid_rays"].to_list() == [2, 2, 2]
    assert scan_df["scan_min_m"].to_list() == pytest.approx([0.75, 0.75, 0.75], abs=1e-6)
    assert scan_df["scan_max_m"].to_list() == pytest.approx([2.5, 2.5, 2.5], abs=1e-6)


def test_hybrid_mode_writes_only_opted_in_topics_to_mcap(tmp_path: Path) -> None:
    pytest.importorskip("rosbag2_py")
    pytest.importorskip("rclpy")
    from geometry_msgs.msg import Twist
    from rclpy.serialization import serialize_message
    from sensor_msgs.msg import LaserScan

    from arena_evaluation.ingestion.episode_writer import EpisodeWriter

    ep_dir = tmp_path / "hybrid_run" / "episodes" / EPISODE
    writer = EpisodeWriter(mode="hybrid", mcap_topics=("scan",))
    writer.open_episode(ep_dir, _metadata())
    writer.write_message(CMD_TOPIC, Twist, serialize_message(_twist_msg(0.5)), 0)
    writer.write_message(SCAN_TOPIC, LaserScan, serialize_message(_scan_msg([1.0, 2.0])), 0)
    writer.close_episode(outcome_state=2)

    assert (ep_dir / "robot_cmd_vel.parquet").exists()
    assert (ep_dir / "robot_scan_summary.parquet").exists()
    assert (ep_dir / f"{EPISODE}.mcap").exists()
    assert _mcap_topics(ep_dir / f"{EPISODE}.mcap") == {SCAN_TOPIC.strip("/")}


@pytest.mark.parametrize(
    ("outcome_state", "expect_mcap"),
    [
        (2, False),  # SUCCESS
        (4, False),  # SKIPPED
        (3, True),  # FAILED
        (5, True),  # FATAL
    ],
)
def test_mcap_on_failure_promotes_only_failed_and_fatal_episodes(
    tmp_path: Path,
    outcome_state: int,
    expect_mcap: bool,
) -> None:
    pytest.importorskip("rosbag2_py")
    pytest.importorskip("rclpy")
    from geometry_msgs.msg import Twist
    from rclpy.serialization import serialize_message

    from arena_evaluation.ingestion.episode_writer import EpisodeWriter

    ep_dir = tmp_path / f"run_{outcome_state}" / "episodes" / EPISODE
    writer = EpisodeWriter(mode="parquet", mcap_on_failure=True)
    writer.open_episode(ep_dir, _metadata())
    writer.write_message(CMD_TOPIC, Twist, serialize_message(_twist_msg(0.3)), 0)
    assert (ep_dir / f"{EPISODE}.pending").is_dir()
    writer.close_episode(outcome_state=outcome_state)

    assert not (ep_dir / f"{EPISODE}.pending").exists()
    assert (ep_dir / "robot_cmd_vel.parquet").exists()
    mcap_path = ep_dir / f"{EPISODE}.mcap"
    assert mcap_path.exists() is expect_mcap
    if expect_mcap:
        assert _mcap_topics(mcap_path) == {CMD_TOPIC.strip("/")}


@pytest.mark.parametrize(
    ("outcome_state", "expect_failure_mcap"),
    [
        (2, False),  # SUCCESS
        (3, True),  # FAILED
    ],
)
def test_hybrid_with_mcap_on_failure_preserves_sidecar_without_collision(
    tmp_path: Path,
    outcome_state: int,
    expect_failure_mcap: bool,
) -> None:
    pytest.importorskip("rosbag2_py")
    pytest.importorskip("rclpy")
    from geometry_msgs.msg import Twist
    from rclpy.serialization import serialize_message
    from sensor_msgs.msg import LaserScan

    from arena_evaluation.ingestion.episode_writer import EpisodeWriter

    ep_dir = tmp_path / f"hybrid_fail_{outcome_state}" / "episodes" / EPISODE
    writer = EpisodeWriter(mode="hybrid", mcap_topics=("scan",), mcap_on_failure=True)
    writer.open_episode(ep_dir, _metadata())
    writer.write_message(CMD_TOPIC, Twist, serialize_message(_twist_msg(0.4)), 0)
    writer.write_message(SCAN_TOPIC, LaserScan, serialize_message(_scan_msg([1.2, 2.4])), 0)
    assert (ep_dir / f"{EPISODE}.pending").is_dir()
    writer.close_episode(outcome_state=outcome_state)

    assert not (ep_dir / f"{EPISODE}.pending").exists()
    assert (ep_dir / f"{EPISODE}.mcap").exists()
    assert _mcap_topics(ep_dir / f"{EPISODE}.mcap") == {SCAN_TOPIC.strip("/")}
    failure_mcap = ep_dir / f"{EPISODE}_failure.mcap"
    assert failure_mcap.exists() is expect_failure_mcap
    if expect_failure_mcap:
        assert _mcap_topics(failure_mcap) == {CMD_TOPIC.strip("/"), SCAN_TOPIC.strip("/")}


def test_recorder_node_param_override_beats_yaml_mcap_on_failure(tmp_path: Path) -> None:
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("rosbag2_py")
    from rclpy.context import Context
    from rclpy.parameter import Parameter

    from arena_evaluation.ingestion.recorder import DataRecorderNode

    ctx = Context()
    rclpy.init(context=ctx)
    node = None
    try:
        node = DataRecorderNode(
            context=ctx,
            namespace="env_0/arena_env_node",
            parameter_overrides=[
                Parameter("record_data_dir", Parameter.Type.STRING, str(tmp_path / "run")),
                Parameter("record.mode", Parameter.Type.STRING, "hybrid"),
                Parameter("record.mcap_on_failure", Parameter.Type.BOOL, False),
            ],
        )
        assert node.recording_mode.value == "hybrid"
        assert node.mcap_on_failure is False
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown(context=ctx)


def test_parquet_mode_ingests_episode_record_and_robot_fleet_with_real_schemas(tmp_path: Path) -> None:
    pytest.importorskip("rosbag2_py")
    pytest.importorskip("rclpy")
    from arena_runtime_msgs.msg import EpisodeRecord, RobotDescriptor, RobotFleet, RobotState
    from geometry_msgs.msg import Twist
    from rclpy.serialization import serialize_message

    from arena_evaluation.ingestion.episode_writer import EpisodeWriter

    ep_dir = tmp_path / "schema_run" / "episodes" / EPISODE
    writer = EpisodeWriter(mode="parquet")
    writer.open_episode(ep_dir, _metadata())

    episode_msg = EpisodeRecord()
    episode_msg.episode_id = 0
    episode_msg.world = "map_empty"
    episode_msg.robots = ["env_0/jackal"]
    episode_msg.outcome_state = int(EpisodeRecord.SUCCESS)

    fleet_msg = RobotFleet()
    state = RobotState()
    descriptor = RobotDescriptor()
    descriptor.name = "jackal"
    descriptor.model = "jackal"
    descriptor.ns = "env_0/jackal"
    descriptor.frame = "env_0/jackal/base_link"
    descriptor.base_frame = "base_link"
    state.descriptor = descriptor
    fleet_msg.robots = [state]

    writer.write_message("/arena/env_0/arena_env_node/state/episode", EpisodeRecord, serialize_message(episode_msg), 100_000_000)
    writer.write_message("/arena/env_0/arena_env_node/state/robots", RobotFleet, serialize_message(fleet_msg), 100_000_000)
    writer.write_message(CMD_TOPIC, Twist, serialize_message(_twist_msg(0.5)), 200_000_000)
    writer.close_episode(outcome_state=int(EpisodeRecord.SUCCESS))

    assert (ep_dir / "robot_cmd_vel.parquet").exists()
    assert pl.read_parquet(ep_dir / "robot_cmd_vel.parquet").height == 1
    assert any(path.name.startswith("episode") for path in ep_dir.glob("*.parquet"))
    descriptor_path = ep_dir / "robot_descriptor.parquet"
    assert descriptor_path.exists()
    descriptor_df = pl.read_parquet(descriptor_path)
    assert descriptor_df.height == 1
    assert descriptor_df["name"].to_list() == ["jackal"]
    assert descriptor_df["model"].to_list() == ["jackal"]
