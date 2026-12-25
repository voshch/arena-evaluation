from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
import pytest

if TYPE_CHECKING:
    from geometry_msgs.msg import Twist
    from sensor_msgs.msg import LaserScan

    from arena_evaluation.ingestion.episode_writer import EpisodeWriter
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


def _only_mcap(bag_dir: Path) -> Path:
    (mcap,) = bag_dir.glob("*.mcap")
    return mcap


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
    assert not (mcap_ep / "topics").exists()

    ref_dir = tmp_path / "ref_tables"
    MCAPReader(mcap_ep / f"{EPISODE}.mcap").read(ref_dir)

    live_bundles = load_bundles(parquet_ep / "topics")
    ref_bundles = load_bundles(ref_dir)
    assert "env_0_jackal" in live_bundles
    assert live_bundles["env_0_jackal"].robot_cmd_vel.collect().equals(ref_bundles["env_0_jackal"].robot_cmd_vel.collect())

    scan_df = pl.read_parquet(parquet_ep / "topics" / "robot_scan_summary.parquet")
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

    assert (ep_dir / "topics" / "robot_cmd_vel.parquet").exists()
    assert (ep_dir / "topics" / "robot_scan_summary.parquet").exists()
    assert not (ep_dir / f"{EPISODE}.mcap").exists()
    assert _mcap_topics(_only_mcap(ep_dir / "sidecar")) == {SCAN_TOPIC.strip("/")}


@pytest.mark.parametrize(
    ("outcome_state", "expect_mcap"),
    [
        (2, False),  # SUCCESS
        (4, False),  # SKIPPED
        (3, True),  # FAILED
        (5, True),  # FATAL
        (None, True),
    ],
)
def test_mcap_on_failure_drops_the_raw_recording_only_of_episodes_known_to_be_fine(
    tmp_path: Path,
    outcome_state: int | None,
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
    assert (ep_dir / "topics" / "robot_cmd_vel.parquet").exists()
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
    assert _mcap_topics(_only_mcap(ep_dir / "sidecar")) == {SCAN_TOPIC.strip("/")}
    failure_mcap = ep_dir / f"{EPISODE}.mcap"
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

    assert (ep_dir / "topics" / "robot_cmd_vel.parquet").exists()
    assert pl.read_parquet(ep_dir / "topics" / "robot_cmd_vel.parquet").height == 1
    assert any(path.name.startswith("episode") for path in (ep_dir / "topics").glob("*.parquet"))
    descriptor_path = ep_dir / "topics" / "robot_descriptor.parquet"
    assert descriptor_path.exists()
    descriptor_df = pl.read_parquet(descriptor_path)
    assert descriptor_df.height == 1
    assert descriptor_df["name"].to_list() == ["jackal"]
    assert descriptor_df["model"].to_list() == ["jackal"]


def _process(ep_dir: Path) -> list[float]:
    """The commanded speeds processing reads from an episode, whatever way it was recorded."""
    from arena_evaluation.processing.pipeline import ProcessingPipeline
    from arena_evaluation.storage.folder_manager import FolderManager

    bundles = ProcessingPipeline(FolderManager(ep_dir.parents[2]), workers=1).extract_run_dir(ep_dir)
    assert bundles is not None
    return bundles["env_0_jackal"].robot_cmd_vel.collect()["linear_x"].to_list()


def _write_speeds(writer: EpisodeWriter, speeds: list[float]) -> None:
    from geometry_msgs.msg import Twist
    from rclpy.serialization import serialize_message

    for idx, vx in enumerate(speeds):
        writer.write_message(CMD_TOPIC, Twist, serialize_message(_twist_msg(vx)), idx * 100_000_000)


@pytest.mark.parametrize("mode", ["parquet", "hybrid", "mcap"])
def test_processing_reads_every_mode(tmp_path: Path, mode: str) -> None:
    pytest.importorskip("rosbag2_py")
    from arena_evaluation.ingestion.episode_writer import EpisodeWriter

    ep_dir = tmp_path / "run" / "episodes" / EPISODE
    writer = EpisodeWriter(mode=mode, mcap_topics=("scan",))
    writer.open_episode(ep_dir, _metadata())
    _write_speeds(writer, [0.1, 0.2, 0.3])
    writer.close_episode(outcome_state=2)

    assert _process(ep_dir) == pytest.approx([0.1, 0.2, 0.3])


def test_a_full_queue_leaves_the_raw_recording(tmp_path: Path) -> None:
    pytest.importorskip("rosbag2_py")
    from arena_evaluation.ingestion.episode_writer import EpisodeWriter
    from arena_evaluation.storage.manifest import MetadataWriter

    ep_dir = tmp_path / "run" / "episodes" / EPISODE
    writer = EpisodeWriter(mode="parquet", queue_size=1)
    speeds = [float(n) for n in range(2000)]
    writer.open_episode(ep_dir, _metadata())
    _write_speeds(writer, speeds)
    writer.close_episode(outcome_state=2)

    metadata = MetadataWriter.read(ep_dir / f"{EPISODE}.yaml")
    assert "queue" in (metadata.tables_failure or "")
    assert metadata.dropped_messages == 0
    assert _process(ep_dir) == speeds


def test_a_failed_alignment_leaves_the_raw_recording_and_the_writer_usable(tmp_path: Path) -> None:
    pytest.importorskip("rosbag2_py")
    from geometry_msgs.msg import TransformStamped
    from rclpy.serialization import serialize_message
    from tf2_msgs.msg import TFMessage

    from arena_evaluation.ingestion.episode_writer import EpisodeWriter

    episodes = tmp_path / "run" / "episodes"
    writer = EpisodeWriter(mode="parquet")
    writer.open_episode(episodes / EPISODE, _metadata())
    anchor = TransformStamped()
    anchor.header.frame_id = "map"
    anchor.child_frame_id = "env_7/map"
    anchor.transform.rotation.w = 1.0
    writer.write_message("/tf_static", TFMessage, serialize_message(TFMessage(transforms=[anchor])), 0)
    _write_speeds(writer, [0.1])
    writer.close_episode(outcome_state=2)
    writer.open_episode(episodes / "episode_001", _metadata(1))
    _write_speeds(writer, [0.2])
    writer.close_episode(outcome_state=2)

    assert _mcap_topics(episodes / EPISODE / f"{EPISODE}.mcap") == {"tf_static", CMD_TOPIC.strip("/")}
    assert _process(episodes / "episode_001") == pytest.approx([0.2])


_KILLED_WRITER = """
import os, pathlib, signal, sys
sys.path.insert(0, sys.argv[3])
from test_episode_writer_modes import _metadata, _write_speeds
from arena_evaluation.ingestion.episode_writer import EpisodeWriter
writer = EpisodeWriter(mode=sys.argv[2])
writer.open_episode(pathlib.Path(sys.argv[1]), _metadata())
_write_speeds(writer, [float(n) for n in range(30000)])
os.kill(os.getpid(), signal.SIGKILL)
"""


@pytest.mark.parametrize("mode", ["parquet", "mcap"])
def test_processing_reads_the_episode_of_a_killed_recorder(tmp_path: Path, mode: str) -> None:
    pytest.importorskip("rosbag2_py")
    import subprocess
    import sys

    from arena_evaluation.storage.manifest import MetadataWriter

    ep_dir = tmp_path / "run" / "episodes" / EPISODE
    ep_dir.mkdir(parents=True)
    MetadataWriter.write(_metadata(), ep_dir / f"{EPISODE}.yaml")
    subprocess.run([sys.executable, "-c", _KILLED_WRITER, str(ep_dir), mode, str(Path(__file__).parent)], check=False, timeout=60)

    speeds = _process(ep_dir)
    assert len(speeds) > 1000
    assert speeds == [float(n) for n in range(len(speeds))]


@pytest.mark.parametrize("mode", ["parquet", "mcap"])
def test_an_episode_being_recorded_is_not_extracted(tmp_path: Path, mode: str) -> None:
    pytest.importorskip("rosbag2_py")
    from arena_evaluation.ingestion.episode_writer import EpisodeWriter
    from arena_evaluation.processing.pipeline import ProcessingPipeline
    from arena_evaluation.storage.folder_manager import FolderManager
    from arena_evaluation.storage.manifest import MetadataWriter

    ep_dir = tmp_path / "run" / "episodes" / EPISODE
    writer = EpisodeWriter(mode=mode)
    writer.open_episode(ep_dir, _metadata())
    MetadataWriter.write(_metadata(), ep_dir / f"{EPISODE}.yaml")
    speeds = [float(n) for n in range(30000)]
    _write_speeds(writer, speeds)
    pipeline = ProcessingPipeline(FolderManager(tmp_path), workers=1)
    assert pipeline.extract_run_dir(ep_dir, force_extract=True) is None
    writer.close_episode(outcome_state=2)

    assert _process(ep_dir) == speeds


@pytest.mark.parametrize("earlier", ["parquet", "mcap"])
def test_a_new_attempt_replaces_an_earlier_one_even_when_extracted_again(tmp_path: Path, earlier: str) -> None:
    pytest.importorskip("rosbag2_py")
    from arena_evaluation.ingestion.episode_writer import EpisodeWriter
    from arena_evaluation.processing.pipeline import ProcessingPipeline
    from arena_evaluation.storage.folder_manager import FolderManager

    ep_dir = tmp_path / "run" / "episodes" / EPISODE
    for mode, speeds in ((earlier, [0.1, 0.2]), ("parquet", [0.7, 0.8])):
        writer = EpisodeWriter(mode=mode)
        writer.open_episode(ep_dir, _metadata())
        _write_speeds(writer, speeds)
        writer.close_episode(outcome_state=2)

    ProcessingPipeline(FolderManager(tmp_path), workers=1).extract_run_dir(ep_dir, force_extract=True)
    assert _process(ep_dir) == pytest.approx([0.7, 0.8])


@pytest.mark.parametrize(("mode", "unkept"), [("parquet", True), ("hybrid", False)])
def test_a_topic_no_table_holds_is_named(tmp_path: Path, mode: str, unkept: bool) -> None:
    pytest.importorskip("rosbag2_py")
    from rclpy.serialization import serialize_message
    from sensor_msgs.msg import Image

    from arena_evaluation.ingestion.episode_writer import EpisodeWriter
    from arena_evaluation.storage.manifest import MetadataWriter

    image = "/arena/env_0/arena_env_node/jackal/front/image"
    ep_dir = tmp_path / "run" / "episodes" / EPISODE
    writer = EpisodeWriter(mode=mode, mcap_topics=("[*Image]",))
    writer.open_episode(ep_dir, _metadata())
    _write_speeds(writer, [0.1])
    writer.write_message(image, Image, serialize_message(Image()), 0)
    writer.close_episode(outcome_state=2)

    assert MetadataWriter.read(ep_dir / f"{EPISODE}.yaml").unkept_topics == ([image.strip("/")] if unkept else [])
