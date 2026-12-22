"""Episode directory writer shared by the recorder node and offline importers."""

from __future__ import annotations

import logging
import os
import pathlib
import queue
import re
import shutil
import threading
from collections.abc import Collection
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Final

import rosbag2_py
from ament_index_python.packages import get_package_share_directory
from arena_runtime_msgs.msg import EpisodeRecord

from arena_evaluation.ingestion.metadata import IngestionMetadata
from arena_evaluation.ingestion.topics import RecordingMode, parse_recording_mode
from arena_evaluation.processing.mcap_reader import _Ingest, align_to_environment, recorded_base_frames
from arena_evaluation.processing.telemetry.messages import env_id_in, robot_id_of, topic_parts
from arena_evaluation.processing.telemetry.sensors import ScanRecorder
from arena_evaluation.processing.telemetry.writer import FLUSH_ROW_LIMIT, TableSink
from arena_evaluation.storage.manifest import MetadataWriter
from arena_evaluation.storage.schemas import RunMetadata

_log = logging.getLogger(__name__)

_FAILURE_OUTCOMES: Final[frozenset[int]] = frozenset({int(EpisodeRecord.FAILED), int(EpisodeRecord.FATAL)})
_LASER_SCAN_TYPE: Final[str] = "sensor_msgs/msg/LaserScan"
_QUEUE_STOP: Final[object] = object()


@dataclass(frozen=True, slots=True)
class _QueuedMessage:
    topic_name: str
    msg_type: type | None
    type_str: str
    serialized: bytes
    timestamp_ns: int


def _topic_matches(topic_name: str, patterns: Collection[str]) -> bool:
    """Whether a topic name matches an exact entry or basename key in patterns."""
    stripped = topic_name.strip("/")
    basename = stripped.rsplit("/", 1)[-1]
    return stripped in patterns or f"/{stripped}" in patterns or basename in patterns


def _is_scan_topic(topic_name: str) -> bool:
    stripped = topic_name.strip("/")
    return stripped.endswith(("/scan", "/lidar")) or stripped in ("scan", "lidar")


_MSG_FIELD_LINE: Final[re.Pattern[str]] = re.compile(r"^\s*([A-Za-z][\w/]*)(?:\[[^\]]*\])?\s+[A-Za-z_]\w*(?:\s|$)")
_ROS_PRIMITIVES: Final[frozenset[str]] = frozenset(
    {
        "bool",
        "byte",
        "char",
        "float32",
        "float64",
        "int8",
        "uint8",
        "int16",
        "uint16",
        "int32",
        "uint32",
        "int64",
        "uint64",
        "string",
        "wstring",
        "time",
        "duration",
    }
)
_MSG_SEPARATOR: Final[str] = "\n" + "=" * 80 + "\n"


def _normalize_msg_type(field_type: str, current_pkg: str) -> str | None:
    """Resolve a .msg field type to pkg/msg/Name, or None for primitives."""
    base = field_type.split("<=", 1)[0]
    if base in _ROS_PRIMITIVES:
        return None
    if base == "Header":
        return "std_msgs/msg/Header"
    parts = base.split("/")
    if len(parts) == 3 and parts[1] == "msg":
        return base
    if len(parts) == 2:
        return f"{parts[0]}/msg/{parts[1]}"
    return f"{current_pkg}/msg/{base}"


def _load_msg_schema_data(type_str: str) -> bytes:
    """Build ros2msg schema bytes with recursively inlined nested MSG sections."""
    if not type_str or "/msg/" not in type_str:
        return b""
    try:
        from rosidl_runtime_py import get_interface_path
    except ImportError:
        return b""

    sections: list[str] = []
    seen: set[str] = set()
    pending: list[str] = [type_str]
    while pending:
        current = pending.pop(0)
        if current in seen or "/msg/" not in current:
            continue
        seen.add(current)
        try:
            text = pathlib.Path(get_interface_path(current)).read_text(encoding="utf-8")
        except (LookupError, OSError, ValueError):
            continue
        pkg, _sep, name = current.partition("/msg/")
        sections.append(text if len(sections) == 0 else f"MSG: {pkg}/{name}\n{text}")
        for raw_line in text.splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line or "=" in line:
                continue
            match = _MSG_FIELD_LINE.match(line)
            if match is None:
                continue
            nested = _normalize_msg_type(match.group(1), pkg)
            if nested is not None and nested not in seen:
                pending.append(nested)
    return _MSG_SEPARATOR.join(sections).encode("utf-8")


class EpisodeWriter:
    """Writes one episode at a time in parquet, hybrid, or mcap mode alongside <name>.yaml."""

    def __init__(
        self,
        base_dir: str | None = None,
        *,
        mode: RecordingMode | str = RecordingMode.MCAP,
        mcap_topics: Collection[str] = (),
        mcap_on_failure: bool = False,
        flush_rows: int = FLUSH_ROW_LIMIT,
        queue_size: int = 8192,
        environment: str | None = None,
    ):
        self.base_dir = base_dir if base_dir is not None else get_package_share_directory("arena_evaluation")
        self.recording_mode: RecordingMode = parse_recording_mode(mode)
        self.mcap_topics: frozenset[str] = frozenset(item.strip("/") for item in mcap_topics if item.strip("/"))
        self.mcap_on_failure: bool = bool(mcap_on_failure)
        self._flush_rows = flush_rows
        self._queue_size = queue_size
        self._environment = environment

        self.current_episode_dir: pathlib.Path | None = None
        self.current_metadata_path: pathlib.Path | None = None
        self.current_metadata: RunMetadata | None = None
        self.current_outcome_state: int | None = None

        self.writer: rosbag2_py.SequentialWriter | None = None
        self._spool_writer: rosbag2_py.SequentialWriter | None = None
        self.writer_lock = threading.Lock()
        self.topics_metadata: dict[str, rosbag2_py.TopicMetadata] = {}
        self._spool_topics_metadata: dict[str, rosbag2_py.TopicMetadata] = {}
        self._topic_registry: dict[str, rosbag2_py.TopicMetadata] = {}
        self._topic_types: dict[str, type] = {}
        self._pre_episode_buffer: list[tuple[str, bytes, int]] = []
        self.latched_topic_names: set[str] = set()
        self.recorded_topics: set[str] = set()
        self.last_recorded_times: dict[str, int] = {}
        self._write_drop_count = 0
        self._write_success_count = 0
        self.git_workspace: str | None = None
        self._git_pending: list[pathlib.Path] = []

        self._parquet_queue: queue.Queue[_QueuedMessage | object] | None = None
        self._parquet_thread: threading.Thread | None = None
        self._parquet_ingest: _Ingest | None = None
        self._parquet_sink: TableSink | None = None
        self._parquet_base_frames: frozenset[str] = frozenset()
        self._parquet_active = False

    def _uses_parquet(self) -> bool:
        return self.recording_mode in (RecordingMode.PARQUET, RecordingMode.HYBRID)

    def _uses_primary_mcap(self) -> bool:
        if self.recording_mode is RecordingMode.MCAP:
            return True
        return self.recording_mode is RecordingMode.HYBRID and bool(self.mcap_topics)

    def _uses_failure_spool(self) -> bool:
        return self.mcap_on_failure and self.recording_mode is not RecordingMode.MCAP

    def _episode_open(self) -> bool:
        return self.writer is not None or self._spool_writer is not None or self._parquet_active

    def open_episode(self, episode_dir: pathlib.Path, metadata: RunMetadata) -> None:
        """Open episode_dir for writing, metadata is finalized and written on close."""
        self._enter_episode_dir(episode_dir)
        self.current_metadata = metadata
        self._open_writer()
        if not self._episode_open():
            raise RuntimeError(f"no MCAP writer for {episode_dir}, the log names the cause")

    def write_message(self, topic_name: str, msg_type: type, serialized: bytes, timestamp_ns: int) -> None:
        self._register_topic(topic_name, msg_type)
        self._write_serialized(topic_name, serialized, timestamp_ns)

    def close_episode(self, outcome_state: int | None = None) -> None:
        if outcome_state is not None:
            self.current_outcome_state = outcome_state
        self._close_current_writer()

    def _log_info(self, msg: str):
        _log.info(msg)

    def _log_warn(self, msg: str):
        _log.warning(msg)

    def _log_error(self, msg: str):
        _log.error(msg)

    def _enter_episode_dir(self, ep_dir: pathlib.Path):
        """Create the episode directory and point the writer state at it."""
        self._write_success_count = 0
        self._write_drop_count = 0
        self.recorded_topics = set()
        self.current_outcome_state = None

        ep_dir.mkdir(parents=True, exist_ok=True)
        try:
            ep_dir.chmod(0o777)
        except Exception:
            pass

        self.current_episode_dir = ep_dir
        self.current_metadata_path = ep_dir / f"{ep_dir.name}.yaml"

    def _mcap_storage_config(self) -> str:
        mcap_config_path = os.path.join(self.base_dir, "config", "mcap_writer_options.yaml")
        if not os.path.exists(mcap_config_path):
            self._log_warn("mcap_writer_options.yaml not found - recording without compression")
            return ""
        return mcap_config_path

    def _open_bag(self, bag_dir: pathlib.Path) -> rosbag2_py.SequentialWriter:
        storage_options = rosbag2_py.StorageOptions(
            uri=str(bag_dir),
            storage_id="mcap",
            max_bagfile_size=0,
            max_cache_size=0,
            storage_config_uri=self._mcap_storage_config(),
        )
        converter_options = rosbag2_py.ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        )
        writer = rosbag2_py.SequentialWriter()
        writer.open(storage_options, converter_options)
        return writer

    def _open_writer(self):
        """Open configured Parquet, MCAP, and failure-spool writers and flush the pre-episode buffer."""
        ep_dir = self.current_episode_dir
        assert ep_dir is not None
        ep_name = ep_dir.name
        self.last_recorded_times = {}

        if self._uses_parquet():
            self._open_parquet_worker(ep_dir)

        if self._uses_primary_mcap():
            bag_dir = ep_dir / ep_name
            if bag_dir.exists():
                index = 0
                while (kept := ep_dir / f"{ep_name}_unclosed_{index}").exists():
                    index += 1
                bag_dir.rename(kept)
                self._log_warn(f"{ep_name} held a bag an earlier recorder left unclosed, kept as {kept.name}")
            self._log_info(f"Opening MCAP writer for {ep_name}: uri={bag_dir}")
            try:
                with self.writer_lock:
                    self.writer = self._open_bag(bag_dir)
                    self.topics_metadata = {}
                self._log_info(f"MCAP writer opened for {ep_name}")
            except Exception as e:
                self._log_error(f"Failed to open MCAP writer for {ep_name}: {e}")
                self.writer = None

        if self._uses_failure_spool():
            spool_dir = ep_dir / f"{ep_name}.pending"
            if spool_dir.exists():
                shutil.rmtree(spool_dir, ignore_errors=True)
            try:
                with self.writer_lock:
                    self._spool_writer = self._open_bag(spool_dir)
                    self._spool_topics_metadata = {}
                self._log_info(f"Failure MCAP spool opened for {ep_name}: uri={spool_dir}")
            except Exception as e:
                self._log_error(f"Failed to open failure MCAP spool for {ep_name}: {e}")
                self._spool_writer = None

        if self._episode_open() and self._pre_episode_buffer:
            self._log_info(f"Flushing {len(self._pre_episode_buffer)} pre-episode buffered messages to writer")
            buffered = list(self._pre_episode_buffer)
            self._pre_episode_buffer.clear()
            for topic_name, serialized_msg, timestamp_ns in buffered:
                self._write_serialized(topic_name, serialized_msg, timestamp_ns)

    def _open_parquet_worker(self, ep_dir: pathlib.Path) -> None:
        run_dir = ep_dir.parent.parent if ep_dir.parent.name == "episodes" else ep_dir.parent
        base_frames = recorded_base_frames(run_dir)
        sink = TableSink(ep_dir, flush_rows=self._flush_rows)
        ingest = _Ingest(sink, environment=self._environment, base_frames=base_frames)
        work_queue: queue.Queue[_QueuedMessage | object] = queue.Queue(maxsize=self._queue_size)

        self._parquet_base_frames = base_frames
        self._parquet_sink = sink
        self._parquet_ingest = ingest
        self._parquet_queue = work_queue
        self._parquet_active = True

        worker = threading.Thread(
            target=self._drain_parquet_queue,
            args=(work_queue, ingest, sink),
            name=f"parquet_writer_{ep_dir.name}",
            daemon=True,
        )
        self._parquet_thread = worker
        worker.start()

    def _drain_parquet_queue(
        self,
        work_queue: queue.Queue[_QueuedMessage | object],
        ingest: _Ingest,
        sink: TableSink,
    ) -> None:
        from mcap.records import Schema
        from rclpy.serialization import deserialize_message

        schemas: dict[str, Schema] = {}
        scan_recorder = ScanRecorder(sink)
        while True:
            item = work_queue.get()
            if item is _QUEUE_STOP:
                return
            assert isinstance(item, _QueuedMessage)
            stripped = item.topic_name.strip("/")
            if _is_scan_topic(stripped) and item.type_str == _LASER_SCAN_TYPE:
                env_id = env_id_in(stripped) or self._environment
                if env_id is None:
                    continue
                robot_id = robot_id_of(topic_parts(stripped), env_id)
                try:
                    scan_recorder.record_cdr(
                        t_ns=item.timestamp_ns,
                        env_id=env_id,
                        robot_id=robot_id,
                        raw=item.serialized,
                    )
                except Exception as error:
                    self._log_warn(f"Failed to summarize LaserScan CDR on {item.topic_name}: {error}")
                continue
            if item.msg_type is None:
                continue
            schema = schemas.get(item.type_str)
            if schema is None:
                schema = Schema(id=0, name=item.type_str, encoding="ros2msg", data=_load_msg_schema_data(item.type_str))
                schemas[item.type_str] = schema
            try:
                body = deserialize_message(item.serialized, item.msg_type)
            except Exception as error:
                self._log_warn(f"Failed to deserialize {item.topic_name}: {error}")
                continue
            try:
                ingest.route(stripped, schema, body, item.timestamp_ns)
            except Exception as error:
                self._log_error(f"Failed to ingest {item.topic_name}: {error}")

    def _close_parquet_worker(self) -> None:
        if not self._parquet_active:
            return
        work_queue = self._parquet_queue
        thread = self._parquet_thread
        ingest = self._parquet_ingest
        ep_dir = self.current_episode_dir
        base_frames = self._parquet_base_frames

        self._parquet_active = False
        self._parquet_queue = None
        self._parquet_thread = None
        self._parquet_ingest = None
        self._parquet_sink = None

        if work_queue is not None:
            work_queue.put(_QUEUE_STOP)
        if thread is not None:
            thread.join()
        if ingest is not None:
            ingest.finish()
            if ep_dir is not None:
                align_to_environment(ep_dir, ingest.pedestrian_frames(), base_frames)

    def _close_bag_and_move(
        self,
        writer: rosbag2_py.SequentialWriter,
        inner_dir: pathlib.Path,
        *,
        keep: bool,
        dest_stem: str | None = None,
    ) -> None:
        try:
            writer.close()
        except Exception as e:
            self._log_error(f"Error closing MCAP writer: {e}")

        if not inner_dir.is_dir():
            return
        ep_dir = self.current_episode_dir
        assert ep_dir is not None
        ep_name = ep_dir.name
        target_stem = dest_stem if dest_stem is not None else ep_name

        if not keep:
            shutil.rmtree(inner_dir, ignore_errors=True)
            self._log_info(f"Deleted failure MCAP spool {inner_dir.name}")
            return

        for mcap_file in sorted(inner_dir.glob("*.mcap")):
            dest = ep_dir / f"{target_stem}.mcap"
            if dest.exists():
                dest = ep_dir / f"{target_stem}_{mcap_file.stem}.mcap"
            try:
                shutil.move(str(mcap_file), str(dest))
                self._log_info(f"Flattened {mcap_file.name} -> {dest.name}")
            except Exception as e:
                self._log_error(f"Failed to flatten {mcap_file}: {e}")

        rosbag_meta = inner_dir / "metadata.yaml"
        if rosbag_meta.exists():
            try:
                import yaml

                with open(rosbag_meta) as f:
                    bag_info = yaml.safe_load(f).get("rosbag2_bagfile_information", {})

                if self.current_metadata is not None:
                    self.current_metadata.rosbag2_message_count = bag_info.get("message_count")
                    self.current_metadata.rosbag2_topics = bag_info.get("topics_with_message_count")
                    self._log_info("Merged rosbag2 metadata into episode metadata.")

                rosbag_meta.unlink()
            except Exception as e:
                self._log_error(f"Failed to merge rosbag metadata: {e}")

        try:
            inner_dir.rmdir()
        except Exception as e:
            self._log_warn(f"Failed to remove inner dir {inner_dir.name}: {e}")

    def _close_current_writer(self):
        """Flush, close active Parquet/MCAP/spool writers, and finalize episode metadata."""
        try:
            self._close_parquet_worker()
        finally:
            with self.writer_lock:
                primary_writer = self.writer
                spool_writer = self._spool_writer
                self.writer = None
                self._spool_writer = None

            if (primary_writer is None and spool_writer is None) or self.current_episode_dir is None:
                if primary_writer is not None:
                    try:
                        primary_writer.close()
                    except Exception as e:
                        self._log_error(f"Error closing MCAP writer: {e}")
                if spool_writer is not None:
                    try:
                        spool_writer.close()
                    except Exception as e:
                        self._log_error(f"Error closing failure MCAP spool: {e}")
                if self.current_episode_dir is not None and self.current_metadata is not None:
                    self._finalize_episode_metadata()
            else:
                ep_dir = self.current_episode_dir
                ep_name = ep_dir.name

                if primary_writer is not None:
                    self._close_bag_and_move(primary_writer, ep_dir / ep_name, keep=True)

                if spool_writer is not None:
                    keep_spool = self.current_outcome_state in _FAILURE_OUTCOMES
                    spool_stem = f"{ep_name}_failure" if primary_writer is not None else ep_name
                    self._close_bag_and_move(spool_writer, ep_dir / f"{ep_name}.pending", keep=keep_spool, dest_stem=spool_stem)

                self._finalize_episode_metadata()

    def _write_serialized(self, topic_name: str, serialized_msg: bytes, timestamp_ns: int):
        """Dispatch serialized bytes to Parquet queue, primary MCAP, and/or failure spool."""
        stripped = topic_name.strip("/")
        wrote = False

        if not self._episode_open():
            if stripped in self.latched_topic_names and len(self._pre_episode_buffer) < 10000:
                self._pre_episode_buffer.append((topic_name, serialized_msg, timestamp_ns))
                return
            self._write_drop_count += 1
            if self._write_drop_count <= 10 or self._write_drop_count % 100 == 0:
                self._log_warn(f"DROP (writer=None) topic={topic_name} drop_count={self._write_drop_count}")
            return

        if self._parquet_active and self._parquet_queue is not None:
            meta = self._topic_registry.get(topic_name)
            type_str = meta.type if meta is not None else ""
            item = _QueuedMessage(
                topic_name=topic_name,
                msg_type=self._topic_types.get(topic_name),
                type_str=type_str,
                serialized=serialized_msg,
                timestamp_ns=timestamp_ns,
            )
            try:
                self._parquet_queue.put_nowait(item)
                wrote = True
            except queue.Full:
                self._write_drop_count += 1
                if self._write_drop_count <= 10 or self._write_drop_count % 100 == 0:
                    self._log_warn(f"DROP (parquet queue full) topic={topic_name} drop_count={self._write_drop_count}")

        write_primary = self.writer is not None and (self.recording_mode is RecordingMode.MCAP or _topic_matches(topic_name, self.mcap_topics))
        write_spool = self._spool_writer is not None

        if write_primary or write_spool:
            with self.writer_lock:
                if write_primary and self.writer is not None:
                    try:
                        self._ensure_topic_in_bag(topic_name)
                        self.writer.write(stripped, serialized_msg, timestamp_ns)  # pyright: ignore[reportArgumentType]
                        wrote = True
                    except Exception as e:
                        self._log_error(f"WRITE ERROR topic={topic_name} ts={timestamp_ns} err={e}")
                if write_spool and self._spool_writer is not None:
                    try:
                        self._ensure_topic_in_spool(topic_name)
                        self._spool_writer.write(stripped, serialized_msg, timestamp_ns)  # pyright: ignore[reportArgumentType]
                        wrote = True
                    except Exception as e:
                        self._log_error(f"SPOOL WRITE ERROR topic={topic_name} ts={timestamp_ns} err={e}")

        if wrote:
            self.recorded_topics.add(stripped)
            self._write_success_count += 1
            if self._write_success_count <= 5 or self._write_success_count % 500 == 0:
                self._log_info(f"Write success count reached {self._write_success_count}")

    def _register_topic(self, topic_name: str, msg_type: type):
        """Pre-register a topic so we know its type string and class before the first message."""
        if topic_name in self._topic_registry:
            return
        try:
            parts = msg_type.__module__.split(".")
            type_str = f"{parts[0]}/msg/{msg_type.__name__}"
        except AttributeError:
            type_str = str(msg_type)

        self._topic_types[topic_name] = msg_type
        self._topic_registry[topic_name] = rosbag2_py.TopicMetadata(
            id=0,
            name=topic_name.strip("/"),
            type=type_str,
            serialization_format="cdr",
        )

    def _ensure_topic_in_bag(self, topic_name: str):
        """Lazily call create_topic on first write. Must be called under writer_lock."""
        assert self.writer is not None
        strip = topic_name.strip("/")
        if strip not in self.topics_metadata and topic_name in self._topic_registry:
            self.writer.create_topic(self._topic_registry[topic_name])
            self.topics_metadata[strip] = self._topic_registry[topic_name]

    def _ensure_topic_in_spool(self, topic_name: str):
        """Lazily call create_topic on the failure spool writer. Must be called under writer_lock."""
        assert self._spool_writer is not None
        strip = topic_name.strip("/")
        if strip not in self._spool_topics_metadata and topic_name in self._topic_registry:
            self._spool_writer.create_topic(self._topic_registry[topic_name])
            self._spool_topics_metadata[strip] = self._topic_registry[topic_name]

    def _finalize_episode_metadata(self):
        """Update episode yaml with final recording stats after writer is closed."""
        if self.current_metadata is None or self.current_metadata_path is None:
            return
        known = None if self.git_workspace is None else IngestionMetadata.known_git_state(self.git_workspace)
        if self.current_metadata.arena_git_dirty is None:
            if known is not None:
                self.current_metadata.arena_git_sha, self.current_metadata.arena_git_dirty = known
            else:
                self._git_pending.append(self.current_metadata_path)
        try:
            self.current_metadata.recording_ended_at = datetime.now(UTC).isoformat()
            self.current_metadata.pedsim_available = any("arena_peds" in t or "agent_states" in t for t in self.recorded_topics)
            self.current_metadata.recorded_topics = sorted(self.recorded_topics)
            MetadataWriter.write(self.current_metadata, self.current_metadata_path)
            self._log_info(f"Finalized episode metadata: {self.current_metadata_path}")
        except Exception as e:
            self._log_error(f"Failed to finalize episode metadata: {e}")
        self._fill_pending_git_state()

    def _fill_pending_git_state(self) -> None:
        """Write the git state, once read, into finalized episodes closed before it was."""
        known = None if self.git_workspace is None else IngestionMetadata.known_git_state(self.git_workspace)
        if known is None:
            return
        for path in self._git_pending:
            try:
                metadata = MetadataWriter.read(path)
                metadata.arena_git_sha, metadata.arena_git_dirty = known
                MetadataWriter.write(metadata, path)
            except Exception as e:
                self._log_error(f"Failed to add the git state to {path}: {e}")
        self._git_pending.clear()
