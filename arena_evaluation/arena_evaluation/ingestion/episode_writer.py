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
from typing import TYPE_CHECKING, Final

import rosbag2_py
import yaml
from ament_index_python.packages import get_package_share_directory
from arena_runtime_msgs.msg import EpisodeRecord

from arena_evaluation.ingestion import tf_cdr
from arena_evaluation.ingestion.metadata import IngestionMetadata
from arena_evaluation.ingestion.topic_rules import TopicRules
from arena_evaluation.ingestion.topics import RecordingMode, parse_recording_mode, type_name
from arena_evaluation.processing.mcap_reader import _Ingest, align_to_environment, recorded_base_frames, run_dir_of
from arena_evaluation.processing.parquet_store import TopicParquetStore
from arena_evaluation.processing.telemetry.messages import env_id_in, robot_id_of, topic_parts
from arena_evaluation.processing.telemetry.sensors import ScanRecorder
from arena_evaluation.processing.telemetry.writer import FLUSH_ROW_LIMIT, TableSink
from arena_evaluation.storage import episode_lock
from arena_evaluation.storage.folder_manager import SIDECAR_DIR, SPOOL_SUFFIX, TOPICS_DIR
from arena_evaluation.storage.manifest import MetadataWriter
from arena_evaluation.storage.schemas import RunMetadata

if TYPE_CHECKING:
    from mcap.records import Schema

_log = logging.getLogger(__name__)

_KEPT_WITHOUT_RAW: Final[frozenset[int]] = frozenset({int(EpisodeRecord.SUCCESS), int(EpisodeRecord.SKIPPED)})
_LASER_SCAN_TYPE: Final[str] = "sensor_msgs/msg/LaserScan"
_TF_TYPE: Final[str] = "tf2_msgs/msg/TFMessage"
_QUEUE_STOP: Final[object] = object()


@dataclass(frozen=True, slots=True)
class _QueuedMessage:
    topic_name: str
    msg_type: type | None
    type_str: str
    serialized: bytes
    timestamp_ns: int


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
        tables_skip_tf_frames: Collection[str] = (),
    ):
        self.base_dir = base_dir if base_dir is not None else get_package_share_directory("arena_evaluation")
        self.recording_mode: RecordingMode = parse_recording_mode(mode)
        self.sidecar_rules: TopicRules | None = TopicRules.parse(",".join(mcap_topics)) if mcap_topics else None
        self._sidecar_topics: dict[str, bool] = {}
        self.mcap_on_failure: bool = bool(mcap_on_failure)
        self._flush_rows = flush_rows
        self._queue_size = queue_size
        self._skipped_frames = tuple(re.compile(pattern) for pattern in tables_skip_tf_frames)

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
        self._episode_lock: int | None = None
        self._untabled_topics: dict[str, str] = {}
        self._untabled_reported: set[str] = set()
        self.git_workspace: str | None = None
        self._git_pending: list[pathlib.Path] = []

        self._parquet_queue: queue.Queue[_QueuedMessage | object] | None = None
        self._parquet_thread: threading.Thread | None = None
        self._parquet_ingest: _Ingest | None = None
        self._parquet_sink: TableSink | None = None
        self._parquet_base_frames: frozenset[str] = frozenset()
        self._parquet_active = False
        self._parquet_failure: str | None = None

    def _uses_parquet(self) -> bool:
        return self.recording_mode is not RecordingMode.MCAP

    def _uses_primary_mcap(self) -> bool:
        if self.recording_mode is RecordingMode.MCAP:
            return True
        return self.recording_mode is RecordingMode.HYBRID and self.sidecar_rules is not None

    def _episode_open(self) -> bool:
        """Whether every message of the current episode reaches a raw recording on disk."""
        return (self._spool_writer if self._uses_parquet() else self.writer) is not None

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
        self._parquet_failure = None
        self._untabled_topics = {}

        ep_dir.mkdir(parents=True, exist_ok=True)
        try:
            ep_dir.chmod(0o777)
        except Exception:
            pass

        self._release_episode()
        self._episode_lock = episode_lock.hold(ep_dir)
        self.current_episode_dir = ep_dir
        self.current_metadata_path = ep_dir / f"{ep_dir.name}.yaml"

    def _release_episode(self) -> None:
        if self._episode_lock is not None:
            os.close(self._episode_lock)
            self._episode_lock = None

    def _mcap_storage_config(self, options: str) -> str:
        mcap_config_path = os.path.join(self.base_dir, "config", options)
        if not os.path.exists(mcap_config_path):
            self._log_warn(f"{options} not found - recording without compression")
            return ""
        return mcap_config_path

    def _open_bag(self, bag_dir: pathlib.Path) -> rosbag2_py.SequentialWriter:
        storage_options = rosbag2_py.StorageOptions(
            uri=str(bag_dir),
            storage_id="mcap",
            max_bagfile_size=0,
            max_cache_size=0,
            storage_config_uri=self._mcap_storage_config("mcap_spool_options.yaml" if bag_dir.name.endswith(SPOOL_SUFFIX) else "mcap_writer_options.yaml"),
        )
        converter_options = rosbag2_py.ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        )
        writer = rosbag2_py.SequentialWriter()
        writer.open(storage_options, converter_options)
        return writer

    def _open_bag_at(self, bag_dir: pathlib.Path, what: str) -> rosbag2_py.SequentialWriter | None:
        """Open a bag in a fresh bag_dir, None when it cannot be opened."""
        self._keep_unclosed(bag_dir)
        self._log_info(f"Opening {what}: uri={bag_dir}")
        try:
            return self._open_bag(bag_dir)
        except Exception as e:
            self._log_error(f"Failed to open {what} at {bag_dir}: {e}")
            return None

    def _keep_unclosed(self, directory: pathlib.Path) -> None:
        """Rename what an earlier recorder left in the episode out of the way."""
        if not directory.exists():
            return
        index = 0
        while (kept := directory.with_name(f"{directory.name}_unclosed_{index}")).exists():
            index += 1
        directory.rename(kept)
        self._log_warn(f"{directory.parent.name} held {directory.name} of an earlier recorder, kept as {kept.name}")

    def _open_writer(self):
        """Open the bags and tables of the recording mode and flush the pre-episode buffer."""
        ep_dir = self.current_episode_dir
        assert ep_dir is not None
        ep_name = ep_dir.name
        self.last_recorded_times = {}

        primary = spool = None
        self._keep_unclosed(ep_dir / TOPICS_DIR)
        if self._uses_parquet():
            for leftover in (ep_dir / SIDECAR_DIR, *sorted(ep_dir.glob("*.mcap"))):
                self._keep_unclosed(leftover)
            spool = self._open_bag_at(ep_dir / f"{ep_name}{SPOOL_SUFFIX}", "MCAP spool")
            if spool is not None:
                if self._uses_primary_mcap():
                    primary = self._open_bag_at(ep_dir / SIDECAR_DIR, "MCAP sidecar")
                self._open_parquet_worker(ep_dir)
        else:
            primary = self._open_bag_at(ep_dir / ep_name, "MCAP writer")
        with self.writer_lock:
            self.writer = primary
            self._spool_writer = spool
            self.topics_metadata = {}
            self._spool_topics_metadata = {}

        if self._episode_open() and self._pre_episode_buffer:
            self._log_info(f"Flushing {len(self._pre_episode_buffer)} pre-episode buffered messages to writer")
            buffered = list(self._pre_episode_buffer)
            self._pre_episode_buffer.clear()
            for topic_name, serialized_msg, timestamp_ns in buffered:
                self._write_serialized(topic_name, serialized_msg, timestamp_ns)

    def _open_parquet_worker(self, ep_dir: pathlib.Path) -> None:
        base_frames = recorded_base_frames(run_dir_of(ep_dir))
        sink = TableSink(ep_dir / TOPICS_DIR, flush_rows=self._flush_rows)
        ingest = _Ingest(sink, base_frames=base_frames)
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
        """Write queued messages into the tables until the stop marker, dropping the rest once one fails."""
        from mcap.records import Schema

        schemas: dict[str, Schema] = {}
        scan_recorder = ScanRecorder(sink)
        while (item := work_queue.get()) is not _QUEUE_STOP:
            assert isinstance(item, _QueuedMessage)
            if self._parquet_failure is not None:
                continue
            try:
                if item.type_str not in schemas:
                    schemas[item.type_str] = Schema(id=0, name=item.type_str, encoding="ros2msg", data=_load_msg_schema_data(item.type_str))
                self._ingest_message(item, schemas[item.type_str], ingest, scan_recorder)
            except Exception as error:
                self._fail_tables(f"{item.topic_name} at {item.timestamp_ns} ns: {error!r}")

    def _ingest_message(self, item: _QueuedMessage, schema: Schema, ingest: _Ingest, scan_recorder: ScanRecorder) -> None:
        from rclpy.serialization import deserialize_message

        topic = item.topic_name.strip("/")
        if not ingest.accepts(topic, schema):
            self._untabled_topics.setdefault(topic, item.topic_name)
            return
        env_id = env_id_in(topic)
        if _is_scan_topic(topic) and item.type_str == _LASER_SCAN_TYPE and env_id is not None:
            robot_id = robot_id_of(topic_parts(topic), env_id)
            scan_recorder.record_cdr(t_ns=item.timestamp_ns, env_id=env_id, robot_id=robot_id, raw=item.serialized)
            return
        raw = item.serialized
        if item.type_str == _TF_TYPE and self._skipped_frames:
            transforms = tf_cdr.transforms(raw)
            kept = [transform for transform in transforms if not self._skips_frame(transform.child_frame_id.decode())]
            if not kept:
                return
            if len(kept) < len(transforms):
                raw = tf_cdr.message(raw, kept)
        if item.msg_type is None:
            raise TypeError(f"unknown message type {item.type_str!r}")
        ingest.route(topic, schema, deserialize_message(raw, item.msg_type), item.timestamp_ns)

    def _skips_frame(self, child_frame: str) -> bool:
        return any(pattern.search(child_frame) for pattern in self._skipped_frames)

    def _fail_tables(self, reason: str) -> None:
        """Give up the live tables of the episode, whose recording is its raw spool from here on."""
        if self._parquet_failure is None:
            self._parquet_failure = reason
            self._log_error(f"Live tables given up, the raw recording is kept instead: {reason}")

    def _close_parquet_worker(self) -> None:
        """Finish the live tables and stamp them as a complete extraction, or remove them once they failed."""
        if not self._parquet_active:
            return
        work_queue, thread, ingest = self._parquet_queue, self._parquet_thread, self._parquet_ingest
        ep_dir = self.current_episode_dir
        base_frames = self._parquet_base_frames
        assert work_queue is not None and thread is not None and ingest is not None and ep_dir is not None

        self._parquet_active = False
        self._parquet_queue = None
        self._parquet_thread = None
        self._parquet_ingest = None
        self._parquet_sink = None

        work_queue.put(_QUEUE_STOP)
        thread.join()
        topics_dir = ep_dir / TOPICS_DIR
        try:
            ingest.finish()
            if self._parquet_failure is None:
                if recorded_base_frames(run_dir_of(ep_dir)) != base_frames:
                    raise RuntimeError("a robot with another base frame joined during the episode")
                align_to_environment(topics_dir, ingest.pedestrian_frames(), base_frames)
                TopicParquetStore.mark_complete(topics_dir)
        except Exception as error:
            self._fail_tables(repr(error))
        if self._parquet_failure is not None:
            shutil.rmtree(topics_dir, ignore_errors=True)

    def _close_bag(self, writer: rosbag2_py.SequentialWriter, bag_dir: pathlib.Path) -> None:
        try:
            writer.close()
        except Exception as e:
            self._write_drop_count += 1
            self._log_error(f"Error closing MCAP writer of {bag_dir.name}: {e}")

    def _merge_bag_metadata(self, bag_dir: pathlib.Path) -> None:
        """Take the message counts of a closed bag over into the episode metadata."""
        rosbag_meta = bag_dir / "metadata.yaml"
        if not rosbag_meta.exists():
            return
        try:
            bag_info = yaml.safe_load(rosbag_meta.read_text()).get("rosbag2_bagfile_information", {})
            if self.current_metadata is not None:
                self.current_metadata.rosbag2_message_count = bag_info.get("message_count")
                self.current_metadata.rosbag2_topics = bag_info.get("topics_with_message_count")
        except Exception as e:
            self._log_error(f"Failed to merge rosbag metadata: {e}")

    def _publish_bag(self, bag_dir: pathlib.Path, ep_dir: pathlib.Path) -> None:
        """Move a closed bag up as the episode's MCAP and remove its directory."""
        for mcap_file in sorted(bag_dir.glob("*.mcap")):
            dest = ep_dir / f"{ep_dir.name}.mcap"
            if dest.exists():
                dest = ep_dir / f"{ep_dir.name}_{mcap_file.stem}.mcap"
            try:
                shutil.move(str(mcap_file), str(dest))
                self._log_info(f"Flattened {mcap_file.name} -> {dest.name}")
            except Exception as e:
                self._log_error(f"Failed to flatten {mcap_file}: {e}")
        try:
            (bag_dir / "metadata.yaml").unlink(missing_ok=True)
            bag_dir.rmdir()
        except OSError as e:
            self._log_warn(f"Failed to remove {bag_dir.name}: {e}")

    def _close_current_writer(self):
        """Close the open episode, keeping its raw spool unless the tables hold it completely, and finalize its metadata."""
        with self.writer_lock:
            primary, spool = self.writer, self._spool_writer
            self.writer = None
            self._spool_writer = None
        if primary is None and spool is None:
            return
        ep_dir = self.current_episode_dir
        if ep_dir is None:
            for writer in (primary, spool):
                if writer is not None:
                    self._close_bag(writer, pathlib.Path("bag"))
            return

        if primary is not None:
            bag_dir = ep_dir / (SIDECAR_DIR if spool is not None else ep_dir.name)
            self._close_bag(primary, bag_dir)
            if spool is None:
                self._merge_bag_metadata(bag_dir)
                self._publish_bag(bag_dir, ep_dir)
        if spool is not None:
            spool_dir = ep_dir / f"{ep_dir.name}{SPOOL_SUFFIX}"
            self._close_bag(spool, spool_dir)
            self._merge_bag_metadata(spool_dir)
            self._close_parquet_worker()
            wanted = self.mcap_on_failure and self.current_outcome_state not in _KEPT_WITHOUT_RAW
            if self._parquet_failure is not None or wanted:
                self._publish_bag(spool_dir, ep_dir)
            else:
                self._report_unkept_topics()
                shutil.rmtree(spool_dir, ignore_errors=True)
        self._finalize_episode_metadata()
        self._release_episode()

    def _report_unkept_topics(self) -> None:
        """Mark the topics of the episode that neither its tables nor its sidecar hold."""
        unkept = sorted(topic for topic, name in self._untabled_topics.items() if not self._uses_primary_mcap() or not self._in_sidecar(name))
        if self.current_metadata is not None:
            self.current_metadata.unkept_topics = unkept
        if new := [topic for topic in unkept if topic not in self._untabled_reported]:
            self._untabled_reported.update(new)
            self._log_warn(f"no table holds {', '.join(new)}: their messages are not kept, list them in mcap_topics with record.mode:=hybrid or record with record.mode:=mcap")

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

        work_queue = self._parquet_queue
        if work_queue is not None and self._parquet_failure is None:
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
                work_queue.put_nowait(item)
            except queue.Full:
                self._fail_tables(f"the queue of {self._queue_size} messages was full")

        write_primary = self.writer is not None and (self.recording_mode is RecordingMode.MCAP or self._in_sidecar(topic_name))
        write_spool = self._spool_writer is not None

        if write_primary or write_spool:
            with self.writer_lock:
                if write_primary and self.writer is not None:
                    try:
                        self._ensure_topic_in_bag(topic_name)
                        self.writer.write(stripped, serialized_msg, timestamp_ns)  # pyright: ignore[reportArgumentType]
                        wrote = True
                    except Exception as e:
                        self._write_drop_count += 1
                        self._log_error(f"WRITE ERROR topic={topic_name} ts={timestamp_ns} err={e}")
                if write_spool and self._spool_writer is not None:
                    try:
                        self._ensure_topic_in_spool(topic_name)
                        self._spool_writer.write(stripped, serialized_msg, timestamp_ns)  # pyright: ignore[reportArgumentType]
                        wrote = True
                    except Exception as e:
                        self._write_drop_count += 1
                        self._log_error(f"SPOOL WRITE ERROR topic={topic_name} ts={timestamp_ns} err={e}")

        if wrote:
            self.recorded_topics.add(stripped)
            self._write_success_count += 1
            if self._write_success_count <= 5 or self._write_success_count % 500 == 0:
                self._log_info(f"Write success count reached {self._write_success_count}")

    def _in_sidecar(self, topic_name: str) -> bool:
        """Whether the rules of mcap_topics choose a registered topic."""
        chosen = self._sidecar_topics.get(topic_name)
        if chosen is None:
            assert self.sidecar_rules is not None
            chosen = self._sidecar_topics[topic_name] = self.sidecar_rules.records(topic_name, self._topic_registry[topic_name].type, default=True)
        return chosen

    def _register_topic(self, topic_name: str, msg_type: type):
        """Pre-register a topic so we know its type string and class before the first message."""
        if topic_name in self._topic_registry:
            return
        self._topic_types[topic_name] = msg_type
        self._topic_registry[topic_name] = rosbag2_py.TopicMetadata(
            id=0,
            name=topic_name.strip("/"),
            type=type_name(msg_type),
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
            self.current_metadata.recording_mode = self.recording_mode.value
            self.current_metadata.dropped_messages = self._write_drop_count
            self.current_metadata.tables_failure = self._parquet_failure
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
