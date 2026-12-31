from __future__ import annotations

import pathlib
import threading
import time
from collections.abc import Callable

import pytest

pytest.importorskip("rosbag2_py")
pytest.importorskip("rclpy")

import yaml
from rclpy.parameter import Parameter
from arena_runtime_msgs.msg import EpisodeRecord

from arena_evaluation.ingestion import recorder
from arena_evaluation.ingestion.recorder import DataRecorderNode
from arena_evaluation.storage.manifest import MetadataWriter

PATIENCE_S = 60.0


class _Clock:
    def __init__(self, *, frozen: bool) -> None:
        self.now = 1000.0
        self.sleeps = 0
        self._frozen = frozen

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps += 1
        if self._frozen:
            time.sleep(seconds)
        else:
            self.now += seconds


def _until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + PATIENCE_S
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.01)


@pytest.fixture
def recorder_node(tmp_path: pathlib.Path):
    node = DataRecorderNode(parameter_overrides=[Parameter("record_data_dir", value=str(tmp_path / "episodes"))])
    yield node
    node.destroy_node()


def _record(episode_id: int, outcome_state: int, *integrity: str) -> EpisodeRecord:
    msg = EpisodeRecord()
    msg.episode_id = episode_id
    msg.outcome_state = outcome_state
    msg.integrity = list(integrity)
    return msg


def _yaml_integrity(node: DataRecorderNode) -> list[str]:
    return yaml.safe_load(node.current_metadata_path.read_text())["integrity"]


def test_recorder_yaml_follows_integrity_reasons_as_they_accrue(recorder_node: DataRecorderNode) -> None:
    recorder_node.episode_record_callback(_record(3, EpisodeRecord.RUNNING))
    assert _yaml_integrity(recorder_node) == []

    recorder_node.episode_record_callback(_record(3, EpisodeRecord.RUNNING, "robot jackal spawned by hand"))
    assert _yaml_integrity(recorder_node) == ["robot jackal spawned by hand"]

    recorder_node.episode_record_callback(_record(3, EpisodeRecord.SUCCESS, "robot jackal spawned by hand", "task parameters changed mid-episode"))
    assert _yaml_integrity(recorder_node) == ["robot jackal spawned by hand", "task parameters changed mid-episode"]
    assert MetadataWriter.read(recorder_node.current_metadata_path).integrity == ["robot jackal spawned by hand", "task parameters changed mid-episode"]


def test_a_replayed_record_does_not_take_back_a_live_reason(recorder_node: DataRecorderNode) -> None:
    recorder_node.episode_record_callback(_record(3, EpisodeRecord.RUNNING, "robot jackal spawned by hand"))
    recorder_node.episode_record_history_callback(_record(3, EpisodeRecord.RUNNING))
    assert _yaml_integrity(recorder_node) == ["robot jackal spawned by hand"]


def test_recorder_keeps_integrity_reasons_arriving_after_stop(
    recorder_node: DataRecorderNode,
) -> None:
    recorder_node.episode_record_callback(_record(4, EpisodeRecord.RUNNING))
    path = recorder_node.current_metadata_path
    recorder_node._stop_episode(4, outcome_state=EpisodeRecord.FAILED, outcome_info="timeout")

    recorder_node.episode_record_callback(_record(4, EpisodeRecord.FAILED, "env_0/jackal moved by hand"))

    assert yaml.safe_load(path.read_text())["integrity"] == ["env_0/jackal moved by hand"]


def test_queued_record_of_the_next_episode_leaves_integrity_of_the_current_one(
    recorder_node: DataRecorderNode,
) -> None:
    recorder_node.episode_record_callback(
        _record(
            5,
            EpisodeRecord.RUNNING,
            "jackal: elevator teleport 'a' -> 'b' failed: TimeoutError()",
        )
    )
    recorder_node.episode_record_callback(_record(6, EpisodeRecord.QUEUED))

    assert recorder_node.current_sim_episode_id == 5
    assert _yaml_integrity(recorder_node) == ["jackal: elevator teleport 'a' -> 'b' failed: TimeoutError()"]


def test_a_stopped_recorder_waits_for_the_record_that_ends_the_episode(recorder_node: DataRecorderNode, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _Clock(frozen=True)
    monkeypatch.setattr(recorder, "time", clock)
    recorder_node.episode_record_callback(_record(7, EpisodeRecord.RUNNING))
    path = recorder_node.current_metadata_path
    waiting = threading.Thread(target=recorder_node.await_episode_end, daemon=True)
    waiting.start()
    _until(lambda: clock.sleeps > 0)
    assert waiting.is_alive()

    recorder_node.episode_record_callback(_record(7, EpisodeRecord.SKIPPED))
    waiting.join(timeout=PATIENCE_S)

    assert not waiting.is_alive()
    assert yaml.safe_load(path.read_text())["outcome_state"] == EpisodeRecord.SKIPPED


@pytest.mark.parametrize("runner_driven", [False, True])
def test_a_stopped_recorder_does_not_wait_without_an_open_episode_or_under_a_runner(recorder_node: DataRecorderNode, monkeypatch: pytest.MonkeyPatch, runner_driven: bool) -> None:
    clock = _Clock(frozen=False)
    monkeypatch.setattr(recorder, "time", clock)
    if runner_driven:
        recorder_node.episode_record_callback(_record(8, EpisodeRecord.RUNNING))
        recorder_node._runner_driven = True
    recorder_node.await_episode_end()
    assert clock.sleeps == 0
