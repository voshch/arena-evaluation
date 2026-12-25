from __future__ import annotations

import logging
import os
import signal
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

_UNIT_TESTS = Path(__file__).resolve().parent / "unit"
if str(_UNIT_TESTS) not in sys.path:
    sys.path.insert(0, str(_UNIT_TESTS))

_ROS_SKIP_REASON = "ROS2 not discoverable, source install/setup.bash to enable"


def _ros_available() -> bool:
    try:
        import rclpy  # noqa: F401
    except ImportError:
        return False
    return True


def pytest_configure(config: pytest.Config) -> None:
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    if worker is None and config.getoption("numprocesses", None) and "ARENA_TEST_DOMAIN_BASE" not in os.environ:
        raise pytest.UsageError("pytest -n needs ARENA_TEST_DOMAIN_BASE, the first of n free ROS domains: worker n runs on base + n")
    if worker is not None:
        os.environ["ROS_DOMAIN_ID"] = str(int(os.environ["ARENA_TEST_DOMAIN_BASE"]) + int(worker.removeprefix("gw")))


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if _ros_available():
        return
    skip = pytest.mark.skip(reason=_ROS_SKIP_REASON)
    for item in items:
        path = str(item.path)
        if "/tests/ros/" in path or "/tests/integration/" in path:
            item.add_marker(skip)


@pytest.fixture(scope="session", autouse=True)
def rclpy_context():
    try:
        import rclpy
        import rclpy.node
    except ImportError:
        yield None
        return
    rclpy.init()
    node = rclpy.node.Node("pytest_host")
    try:
        yield rclpy
    finally:
        node.destroy_node()
        rclpy.shutdown()


@pytest.fixture(autouse=True)
def _signal_handlers() -> Iterator[None]:
    """Restore the SIGINT and SIGTERM handlers a closed recorder leaves ignored."""
    handlers = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    yield
    for number, handler in handlers.items():
        signal.signal(number, handler)


class _Messages(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@pytest.fixture
def runner_log() -> Iterator[list[str]]:
    from arena_evaluation.benchmark import runner

    handler = _Messages()
    runner._log.addHandler(handler)
    yield handler.messages
    runner._log.removeHandler(handler)


@pytest.fixture
def bag(tmp_path: Path) -> Path:
    pytest.importorskip("rosbags")
    from musohu_bag import write_bag

    return write_bag(tmp_path / "run.bag", cmd=True)


@pytest.fixture
def converted(tmp_path: Path, bag: Path) -> Path:
    from musohu_bag import CMD_VEL, convert

    return convert(bag, tmp_path / "musohu", cmd_vel=CMD_VEL)
