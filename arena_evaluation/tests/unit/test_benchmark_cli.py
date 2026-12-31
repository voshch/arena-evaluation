"""Tests for the benchmark management CLI (list / status / tail / ps / console)."""

from __future__ import annotations

import argparse
import collections.abc
import pathlib
import signal
import subprocess
import sys
import time

import pytest

from arena_evaluation.benchmark import cli as cli_mod
from arena_evaluation.benchmark.state import Manifest, RunDir
from arena_evaluation.benchmark.step import StepErrorKind, StepResult


# helpers


def _make_manifest(run_id: str = "r1", **overrides: object) -> Manifest:
    base: dict[str, object] = {
        "run_id": run_id,
        "created_at": "2026-06-23T20:25:09+00:00",
        "arena_git_sha": None,
        "arena_git_dirty": False,
        "cli_args": ["--suite", "basic"],
        "env_n": 1,
        "headless": False,
        "config_hash": "h" * 40,
        "simulator": "gazebo",
        "scale_episodes": 1.0,
        "suite_name": "basic",
        "contest_name": "basic",
        "suite": {"stages": [{"name": "s1"}]},
        "contest": [{"name": "c1"}],
        "steps": [{"key": "c1/s1"}],
    }
    base.update(overrides)
    return Manifest(**base)  # type: ignore[arg-type]


def _make_run(
    data_root: pathlib.Path,
    run_id: str,
    manifest: Manifest | None = None,
    state_steps: dict[str, StepResult] | None = None,
    progress_csv: str | None = None,
) -> pathlib.Path:
    run_dir = RunDir.create(data_root, run_id, manifest or _make_manifest(run_id=run_id))
    if state_steps:
        run_dir.state.write(state_steps)
    if progress_csv is not None:
        (run_dir.path / "progress.csv").write_text(progress_csv)
    return run_dir.path


def _args(**kw: object) -> argparse.Namespace:
    return argparse.Namespace(**kw)


# _resolve_run


def test_resolve_run_missing_data_root_raises(tmp_path: pathlib.Path):
    with pytest.raises(SystemExit, match="data root does not exist"):
        cli_mod._resolve_run(tmp_path / "nope", None)


def test_resolve_run_empty_root_raises(tmp_path: pathlib.Path):
    with pytest.raises(SystemExit, match="no benchmark runs"):
        cli_mod._resolve_run(tmp_path, None)


# _count_by_status


def _sr(key: str, status: str) -> StepResult:
    return StepResult(key, status, None, 0.0, 1.0, None, None)


# _cmd_list


def test_cmd_list_missing_root(tmp_path: pathlib.Path, capsys):
    rc = cli_mod._cmd_list(_args(data_root=str(tmp_path / "nope")))
    assert rc == 0
    assert "no benchmark runs in" in capsys.readouterr().out


def test_cmd_list_empty_root(tmp_path: pathlib.Path, capsys):
    rc = cli_mod._cmd_list(_args(data_root=str(tmp_path)))
    assert rc == 0
    assert "no benchmark runs in" in capsys.readouterr().out


def test_cmd_list_skips_runs_without_valid_manifest(tmp_path: pathlib.Path, capsys):
    (tmp_path / "bad-manifest").mkdir()
    (tmp_path / "bad-manifest" / "manifest.yaml").write_text("not: [valid yaml\n")
    (tmp_path / "no-manifest").mkdir()
    rc = cli_mod._cmd_list(_args(data_root=str(tmp_path)))
    assert rc == 0
    assert "no benchmark runs in" in capsys.readouterr().out


# _format_status_block


# _ago


def test_ago_none():
    assert cli_mod._ago(None) is None


def test_ago_seconds_minutes_hours():
    now = __import__("time").time()
    assert cli_mod._ago(now - 30) == "30s ago"
    assert cli_mod._ago(now - 300) == "5m ago"
    assert cli_mod._ago(now - 7200) == "2h ago"


# _status_from_disk / _cmd_status


def test_status_from_disk_active_and_failed(tmp_path: pathlib.Path):
    _make_run(
        tmp_path,
        "r1",
        state_steps={
            "p/s0": _sr("p/s0", "ok"),  # neither active nor failed
            "p/s1": StepResult("p/s1", "in_progress", None, 100.0, None, None, None),
            "p/s2": StepResult("p/s2", "failed", 1, 0.0, 1.0, StepErrorKind.INTERNAL, "boom"),
        },
    )
    block = cli_mod._status_from_disk(tmp_path, "r1")
    assert "run: r1" in block
    assert "p/s2: internal: boom" in block
    assert "active:" in block and "p/s1" in block
    assert "pending:" in block
    assert "p/s0" not in block  # ok steps render nowhere


def test_cmd_status_no_run_id_resolves_latest(tmp_path: pathlib.Path, capsys):
    _make_run(tmp_path, "r2")
    _make_run(tmp_path, "r1")
    rc = cli_mod._cmd_status(_args(data_root=str(tmp_path), run_id=None, watch=False))
    assert "run: r2" in capsys.readouterr().out
    assert rc == 0


_WATCH_SCRIPT = "import argparse, sys\nfrom arena_evaluation.benchmark import cli\nargs = argparse.Namespace(data_root=sys.argv[1], run_id=None, watch=True)\nsys.exit(cli._cmd_status(args))\n"


_STATE_TOPIC = "/arena/benchmark/state"
PATIENCE_S = 60.0


def _until(condition: collections.abc.Callable[[], bool]) -> None:
    deadline = time.monotonic() + PATIENCE_S
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.05)


def _watch(tmp_path: pathlib.Path, *, publish: bool) -> subprocess.CompletedProcess[str]:
    import rclpy
    from arena_evaluation_msgs.msg import BenchmarkState
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

    node = rclpy.create_node("benchmark_state_publisher")
    try:
        if publish:
            qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
            publisher = node.create_publisher(BenchmarkState, _STATE_TOPIC, qos)
            publisher.publish(
                BenchmarkState(
                    run_id="r1",
                    suite="suite_x",
                    contest="contest_y",
                    simulator="gazebo",
                    physics="mujoco",
                    env_n=2,
                    headless=True,
                    steps_total=4,
                    steps_done=2,
                    steps_in_flight=1,
                    active_keys=["p/s1"],
                )
            )
        out_path, err_path = tmp_path / "watch.out", tmp_path / "watch.err"
        with out_path.open("w") as out, err_path.open("w") as err:
            proc = subprocess.Popen([sys.executable, "-u", "-c", _WATCH_SCRIPT, str(tmp_path)], stdout=out, stderr=err)
            try:
                _until(lambda: proc.poll() is not None or ("p/s1" in out_path.read_text() if publish else node.count_subscribers(_STATE_TOPIC) > 0))
                proc.send_signal(signal.SIGINT)
                proc.wait(timeout=PATIENCE_S)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        return subprocess.CompletedProcess(proc.args, proc.returncode, out_path.read_text(), err_path.read_text())
    finally:
        node.destroy_node()


def test_cmd_status_watch_prints_the_published_state(tmp_path: pathlib.Path):
    done = _watch(tmp_path, publish=True)
    assert done.returncode == 0, done.stderr
    assert "run: r1" in done.stdout
    assert "suite/contest: suite_x/contest_y" in done.stdout
    assert "simulator: gazebo    physics: mujoco" in done.stdout
    assert "steps: 4" in done.stdout
    assert "p/s1" in done.stdout


def test_cmd_status_watch_keyboard_interrupt(tmp_path: pathlib.Path):
    done = _watch(tmp_path, publish=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout == ""


# _cmd_tail


def test_cmd_tail_waits_for_csv_then_tails(tmp_path: pathlib.Path, capsys, monkeypatch):
    run_path = _make_run(tmp_path, "r1")
    csv_path = run_path / "progress.csv"
    csv_path.unlink()  # simulate a run whose csv does not exist yet
    calls: list[tuple] = []

    def _fake_sleep(secs: float) -> None:  # noqa: ARG001
        csv_path.write_text("ts_iso,...\n")

    def _fake_run(cmd, check=False):
        calls.append((list(cmd), check))

    monkeypatch.setattr(cli_mod.time, "sleep", _fake_sleep)
    monkeypatch.setattr(cli_mod.subprocess, "run", _fake_run)

    rc = cli_mod._cmd_tail(_args(data_root=str(tmp_path), run_id="r1"))
    assert rc == 0
    assert "progress.csv not yet created" in capsys.readouterr().out
    assert calls == [(["tail", "-n", "50", "-F", str(csv_path)], False)]


def test_cmd_tail_keyboard_interrupt(tmp_path: pathlib.Path, monkeypatch):
    _make_run(tmp_path, "r1")

    def _fake_run(cmd, check=False):  # noqa: ARG001
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_mod.subprocess, "run", _fake_run)
    rc = cli_mod._cmd_tail(_args(data_root=str(tmp_path), run_id="r1"))
    assert rc == 0


# _cmd_ps


def test_cmd_ps_prints_rows_and_elapsed_formats(capsys, monkeypatch):
    monkeypatch.setattr(
        "arena_evaluation.benchmark.debug.running_processes",
        lambda: [
            {
                "pid": 7,
                "kind": "benchmark_runner",
                "elapsed_s": None,
                "command": "eval benchmark r1",
            },
            {"pid": 12, "kind": "simulation", "elapsed_s": 12.0, "command": "gz sim"},
            {
                "pid": 305,
                "kind": "arena_runtime_node",
                "elapsed_s": 305.0,
                "command": "arena_runtime_node",
            },
            {
                "pid": 3900,
                "kind": "arena_cli",
                "elapsed_s": 3900.0,
                "command": "arena_cli x",
            },
        ],
    )
    rc = cli_mod._cmd_ps(_args(data_root=None))
    out = capsys.readouterr().out
    assert rc == 0
    assert "PID" in out and "KIND" in out and "ELAPSED" in out
    assert "?" in out  # None elapsed
    assert "12s" in out
    assert "5m05s" in out
    assert "1h05m" in out
    assert "benchmark_runner" in out


# _cmd_console


def test_cmd_console_resolves_latest_run(monkeypatch, tmp_path: pathlib.Path, capsys):
    monkeypatch.setenv("ARENA_DATA_DIR", str(tmp_path))
    # _data_root() = $ARENA_DATA_DIR/benchmarks; _resolve_run sorts reverse,
    # so the lexicographically-largest run name wins
    _make_run(tmp_path / "benchmarks", "a_older")
    _make_run(tmp_path / "benchmarks", "z_newest")
    rc = cli_mod._cmd_console(_args(data_root=None, run_id=None, lines=200, follow=False))
    out = capsys.readouterr().out
    assert rc == 1
    # resolution came from the manifest of the most recent run
    assert "no console log for run 'z_newest'" in out


def test_cmd_console_truncated_message(capsys, monkeypatch):
    """Pins current truncation notice. NOTE: it reports args.lines twice
    instead of the actual line count — suspected source bug."""
    monkeypatch.setattr(
        "arena_evaluation.benchmark.debug.tail_console",
        lambda run_id, lines: {
            "run_id": run_id,
            "path": "/logs/runner.log",
            "exists": True,
            "pid": 1,
            "alive": False,
            "truncated": True,
            "lines": ["a", "b", "c"],
        },
    )
    rc = cli_mod._cmd_console(_args(data_root=None, run_id="r1", lines=2, follow=False))
    out = capsys.readouterr().out
    assert rc == 0
    assert "(last 2 of 2 lines, use --lines to see more)" in out


def test_cmd_console_follow_until_runner_exits(capsys, monkeypatch):
    state = {"n": 0}

    def _tail(run_id, lines):  # noqa: ARG001
        state["n"] += 1
        if state["n"] == 1:
            return {
                "run_id": run_id,
                "path": "/logs/runner.log",
                "exists": True,
                "pid": 7,
                "alive": True,
                "truncated": False,
                "lines": ["a", "b"],
            }
        if state["n"] == 2:
            return {
                "run_id": run_id,
                "path": "/logs/runner.log",
                "exists": False,
                "pid": 7,
                "alive": True,
                "truncated": False,
                "lines": [],
            }
        return {
            "run_id": run_id,
            "path": "/logs/runner.log",
            "exists": True,
            "pid": 7,
            "alive": False,
            "truncated": False,
            "lines": ["a", "b", "c"],
        }

    monkeypatch.setattr("arena_evaluation.benchmark.debug.tail_console", _tail)
    monkeypatch.setattr(cli_mod.time, "sleep", lambda secs: None)

    rc = cli_mod._cmd_console(_args(data_root=None, run_id="r1", lines=200, follow=True))
    out = capsys.readouterr().out
    assert rc == 0
    assert out.count("console log:") == 1  # header printed once
    assert out.count("a\n") >= 1
    assert out.count("b\n") >= 1
    assert out.count("c\n") == 1
    assert out.rstrip().endswith("runner exited")


# main() dispatch


def test_main_list_command(tmp_path: pathlib.Path, capsys):
    _make_run(tmp_path, "r1")
    rc = cli_mod.main(["list", "--data-root", str(tmp_path)])
    assert rc == 0
    assert "r1" in capsys.readouterr().out


def test_main_status_command(tmp_path: pathlib.Path, capsys):
    _make_run(tmp_path, "r1")
    rc = cli_mod.main(["status", "--data-root", str(tmp_path), "r1"])
    assert rc == 0
    assert "run: r1" in capsys.readouterr().out


def test_main_ps_command_no_processes(capsys, monkeypatch):
    monkeypatch.setattr("arena_evaluation.benchmark.debug.running_processes", lambda: [])
    assert cli_mod.main(["ps"]) == 0
    assert "no arena processes running" in capsys.readouterr().out


def test_main_tail_missing_run_re_raises_systemexit(tmp_path: pathlib.Path):
    """SystemExit from inside a command handler is re-raised by main()"""
    with pytest.raises(SystemExit, match="no run found"):
        cli_mod.main(["tail", "--data-root", str(tmp_path), "ghost"])


def test_main_errors_go_to_stderr_return_1(monkeypatch, tmp_path: pathlib.Path, capsys):
    monkeypatch.setenv("ARENA_DATA_DIR", str(tmp_path))
    (tmp_path / "benchmarks").mkdir()
    (tmp_path / "benchmarks" / "no-manifest").mkdir()
    rc = cli_mod.main(["console"])
    assert rc == 1
    assert "error:" in capsys.readouterr().err


def test_main_bare_kill_stops_nothing_and_asks_for_targets(capsys):
    assert cli_mod.main(["kill"]) == 2
    assert "pass PIDs, --kind KIND or --all" in capsys.readouterr().out


def test_main_kill_with_processes(capsys, monkeypatch):
    killed = [
        {
            "pid": 1234,
            "kind": "benchmark_runner",
            "command": "python benchmark ...",
            "status": "killed",
        },
        {
            "pid": 5678,
            "kind": "simulation",
            "command": "gz sim ...",
            "status": "force_killed",
        },
    ]
    monkeypatch.setattr("arena_evaluation.benchmark.debug.kill_processes", lambda **kwargs: killed)
    assert cli_mod.main(["kill", "1234", "5678", "-9"]) == 0
    out = capsys.readouterr().out
    assert "[killed] pid 1234 (benchmark_runner)" in out
    assert "[force_killed] pid 5678 (simulation)" in out
