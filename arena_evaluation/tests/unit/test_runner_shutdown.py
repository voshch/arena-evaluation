import pathlib
import signal
import subprocess
import sys
import textwrap
import time

_SCRIPT = textwrap.dedent(
    """
    import asyncio
    import pathlib
    import sys
    import time

    from arena_evaluation.benchmark.config import Contest, Contestant, Suite
    from arena_evaluation.benchmark.runner import BenchmarkRunner
    from arena_evaluation.benchmark.state import Manifest, RunDir


    class Runner(BenchmarkRunner):
        shutdown_deadline_s = 3.0 if sys.argv[1] == "hang" else 10.0

        async def setup(self):
            print("running", flush=True)
            await asyncio.sleep(3600)

        async def _shutdown_arena(self):
            if sys.argv[1] == "hang":
                time.sleep(3600)


    manifest = Manifest(
        run_id="run",
        created_at="2026-10-13T00:00:00+00:00",
        arena_git_sha=None,
        arena_git_dirty=False,
        cli_args=[],
        env_n=1,
        headless=True,
        config_hash="0" * 40,
        simulator=None,
        scale_episodes=1.0,
        suite_name="suite",
        contest_name="contest",
        suite={},
        contest=[],
        steps=[],
    )
    Runner.run_main(
        Suite(name="suite", stages=[]),
        Contest(name="contest", description=None, contestants=[Contestant(name="dwb", args={})]),
        simulator=None,
        physics=None,
        scale_episodes=1.0,
        env_n=1,
        run_id="run",
        headless=True,
        run_dir=RunDir.create(pathlib.Path(sys.argv[2]), "run", manifest),
    )
    print("returned", flush=True)
    time.sleep(Runner.shutdown_deadline_s + 2.0)
    sys.exit(Runner.exit_code)
    """
)


def _start(mode: str, run_root: pathlib.Path) -> subprocess.Popen[str]:
    process = subprocess.Popen(
        [sys.executable, "-c", _SCRIPT, mode, str(run_root)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert process.stdout is not None
    assert process.stdout.readline().strip() == "running"
    return process


def test_hung_shutdown_exits_at_the_deadline_with_a_stack_dump(tmp_path: pathlib.Path) -> None:
    process = _start("hang", tmp_path)
    start = time.monotonic()
    process.send_signal(signal.SIGTERM)
    _, err = process.communicate(timeout=60.0)
    assert process.returncode == 1
    assert time.monotonic() - start < 30.0
    assert "Timeout (0:00:03)!" in err
    assert "_shutdown_arena" in err


def test_clean_shutdown_disarms_the_deadline(tmp_path: pathlib.Path) -> None:
    process = _start("clean", tmp_path)
    process.send_signal(signal.SIGINT)
    out, err = process.communicate(timeout=120.0)
    assert "returned" in out
    assert "Timeout" not in err
    assert process.returncode == 130


_HUNG_SCRIPT = textwrap.dedent(
    """
    import asyncio
    import pathlib
    import sys

    import rclpy

    from arena_evaluation.benchmark.config import Contest, Contestant, Suite
    from arena_evaluation.benchmark.runner import BenchmarkRunner
    from arena_evaluation.benchmark.state import Manifest, RunDir

    manifest = Manifest(
        run_id="run",
        created_at="2026-10-13T00:00:00+00:00",
        arena_git_sha=None,
        arena_git_dirty=False,
        cli_args=[],
        env_n=1,
        headless=True,
        config_hash="0" * 40,
        simulator=None,
        scale_episodes=1.0,
        suite_name="suite",
        contest_name="contest",
        suite={},
        contest=[],
        steps=[],
    )


    async def main():
        rclpy.init()
        runner = BenchmarkRunner(
            Suite(name="suite", stages=[]),
            Contest(name="contest", description=None, contestants=[Contestant(name="dwb", args={})]),
            simulator=None,
            physics=None,
            scale_episodes=1.0,
            env_n=1,
            run_id="run",
            headless=True,
            run_dir=RunDir.create(pathlib.Path(sys.argv[1]), "run", manifest),
        )
        recorder = await asyncio.create_subprocess_exec("sleep", "600", start_new_session=True)
        runner._recorder_procs[0] = recorder
        print(recorder.pid, flush=True)
        runner._exit_hung("test")


    asyncio.run(main())
    """
)


def _running(pid: int) -> bool:
    try:
        return pathlib.Path(f"/proc/{pid}/stat").read_text().split(") ")[1][0] != "Z"
    except OSError:
        return False


def test_a_hung_exit_takes_the_recorders_down(tmp_path: pathlib.Path) -> None:
    process = subprocess.Popen([sys.executable, "-c", _HUNG_SCRIPT, str(tmp_path)], stdout=subprocess.PIPE, text=True)
    out, _ = process.communicate(timeout=60.0)
    recorder = int(out.split()[0])
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline and _running(recorder):
        time.sleep(0.1)
    assert (process.returncode, _running(recorder)) == (4, False)
