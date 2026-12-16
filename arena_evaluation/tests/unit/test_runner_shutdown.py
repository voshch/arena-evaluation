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
        shutdown_deadline_s = 3.0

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
    time.sleep(5.0)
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
    out, err = process.communicate(timeout=60.0)
    assert "returned" in out
    assert "Timeout" not in err
    assert process.returncode == 130
