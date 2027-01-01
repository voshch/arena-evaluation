import fcntl
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

from arena_evaluation.storage.registry.facts import FactEpisodes

FIXTURE = pathlib.Path(__file__).parent.parent / "fixtures" / "sample_benchmark" / "episodes" / "episode_000"


def _episode(tmp_path: pathlib.Path) -> pathlib.Path:
    episode = tmp_path / "sample_benchmark" / "episodes" / "episode_000"
    shutil.copytree(FIXTURE, episode)
    return episode


def _cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "arena_evaluation.cli", *args],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )


@pytest.fixture(scope="session")
def migrated_benchmark(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """The sample episode migrated once through the CLI, shared by all xdist workers."""
    base = tmp_path_factory.getbasetemp()
    root = (base.parent if "PYTEST_XDIST_WORKER" in os.environ else base) / "migrated_run_dir"
    root.mkdir(exist_ok=True)
    with (root / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (root / "done").exists():
            shutil.rmtree(root / "sample_benchmark", ignore_errors=True)
            result = _cli("migrate", str(_episode(root)))
            assert result.returncode == 0, result.stdout + result.stderr
            (root / "done").touch()
    return root / "sample_benchmark"


def _migrated(tmp_path: pathlib.Path, benchmark: pathlib.Path) -> pathlib.Path:
    copy = shutil.copytree(benchmark, tmp_path / "sample_benchmark")
    return pathlib.Path(copy) / "episodes" / "episode_000"


def test_extract_run_dir_writes_topic_parquet(tmp_path: pathlib.Path) -> None:
    episode = _episode(tmp_path)
    result = _cli("extract", "--run-dir", str(episode))
    assert result.returncode == 0, result.stdout + result.stderr
    assert any((episode / "topics").rglob("*.parquet"))


def test_process_run_dir_writes_the_episode_metrics(tmp_path: pathlib.Path, migrated_benchmark: pathlib.Path) -> None:
    episode = _migrated(tmp_path, migrated_benchmark)
    result = _cli("process", "--run-dir", str(episode))
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"Star Schema tables written to: {episode / 'metrics'}" in result.stdout
    assert FactEpisodes.scan(episode).collect().height == 1


def test_run_run_dir_processes_and_reports(tmp_path: pathlib.Path, migrated_benchmark: pathlib.Path) -> None:
    episode = _migrated(tmp_path, migrated_benchmark)
    out = tmp_path / "report"
    result = _cli("run", "--run-dir", str(episode), "--output-dir", str(out))
    assert result.returncode == 0, result.stdout + result.stderr
    assert FactEpisodes.scan(episode).collect().height == 1
    report = pathlib.Path(result.stdout.splitlines()[-1].removeprefix("Report written to: "))
    assert report.is_relative_to(out)
    assert report.is_file()
    assert any(out.iterdir())
