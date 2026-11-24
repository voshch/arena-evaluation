from __future__ import annotations

import pathlib

import pytest

pytest.importorskip("polars")
pytest.importorskip("arena_simulation_setup.shared.track")

import polars as pl

from arena_evaluation.processing.parquet_store import TopicParquetStore
from arena_evaluation.processing.ref_export import export_ref
from arena_simulation_setup.shared.track import Track

S = 1_000_000_000
ENV = "env_0"
ROBOT = "env_0_fr3_0"


def _run(tmp_path: pathlib.Path, *, joints: bool) -> pathlib.Path:
    run_dir = tmp_path / "run"
    topics = run_dir / "episodes" / "nav2" / "episode_002" / "topics"
    topics.mkdir(parents=True)
    times = [10 * S + i * S // 10 for i in range(6)]
    pl.DataFrame(
        {
            "t_ns": times,
            "env_id": [ENV] * 6,
            "robot_id": [ROBOT] * 6,
            "stamp_ns": times,
            "pos_x": [0.1 * i for i in range(6)],
            "pos_y": [1.0] * 6,
            "yaw": [0.0] * 6,
        }
    ).write_parquet(topics / "robot_task_pose.parquet")
    if joints:
        rows = [(times[0] - S, "j1", 0.5), (times[1], "j1", 0.6), (times[1], "j2", -0.2), (times[1], "wheel", 3.0), (times[3], "j2", -0.4)]
        pl.DataFrame(
            {
                "t_ns": [t for t, _, _ in rows],
                "stamp_ns": [t for t, _, _ in rows],
                "env_id": [ENV] * len(rows),
                "robot_id": [ROBOT] * len(rows),
                "joint_name": [j for _, j, _ in rows],
                "position": [p for _, _, p in rows],
                "velocity": [0.0] * len(rows),
                "effort": [0.0] * len(rows),
            }
        ).write_parquet(topics / "robot_joint_states.parquet")
    TopicParquetStore.mark_complete(topics)
    return run_dir


def test_export_ref_writes_mobile_track_and_the_named_arm_chain(tmp_path: pathlib.Path) -> None:
    run_dir = _run(tmp_path, joints=True)
    out = tmp_path / "out"
    result = export_ref(run_dir, 2, "fr3_0", out, ("j1", "j2"))

    track = Track.load(out / "mobile.csv")
    assert len(track.t) == result["mobile"]["rows"] == 6
    assert track.start == 0.0
    assert track.x[-1] == pytest.approx(0.5)

    lines = (out / "arm.csv").read_text().splitlines()
    assert lines[0] == "t,j1,j2"
    assert result["arm"]["joints"] == ["j1", "j2"]
    assert len(lines) - 1 == result["arm"]["rows"]
    first = [float(v) for v in lines[1].split(",")]
    assert first == pytest.approx([0.1, 0.6, -0.2])
    last = [float(v) for v in lines[-1].split(",")]
    assert last == pytest.approx([0.3, 0.6, -0.4])
    assert result["ref"] == {"mobile": {"track": "mobile.csv", "timing": "time"}, "arm": {"track": "arm.csv"}}


def test_export_ref_without_joint_states_writes_only_mobile(tmp_path: pathlib.Path) -> None:
    run_dir = _run(tmp_path, joints=False)
    out = tmp_path / "out"
    result = export_ref(run_dir, 2, ROBOT, out)

    assert (out / "mobile.csv").is_file()
    assert not (out / "arm.csv").exists()
    assert result["arm"] is None
    assert "robot_joint_states" in result["note"]
    assert result["ref"] == {"mobile": {"track": "mobile.csv", "timing": "time"}}


def test_export_ref_without_descriptor_or_joints_writes_only_mobile(tmp_path: pathlib.Path) -> None:
    run_dir = _run(tmp_path, joints=True)
    out = tmp_path / "out"
    result = export_ref(run_dir, 2, ROBOT, out)

    assert not (out / "arm.csv").exists()
    assert result["arm"] is None
    assert "robot_descriptor" in result["note"]


def test_export_ref_with_a_chain_joint_never_recorded_writes_only_mobile(tmp_path: pathlib.Path) -> None:
    run_dir = _run(tmp_path, joints=True)
    out = tmp_path / "out"
    result = export_ref(run_dir, 2, ROBOT, out, ("j1", "j3"))

    assert not (out / "arm.csv").exists()
    assert "j3" in result["note"]


def test_export_ref_times_the_mobile_track_by_the_pose_stamp(tmp_path: pathlib.Path) -> None:
    run_dir = _run(tmp_path, joints=False)
    path = run_dir / "episodes" / "nav2" / "episode_002" / "topics" / "robot_task_pose.parquet"
    poses = pl.read_parquet(path)
    logged = [10 * S + S // 2, *[10 * S + S // 2 + 1_000_000 * i for i in range(1, 6)]]
    poses.with_columns(pl.Series("t_ns", logged)).write_parquet(path)
    export_ref(run_dir, 2, "fr3_0", tmp_path / "out")
    assert Track.load(tmp_path / "out" / "mobile.csv").t == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])


def test_export_ref_times_the_arm_track_by_the_joint_stamp(tmp_path: pathlib.Path) -> None:
    run_dir = _run(tmp_path, joints=True)
    path = run_dir / "episodes" / "nav2" / "episode_002" / "topics" / "robot_joint_states.parquet"
    pl.read_parquet(path).with_columns(pl.col("t_ns").clip(lower_bound=10 * S + S // 2)).write_parquet(path)
    export_ref(run_dir, 2, "fr3_0", tmp_path / "out", ("j1", "j2"))
    assert pl.read_csv(tmp_path / "out" / "arm.csv").get_column("t").to_list() == pytest.approx([0.1, 0.3])
