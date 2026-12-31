"""Environment alignment of the recorded transforms: map-frame transforms move with the anchor, odometry follows its map -> odom offset, rotated frames are refused."""

from __future__ import annotations

import math
import pathlib

import numpy as np
import pytest

pytest.importorskip("polars")

import polars as pl

from arena_evaluation.processing import mcap_reader

ENV = "env_3"
PEDESTRIAN_FRAMES = {(ENV, "pedestrian_arena_peds"): frozenset({"map", ""})}


def _tf_row(t_ns: int, parent: str, child: str, tx: float, ty: float, yaw: float = 0.0) -> dict:
    return {
        "t_ns": t_ns,
        "parent_frame": parent,
        "child_frame": child,
        "tx": tx,
        "ty": ty,
        "tz": 0.0,
        "qx": 0.0,
        "qy": 0.0,
        "qz": math.sin(yaw / 2),
        "qw": math.cos(yaw / 2),
    }


def _write(topics: pathlib.Path, name: str, rows: list[dict]) -> None:
    pl.DataFrame(rows).write_parquet(topics / f"{name}.parquet")


def _row(topics: pathlib.Path, name: str, child: str) -> dict:
    return pl.read_parquet(topics / f"{name}.parquet").filter(pl.col("child_frame") == child).row(0, named=True)


def test_recorded_transforms_from_the_map_frame_move_with_the_anchor(
    tmp_path: pathlib.Path,
) -> None:
    topics = tmp_path / "topics"
    topics.mkdir()
    _write(
        topics,
        "tf_static",
        [
            _tf_row(0, "map", f"{ENV}/map", 10.0, 20.0),
            _tf_row(0, "map", f"{ENV}/jackal/odom", 0.0, 0.0),
            _tf_row(0, f"{ENV}/jackal/odom", f"{ENV}/jackal/base_link", 6.0, 7.0),
        ],
    )
    _write(
        topics,
        "tf",
        [
            _tf_row(50, "map", f"body_{ENV}_agent_1", 25.0, 22.0),
            _tf_row(50, f"{ENV}/jackal/odom", f"{ENV}/jackal/base_link", 6.0, 7.0),
        ],
    )

    mcap_reader.align_to_environment(topics, PEDESTRIAN_FRAMES)

    anchor = _row(topics, "tf_static", f"{ENV}/map")
    odom = _row(topics, "tf_static", f"{ENV}/jackal/odom")
    body = _row(topics, "tf", f"body_{ENV}_agent_1")
    relative = _row(topics, "tf_static", f"{ENV}/jackal/base_link")
    assert (anchor["tx"], anchor["ty"]) == pytest.approx((0.0, 0.0))
    assert (odom["tx"], odom["ty"]) == pytest.approx((-10.0, -20.0))
    assert (body["tx"], body["ty"]) == pytest.approx((15.0, 2.0))
    assert (relative["tx"], relative["ty"]) == pytest.approx((6.0, 7.0))


def test_a_rotated_environment_frame_is_refused(tmp_path: pathlib.Path) -> None:
    topics = tmp_path / "topics"
    topics.mkdir()
    _write(
        topics,
        "tf_static",
        [_tf_row(0, "map", f"{ENV}/map", 10.0, 20.0, yaw=math.pi / 2)],
    )

    with pytest.raises(ValueError, match="rotated"):
        mcap_reader.align_to_environment(topics, PEDESTRIAN_FRAMES)


def _robot_rows(*rows: tuple[int, float, float]) -> list[dict]:
    return [{"t_ns": t_ns, "env_id": ENV, "robot_id": f"{ENV}_jackal", "x": x, "y": y} for t_ns, x, y in rows]


def _odom_rows(*rows: tuple[int, float, float]) -> list[dict]:
    return [{"t_ns": t_ns, "env_id": ENV, "robot_id": f"{ENV}_jackal", "odom_x": x, "odom_y": y} for t_ns, x, y in rows]


def _stacked(topics: pathlib.Path, ground_truth_parents: tuple[str, ...]) -> None:
    """A robot whose map -> odom is the identity until t=100 and 25 m off from then on, as a stacked level puts it."""
    _write(
        topics,
        "tf_static",
        [
            _tf_row(0, "map", f"{ENV}/map", 10.0, 20.0),
            _tf_row(0, "map", f"{ENV}/jackal/odom", 0.0, 0.0),
            _tf_row(100, "map", f"{ENV}/jackal/odom", 25.0, 0.0),
        ],
    )
    _write(topics, "tf", [_tf_row(t_ns, parent, f"{ENV}/jackal/base_link", 1.0, 2.0) for parent in ground_truth_parents for t_ns in (50, 150)])
    _write(topics, "robot_odom", _odom_rows((50, 1.0, 2.0), (150, 1.0, 2.0)))
    _write(topics, "robot_tracks", _robot_rows((50, 1.0, 2.0), (150, 1.0, 2.0)))


def _positions(topics: pathlib.Path, name: str, x: str, y: str) -> list[tuple[float, float]]:
    return [(row[x], row[y]) for row in pl.read_parquet(topics / f"{name}.parquet").sort("t_ns").iter_rows(named=True)]


def test_odometry_and_odom_ground_truth_follow_the_odom_offset_in_effect(tmp_path: pathlib.Path) -> None:
    topics = tmp_path / "topics"
    topics.mkdir()
    _stacked(topics, (f"{ENV}/jackal/odom",))

    mcap_reader.align_to_environment(topics, PEDESTRIAN_FRAMES)

    assert np.array(_positions(topics, "robot_odom", "odom_x", "odom_y")) == pytest.approx(np.array([(-9.0, -18.0), (16.0, -18.0)]))
    assert np.array(_positions(topics, "robot_tracks", "x", "y")) == pytest.approx(np.array([(-9.0, -18.0), (16.0, -18.0)]))


def test_ground_truth_hung_from_the_map_frame_ignores_the_odom_offset(tmp_path: pathlib.Path) -> None:
    topics = tmp_path / "topics"
    topics.mkdir()
    _stacked(topics, ("map",))

    mcap_reader.align_to_environment(topics, PEDESTRIAN_FRAMES)

    assert np.array(_positions(topics, "robot_odom", "odom_x", "odom_y")) == pytest.approx(np.array([(-9.0, -18.0), (16.0, -18.0)]))
    assert np.array(_positions(topics, "robot_tracks", "x", "y")) == pytest.approx(np.array([(-9.0, -18.0), (-9.0, -18.0)]))


def test_ground_truth_hung_from_both_odom_and_map_is_refused_under_an_odom_offset(tmp_path: pathlib.Path) -> None:
    topics = tmp_path / "topics"
    topics.mkdir()
    _stacked(topics, ("map", f"{ENV}/jackal/odom"))

    with pytest.raises(ValueError, match="ground truth"):
        mcap_reader.align_to_environment(topics, PEDESTRIAN_FRAMES)


def test_a_rotated_odometry_frame_is_refused(tmp_path: pathlib.Path) -> None:
    topics = tmp_path / "topics"
    topics.mkdir()
    _write(
        topics,
        "tf_static",
        [
            _tf_row(0, "map", f"{ENV}/map", 10.0, 20.0),
            _tf_row(0, "map", f"{ENV}/jackal/odom", 1.0, 0.0, yaw=math.pi / 2),
        ],
    )

    with pytest.raises(ValueError, match="odom transform is rotated"):
        mcap_reader.align_to_environment(topics, PEDESTRIAN_FRAMES)
