from __future__ import annotations

import pytest

pytest.importorskip("polars")

import polars as pl

from arena_evaluation.processing.pose_anchor import pose_frame


BASE = frozenset({"base_link"})


def test_pose_frame_is_the_most_frequent_ground_truth_parent_inside_the_window() -> None:
    tf_gt = pl.DataFrame(
        {
            "t_ns": [1, 2, 3, 4],
            "parent_frame": ["map", "env_0/jackal/odom", "env_0/jackal/odom", "map"],
            "child_frame": ["env_0/jackal/base_link"] * 4,
        }
    )
    assert pose_frame(tf_gt, (2, 3), "env_0_jackal", BASE) == "env_0/jackal/odom"
    assert pose_frame(tf_gt, (None, None), "env_0_jackal", BASE) == "env_0/jackal/odom"
    assert pose_frame(tf_gt.lazy(), (4, None), "env_0_jackal", BASE) == "map"
    assert pose_frame(None, (None, None), "env_0_jackal", BASE) is None


def test_pose_frame_ignores_link_transforms_and_other_robots() -> None:
    rows = [
        *[(t, "env_0/jackal/chassis_link", f"env_0/jackal/{wheel}_wheel_link") for t in range(10) for wheel in ("front_left", "front_right", "rear_left", "rear_right")],
        *[(t, "map", "env_0/jackal/odom") for t in range(10)],
        *[(t, "env_0/jackal/odom", "env_0/jackal/base_link") for t in range(10)],
        *[(t, "map", "env_1/jackal/base_link") for t in range(20)],
    ]
    tf = pl.DataFrame(rows, schema=["t_ns", "parent_frame", "child_frame"], orient="row")
    assert pose_frame(tf, (None, None), "env_0_jackal", BASE) == "env_0/jackal/odom"
    assert pose_frame(tf, (None, None), "env_1_jackal", BASE) == "map"


def test_pose_frame_is_none_without_a_ground_truth_transform_of_the_robot() -> None:
    tf = pl.DataFrame({"t_ns": [1], "parent_frame": ["env_0/jackal/chassis_link"], "child_frame": ["env_0/jackal/front_left_wheel_link"]})
    assert pose_frame(tf, (None, None), "env_0_jackal", BASE) is None


def test_pose_frame_is_none_when_the_window_excludes_every_row() -> None:
    tf_gt = pl.DataFrame({"t_ns": [1, 2], "parent_frame": ["map", "map"], "child_frame": ["env_0/jackal/base_link"] * 2})
    assert pose_frame(tf_gt, (10, 20), "env_0_jackal", BASE) is None


def test_pose_frame_ignores_null_frame_ids() -> None:
    tf_gt = pl.DataFrame({"t_ns": [1, 2, 3], "parent_frame": [None, None, "map"], "child_frame": ["env_0/jackal/base_link"] * 3})
    assert pose_frame(tf_gt, (None, None), "env_0_jackal", BASE) == "map"
