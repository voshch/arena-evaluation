"""The env-sibling check names an env far from its siblings with its map offset."""

from __future__ import annotations

import pathlib

import polars as pl

from arena_evaluation.processing.env_siblings import env_outliers


def _write_run(root: pathlib.Path, successes: dict[str, list[bool]]) -> pathlib.Path:
    dims = []
    episode_id = 0
    for env, outcomes in successes.items():
        for success in outcomes:
            episode = root / "episodes" / f"episode_{episode_id:03d}"
            (episode / "metrics").mkdir(parents=True)
            (episode / "topics").mkdir()
            robot = f"{env}_jackal"
            pl.DataFrame({"run_id": ["run"], "episode_id": [episode_id], "env_id": [env], "robot_id": [robot], "success": [success]}).write_parquet(episode / "metrics" / "fact_robots.parquet")
            offset = 20.0 * int(env.removeprefix("env_"))
            pl.DataFrame({"parent_frame": ["map"], "child_frame": [f"{env}/map"], "tx": [offset], "ty": [0.0]}).write_parquet(episode / "topics" / "tf_static.parquet")
            dims.append({"run_id": "run", "episode_id": episode_id, "robot_id": robot, "planner": "dwb", "is_reference": False})
            episode_id += 1
    pl.DataFrame(dims).write_parquet(root / "dim_episodes.parquet")
    return root


def test_an_env_failing_where_its_siblings_succeed_is_named_with_its_map_offset(tmp_path: pathlib.Path) -> None:
    run = _write_run(tmp_path, {"env_0": [True] * 10, "env_1": [True] * 9 + [False], "env_2": [False] * 9 + [True], "env_3": [True] * 10})

    outliers = env_outliers(run)

    assert [(outlier.env_id, outlier.successes, outlier.episodes, outlier.sibling_successes, outlier.sibling_episodes, outlier.map_offset) for outlier in outliers] == [("env_2", 1, 10, 29, 30, (40.0, 0.0))]
    assert "map offset x 40.00 m, y 0.00 m" in outliers[0].describe()


def test_envs_within_chance_of_each_other_are_not_named(tmp_path: pathlib.Path) -> None:
    run = _write_run(tmp_path, {"env_0": [True] * 7 + [False] * 3, "env_1": [True] * 5 + [False] * 5, "env_2": [True] * 6 + [False] * 4})

    assert env_outliers(run) == []
