"""Envs whose success rate departs from their sibling envs of the same contestant."""

from __future__ import annotations

import dataclasses
import pathlib
from typing import Final

import numpy as np
import polars as pl
import scipy.stats

from arena_evaluation.storage.attempts import counted_episodes

OUTLIER_P_VALUE: Final[float] = 0.01
_CONTESTANT: Final[tuple[str, ...]] = ("planner", "is_reference")


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class EnvOutlier:
    """One env a Fisher exact test separates from its siblings at OUTLIER_P_VALUE."""

    planner: str
    env_id: str
    successes: int
    episodes: int
    sibling_successes: int
    sibling_episodes: int
    p_value: float
    map_offset: tuple[float, float] | None

    def describe(self) -> str:
        """One line naming the env, both success counts and its map offset."""
        offset = "not recorded" if self.map_offset is None else f"x {self.map_offset[0]:.2f} m, y {self.map_offset[1]:.2f} m"
        return f"Env {self.env_id} succeeds in {self.successes} of {self.episodes} episodes of {self.planner}, its sibling envs in {self.sibling_successes} of {self.sibling_episodes} (Fisher p {self.p_value:.2g}), map offset {offset}"


def env_outliers(benchmark_dir: pathlib.Path) -> list[EnvOutlier]:
    """Every env whose success rate departs from its siblings', by contestant and env."""
    episodes = counted_episodes(benchmark_dir)
    facts = [path / "metrics" / "fact_robots.parquet" for path in episodes]
    facts = [path for path in facts if path.is_file()]
    if not facts or not (benchmark_dir / "dim_episodes.parquet").is_file():
        return []
    success = pl.concat([pl.read_parquet(path, columns=["run_id", "episode_id", "env_id", "robot_id", "success"]) for path in facts], how="vertical_relaxed")
    dims = pl.read_parquet(benchmark_dir / "dim_episodes.parquet", columns=["run_id", "episode_id", "robot_id", *_CONTESTANT])
    counts = (
        success.drop_nulls("success")
        .join(dims, on=["run_id", "episode_id", "robot_id"])
        .group_by(*_CONTESTANT, "env_id")
        .agg(successes=pl.col("success").cast(pl.Int64).sum(), episodes=pl.len().cast(pl.Int64))
        .with_columns(
            sibling_successes=pl.col("successes").sum().over(_CONTESTANT) - pl.col("successes"),
            sibling_episodes=pl.col("episodes").sum().over(_CONTESTANT) - pl.col("episodes"),
        )
        .filter(pl.col("sibling_episodes") > 0)
        .sort(*_CONTESTANT, "env_id")
    )
    offsets = _map_offsets(episodes)
    outliers = []
    for row in counts.iter_rows(named=True):
        table = [
            [row["successes"], row["episodes"] - row["successes"]],
            [row["sibling_successes"], row["sibling_episodes"] - row["sibling_successes"]],
        ]
        p_value = float(np.asarray(scipy.stats.fisher_exact(table))[1])
        if p_value < OUTLIER_P_VALUE:
            outliers.append(
                EnvOutlier(
                    planner=str(row["planner"]),
                    env_id=str(row["env_id"]),
                    successes=row["successes"],
                    episodes=row["episodes"],
                    sibling_successes=row["sibling_successes"],
                    sibling_episodes=row["sibling_episodes"],
                    p_value=p_value,
                    map_offset=offsets.get(str(row["env_id"])),
                )
            )
    return outliers


def _map_offsets(episodes: tuple[pathlib.Path, ...]) -> dict[str, tuple[float, float]]:
    """The recorded map to ``<env>/map`` translation of each env."""
    offsets: dict[str, tuple[float, float]] = {}
    for path in episodes:
        static = path / "topics" / "tf_static.parquet"
        if not static.is_file():
            continue
        rows = pl.read_parquet(static, columns=["parent_frame", "child_frame", "tx", "ty"]).filter((pl.col("parent_frame") == "map") & pl.col("child_frame").str.ends_with("/map")).select("child_frame", "tx", "ty")
        for child, tx, ty in rows.iter_rows():
            offsets.setdefault(str(child).removesuffix("/map"), (float(tx), float(ty)))
    return offsets
