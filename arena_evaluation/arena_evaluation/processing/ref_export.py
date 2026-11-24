"""Export one recorded robot episode as the reference tracks a scripted driver replays."""

from __future__ import annotations

import pathlib
import typing

import polars as pl
import yaml
from arena_simulation_setup.shared.track import Track

from arena_evaluation.processing.parquet_store import TopicParquetStore
from arena_evaluation.storage.schemas import TopicBundle

MOBILE_FILE = "mobile.csv"
ARM_FILE = "arm.csv"
_NS = 1e9


def episode_topics_dir(run_dir: pathlib.Path, episode: int) -> pathlib.Path:
    """The topics directory of `episode_NNN` under the run, refused when absent or ambiguous across stages."""
    found = sorted(path for path in (run_dir / "episodes").rglob(f"episode_{episode:03d}") if path.is_dir())
    if not found:
        raise ValueError(f"no episode {episode} in {run_dir}")
    if len(found) > 1:
        raise ValueError(f"episode {episode} exists under several stages in {run_dir}: {', '.join(str(p.relative_to(run_dir)) for p in found)}")
    return found[0] / "topics"


def _bundle(bundles: typing.Mapping[str, TopicBundle], robot: str) -> tuple[str, TopicBundle]:
    matches = [name for name in bundles if name == robot or name.endswith(f"_{robot}")]
    exact = [name for name in matches if name == robot]
    matches = exact or matches
    if len(matches) != 1:
        raise ValueError(f"robot {robot!r} matches {matches or 'nothing'}, recorded robots are {sorted(bundles)}")
    return matches[0], bundles[matches[0]]


def _mobile_track(poses: pl.DataFrame, t0_ns: int) -> Track:
    rows = (
        poses.select(
            ((pl.col("stamp_ns") - t0_ns) / _NS).round(3).alias("t"),
            pl.col("pos_x").alias("x"),
            pl.col("pos_y").alias("y"),
            pl.col("yaw"),
        )
        .sort("t")
        .unique(subset="t", keep="first", maintain_order=True)
    )
    return Track.from_segments([[rows[name].to_numpy() for name in ("t", "x", "y", "yaw")]])


def _arm_chain(bundle: TopicBundle) -> tuple[list[str], str]:
    """The joints of the recorded model's arm, with the reason when there is none to export."""
    if bundle.robot_descriptor is None:
        return [], "no robot_descriptor was recorded, pass joints"
    model = str(_collect(bundle.robot_descriptor).get_column("model")[0])
    from arena_robots.Robot import RobotIdentifier

    arms = RobotIdentifier.parse(model).resolve_sync().effective_caps({}).arm
    if arms is None or len(arms) != 1:
        return [], f"model {model!r} has {len(arms or {})} built-in arms, pass joints to name the chain to export"
    return list(next(iter(arms.values())).chain), ""


def _arm_frame(joints: pl.DataFrame, t0_ns: int, chain: typing.Sequence[str]) -> pl.DataFrame:
    joints = joints.filter(pl.col("joint_name").is_in(list(chain)))
    order = [joint for joint in chain if joint in set(joints.get_column("joint_name").unique().to_list())]
    if len(order) != len(chain):
        return pl.DataFrame()
    wide = joints.sort("stamp_ns").pivot(on="joint_name", index="stamp_ns", values="position", aggregate_function="last").sort("stamp_ns").select("stamp_ns", *order).with_columns(pl.col(order).forward_fill()).drop_nulls()
    return wide.filter(pl.col("stamp_ns") >= t0_ns).select(((pl.col("stamp_ns") - t0_ns) / _NS).round(3).alias("t"), *order).unique(subset="t", keep="first", maintain_order=True)


def _collect(frame: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
    return frame.collect() if isinstance(frame, pl.LazyFrame) else frame


def export_ref(run_dir: pathlib.Path, episode: int, robot: str, out_dir: pathlib.Path, joints: typing.Sequence[str] = ()) -> dict[str, typing.Any]:
    """Write `mobile.csv` (and `arm.csv` for the arm chain, the model's built-in arm or `joints`) of one robot's episode into out_dir."""
    topics_dir = episode_topics_dir(run_dir, episode)
    bundles = TopicParquetStore.read(topics_dir) if TopicParquetStore.is_current(topics_dir) else None
    if bundles is None:
        raise ValueError(f"episode {episode} has no extracted topics in {topics_dir}, extract the run first")
    robot_id, bundle = _bundle(bundles, robot)
    if bundle.robot_task_pose is None:
        raise ValueError(f"robot {robot_id!r} recorded no robot_task_pose in episode {episode}")
    poses = _collect(bundle.robot_task_pose)
    t0_ns = int(poses.select(pl.col("stamp_ns").min()).item())

    out_dir.mkdir(parents=True, exist_ok=True)
    track = _mobile_track(poses, t0_ns)
    track.save(out_dir / MOBILE_FILE)
    written: dict[str, typing.Any] = {"mobile": {"path": str(out_dir / MOBILE_FILE), "rows": len(track.t)}, "arm": None}
    ref: dict[str, typing.Any] = {"mobile": {"track": MOBILE_FILE, "timing": "time"}}

    chain, why = (list(joints), "") if joints else _arm_chain(bundle)
    if bundle.robot_joint_states is None:
        written["note"] = f"robot {robot_id!r} recorded no robot_joint_states in episode {episode}, only {MOBILE_FILE} was written"
    elif not chain:
        written["note"] = f"{why}, only {MOBILE_FILE} was written"
    else:
        arm = _arm_frame(_collect(bundle.robot_joint_states), t0_ns, chain)
        if arm.height:
            arm.write_csv(out_dir / ARM_FILE, float_precision=6)
            written["arm"] = {"path": str(out_dir / ARM_FILE), "rows": arm.height, "joints": arm.columns[1:]}
            ref["arm"] = {"track": ARM_FILE}
            written["note"] = ""
        else:
            written["note"] = f"robot {robot_id!r} did not record every arm joint {chain} in episode {episode}, only {MOBILE_FILE} was written"
    written["robot_id"] = robot_id
    written["ref"] = ref
    written["ref_yaml"] = yaml.safe_dump({"ref": ref}, default_flow_style=None, sort_keys=False).strip()
    return written
