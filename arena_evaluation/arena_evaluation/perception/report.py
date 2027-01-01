"""Perception report of a benchmark: metrics per stage and contestant, written as perception.json and perception.md."""

from __future__ import annotations

import json
import pathlib

import yaml

from arena_evaluation.perception.episodes import perceived_topics, read_episode
from arena_evaluation.perception.metrics import Frame, detection_metrics, tracking_metrics
from arena_evaluation.perception.video import write_video
from arena_evaluation.storage.data_root import shown_path


def read_meta(episode_dir: pathlib.Path) -> dict:
    return yaml.safe_load((episode_dir / f"{episode_dir.name}.yaml").read_text()) or {}


def latest_episode_dirs(benchmark_dir: pathlib.Path) -> list[pathlib.Path]:
    """The last recording of every episode; a retried episode also leaves the recordings of its failed attempts."""
    latest: dict[tuple[str, str, str], pathlib.Path] = {}  # (stage, contestant, episode id) -> episode dir
    for episode_dir in sorted((benchmark_dir / "episodes").glob("episode_*")):
        meta = read_meta(episode_dir)
        key = (str(meta.get("stage")), str(meta.get("planner")), str(meta.get("task_generator_episode_id")))
        if key in latest:
            started = str(meta.get("recording_started_at"))
            started_before = str(read_meta(latest[key]).get("recording_started_at"))
            if started < started_before:
                continue
        latest[key] = episode_dir
    return sorted(latest.values())


def run(benchmark_dir: pathlib.Path, output_dir: pathlib.Path | None = None, videos: bool = False) -> dict:
    """Evaluate every recorded episode that has perceived_peds and write the report; returns the metrics."""
    output_dir = output_dir or benchmark_dir / "analysis" / "perception"
    output_dir.mkdir(parents=True, exist_ok=True)
    frames_by_run: dict[tuple[str, str], list[Frame]] = {}  # (stage, contestant) -> frames
    episodes_by_run: dict[tuple[str, str], int] = {}
    sequence = 0
    for episode_dir in latest_episode_dirs(benchmark_dir):
        mcap = episode_dir / f"{episode_dir.name}.mcap"
        if not mcap.is_file():
            continue
        meta = read_meta(episode_dir)
        frames: list[Frame] = []
        for topic in perceived_topics(mcap):
            frames.extend(read_episode(mcap, sequence, topic))
            sequence += 1
        if not frames:
            continue
        key = (str(meta.get("stage", "all")), str(meta.get("planner", "unknown")))
        if videos and key not in frames_by_run:  # the first episode of this stage and contestant
            write_video(mcap, output_dir / f"{key[0]}_{key[1]}.mp4", f"{key[0]}, {key[1]}, {episode_dir.name}")
        frames_by_run.setdefault(key, []).extend(frames)
        episodes_by_run[key] = episodes_by_run.get(key, 0) + 1

    results: dict[str, dict] = {}  # stage -> contestant -> metrics
    for (stage, contestant), frames in sorted(frames_by_run.items()):
        result = detection_metrics(frames)
        result["episodes"] = episodes_by_run[(stage, contestant)]
        result["tracking"] = tracking_metrics(frames)
        results.setdefault(stage, {})[contestant] = result
    lines = ["# People perception against truth", ""]
    for stage, by_contestant in results.items():
        lines.append(f"## {stage}")
        lines.append("")
        lines.append(markdown(by_contestant))
    (output_dir / "perception.json").write_text(json.dumps(results, indent=2))
    (output_dir / "perception.md").write_text("\n".join(lines))
    print(f"perception report: {shown_path(output_dir / 'perception.md')}")
    return results


def number(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def percent(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.0f}%"


def table_row(label: str, cells: list[str]) -> str:
    return f"| {label} | " + " | ".join(cells) + " |"


def markdown(results: dict) -> str:
    """Table of one stage: one column per contestant, one row per metric."""
    names = list(results)
    lines = [table_row("", names), "|---|" + "---|" * len(names)]
    if not results:
        return "\n".join(lines) + "\n"
    rows = list(results.values())

    lines.append(table_row("episodes / frames", [f"{r['episodes']} / {r['frames']}" for r in rows]))
    lines.append(table_row("recall", [percent(r["recall"]) for r in rows]))
    lines.append(table_row("precision", [percent(r["precision"]) for r in rows]))
    lines.append(table_row("position error, median (m)", [number(r["position_error_m"]["median"]) for r in rows]))
    lines.append(table_row("velocity error, median (m/s)", [number(r["velocity_error_mps"]["median"]) for r in rows]))
    latency_cells = []
    for r in rows:
        latency_cells.append(number(r["latency_ms"]["median"], 0) + " / " + number(r["latency_ms"]["p95"], 0))
    lines.append(table_row("latency, median / p95 (ms)", latency_cells))
    for name in ("HOTA", "DetA", "AssA", "MOTA", "IDF1"):
        lines.append(table_row(name, [number(r["tracking"][name]) for r in rows]))
    lines.append(table_row("ID switches", [str(r["tracking"]["id_switches"]) for r in rows]))

    for group, label in (("by_distance_m", "at {} m"), ("by_robot_turn", "robot {}")):
        for name in rows[0][group]:  # every contestant has the same bins
            cells = []
            for r in rows:
                in_bin = r[group][name]
                cells.append(percent(in_bin["recall"]) + " / " + percent(in_bin["precision"]))
            lines.append(table_row("recall / precision " + label.format(name), cells))
    for group in ("by_occlusion", "by_direction", "by_kind", "by_speed"):
        for name in rows[0][group]:
            cells = []
            for r in rows:
                in_group = r[group][name]
                cells.append(f"{percent(in_group['recall'])} ({in_group['people']})")
            lines.append(table_row(f"recall, {name}", cells))
    return "\n".join(lines) + "\n"
