"""Which episode folders of a run hold an earlier attempt of a step that was run again."""

from __future__ import annotations

import datetime
import json
import pathlib
from typing import Final

import yaml

STATE_FILENAME: Final[str] = ".benchmark_state.json"
_LANE_STATES: Final[str] = ".benchmark_state.*.json"
_STEP_FIELDS: Final[frozenset[str]] = frozenset({"planner", "stage", "is_reference", "reference_type", "recording_started_at"})


def step_key(contestant: str, stage: str, reference_type: str | None = None) -> str:
    """The run state's key of one step, a reference step named by its kind."""
    if reference_type and not contestant.endswith(reference_type):
        return f"{contestant}_{reference_type}/{stage}"
    return f"{contestant}/{stage}"


def superseded_episodes(benchmark_dir: pathlib.Path) -> tuple[pathlib.Path, ...]:
    """The episode folders recorded before the attempt of their step that counts began, sorted."""
    started = _attempt_starts(benchmark_dir)
    episodes = benchmark_dir / "episodes"
    if not started or not episodes.is_dir():
        return ()
    return tuple(path for path in sorted(episodes.glob("episode_*")) if path.is_dir() and _is_superseded(path, started))


def counted_episodes(benchmark_dir: pathlib.Path) -> tuple[pathlib.Path, ...]:
    """The ``episodes/*`` folders of a benchmark without the superseded ones, sorted."""
    episodes = benchmark_dir / "episodes"
    if not episodes.is_dir():
        return ()
    superseded = set(superseded_episodes(benchmark_dir))
    return tuple(sorted(path for path in episodes.iterdir() if path.is_dir() and path not in superseded))


def unrecorded_steps(benchmark_dir: pathlib.Path) -> tuple[str, ...]:
    """The steps the run state lists as run that have no counted episode folder, sorted."""
    recorded = {key for path in counted_episodes(benchmark_dir) if (key := _recorded_step(path)[0]) is not None}
    return tuple(sorted(_attempt_starts(benchmark_dir).keys() - recorded))


def _attempt_starts(benchmark_dir: pathlib.Path) -> dict[str, float]:
    """Wall-clock start of the attempt that counts per step: the ok one, otherwise the latest."""
    best: dict[str, tuple[bool, float]] = {}
    for source in (benchmark_dir / STATE_FILENAME, *sorted(benchmark_dir.glob(_LANE_STATES))):
        if not source.is_file():
            continue
        for key, step in json.loads(source.read_text())["steps"].items():
            attempt = (step["status"] == "ok", float(step["started_at"]))
            best[key] = max(best.get(key, attempt), attempt)
    return {key: started for key, (_, started) in best.items()}


def _is_superseded(episode_dir: pathlib.Path, started: dict[str, float]) -> bool:
    key, recorded_at = _recorded_step(episode_dir)
    start = None if key is None else started.get(key)
    return start is not None and recorded_at < start


def _recorded_step(episode_dir: pathlib.Path) -> tuple[str | None, float]:
    """The step key and recording start an episode folder names, None and 0 without one."""
    path = episode_dir / f"{episode_dir.name}.yaml"
    if not path.is_file():
        return None, 0.0
    with path.open() as lines:
        fields = yaml.safe_load("".join(line for line in lines if line.partition(":")[0] in _STEP_FIELDS)) or {}
    if not {"planner", "stage", "recording_started_at"} <= fields.keys():
        return None, 0.0
    reference_type = fields.get("reference_type") if fields.get("is_reference") else None
    recorded_at = datetime.datetime.fromisoformat(str(fields["recording_started_at"])).timestamp()
    return step_key(str(fields["planner"]), str(fields["stage"]), reference_type), recorded_at
