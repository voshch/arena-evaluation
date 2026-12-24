from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from arena_evaluation.ingestion.topics import RecordingMode, parse_recording_mode

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("parquet", RecordingMode.PARQUET),
        ("PARQUET", RecordingMode.PARQUET),
        ("hybrid", RecordingMode.HYBRID),
        (" hybrid ", RecordingMode.HYBRID),
        ("mcap", RecordingMode.MCAP),
        (RecordingMode.PARQUET, RecordingMode.PARQUET),
    ],
)
def test_parse_recording_mode_accepts_valid_values(raw: str | RecordingMode, expected: RecordingMode) -> None:
    assert parse_recording_mode(raw) is expected


@pytest.mark.parametrize("invalid", ["", "csv", "parquet_only", "both", "unknown"])
def test_parse_recording_mode_rejects_invalid_values(invalid: str) -> None:
    with pytest.raises(ValueError, match="Unsupported recording mode"):
        parse_recording_mode(invalid)


def test_default_data_recorder_config_uses_mcap_mode_and_empty_mcap_topics() -> None:
    config = yaml.safe_load((CONFIG_DIR / "data_recorder_config.yaml").read_text())
    assert parse_recording_mode(config["record_mode"]) is RecordingMode.MCAP
    assert config["mcap_on_failure"] is False
    assert config["mcap_topics"] == []


def test_the_spool_avoids_slow_compression() -> None:
    options = yaml.safe_load((CONFIG_DIR / "mcap_spool_options.yaml").read_text())
    assert options["compressionLevel"] != "Slow"


def test_every_plan_is_recorded_by_default() -> None:
    pytest.importorskip("arena_humansim_msgs")
    from arena_evaluation.ingestion.topics import get_topics

    assert get_topics("env_0/jackal", "env_0/arena_env_node")["plan"].throttled is False


def test_default_tables_skip_pedestrian_frames_the_raw_recording_keeps() -> None:
    import re

    config = yaml.safe_load((CONFIG_DIR / "data_recorder_config.yaml").read_text())
    rules = [(re.compile(pattern), float(ms)) for pattern, ms in config["tf_frames"]]

    def interval_ms(child_frame: str) -> float | None:
        return next((ms for pattern, ms in rules if pattern.search(child_frame)), None)

    skipped = [re.compile(pattern) for pattern in config["tables_skip_tf_frames"]]
    assert interval_ms("body_env_0_agent_3") == 0.0
    assert interval_ms("left_foot_env_0_agent_3") == 200.0
    assert interval_ms("env_0/jackal/base_link") is None
    assert all(any(pattern.search(frame) for pattern in skipped) for frame in ("body_env_0_agent_3", "left_foot_env_0_agent_3"))
    assert not any(pattern.search("env_0/jackal/base_link") for pattern in skipped)
