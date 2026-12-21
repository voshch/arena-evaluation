from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from arena_evaluation.ingestion.topics import PLAN_THROTTLE_RATE_HZ, RecordingMode, parse_recording_mode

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


def test_default_data_recorder_config_uses_parquet_mode_and_empty_mcap_topics() -> None:
    config = yaml.safe_load((CONFIG_DIR / "data_recorder_config.yaml").read_text())
    assert parse_recording_mode(config["record_mode"]) is RecordingMode.PARQUET
    assert config["mcap_on_failure"] is False
    assert config["mcap_topics"] == []


def test_mcap_writer_options_avoids_slow_compression() -> None:
    options = yaml.safe_load((CONFIG_DIR / "mcap_writer_options.yaml").read_text())
    assert options["compressionLevel"] != "Slow"


def test_plan_topic_is_throttled_by_default() -> None:
    pytest.importorskip("arena_humansim_msgs")
    from arena_evaluation.ingestion.topics import get_topics

    plan_def = get_topics("env_0/jackal", "env_0/arena_env_node")["plan"]
    assert plan_def.throttled is True
    assert plan_def.throttle_rate_hz == pytest.approx(PLAN_THROTTLE_RATE_HZ)
    assert plan_def.throttle_rate_hz > 0.0
