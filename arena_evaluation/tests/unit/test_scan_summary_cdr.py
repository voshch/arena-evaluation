from __future__ import annotations

import math
import struct

import numpy as np
import pytest

from arena_evaluation.processing.telemetry.sensors import summarize_laser_scan_cdr, summarize_laser_scan_ranges


def _build_scan_cdr(frame_id: str, range_min: float, range_max: float, ranges: list[float]) -> bytes:
    enc = b"\x00\x01\x00\x00"
    frame_bytes = frame_id.encode("utf-8") + b"\x00"
    header = struct.pack("<iII", 1, 2, len(frame_bytes)) + frame_bytes
    pad = (-len(header)) % 4
    header += b"\x00" * pad
    floats = struct.pack("<7f", -1.5, 1.5, 0.1, 0.0, 0.1, range_min, range_max)
    array_header = struct.pack("<I", len(ranges))
    payload = np.asarray(ranges, dtype="<f4").tobytes()
    return enc + header + floats + array_header + payload


@pytest.mark.parametrize(
    ("ranges", "range_min", "range_max", "expected_min", "expected_max", "expected_count"),
    [
        ([0.5, 1.2, 3.4, 9.9], 0.1, 5.0, 0.5, 3.4, 3),
        ([float("nan"), float("inf"), float("-inf"), -1.0, 5.0], 0.1, 5.0, 5.0, 5.0, 0),
        ([], 0.2, 8.0, 8.0, 8.0, 0),
        ([0.1, 4.999, 5.0], 0.1, 5.0, 0.1, 4.999, 2),
    ],
)
def test_summarize_laser_scan_ranges_handles_boundaries(
    ranges: list[float],
    range_min: float,
    range_max: float,
    expected_min: float,
    expected_max: float,
    expected_count: int,
) -> None:
    smin, smax, rmin, rmax, count = summarize_laser_scan_ranges(ranges, range_min, range_max)
    assert math.isclose(smin, expected_min, rel_tol=0.0, abs_tol=1e-6)
    assert math.isclose(smax, expected_max, rel_tol=0.0, abs_tol=1e-6)
    assert math.isclose(rmin, range_min, rel_tol=0.0, abs_tol=1e-6)
    assert math.isclose(rmax, range_max, rel_tol=0.0, abs_tol=1e-6)
    assert count == expected_count


@pytest.mark.parametrize("frame_id", ["", "laser", "env_0/jackal/lidar_link"])
def test_summarize_laser_scan_cdr_matches_ranges_summary(frame_id: str) -> None:
    ranges = [0.05, 0.8, float("nan"), 2.5, float("inf"), 6.0]
    raw = _build_scan_cdr(frame_id, 0.1, 5.0, ranges)
    cdr_result = summarize_laser_scan_cdr(raw)
    ref_result = summarize_laser_scan_ranges(ranges, 0.1, 5.0)
    assert cdr_result == pytest.approx(ref_result, abs=1e-6)


def test_summarize_laser_scan_cdr_rejects_non_little_endian_header() -> None:
    with pytest.raises(ValueError, match="not little-endian plain CDR"):
        summarize_laser_scan_cdr(b"\x00\x00\x00\x00")


def test_summarize_laser_scan_cdr_rejects_truncated_ranges_buffer() -> None:
    raw = _build_scan_cdr("laser", 0.1, 5.0, [1.0, 2.0, 3.0])[:-4]
    with pytest.raises(ValueError, match="ends inside ranges"):
        summarize_laser_scan_cdr(raw)
