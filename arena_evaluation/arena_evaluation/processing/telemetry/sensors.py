"""Robot sensor and power telemetry: scans, joint states, power, energy and acoustics as flat rows."""

from __future__ import annotations

import struct
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from arena_evaluation.processing.telemetry.messages import Envelope, robot_row, stamp_ns, value_at
from arena_evaluation.processing.telemetry.writer import TableSink

if TYPE_CHECKING:
    from arena_robots_msgs.msg import Acoustics, Energy, Power
    from sensor_msgs.msg import JointState, LaserScan

SCAN_SUMMARY_TABLE = "robot_scan_summary"
_CDR_LE = b"\x00\x01"
_CDR_ORIGIN = 4
_CDR_STAMP_LEN = struct.Struct("<iII")
_CDR_U32 = struct.Struct("<I")
_CDR_SCAN_FLOATS = struct.Struct("<7f")


def _cdr_aligned(offset: int, size: int) -> int:
    return offset + (-(offset - _CDR_ORIGIN) % size)


def summarize_laser_scan_ranges(
    ranges: np.ndarray | Sequence[float],
    range_min: float,
    range_max: float,
) -> tuple[float, float, float, float, int]:
    """Return (scan_min_m, scan_max_m, range_min_m, range_max_m, n_valid_rays) for one scan."""
    rmin = float(range_min)
    rmax = float(range_max)
    arr = np.asarray(ranges, dtype=np.float32)
    valid = arr[np.isfinite(arr) & (arr >= rmin) & (arr < rmax)]
    if valid.size == 0:
        return rmax, rmax, rmin, rmax, 0
    return float(valid.min()), float(valid.max()), rmin, rmax, int(valid.size)


def summarize_laser_scan_cdr(raw: bytes) -> tuple[float, float, float, float, int]:
    """Summarize a little-endian plain-CDR sensor_msgs/LaserScan without full message deserialization."""
    if raw[:2] != _CDR_LE:
        raise ValueError(f"LaserScan encapsulation {raw[:2].hex()} is not little-endian plain CDR")
    _sec, _nanosec, frame_len = _CDR_STAMP_LEN.unpack_from(raw, _CDR_ORIGIN)
    offset = _cdr_aligned(_CDR_ORIGIN + _CDR_STAMP_LEN.size + frame_len, 4)
    _amin, _amax, _ainc, _tinc, _stime, range_min, range_max = _CDR_SCAN_FLOATS.unpack_from(raw, offset)
    offset += _CDR_SCAN_FLOATS.size
    (count,) = _CDR_U32.unpack_from(raw, offset)
    offset += _CDR_U32.size
    end = offset + count * 4
    if end > len(raw):
        raise ValueError(f"LaserScan CDR of {len(raw)} bytes ends inside ranges ({count} floats)")
    ranges = np.frombuffer(raw, dtype="<f4", count=count, offset=offset)
    return summarize_laser_scan_ranges(ranges, range_min, range_max)


class ScanRecorder:
    """Writes one summary row per laser scan."""

    def __init__(self, sink: TableSink) -> None:
        self._sink = sink

    def record(self, envelope: Envelope[LaserScan]) -> None:
        if envelope.ref is None:
            raise ValueError("ScanRecorder.record requires an envelope with a RobotRef")
        scan = envelope.body
        summary = summarize_laser_scan_ranges(
            scan.ranges,
            float(scan.range_min),
            float(scan.range_max),
        )
        self._append_summary(
            t_ns=envelope.t_ns,
            env_id=envelope.ref.env_id,
            robot_id=envelope.ref.robot_id,
            summary=summary,
        )

    def record_cdr(self, *, t_ns: int, env_id: str, robot_id: str, raw: bytes) -> None:
        """Write one robot_scan_summary row directly from raw little-endian plain-CDR bytes."""
        summary = summarize_laser_scan_cdr(raw)
        self._append_summary(t_ns=t_ns, env_id=env_id, robot_id=robot_id, summary=summary)

    def _append_summary(
        self,
        *,
        t_ns: int,
        env_id: str,
        robot_id: str,
        summary: tuple[float, float, float, float, int],
    ) -> None:
        scan_min_m, scan_max_m, range_min_m, range_max_m, n_valid_rays = summary
        self._sink.append(
            SCAN_SUMMARY_TABLE,
            {
                "t_ns": t_ns,
                "env_id": env_id,
                "robot_id": robot_id,
                "scan_min_m": scan_min_m,
                "scan_max_m": scan_max_m,
                "range_min_m": range_min_m,
                "range_max_m": range_max_m,
                "n_valid_rays": n_valid_rays,
            },
        )


def record_joint_states(sink: TableSink, envelope: Envelope[JointState]) -> None:
    state = envelope.body
    stamp = stamp_ns(state.header)
    for index, name in enumerate(state.name):
        sink.append(
            "robot_joint_states",
            robot_row(
                envelope,
                stamp_ns=stamp,
                joint_name=str(name),
                position=value_at(state.position, index),
                velocity=value_at(state.velocity, index),
                effort=value_at(state.effort, index),
            ),
        )


def record_power(sink: TableSink, envelope: Envelope[Power]) -> None:
    power = envelope.body
    sink.append(
        "robot_power",
        robot_row(
            envelope,
            total_power_w=float(power.total_power_w),
            static_power_w=float(power.static_power_w),
            total_mech_power_w=float(power.total_mechanical_power_w),
            total_thermal_power_w=float(power.total_thermal_power_w),
        ),
    )
    for index, name in enumerate(power.joint_names):
        sink.append(
            "robot_joint_power",
            robot_row(
                envelope,
                joint_name=str(name),
                mechanical_power_w=value_at(power.joint_mechanical_power_w, index),
                thermal_power_w=value_at(power.joint_thermal_power_w, index),
                total_power_w=value_at(power.joint_total_power_w, index),
            ),
        )


def record_energy(sink: TableSink, envelope: Envelope[Energy]) -> None:
    energy = envelope.body
    sink.append(
        "robot_energy",
        robot_row(
            envelope,
            total_energy_consumed_wh=float(energy.total_energy_consumed_wh),
            battery_soc_percent=float(energy.battery_soc_percent),
        ),
    )


def record_acoustics(sink: TableSink, envelope: Envelope[Acoustics]) -> None:
    acoustics = envelope.body
    sink.append(
        "robot_acoustics",
        robot_row(
            envelope,
            total_level_af_dba=float(acoustics.total_level_af_dba),
            total_level_zf_db=float(acoustics.total_level_zf_db),
            baseline_level_dba=float(acoustics.baseline_level_dba),
            drivetrain_level_dba=float(acoustics.drivetrain_level_dba),
            operating_state=str(acoustics.operating_state),
            calibration_status=str(acoustics.calibration_status),
            uncertainty_1sigma_dba=float(acoustics.uncertainty_1sigma_dba),
            validity_flags=int(acoustics.validity_flags),
        ),
    )
