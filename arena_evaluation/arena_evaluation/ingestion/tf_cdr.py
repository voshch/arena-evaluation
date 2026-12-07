"""The frames and stamp of each transform in a serialized tf2_msgs/TFMessage, and a TFMessage of a chosen subset, without deserializing."""

from __future__ import annotations

import struct
from typing import NamedTuple

_CDR_LE = b"\x00\x01"
_ORIGIN = 4
_U32 = struct.Struct("<I")
_STAMP = struct.Struct("<iII")
_POSE_BYTES = 56
_NS_PER_SECOND = 1_000_000_000


class Transform(NamedTuple):
    """One transform of a serialized TFMessage, its frames as raw bytes and its byte ranges in that message."""

    stamp_ns: int
    frame_id: bytes
    child_frame_id: bytes
    head: slice
    pose: int


def _aligned(offset: int, size: int) -> int:
    return offset + (-(offset - _ORIGIN) % size)


def transforms(raw: bytes) -> list[Transform]:
    """Each transform of a little-endian plain-CDR TFMessage, ValueError for any other encoding."""
    if raw[:2] != _CDR_LE:
        raise ValueError(f"TFMessage encapsulation {raw[:2].hex()} is not little-endian plain CDR")
    (count,) = _U32.unpack_from(raw, _ORIGIN)
    offset = _ORIGIN + 4
    found = []
    for _ in range(count):
        start = _aligned(offset, 4)
        sec, nanosec, length = _STAMP.unpack_from(raw, start)
        offset = start + _STAMP.size
        frame_id = raw[offset : offset + length - 1]
        offset = _aligned(offset + length, 4)
        (length,) = _U32.unpack_from(raw, offset)
        offset += 4
        child_frame_id = raw[offset : offset + length - 1]
        end = offset + length
        pose = _aligned(end, 8)
        offset = pose + _POSE_BYTES
        if offset > len(raw):
            raise ValueError(f"TFMessage of {len(raw)} bytes ends inside transform {len(found)}")
        found.append(Transform(sec * _NS_PER_SECOND + nanosec, frame_id, child_frame_id, slice(start, end), pose))
    return found


def message(raw: bytes, chosen: list[Transform]) -> bytes:
    """The serialized TFMessage of the chosen transforms of raw, in their order."""
    out = bytearray(raw[:_ORIGIN])
    out += _U32.pack(len(chosen))
    for transform in chosen:
        out += bytes(_aligned(len(out), 4) - len(out))
        out += raw[transform.head]
        out += bytes(_aligned(len(out), 8) - len(out))
        out += raw[transform.pose : transform.pose + _POSE_BYTES]
    return bytes(out)
