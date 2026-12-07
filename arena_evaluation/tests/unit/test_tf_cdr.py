"""Unit tests for reading and subsetting serialized TFMessages without deserializing."""

from __future__ import annotations

import pytest

pytest.importorskip("rclpy")

from geometry_msgs.msg import TransformStamped
from rclpy.serialization import deserialize_message, serialize_message
from tf2_msgs.msg import TFMessage

from arena_evaluation.ingestion import tf_cdr


def _transform(index: int) -> TransformStamped:
    tf = TransformStamped()
    tf.header.stamp.sec = 100 + index
    tf.header.stamp.nanosec = 1_000 * index
    tf.header.frame_id = "p" * index
    tf.child_frame_id = f"child_{'c' * (index % 9)}_{index}"
    tf.transform.translation.x = 0.5 * index
    tf.transform.translation.z = -1.25 * index
    tf.transform.rotation.y = 0.125 * index
    tf.transform.rotation.w = 1.0 - 0.01 * index
    return tf


def _raw(count: int) -> bytes:
    return serialize_message(TFMessage(transforms=[_transform(index) for index in range(count)]))


def _fields(tf: TransformStamped) -> tuple:
    t, r = tf.transform.translation, tf.transform.rotation
    return (tf.header.stamp.sec, tf.header.stamp.nanosec, tf.header.frame_id, tf.child_frame_id, t.x, t.y, t.z, r.x, r.y, r.z, r.w)


def test_transforms_reads_frames_and_stamps_for_every_name_length():
    found = tf_cdr.transforms(_raw(17))

    assert [(t.stamp_ns, t.frame_id, t.child_frame_id) for t in found] == [((100 + i) * 1_000_000_000 + 1_000 * i, _transform(i).header.frame_id.encode(), _transform(i).child_frame_id.encode()) for i in range(17)]


def test_message_of_a_subset_deserializes_to_those_transforms():
    raw = _raw(17)
    chosen = tf_cdr.transforms(raw)[1::3]

    out = deserialize_message(tf_cdr.message(raw, chosen), TFMessage)

    assert [_fields(tf) for tf in out.transforms] == [_fields(_transform(i)) for i in range(1, 17, 3)]


def test_message_of_every_transform_keeps_the_size_and_content():
    raw = _raw(9)

    rebuilt = tf_cdr.message(raw, tf_cdr.transforms(raw))

    assert len(rebuilt) == len(raw)
    assert [_fields(tf) for tf in deserialize_message(rebuilt, TFMessage).transforms] == [_fields(_transform(i)) for i in range(9)]


def test_empty_message_has_no_transforms():
    raw = serialize_message(TFMessage())

    assert tf_cdr.transforms(raw) == []
    assert deserialize_message(tf_cdr.message(raw, []), TFMessage).transforms == []


def test_big_endian_encapsulation_is_refused():
    raw = bytearray(_raw(2))
    raw[1] = 0

    with pytest.raises(ValueError, match="little-endian"):
        tf_cdr.transforms(bytes(raw))


def test_truncated_message_is_refused():
    raw = _raw(3)

    with pytest.raises(ValueError, match="ends inside transform 2"):
        tf_cdr.transforms(raw[:-8])
