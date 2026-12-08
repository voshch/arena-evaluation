"""Runtime blending quality, read back from recorded episodes (manuscript section 3.2 playback gate, applied in the loop).

Every recorded pedestrian's joint state goes through the rig's own FK, and the per-tick step of the wrist,
elbow and head links is compared against the playback gate's 0.25 m per 50 ms. Ticks are split into
*transition* windows (a gesture slot fading in or out, a clip installed, the base animation switching
between gait and a canned clip) and *steady* playback, from the recorded `animation_states`.

`--source replay` (default) re-runs the recorded layer inputs (each ped's gesture channels, locomotion state,
velocity and heading, all on arena_peds) through the current AnimationManager + GestureLayer, so the numbers
describe the layer as it is now, independent of the build the episodes were recorded with. `--source recorded`
reads the joint states as published.

    python -m arena_evaluation.experiments.blend_quality --benchmark-dir <data_root>/<run_id> [--source replay] [--out DIR]
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import numbers
import pathlib
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, cast

import numpy as np
from arena_simulation_setup.shared.body import body_to_semantic, load_stance
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

if TYPE_CHECKING:
    from arena_people_msgs.msg import Pedestrian, PedestrianFrame, Pedestrians
    from geometry_msgs.msg import Quaternion

PEDESTRIAN_FRAME_SCHEMA = "arena_people_msgs/msg/PedestrianFrame"

TICK_S = 0.05
LINKS = ("l_wrist", "r_wrist", "l_elbow", "r_elbow", "head")
WINDOW_BEFORE_S = 0.1
WINDOW_AFTER_S = 0.9


def _messages(mcap_path: pathlib.Path, suffixes: tuple[str, ...]):
    with open(mcap_path, "rb") as f:
        reader = make_reader(f, decoder_factories=[DecoderFactory()])
        summary = reader.get_summary()
        if summary is None:
            raise ValueError(f"{mcap_path} has no summary section")
        topics = [c.topic for c in summary.channels.values() if c.topic.endswith(suffixes)]
        for schema, channel, message, ros_msg in reader.iter_decoded_messages(topics=topics):
            yield channel.topic, message.log_time, ros_msg, schema.name if schema is not None else ""


_stance = functools.cache(load_stance)


def _yaw(q: Quaternion) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def ped_angles(ped: Pedestrian) -> dict[str, float]:
    """A recorded ped's semantic joint angles, its joint_state on recordings from before the body pose."""
    try:
        body = ped.body
    except AttributeError:
        return dict(zip(ped.joint_state.name, ped.joint_state.position, strict=False))
    if not body.joints:
        return dict(zip(ped.joint_state.name, ped.joint_state.position, strict=False))
    return body_to_semantic(_body_rotations(list(body.joints), body.rotations), _stance(ped.model_uri))


def _body_rotations(joints: Sequence[str], rotations: Sequence) -> dict[str, tuple[float, float, float, float]]:
    if len(rotations) and not isinstance(rotations[0], numbers.Real):
        return {joint: (q.x, q.y, q.z, q.w) for joint, q in zip(joints, rotations, strict=True)}
    quaternions = np.asarray(rotations, dtype=np.float64).reshape(-1, 4)
    return {joint: (q[0], q[1], q[2], q[3]) for joint, q in zip(joints, quaternions.tolist(), strict=True) if not math.isnan(q[0])}


def frame_rows(frame: PedestrianFrame) -> list[tuple]:
    """Per ped of one frame: id, joint angles, animation state, linear x and y, x, y, yaw and gesture channels."""
    n = len(frame.id)
    joints = list(frame.joints)
    model_uri, driven_name = list(frame.model_uri), list(frame.driven_name)
    slot, clip, hand, override = list(frame.gesture_slot), list(frame.gesture_clip), list(frame.gesture_hand), list(frame.gesture_render_pose_override)
    rotations = np.asarray(frame.body_rotations, dtype=np.float32).reshape(n, len(joints), 4)
    position = np.asarray(frame.position, dtype=np.float64).reshape(n, 3).tolist()
    orientation = np.asarray(frame.orientation, dtype=np.float64).reshape(n, 4).tolist()
    linear = np.asarray(frame.linear, dtype=np.float64).reshape(n, 3).tolist()
    offsets = np.asarray(frame.driven_offset, dtype=np.int64)
    gesture_ped = np.asarray(frame.gesture_ped, dtype=np.int64)
    gesture_at = np.asarray(frame.gesture_at, dtype=np.float64).reshape(-1, 3)
    animation_state = np.frombuffer(frame.animation_state, dtype=np.uint8) if isinstance(frame.animation_state, (bytes, bytearray)) else np.asarray(frame.animation_state, dtype=np.uint8)
    rows = []
    for i in range(n):
        if joints and not np.isnan(rotations[i]).all():
            angles = body_to_semantic(_body_rotations(joints, rotations[i].ravel()), _stance(model_uri[i]))
        else:
            lo, hi = offsets[i], offsets[i + 1]
            angles = dict(zip(driven_name[lo:hi], np.asarray(frame.driven_position, dtype=np.float64)[lo:hi].tolist(), strict=True))
        channels = tuple(
            (
                slot[k],
                tuple(gesture_at[k].tolist()),
                clip[k],
                hand[k],
                bool(override[k]),
            )
            for k in np.flatnonzero(gesture_ped == i).tolist()
        )
        qx, qy, qz, qw = orientation[i]
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        rows.append((int(frame.id[i]), angles, int(animation_state[i]), linear[i][0], linear[i][1], position[i][0], position[i][1], yaw, channels))
    return rows


def ped_rows(msg: object, schema_name: str) -> list[tuple]:
    """Per ped of one arena_peds message of either generation, see frame_rows."""
    if schema_name == PEDESTRIAN_FRAME_SCHEMA:
        return frame_rows(cast("PedestrianFrame", msg))
    rows = []
    for p in cast("Pedestrians", msg).pedestrians:
        yaw = _yaw(p.pose.orientation)
        channels = tuple(
            (
                g.slot,
                (g.at.x, g.at.y, g.at.z),
                g.clip,
                g.hand,
                bool(g.render_pose_override),
            )
            for g in p.gestures
        )
        rows.append((int(p.id), ped_angles(p), int(p.animation_state), p.twist.linear.x, p.twist.linear.y, p.pose.position.x, p.pose.position.y, yaw, channels))
    return rows


def episode_tracks(
    mcap_path: pathlib.Path,
) -> tuple[dict[int, list], dict[int, list], dict[int, list]]:
    """Per ped: joint angles as published, animation_states slot keys and base, and the layer inputs off arena_peds."""
    joints: dict[int, list] = defaultdict(list)
    anim: dict[int, list] = defaultdict(list)
    inputs: dict[int, list] = defaultdict(list)
    for topic, t_ns, msg, schema_name in _messages(mcap_path, ("/arena_peds", "/animation_states")):
        t = t_ns / 1e9
        if topic.endswith("/arena_peds"):
            for pid, angles, state, vx, vy, x, y, yaw, channels in ped_rows(msg, schema_name):
                if angles:
                    joints[pid].append((t, angles))
                inputs[pid].append((t, state, vx * math.cos(yaw) + vy * math.sin(yaw), (x, y, yaw), channels))
        else:
            for p in msg.peds:
                keys = frozenset((s.slot, s.animation, s.phase) for s in p.slots)
                anim[int(p.id)].append((t, keys, p.base))
    return joints, anim, inputs


def replay(inputs: dict[int, list]) -> dict[int, list]:
    """Joint angles the current layer produces from the recorded inputs, the way publish_arena_peds computes them."""
    from arena_people_msgs.msg import Pedestrian
    from arena_runtime.humans import animation_manager as am
    from arena_runtime.humans.gestures import Channel, GestureLayer, GestureRequest

    log = _Log()
    mgr = am.AnimationManager(logger=log, fps=20.0)
    layer = GestureLayer(mgr, log)
    mgr.gesture_hook = layer
    moving_states = (Pedestrian.WALKING, Pedestrian.RUNNING)
    out: dict[int, list] = defaultdict(list)
    samples = sorted((t, pid, state, speed, pose, chans) for pid, rows in inputs.items() for t, state, speed, pose, chans in rows)
    prev: dict[int, float] = {}
    for t, pid, state, speed, pose, chans in samples:
        dt = 0.05 if pid not in prev else max(0.0, t - prev[pid])
        prev[pid] = t
        req = GestureRequest(
            channels=tuple(Channel(slot=c[0], at=c[1], clip=c[2], hand=c[3], lock=c[4]) for c in chans),
            pose=pose,
            moving=state in moving_states,
        )
        out[pid].append((t, mgr.compute(pid, state, speed, dt, gesture=req)))
    return out


class _Log:
    def info(self, msg: str) -> None:
        pass

    def warning(self, msg: str) -> None:
        pass


def transition_times(states: list) -> list[float]:
    """Times the animation layer changes what it plays: a slot appears, leaves, changes clip or phase, or the base switches."""
    out = []
    prev_keys, prev_base = None, None
    for t, keys, base in states:
        if prev_keys is not None and (keys != prev_keys or base != prev_base):
            out.append(t)
        prev_keys, prev_base = keys, base
    return out


def link_steps(samples: list, fk: Callable[..., tuple[dict, object]], body: object) -> tuple[np.ndarray, np.ndarray]:
    """(t, worst link step in m per tick) between consecutive joint-state samples, rescaled to a 50 ms tick."""
    ts, pos = [], []
    for t, angles in samples:
        p, _ = fk(angles, body)
        ts.append(t)
        pos.append(np.stack([p[k] for k in LINKS]))
    ts, pos = np.asarray(ts), np.asarray(pos)
    if len(ts) < 2:
        return np.zeros(0), np.zeros(0)
    dt = np.diff(ts)
    ok = dt > 1e-4
    step = np.linalg.norm(np.diff(pos, axis=0), axis=-1).max(axis=1)
    return ts[1:][ok], (step[ok] * TICK_S / dt[ok])


def analyze_episode(
    mcap_path: pathlib.Path,
    fk: Callable[..., tuple[dict, object]],
    body: object,
    source: str = "replay",
) -> dict:
    joints, anim, inputs = episode_tracks(mcap_path)
    if source == "replay":
        joints = replay(inputs)
    trans_steps, steady_steps, events, events_over = [], [], 0, 0
    for pid, samples in joints.items():
        full = []
        for t, a in samples:
            full.append((t, {**dict.fromkeys(_joint_names(), 0.0), **a}))
        t, step = link_steps(full, fk, body)
        if len(t) == 0:
            continue
        in_window = np.zeros(len(t), dtype=bool)
        for te in transition_times(anim.get(pid, [])):
            w = (t >= te - WINDOW_BEFORE_S) & (t <= te + WINDOW_AFTER_S)
            in_window |= w
            if w.any():
                events += 1
                events_over += int(step[w].max() > gate_link_step_m())
        trans_steps.append(step[in_window])
        steady_steps.append(step[~in_window])
    trans = np.concatenate(trans_steps) if trans_steps else np.zeros(0)
    steady = np.concatenate(steady_steps) if steady_steps else np.zeros(0)
    return {
        "episode": mcap_path.parent.name,
        "peds": len(joints),
        "events": events,
        "events_over_gate": events_over,
        "trans": trans,
        "steady": steady,
    }


def gate_link_step_m() -> float:
    from arena_runtime.humans.gestures.qa import MAX_LINK_STEP_M

    return MAX_LINK_STEP_M


_NAMES: list[str] = []


def _joint_names() -> list[str]:
    if not _NAMES:
        from arena_runtime.humans.pointing.contract import ROS_JOINT_ORDER

        _NAMES.extend(ROS_JOINT_ORDER)
    return _NAMES


def summarize(results: list[dict]) -> dict:
    trans = np.concatenate([r["trans"] for r in results]) if results else np.zeros(0)
    steady = np.concatenate([r["steady"] for r in results]) if results else np.zeros(0)

    def stats(x: np.ndarray) -> dict:
        if len(x) == 0:
            return {"ticks": 0}
        return {
            "ticks": int(len(x)),
            "median_m": float(np.median(x)),
            "p99_m": float(np.percentile(x, 99)),
            "max_m": float(x.max()),
            "over_gate": int((x > gate_link_step_m()).sum()),
        }

    events = sum(r["events"] for r in results)
    over = sum(r["events_over_gate"] for r in results)
    return {
        "episodes": len(results),
        "transitions": events,
        "transitions_over_gate": over,
        "transition_pass_rate": (1.0 - over / events) if events else None,
        "transition_ticks": stats(trans),
        "steady_ticks": stats(steady),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, default=None)
    ap.add_argument("--limit", type=int, default=None, help="only the first N episodes")
    ap.add_argument("--source", choices=("replay", "recorded"), default="replay")
    args = ap.parse_args(argv)
    from arena_runtime.humans.gestures import BODY_HEIGHT
    from arena_runtime.humans.pointing import skeleton as S

    body = S.Body(BODY_HEIGHT)
    mcaps = sorted(args.benchmark_dir.glob("episodes/*/*.mcap"))[: args.limit]
    results = []
    for m in mcaps:
        try:
            results.append(analyze_episode(m, S.fk, body, args.source))
        except Exception as e:
            print(f"skip {m.parent.name}: {e!r}", file=sys.stderr)
    summary = {"source": args.source, **summarize(results)}
    out = args.out or args.benchmark_dir / "layer"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"blend_quality_{args.source}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
