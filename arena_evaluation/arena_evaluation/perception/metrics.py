"""Perception metrics: every perceived_peds message (a frame) against the simulator's pedestrians at its stamp."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment
from trackers.eval import compute_clear_metrics, compute_hota_metrics, compute_identity_metrics

GATE = 0.5  # m, an estimate further than this from a person has not found them
SIMILARITY_RANGE = 2 * GATE  # m, tracking similarity falls from 1 to 0 over this distance, so 0.5 similarity = GATE
FRONT_HALF_ANGLE = math.radians(35)  # half the camera's field of view
DISTANCE_BINS = [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0), (6.0, 10.0)]
KINDS = ["on foot", "wheelchair", "cane", "walker"]
FAST = 1.5  # m/s, from here a person counts as fast
STANDING = 0.2  # m/s, below this a person counts as standing
TURNING = 0.3  # rad/s, from here the robot counts as turning


@dataclass
class Person:
    id: int
    x: float
    y: float
    vx: float
    vy: float
    occlusion: float = 0.0  # fraction of the person hidden from the robot, truth only
    kind: str = "on foot"  # one of KINDS, truth only


@dataclass
class Frame:
    stamp: float
    latency: float  # s, from the sensor's stamp to the estimate being published
    robot: tuple[float, float, float]  # x, y, yaw in the map
    truth: list[Person] = field(default_factory=list)
    estimate: list[Person] = field(default_factory=list)
    robot_turn_rate: float = 0.0  # rad/s


@dataclass
class Row:
    """One truth person or one estimate in one frame, and whether it was matched."""

    found: bool
    distance: float  # m from the robot
    occlusion: float
    in_front: bool
    kind: str
    speed: float  # m/s
    robot_turning: bool


def person_kind(agent_type: str) -> str:
    """on foot, wheelchair, cane or walker (rollator, walking frame), from the humansim agent type name."""
    if "wheelchair" in agent_type:
        return "wheelchair"
    if "cane" in agent_type:
        return "cane"
    if "rollator" in agent_type or "walking_frame" in agent_type:
        return "walker"
    return "on foot"


def distances(frame: Frame) -> np.ndarray:
    """(truth, estimate) matrix of distances in metres."""
    truth = np.array([(p.x, p.y) for p in frame.truth]).reshape(-1, 2)
    estimate = np.array([(p.x, p.y) for p in frame.estimate]).reshape(-1, 2)
    return np.linalg.norm(truth[:, None, :] - estimate[None, :, :], axis=2)


def match(frame: Frame) -> list[tuple[int, int, float]]:
    """(truth index, estimate index, distance) of the one-to-one pairs within GATE, with the smallest total distance."""
    if not frame.truth or not frame.estimate:
        return []
    cost = distances(frame)
    rows, cols = linear_sum_assignment(cost)
    pairs = []
    for r, c in zip(rows, cols, strict=True):
        if cost[r, c] <= GATE:
            pairs.append((int(r), int(c), float(cost[r, c])))
    return pairs


def row(frame: Frame, person: Person, found: bool) -> Row:
    dx, dy = person.x - frame.robot[0], person.y - frame.robot[1]
    bearing = math.atan2(dy, dx) - frame.robot[2]
    bearing = math.atan2(math.sin(bearing), math.cos(bearing))
    return Row(
        found=found,
        distance=math.hypot(dx, dy),
        occlusion=person.occlusion,
        in_front=abs(bearing) <= FRONT_HALF_ANGLE,
        kind=person.kind,
        speed=math.hypot(person.vx, person.vy),
        robot_turning=abs(frame.robot_turn_rate) >= TURNING,
    )


def found_ratio(rows: list[Row]) -> float | None:
    """Share of rows that were matched, None without rows."""
    if not rows:
        return None
    found = 0
    for r in rows:
        if r.found:
            found += 1
    return found / len(rows)


def recall(rows: list[Row]) -> dict:
    return {"people": len(rows), "recall": found_ratio(rows)}


def precision(rows: list[Row]) -> dict:
    return {"estimates": len(rows), "precision": found_ratio(rows)}


def recall_and_precision(truth_rows: list[Row], estimate_rows: list[Row]) -> dict:
    return {
        "people": len(truth_rows),
        "recall": found_ratio(truth_rows),
        "estimates": len(estimate_rows),
        "precision": found_ratio(estimate_rows),
    }


def detection_metrics(frames: list[Frame]) -> dict:
    """Recall, precision, position and velocity error, latency, and recall by distance, occlusion and direction."""
    position_errors, velocity_errors = [], []
    truth_rows, estimate_rows = [], []
    for frame in frames:
        pairs = match(frame)
        for t, e, distance in pairs:
            truth, estimate = frame.truth[t], frame.estimate[e]
            position_errors.append(distance)
            velocity_errors.append(math.hypot(truth.vx - estimate.vx, truth.vy - estimate.vy))
        matched_truth = [t for t, _, _ in pairs]
        matched_estimates = [e for _, e, _ in pairs]
        for i, person in enumerate(frame.truth):
            truth_rows.append(row(frame, person, i in matched_truth))
        for i, person in enumerate(frame.estimate):
            estimate_rows.append(row(frame, person, i in matched_estimates))

    by_distance = {}
    for low, high in DISTANCE_BINS:
        truth_in_bin = [r for r in truth_rows if low <= r.distance < high]
        estimates_in_bin = [r for r in estimate_rows if low <= r.distance < high]
        by_distance[f"{low:g}-{high:g}"] = recall_and_precision(truth_in_bin, estimates_in_bin)
    by_kind = {}
    for kind in KINDS:
        by_kind[kind] = recall([r for r in truth_rows if r.kind == kind])
    latencies = [frame.latency for frame in frames]
    return {
        "frames": len(frames),
        "people": len(truth_rows),
        "recall": found_ratio(truth_rows),
        "estimates": len(estimate_rows),
        "precision": found_ratio(estimate_rows),
        "position_error_m": summary(position_errors),
        "velocity_error_mps": summary(velocity_errors),
        "latency_ms": summary([1000 * latency for latency in latencies]),
        "by_distance_m": by_distance,
        "by_occlusion": {
            "visible": recall([r for r in truth_rows if r.occlusion == 0]),
            "up to half hidden": recall([r for r in truth_rows if 0 < r.occlusion <= 0.5]),
            "more than half hidden": recall([r for r in truth_rows if 0.5 < r.occlusion < 1]),
            "hidden": recall([r for r in truth_rows if r.occlusion == 1]),
        },
        "by_direction": {
            "front": recall([r for r in truth_rows if r.in_front]),
            "side or rear": recall([r for r in truth_rows if not r.in_front]),
        },
        "by_kind": by_kind,
        "by_speed": {
            "standing": recall([r for r in truth_rows if r.speed < STANDING]),
            "normal speed": recall([r for r in truth_rows if STANDING <= r.speed < FAST]),
            "fast": recall([r for r in truth_rows if r.speed >= FAST]),
        },
        "by_robot_turn": {
            "driving straight": recall_and_precision([r for r in truth_rows if not r.robot_turning], [r for r in estimate_rows if not r.robot_turning]),
            "turning": recall_and_precision([r for r in truth_rows if r.robot_turning], [r for r in estimate_rows if r.robot_turning]),
        },
    }


def tracking_metrics(frames: list[Frame]) -> dict:
    """HOTA, MOTA, ID switches and IDF1 from the trackers library, with similarity 1 - distance / SIMILARITY_RANGE."""
    if not frames:
        return {}
    truth_ids, estimate_ids, similarities = [], [], []
    for frame in frames:
        truth_ids.append(np.array([p.id for p in frame.truth], dtype=np.int64))
        estimate_ids.append(np.array([p.id for p in frame.estimate], dtype=np.int64))
        similarities.append(np.clip(1 - distances(frame) / SIMILARITY_RANGE, 0, 1))
    clear = compute_clear_metrics(truth_ids, estimate_ids, similarities)
    identity = compute_identity_metrics(truth_ids, estimate_ids, similarities)
    hota = compute_hota_metrics(truth_ids, estimate_ids, similarities)
    return {
        "HOTA": float(hota["HOTA"]),
        "DetA": float(hota["DetA"]),
        "AssA": float(hota["AssA"]),
        "MOTA": float(clear["MOTA"]),
        "id_switches": int(clear["IDSW"]),
        "IDF1": float(identity["IDF1"]),
    }


def summary(values: list[float]) -> dict:
    if not values:
        return {"mean": None, "median": None, "p95": None}
    return {"mean": float(np.mean(values)), "median": float(np.median(values)), "p95": float(np.percentile(values, 95))}
