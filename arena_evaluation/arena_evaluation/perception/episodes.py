"""Read one recorded episode (.mcap) into perception frames."""

from __future__ import annotations

import bisect
import math
import pathlib
from dataclasses import dataclass

import rclpy.duration
import rclpy.time
import rosbag2_py
import tf2_ros
from arena_people_msgs.msg import PedestrianFrame
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

from arena_evaluation.perception.metrics import Frame, Person, person_kind
from arena_evaluation.perception.occlusion import Grid, occlusion
from arena_evaluation.processing.mcap_reader import recorded_base_frames, run_dir_of

MAX_RANGE = 10.0  # m, people further from the robot are left out of the evaluation
MAX_TRUTH_GAP = 0.2  # s, an estimate without a truth message this close in time is skipped
TURN_RATE_WINDOW = 0.2  # s, the robot's turn rate is its heading change over this time


MAP_TYPE = "nav_msgs/msg/OccupancyGrid"


@dataclass(frozen=True)
class FramePerson:
    """One row of a PedestrianFrame."""

    id: int
    x: float
    y: float
    vx: float
    vy: float
    radius: float
    agent_type: str


def frame_people(frame: PedestrianFrame) -> list[FramePerson]:
    """The rows of a PedestrianFrame, which keeps every person in parallel arrays."""
    people = []
    agent_types = list(frame.agent_type)
    for i in range(len(frame.id)):
        people.append(
            FramePerson(
                id=int(frame.id[i]),
                x=float(frame.position[3 * i]),
                y=float(frame.position[3 * i + 1]),
                vx=float(frame.linear[3 * i]),
                vy=float(frame.linear[3 * i + 1]),
                radius=float(frame.radius[i]),
                agent_type=agent_types[i],
            )
        )
    return people


def stamp_of(msg: PedestrianFrame) -> float:
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def find_topic(types: dict[str, str], suffix: str, type_name: str | None = None) -> str | None:
    """The first recorded topic ending in suffix (and of type type_name, if given), or None."""
    for topic, topic_type in types.items():
        if topic.endswith(suffix) and (type_name is None or topic_type == type_name):
            return topic
    return None


def nearest_index(stamps: list[float], stamp: float) -> int | None:
    """Index of the value in the sorted list stamps that is closest to stamp, or None for an empty list."""
    if not stamps:
        return None
    i = bisect.bisect_left(stamps, stamp)  # stamps[i - 1] < stamp <= stamps[i]
    if i == 0:
        return 0
    if i == len(stamps):
        return len(stamps) - 1
    if stamps[i] - stamp < stamp - stamps[i - 1]:
        return i
    return i - 1


def read_map(mcap: pathlib.Path) -> Grid | None:
    """The occupancy map recorded in the episode, if any."""
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(mcap), storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    map_topic = find_topic(types, "map", MAP_TYPE)
    if map_topic is None:
        return None
    reader.set_filter(rosbag2_py.StorageFilter(topics=[map_topic]))
    while reader.has_next():
        _topic, data, _time = reader.read_next()
        return Grid.from_msg(deserialize_message(data, get_message(types[map_topic])))
    return None


def perceived_topics(mcap: pathlib.Path) -> list[str]:
    """The perceived_peds topic of every robot recorded in the episode."""
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(mcap), storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    return sorted(t.name for t in reader.get_all_topics_and_types() if t.name.endswith("/perceived_peds"))


def read_episode(mcap: pathlib.Path, sequence: int, perceived_topic: str) -> list[Frame]:
    """The perception frames of one robot in one episode; ids are offset by the sequence so no two share an id."""
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(mcap), storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    truth_topic = find_topic(types, "/arena_peds")
    if truth_topic is None:
        return []
    map_topic = find_topic(types, "map", MAP_TYPE)
    tf_topics = [t for t in types if types[t] == "tf2_msgs/msg/TFMessage" and t.lstrip("/").startswith("tf")]
    static_topics = [t for t in tf_topics if t.endswith("static")]
    wanted = [perceived_topic, truth_topic, *tf_topics]
    if map_topic is not None:
        wanted.append(map_topic)
    reader.set_filter(rosbag2_py.StorageFilter(topics=wanted))

    tf = tf2_ros.Buffer(rclpy.duration.Duration(seconds=3600))
    perceived: list[tuple[float, PedestrianFrame]] = []  # (receive time, message)
    truth: list[PedestrianFrame] = []
    grid = None
    frames_seen: set[str] = set()
    while reader.has_next():
        topic, data, receive_ns = reader.read_next()
        msg = deserialize_message(data, get_message(types[topic]))
        if topic == perceived_topic:
            perceived.append((receive_ns * 1e-9, msg))
        elif topic == truth_topic:
            truth.append(msg)
        elif topic == map_topic:
            grid = Grid.from_msg(msg)
        else:
            for transform in msg.transforms:
                frames_seen.add(transform.child_frame_id)
                if topic in static_topics:
                    tf.set_transform_static(transform, "bag")
                else:
                    tf.set_transform(transform, "bag")

    robot_frame = base_frame_of(perceived_topic, frames_seen, recorded_base_frames(run_dir_of(mcap)))
    if robot_frame is None:
        return []
    truth_stamps = [stamp_of(m) for m in truth]
    frames = []
    for receive_time, msg in perceived:
        stamp = stamp_of(msg)
        nearest = nearest_index(truth_stamps, stamp)
        if nearest is None or abs(truth_stamps[nearest] - stamp) > MAX_TRUTH_GAP:
            continue
        robot = robot_pose(tf, msg.header.frame_id, robot_frame, stamp)
        if robot is None:
            continue
        frame = make_frame(sequence, stamp, receive_time - stamp, robot, truth[nearest], msg, grid)
        before = robot_pose(tf, msg.header.frame_id, robot_frame, stamp - TURN_RATE_WINDOW)
        if before is not None:
            turn = math.atan2(math.sin(robot[2] - before[2]), math.cos(robot[2] - before[2]))
            frame.robot_turn_rate = turn / TURN_RATE_WINDOW
        frames.append(frame)
    return frames


def robot_pose(tf: tf2_ros.Buffer, map_frame: str, robot_frame: str, stamp: float) -> tuple[float, float, float] | None:
    """x, y, yaw of the robot in the map at stamp, None when the recording has no pose then."""
    try:
        pose = tf.lookup_transform(map_frame, robot_frame, rclpy.time.Time(seconds=stamp))
    except tf2_ros.TransformException:
        return None
    q = pose.transform.rotation
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    return pose.transform.translation.x, pose.transform.translation.y, yaw


def make_frame(sequence: int, stamp: float, latency: float, robot: tuple[float, float, float], truth: PedestrianFrame, estimate: PedestrianFrame, grid: Grid | None) -> Frame:
    """One frame with the people within MAX_RANGE; truth is moved forward to the estimate's stamp with its own velocity."""
    dt = stamp - stamp_of(truth)
    offset = sequence * 1_000_000
    people = []  # (x, y, pedestrian) at the estimate's stamp
    for p in frame_people(truth):
        people.append((p.x + p.vx * dt, p.y + p.vy * dt, p))
    truth_people = []
    for x, y, p in people:
        if math.dist((x, y), robot[:2]) > MAX_RANGE:
            continue
        others = [(ox, oy) for ox, oy, o in people if o is not p]
        hidden = occlusion(robot[:2], (x, y), p.radius or 0.25, others, grid)
        truth_people.append(Person(offset + p.id, x, y, p.vx, p.vy, hidden, person_kind(p.agent_type)))
    estimates = []
    for p in frame_people(estimate):
        if math.dist((p.x, p.y), robot[:2]) <= MAX_RANGE:
            estimates.append(Person(offset + p.id, p.x, p.y, p.vx, p.vy))
    return Frame(stamp=stamp, latency=latency, robot=robot, truth=truth_people, estimate=estimates)


def base_frame_of(perceived_topic: str, frames: set[str], base_frames: frozenset[str]) -> str | None:
    """The recorded base frame of the robot whose namespace published perceived_peds."""
    parts = perceived_topic.strip("/").split("/")  # arena/env_0/arena_env_node/jackal/perceived_peds
    env = next((part for part in parts if part.startswith("env_")), "")
    wanted = {f"{env}/{parts[-2]}/{base}".lower().lstrip("/") for base in base_frames}
    return next((frame for frame in sorted(frames) if frame.lower().lstrip("/") in wanted), None)
