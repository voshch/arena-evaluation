"""Read one recorded episode (.mcap) into perception frames."""

from __future__ import annotations

import bisect
import math
import pathlib

import rclpy.duration
import rclpy.time
import rosbag2_py
import tf2_ros
from arena_people_msgs.msg import Pedestrians
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

from arena_evaluation.perception.metrics import Frame, Person
from arena_evaluation.perception.occlusion import Grid, occlusion

MAX_RANGE = 10.0  # m, people further from the robot are left out of the evaluation
MAX_TRUTH_GAP = 0.2  # s, an estimate without a truth message this close in time is skipped


MAP_TYPE = "nav_msgs/msg/OccupancyGrid"


def stamp_of(msg: Pedestrians) -> float:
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


def read_episode(mcap: pathlib.Path, episode: int) -> list[Frame]:
    """The perception frames of one episode; ids are offset by the episode so episodes never share an id."""
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(mcap), storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    perceived_topic = find_topic(types, "/perceived_peds")
    truth_topic = find_topic(types, "/arena_peds")
    if perceived_topic is None or truth_topic is None:
        return []
    map_topic = find_topic(types, "map", MAP_TYPE)
    tf_topics = [t for t in types if types[t] == "tf2_msgs/msg/TFMessage" and t.lstrip("/").startswith("tf")]
    static_topics = [t for t in tf_topics if t.endswith("static")]
    wanted = [perceived_topic, truth_topic, *tf_topics]
    if map_topic is not None:
        wanted.append(map_topic)
    reader.set_filter(rosbag2_py.StorageFilter(topics=wanted))

    tf = tf2_ros.Buffer(rclpy.duration.Duration(seconds=3600))
    perceived: list[tuple[float, Pedestrians]] = []  # (receive time, message)
    truth: list[Pedestrians] = []
    grid = None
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
                if topic in static_topics:
                    tf.set_transform_static(transform, "bag")
                else:
                    tf.set_transform(transform, "bag")

    robot_frame = base_link_of(perceived_topic)
    truth_stamps = [stamp_of(m) for m in truth]
    frames = []
    for receive_time, msg in perceived:
        stamp = stamp_of(msg)
        nearest = nearest_index(truth_stamps, stamp)
        if nearest is None or abs(truth_stamps[nearest] - stamp) > MAX_TRUTH_GAP:
            continue
        try:
            pose = tf.lookup_transform(msg.header.frame_id, robot_frame, rclpy.time.Time(seconds=stamp))
        except tf2_ros.TransformException:
            continue
        q = pose.transform.rotation
        robot = (pose.transform.translation.x, pose.transform.translation.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
        frames.append(make_frame(episode, stamp, receive_time - stamp, robot, truth[nearest], msg, grid))
    return frames


def make_frame(episode: int, stamp: float, latency: float, robot: tuple[float, float, float], truth: Pedestrians, estimate: Pedestrians, grid: Grid | None) -> Frame:
    """One frame with the people within MAX_RANGE; truth is moved forward to the estimate's stamp with its own velocity."""
    dt = stamp - stamp_of(truth)
    offset = episode * 1_000_000
    people = []  # (x, y, pedestrian) at the estimate's stamp
    for p in truth.pedestrians:
        people.append((p.pose.position.x + p.twist.linear.x * dt, p.pose.position.y + p.twist.linear.y * dt, p))
    truth_people = []
    for x, y, p in people:
        if math.dist((x, y), robot[:2]) > MAX_RANGE:
            continue
        others = [(ox, oy) for ox, oy, o in people if o is not p]
        hidden = occlusion(robot[:2], (x, y), p.radius or 0.25, others, grid)
        truth_people.append(Person(offset + p.id, x, y, p.twist.linear.x, p.twist.linear.y, hidden))
    estimates = []
    for p in estimate.pedestrians:
        if math.dist((p.pose.position.x, p.pose.position.y), robot[:2]) <= MAX_RANGE:
            estimates.append(Person(offset + p.id, p.pose.position.x, p.pose.position.y, p.twist.linear.x, p.twist.linear.y))
    return Frame(stamp=stamp, latency=latency, robot=robot, truth=truth_people, estimate=estimates)


def base_link_of(perceived_topic: str) -> str:
    """`<env>/<robot>/base_link` of the robot whose namespace published perceived_peds."""
    parts = perceived_topic.strip("/").split("/")  # arena/env_0/arena_env_node/jackal/perceived_peds
    env = ""
    for part in parts:
        if part.startswith("env_"):
            env = part
    robot = parts[-2]
    return f"{env}/{robot}/base_link"
