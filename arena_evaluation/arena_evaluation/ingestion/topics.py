from __future__ import annotations

import dataclasses
from enum import StrEnum
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from arena_runtime_msgs.msg import RecordedTopic

DEFAULT_THROTTLE_RATE_HZ: Final[float] = 20.0
SENSOR_THROTTLE_RATE_HZ: Final[float] = 10.0


class RecordingMode(StrEnum):
    """Recording output mode for episode telemetry."""

    PARQUET = "parquet"
    HYBRID = "hybrid"
    MCAP = "mcap"


def parse_recording_mode(value: str | RecordingMode) -> RecordingMode:
    """Validate and return a RecordingMode, raising ValueError for unsupported names."""
    if isinstance(value, RecordingMode):
        return value
    try:
        return RecordingMode(value.strip().lower())
    except ValueError as error:
        valid = ", ".join(mode.value for mode in RecordingMode)
        raise ValueError(f"Unsupported recording mode {value!r}; expected one of: {valid}") from error


@dataclasses.dataclass
class TopicDefinition:
    """Definition of a topic to record."""

    name_template: str
    msg_type: type
    throttled: bool = True
    throttle_rate_hz: float = DEFAULT_THROTTLE_RATE_HZ
    qos_transient_local: bool = False
    recorded: bool = True
    reliable: bool = False
    depth: int = 0


def get_topics(namespace: str, parent_namespace: str = "") -> dict[str, TopicDefinition]:
    """Return the dictionary of topics to subscribe to."""
    from arena_humansim_msgs.msg import AgentFrame, AgentMeta, InteractionFrame
    from arena_people_msgs.msg import PedestrianFrame
    from arena_robots_msgs.msg import Acoustics, CollisionEvents, Energy, Power
    from arena_runtime_msgs.msg import EpisodeRecord, RobotFleet, SemanticSnapshot
    from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
    from nav2_msgs.msg import CollisionMonitorState
    from nav_msgs.msg import OccupancyGrid, Path
    from sensor_msgs.msg import JointState, LaserScan
    from std_msgs.msg import String
    from tf2_msgs.msg import TFMessage

    ns = f"/{namespace}" if namespace else ""
    p_ns = f"/{parent_namespace}" if parent_namespace else ""
    if ns == "/":
        ns = ""
    if p_ns == "/":
        p_ns = ""
    # The human simulator publishes under the task generator's namespace, one level above its node name.
    env_ns = p_ns.rsplit("/", 1)[0]

    topics = {
        "cmd_vel": TopicDefinition(f"{ns}/cmd_vel", Twist, throttled=True),
        "scan": TopicDefinition(
            f"{ns}/scan",
            LaserScan,
            throttled=True,
            throttle_rate_hz=SENSOR_THROTTLE_RATE_HZ,
        ),
        "lidar": TopicDefinition(
            f"{ns}/lidar",
            LaserScan,
            throttled=True,
            throttle_rate_hz=SENSOR_THROTTLE_RATE_HZ,
        ),
        "joint_states": TopicDefinition(f"{ns}/joint_states", JointState, throttled=True),
        "plan": TopicDefinition(f"{ns}/plan", Path, throttled=False),
        "goal_pose": TopicDefinition(f"{ns}/goal_pose", PoseStamped, throttled=False),
        "task_pose": TopicDefinition(f"{ns}/task_pose", PoseStamped, throttled=False),
        "initialpose": TopicDefinition(f"{p_ns}/initialpose", PoseWithCovarianceStamped, throttled=False),
        "tf": TopicDefinition("/tf", TFMessage, throttled=True),
        "tf_static": TopicDefinition("/tf_static", TFMessage, throttled=False, qos_transient_local=True),
        "tf_humans": TopicDefinition(f"{env_ns}/humans/tf", TFMessage, throttled=True),
        "peds": TopicDefinition(f"{env_ns}/arena_peds", PedestrianFrame, throttled=True),
        "perceived_peds": TopicDefinition(f"{ns}/perceived_peds", PedestrianFrame, throttled=False),  # robot.mobile.peds:=perceived
        "agent_states": TopicDefinition(f"{p_ns}/agent_states", AgentFrame, throttled=True),
        "agent_meta": TopicDefinition(f"{p_ns}/agent_meta", AgentMeta, throttled=False, qos_transient_local=True),
        "interactions": TopicDefinition(
            f"{p_ns}/interactions",
            InteractionFrame,
            throttled=False,
            qos_transient_local=True,
        ),
        "episode_record": TopicDefinition(
            f"{p_ns}/state/episode",
            EpisodeRecord,
            throttled=False,
            qos_transient_local=True,
        ),
        "robots_fleet": TopicDefinition(
            f"{p_ns}/state/robots",
            RobotFleet,
            throttled=False,
            qos_transient_local=True,
        ),
        "semantic_snapshot": TopicDefinition(
            f"{p_ns}/state/semantics",
            SemanticSnapshot,
            throttled=False,
            qos_transient_local=True,
        ),
        "collision_events": TopicDefinition(f"{ns}/collision_events", CollisionEvents, throttled=False),
        "power": TopicDefinition(
            f"{ns}/power_publisher/power",
            Power,
            throttled=True,
            throttle_rate_hz=SENSOR_THROTTLE_RATE_HZ,
        ),
        "energy": TopicDefinition(
            f"{ns}/power_publisher/energy",
            Energy,
            throttled=True,
            throttle_rate_hz=SENSOR_THROTTLE_RATE_HZ,
        ),
        "acoustics": TopicDefinition(
            f"{ns}/acoustics",
            Acoustics,
            throttled=True,
            throttle_rate_hz=SENSOR_THROTTLE_RATE_HZ,
        ),
        "characterization_phase": TopicDefinition(f"{ns}/characterization_phase", String, throttled=False),
        "characterization_schedule": TopicDefinition(
            f"{ns}/characterization_schedule",
            String,
            throttled=False,
            qos_transient_local=True,
        ),
        "collision_monitor_state": TopicDefinition(f"{ns}/collision_monitor_state", CollisionMonitorState, throttled=False),
        "map": TopicDefinition(f"{p_ns}/map", OccupancyGrid, throttled=False, qos_transient_local=True),
        "door_mask": TopicDefinition(
            f"{p_ns}/door_mask",
            OccupancyGrid,
            throttled=False,
            qos_transient_local=True,
        ),
    }

    return topics


def type_name(msg_type: type) -> str:
    """The `pkg/msg/Name` of a message class."""
    try:
        return f"{msg_type.__module__.split('.')[0]}/msg/{msg_type.__name__}"
    except AttributeError:
        return str(msg_type)


def recorded_topic_definition(row: RecordedTopic, tg_namespace: str, robot_namespace: str = "") -> TopicDefinition | None:
    """The TopicDefinition of one recorded-topics row, None when its message type does not import."""
    from rosidl_runtime_py.utilities import get_message

    try:
        msg_type = get_message(row.msg_type)
    except (ImportError, AttributeError, ValueError):
        return None
    tg = f"/{tg_namespace}" if tg_namespace else ""
    ns = f"/{robot_namespace}" if robot_namespace else ""
    return TopicDefinition(
        row.topic.replace("{tg}", tg).replace("{ns}", ns),
        msg_type,
        throttled=row.throttled,
        qos_transient_local=row.qos_transient_local,
        recorded=row.recorded,
        reliable=row.reliable,
        depth=row.depth,
    )
