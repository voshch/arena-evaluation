"""What the `record.topics` rules of a run would take from its metrics, before anything starts."""

from __future__ import annotations

import collections
import dataclasses
from collections.abc import Mapping

from arena_robots.fleet import instance_caps
from arena_robots.SetupFile import Config, RobotSetupIdentifier
from arena_runtime.env.adapters import TASK_PHASE_TOPIC
from arena_runtime.env.robot_manager.robots_manager import desugar_robot_entry, split_robot_arg

from arena_evaluation.processing.mcap_reader import extraction_reads

from .topic_rules import TopicRules
from .topics import get_topics, type_name

ENV_NAMESPACE = "arena/env_0/arena_env_node"


@dataclasses.dataclass(frozen=True, slots=True)
class RuleCheck:
    """The topics the metrics read that a rule excludes, with the rule, and those a whitelist leaves out."""

    excluded: dict[str, str]
    left_out: tuple[str, ...]

    @property
    def errors(self) -> list[str]:
        return [f"record.topics: rule {rule!r} excludes {topic}, which the metrics read" for topic, rule in self.excluded.items()]

    @property
    def missing(self) -> list[str]:
        return [f"record.topics: no rule includes these topics the metrics read: {', '.join(self.left_out)}"] if self.left_out else []


def metric_topics(env_namespace: str, robots: Mapping[str, str]) -> dict[str, str]:
    """Name and type of every topic an env with these robots, model by name, records by default and the metrics read."""
    found: dict[str, str] = {}
    for name, model in (robots or {"": ""}).items():
        robot_ns = f"{env_namespace}/{name}" if name else ""
        for topic in get_topics(namespace=robot_ns, parent_namespace=env_namespace).values():
            if topic.recorded and (robot_ns or topic.name_template.startswith((f"/{env_namespace.rsplit('/', 1)[0]}/", "/tf"))):
                found[topic.name_template] = type_name(topic.msg_type)
        if robot_ns:
            found |= {f"/{robot_ns}/{rel}": kind for rel, kind in _control_topics(model).items()}
            found[TASK_PHASE_TOPIC.topic.replace("{ns}", f"/{robot_ns}")] = TASK_PHASE_TOPIC.msg_type
    return {topic: kind for topic, kind in found.items() if extraction_reads(topic, kind)}


def _control_topics(model: str) -> dict[str, str]:
    topics = {"odom": "nav_msgs/msg/Odometry"}
    try:
        body = instance_caps(model, {}).snapshot()["effective"].get("body")
    except Exception:
        return topics
    if body is not None and "/" in str(body["cmd_vel_topic"]):
        topics[str(body["cmd_vel_topic"])] = "geometry_msgs/msg/TwistStamped"
    return topics


def check_rules(text: str, robots: Mapping[str, str], env_namespace: str = ENV_NAMESPACE) -> RuleCheck:
    """Parse a `record.topics` value and compare it with what the metrics read."""
    rules = TopicRules.parse(text)
    excluded: dict[str, str] = {}
    left_out: list[str] = []
    for topic, kind in metric_topics(env_namespace.strip("/"), robots).items():
        if rules.records(topic, kind, default=True):
            continue
        rule = rules.deciding(topic, kind)
        if rule is None:
            left_out.append(topic)
        else:
            excluded[topic] = rule.text
    return RuleCheck(excluded=excluded, left_out=tuple(left_out))


def refuse_rules(text: str, robot: str, env_namespace: str = ENV_NAMESPACE) -> list[str]:
    """Raise when a rule excludes a topic the metrics read, return a line naming the ones a whitelist leaves out."""
    check = check_rules(text, robot_models(robot), env_namespace)
    if check.errors:
        raise RuntimeError("; ".join(check.errors))
    return check.missing


def robot_models(robot: str) -> dict[str, str]:
    """Model by name of every robot a `robot:=` launch value spawns, named as the runtime names them."""
    named: dict[str, str] = {}
    unnamed: list[str] = []
    for entry in split_robot_arg(robot):
        configs = RobotSetupIdentifier(entry).resolve_sync() if entry.endswith(".yaml") else Config.parse(desugar_robot_entry(entry))
        for config in configs:
            if config.name is None:
                unnamed.append(config.robot)
            else:
                named[config.name] = config.robot
    for model, count in collections.Counter(unnamed).items():
        index = 0
        for _ in range(count):
            name = f"{model}_{index}" if count > 1 else model
            while name in named:
                index += 1
                name = f"{model}_{index}"
            named[name] = model
    return named
