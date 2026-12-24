from __future__ import annotations

import pytest

from arena_evaluation.ingestion.topic_rules import TopicRuleError, TopicRules

ROOT = "/arena/env_0/arena_env_node"
SCAN = (f"{ROOT}/jackal_0/scan", "sensor_msgs/msg/LaserScan")
ODOM = (f"{ROOT}/jackal_0/odom", "nav_msgs/msg/Odometry")
CMD = (f"{ROOT}/burger_0/cmd_vel", "geometry_msgs/msg/Twist")
JACKAL_IMAGE = (f"{ROOT}/jackal_0/front/image_raw", "sensor_msgs/msg/Image")
BURGER_IMAGE = (f"{ROOT}/burger_0/front/image_raw", "sensor_msgs/msg/CompressedImage")
CLOUD = (f"{ROOT}/burger_0/points", "sensor_msgs/msg/PointCloud2")
MARKERS = ("/arena/env_0/debug/deep/walls", "visualization_msgs/msg/MarkerArray")
TOPICS = {"scan": SCAN, "odom": ODOM, "cmd": CMD, "jackal image": JACKAL_IMAGE, "burger image": BURGER_IMAGE, "cloud": CLOUD, "markers": MARKERS}
EVERYTHING = set(TOPICS)


@pytest.mark.parametrize(
    ("text", "recorded"),
    [
        ("", EVERYTHING),
        ("all", EVERYTHING),
        ("^[*Image]", EVERYTHING - {"jackal image", "burger image"}),
        ("^[PointCloud2],^[visualization_msgs/*]", EVERYTHING - {"cloud", "markers"}),
        ("^[visualization_msgs/msg/*]", EVERYTHING - {"markers"}),
        ("^[*Image], **/jackal*/**[*Image]", EVERYTHING - {"burger image"}),
        ("^[{*Image,PointCloud2}]", EVERYTHING - {"jackal image", "burger image", "cloud"}),
        ("^**/debug/**", EVERYTHING - {"markers"}),
        ("cmd_*", {"cmd"}),
        ("**/jackal*/{scan,odom}", {"scan", "odom"}),
        ("**/{jackal_0/scan,burger_0/*}", {"scan", "cmd", "cloud"}),
        ("/arena/*/scan", set()),
        (f"{ROOT}/jackal_0/scan", {"scan"}),
        (f"{ROOT[1:]}/jackal_0/scan", {"scan"}),
        ("scan,^**", set()),
        ("^**,scan", {"scan"}),
        ("**", EVERYTHING),
    ],
)
def test_rules_choose_topics(text: str, recorded: set[str]) -> None:
    rules = TopicRules.parse(text)
    assert {name for name, topic in TOPICS.items() if rules.records(*topic, default=True)} == recorded


def test_only_an_including_rule_adds_a_topic_that_is_off_by_default() -> None:
    assert not TopicRules.parse("").records(*CLOUD, default=False)
    assert not TopicRules.parse("^scan").records(*CLOUD, default=False)
    assert TopicRules.parse("^[*Image],points").records(*CLOUD, default=False)


@pytest.mark.parametrize(
    ("text", "position"),
    [
        ("scan,**/{a,b", 9),
        ("scan,b}", 7),
        ("scan,,odom", 6),
        ("scan,", 6),
        ("^", 2),
        ("[Image", 1),
        ("[]", 2),
        ("scan[Image]x", 5),
        ("a|b", 2),
        ("[Image,PointCloud2]", 1),
        ("metrics,scan", 1),
    ],
)
def test_a_malformed_list_names_the_position(text: str, position: int) -> None:
    with pytest.raises(TopicRuleError, match=f"at position {position} of"):
        TopicRules.parse(text)


def test_the_metrics_preset_keeps_what_processing_reads() -> None:
    rules = TopicRules.parse("metrics")
    assert rules.records(*SCAN, default=True)
    assert not rules.records("/arena/env_0/humans/tf", "tf2_msgs/msg/TFMessage", default=True)
    assert not rules.records(*CLOUD, default=False)


@pytest.mark.parametrize(
    ("text", "excluded"),
    [
        ("^[*Image],^[PointCloud2]", []),
        ("^scan", [f"{ROOT}/jackal/scan"]),
        ("^**/jackal/{lidar,task_phase}", [f"{ROOT}/jackal/lidar", f"{ROOT}/jackal/task_phase"]),
        ("^[TFMessage]", ["/tf", "/tf_static"]),
        ("^**/jackal*/**,**/jackal/**", []),
    ],
)
def test_the_check_names_the_excluded_topics_the_metrics_read(text: str, excluded: list[str]) -> None:
    pytest.importorskip("rclpy")
    from arena_evaluation.ingestion.rule_check import check_rules

    check = check_rules(text, {"jackal": "jackal"})
    assert sorted(check.excluded) == excluded
    assert check.left_out == ()


def test_the_check_names_what_a_whitelist_leaves_out() -> None:
    pytest.importorskip("rclpy")
    from arena_evaluation.ingestion.rule_check import check_rules

    check = check_rules("cmd_*", {"jackal": "jackal"})
    assert check.excluded == {}
    assert f"{ROOT}/jackal/scan" in check.left_out
    assert f"{ROOT}/jackal/cmd_vel" not in check.left_out


def test_the_check_names_robots_as_the_runtime_does() -> None:
    pytest.importorskip("rclpy")
    from arena_evaluation.ingestion.rule_check import check_rules, robot_models

    assert robot_models("jackal") == {"jackal": "jackal"}
    assert robot_models("jackal[2, top=camera/d435_color[a=1,b=2]], burger") == {"jackal_0": "jackal", "jackal_1": "jackal", "burger": "burger"}
    assert robot_models("jackal[name=scout],jackal") == {"scout": "jackal", "jackal": "jackal"}
    check = check_rules("^scan", robot_models("jackal,burger,jackal"))
    assert sorted(check.excluded) == [f"{ROOT}/burger/scan", f"{ROOT}/jackal_0/scan", f"{ROOT}/jackal_1/scan"]
