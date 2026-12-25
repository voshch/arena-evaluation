import pytest
from robot_params_factory import make_robot_params

import polars as pl

pytest.importorskip("arena_simulation_setup.shared.judge")

import shapely

from arena_evaluation.processing.metrics.common.caching import LoadedWorld, loaded_worlds, world_cache
from arena_evaluation.processing.metrics.common.events import reconstruct_events
from arena_evaluation.processing.metrics.common.zones import ZoneGeometry
from arena_evaluation.processing.metrics.ecological.condition_metrics import _wall_cache
from arena_evaluation.processing.metrics.performance.task_metrics import (
    TaskReplayCalculator,
    _active_phase_spans,
    _robot_events,
)
from arena_evaluation.storage.schemas import AlignedEpisodeBundle

S = 1_000_000_000


def _square(name, x0, y0):
    return ZoneGeometry(
        name=name,
        polygon=shapely.Polygon([(x0, y0), (x0, y0 + 4), (x0 + 4, y0 + 4), (x0 + 4, y0)]),
        max_speed=None,
        quiet=False,
        restricted=False,
    )


def _calc(world="synthetic_task", walls=None):
    calc = TaskReplayCalculator(make_robot_params(robot_radius=0.2, laser_min_range=0.0, laser_max_range=10.0))
    calc.world = world
    world_cache[world] = [_square("kitchen", 0, 0), _square("hallway", 10, 0)]
    _wall_cache[(world, None)] = walls
    return calc


def _snapshot(rows):
    """Long-format snapshot rows (t_ns, entity_name, kind, field_name, value_str)."""
    return pl.DataFrame(
        {
            "t_ns": [r[0] for r in rows],
            "entity_name": [r[1] for r in rows],
            "kind": [r[2] for r in rows],
            "field_name": [r[3] for r in rows],
            "field_kind": ["discrete"] * len(rows),
            "value_str": [r[4] for r in rows],
            "value_num": [None] * len(rows),
            "value_bool": [None] * len(rows),
        }
    )


def _robot_rows(t, phase, met="", failed="", dropped="", violated="", entity="env_0/jackal_0"):
    return [
        (t, entity, "robot", "phase", phase),
        (t, entity, "robot", "met", met),
        (t, entity, "robot", "failed", failed),
        (t, entity, "robot", "dropped", dropped),
        (t, entity, "robot", "violated", violated),
    ]


def _poses(points):
    """(time_s, x, y) -> task_pose frame."""
    return pl.DataFrame(
        {
            "t_ns": [int(t * S) for t, _, _ in points],
            "pos_x": [x for _, x, _ in points],
            "pos_y": [y for _, _, y in points],
            "yaw": [0.0] * len(points),
        }
    )


def _episode(phases, poses, snapshot, peds=None, fleet=None, gestures=None):
    topics = {"robot_task_pose": poses}
    if gestures is not None:
        topics["pedestrian_gestures"] = gestures
    if peds is not None:
        topics["pedestrian_arena_peds"] = peds
    return AlignedEpisodeBundle(
        episode_id=1,
        data=pl.DataFrame({"t_ns": [0]}),
        start_pos=[0.0, 0.0, 0.0],
        goal_pos=[],
        robot_name="env_0_jackal_0",
        semantic_snapshot=snapshot,
        phases=phases,
        fleet=fleet or {},
        peds=peds,
        topics=topics,
    )


def _gestures(rows):
    """(time_s, ped id, clip) -> ped_gestures frame."""
    return pl.DataFrame(
        {
            "t_ns": [int(t * S) for t, _, _ in rows],
            "ped_id": [str(pid) for _, pid, _ in rows],
            "slot": ["body"] * len(rows),
            "clip": [clip for _, _, clip in rows],
            "hand": [""] * len(rows),
            "at_x": [0.0] * len(rows),
            "at_y": [0.0] * len(rows),
            "at_z": [0.0] * len(rows),
            "render_pose_override": [False] * len(rows),
        }
    )


def _walled_room():
    """A 10 m square room split by a wall along x = 5 from y = 2 up, open below it."""
    from arena_simulation_setup.shared.judge import WallGrid
    from arena_simulation_setup.tree.World import Level, WallPath, Zone
    from arena_simulation_setup.utils.geometry import Position

    level = Level(
        zones=[
            Zone(
                name="room",
                polygon=[
                    Position(0, 0),
                    Position(10, 0),
                    Position(10, 10),
                    Position(0, 10),
                ],
            )
        ],
        walls=[WallPath(path=[Position(5, 2), Position(5, 10)])],
    )
    return WallGrid.of_level(level)


def test_robot_events_and_spans():
    snapshot = _snapshot(_robot_rows(0, "0") + _robot_rows(2 * S, "1", met="0") + _robot_rows(4 * S, "", met="0,1"))
    series = _robot_events(reconstruct_events(snapshot), "jackal_0")
    assert series["met"][1] == ["", "0", "0,1"]
    assert _active_phase_spans(series, 5 * S) == {0: (0, 2 * S), 1: (2 * S, 4 * S)}


def test_replay_reads_the_robot_semantic_entity_in_the_underscore_form():
    phases = {
        "phases": [
            {
                "goto": [1.0, 1.0, 0.0],
                "tolerance_radius": 0.5,
                "tolerance_angle": 0.0,
                "hold_time": 0.0,
            },
            {
                "goto": [9.0, 9.0, 0.0],
                "tolerance_radius": 0.5,
                "tolerance_angle": 0.0,
                "hold_time": 0.0,
            },
        ],
        "conditions": [],
    }
    poses = _poses([(0.0, 5.0, 5.0), (1.0, 1.0, 1.0), (2.0, 5.0, 5.0)])
    entity = "env_0_jackal_0"
    snapshot = _snapshot(_robot_rows(0, "0", entity=entity) + _robot_rows(1 * S, "1", met="0", entity=entity) + _robot_rows(2 * S, "", met="0", failed="1", entity=entity))
    results = _calc().calculate(_episode(phases, poses, snapshot), {})
    assert results["phases_met"] == 1
    assert results["phases_failed"] == 1
    assert results["phase_outcomes"] == ["met", "failed"]


def test_replay_agrees_with_recorded_gotos():
    phases = {
        "phases": [
            {
                "goto": [1.0, 1.0, 0.0],
                "tolerance_radius": 0.5,
                "tolerance_angle": 0.0,
                "hold_time": 0.0,
            },
            {
                "goto": "hallway",
                "pose": [12.0, 2.0, 0.0],
                "tolerance_radius": 0.5,
                "tolerance_angle": 0.0,
                "hold_time": 0.0,
            },
        ],
        "conditions": [],
    }
    poses = _poses([(0.0, 5.0, 5.0), (1.0, 1.0, 1.0), (2.0, 6.0, 1.0), (3.0, 12.0, 1.0)])
    snapshot = _snapshot(_robot_rows(0, "0") + _robot_rows(int(1.5 * S), "1", met="0") + _robot_rows(int(3.5 * S), "", met="0,1"))
    results = _calc().calculate(_episode(phases, poses, snapshot), {})
    assert results["phases_total"] == 2
    assert results["phases_met"] == 2
    assert results["goal_condition_rate"] == 1.0
    assert results["phase_outcomes"] == ["met", "met"]
    assert results["unsafe"] == 0
    assert results["judge_agrees"] is True
    assert results["judge_disagreements"] == []


def test_replay_judges_the_tick_that_closed_the_phase():
    phases = {
        "phases": [
            {
                "goto": [1.0, 1.0, 0.0],
                "tolerance_radius": 0.5,
                "tolerance_angle": 0.0,
                "hold_time": 0.0,
            },
            {
                "goto": [9.0, 9.0, 0.0],
                "tolerance_radius": 0.5,
                "tolerance_angle": 0.0,
                "hold_time": 0.0,
            },
        ],
        "conditions": [],
    }
    poses = _poses([(1.0, 5.0, 5.0), (2.0, 1.0, 1.0), (3.0, 5.0, 5.0)])
    snapshot = _snapshot(_robot_rows(0, "0") + _robot_rows(2 * S, "1", met="0"))
    results = _calc().calculate(_episode(phases, poses, snapshot), {})
    assert results["phase_outcomes"] == ["met", "pending"]
    assert results["judge_agrees"] is True
    assert results["judge_disagreements"] == []


def test_replay_disagrees_when_recorded_met_is_not_reached():
    phases = {
        "phases": [
            {
                "goto": [1.0, 1.0, 0.0],
                "tolerance_radius": 0.5,
                "tolerance_angle": 0.0,
                "hold_time": 0.0,
            }
        ],
        "conditions": [],
    }
    poses = _poses([(0.0, 5.0, 5.0), (1.0, 4.0, 4.0)])
    snapshot = _snapshot(_robot_rows(0, "0") + _robot_rows(int(1.5 * S), "", met="0"))
    results = _calc().calculate(_episode(phases, poses, snapshot), {})
    assert results["judge_agrees"] is False
    assert results["judge_disagreements"] == ["phase 0 recorded as met but not met in replay"]


def test_a_failed_phase_the_replay_does_not_meet_agrees():
    phases = {
        "phases": [
            {
                "goto": [9.0, 9.0, 0.0],
                "tolerance_radius": 0.5,
                "tolerance_angle": 0.0,
                "hold_time": 0.0,
            }
        ],
        "conditions": [],
    }
    poses = _poses([(0.0, 1.0, 1.0), (1.0, 1.0, 1.0)])
    snapshot = _snapshot(_robot_rows(0, "0") + _robot_rows(int(1.5 * S), "", failed="0"))
    results = _calc().calculate(_episode(phases, poses, snapshot), {})
    assert results["judge_agrees"] is True
    assert results["judge_disagreements"] == []


def test_a_failed_phase_the_replay_meets_is_the_contradiction():
    phases = {
        "phases": [
            {
                "goto": [1.0, 1.0, 0.0],
                "tolerance_radius": 0.5,
                "tolerance_angle": 0.0,
                "hold_time": 0.0,
            }
        ],
        "conditions": [],
    }
    poses = _poses([(0.0, 1.0, 1.0), (1.0, 1.0, 1.0)])
    snapshot = _snapshot(_robot_rows(0, "0") + _robot_rows(int(1.5 * S), "", failed="0"))
    results = _calc().calculate(_episode(phases, poses, snapshot), {})
    assert results["judge_agrees"] is False
    assert results["judge_disagreements"] == ["phase 0 recorded as failed but met in replay"]


def test_replay_takes_gesture_outcome_from_the_record():
    phases = {
        "phases": [
            {"gesture": "wave"},
            {
                "goto": [1.0, 1.0, 0.0],
                "tolerance_radius": 0.5,
                "tolerance_angle": 0.0,
                "hold_time": 0.0,
            },
        ],
        "conditions": [],
    }
    poses = _poses([(0.0, 1.0, 1.0), (1.0, 1.0, 1.0), (2.0, 1.0, 1.0)])
    snapshot = _snapshot(_robot_rows(0, "0") + _robot_rows(int(1.5 * S), "1", failed="0") + _robot_rows(int(2.5 * S), "", met="1", failed="0"))
    results = _calc().calculate(_episode(phases, poses, snapshot), {})
    assert results["phase_outcomes"] == ["failed", "met"]
    assert results["phases_failed"] == 1
    assert results["judge_agrees"] is True
    assert results["judge_disagreements"] == []


def test_replay_agrees_with_a_reach_ended_by_its_stop_condition():
    phases = {
        "phases": [
            {
                "reach": [0.3, -0.2, 0.55],
                "frame": "chest",
                "motion": "linear",
                "speed": 0.1,
                "stop": {"field": "chest.openness.drawer", "le": 0.02},
            }
        ],
        "conditions": [],
    }
    poses = _poses([(0.0, 1.0, 1.0), (1.0, 1.0, 1.0), (2.0, 1.0, 1.0)])
    chest = [
        (0, "env_0/chest", "articulated", "openness.drawer", "0.5"),
        (int(1.5 * S), "env_0/chest", "articulated", "openness.drawer", "0.01"),
    ]
    snapshot = _snapshot(_robot_rows(0, "0") + chest + _robot_rows(int(1.6 * S), "", met="0"))
    results = _calc().calculate(_episode(phases, poses, snapshot), {})
    assert results["phase_outcomes"] == ["met"]
    assert results["judge_agrees"] is True


def test_replay_skips_dropped_phases_and_counts_them_as_not_met():
    phases = {
        "phases": [
            {
                "goto": [1.0, 1.0, 0.0],
                "tolerance_radius": 0.5,
                "tolerance_angle": 0.0,
                "hold_time": 0.0,
            },
            {
                "goto": [9.0, 9.0, 0.0],
                "tolerance_radius": 0.5,
                "tolerance_angle": 0.0,
                "hold_time": 0.0,
            },
        ],
        "conditions": [],
    }
    poses = _poses([(0.0, 1.0, 1.0), (1.0, 1.0, 1.0)])
    snapshot = _snapshot(_robot_rows(0, "0") + _robot_rows(int(0.5 * S), "1", met="0") + _robot_rows(int(0.7 * S), "", met="0", dropped="1"))
    results = _calc().calculate(_episode(phases, poses, snapshot), {})
    assert results["phase_outcomes"] == ["met", "dropped"]
    assert results["goal_condition_rate"] == 0.5
    assert results["judge_agrees"] is True


@pytest.mark.parametrize(
    "phase",
    [
        {
            "goto": "kitchen",
            "pose": [1.0, 1.0, 0.0],
            "tolerance_radius": 0.5,
            "tolerance_angle": 0.0,
            "hold_time": 0.0,
            "until": "not alice in kitchen",
        },
        {
            "goto": [1.0, 1.0, 0.0],
            "tolerance_radius": 0.5,
            "tolerance_angle": 0.0,
            "hold_time": 0.0,
            "until": "not alice in kitchen",
        },
        {
            "tolerance_radius": 0.5,
            "tolerance_angle": 0.0,
            "hold_time": 0.0,
            "until": "not alice in kitchen",
        },
    ],
)
def test_replay_hold_phase_with_until_on_ped_leaving(phase):
    phases = {"phases": [phase], "conditions": []}
    poses = _poses([(0.0, 1.0, 1.0), (1.0, 1.0, 1.0), (2.0, 1.0, 1.0)])
    peds = pl.DataFrame(
        {
            "t_ns": [0, S, 2 * S],
            "ped_id": ["alice", "alice", "alice"],
            "ped_name": ["env_0/alice", "env_0/alice", "env_0/alice"],
            "x": [2.0, 2.0, 12.0],
            "y": [2.0, 2.0, 2.0],
        }
    )
    snapshot = _snapshot(_robot_rows(0, "0") + _robot_rows(int(2.2 * S), "", met="0"))
    results = _calc().calculate(_episode(phases, poses, snapshot, peds=peds), {})
    assert results["judge_agrees"] is True
    early = _snapshot(_robot_rows(0, "0") + _robot_rows(int(1.2 * S), "", met="0"))
    assert _calc().calculate(_episode(phases, poses, early, peds=peds), {})["judge_agrees"] is False


def test_replay_fails_a_reach_the_record_failed_on_the_tick_it_began():
    phases = {
        "phases": [
            {"goto": [1.0, 1.0, 0.0], "tolerance_radius": 0.5, "tolerance_angle": 0.0, "hold_time": 0.0},
            {"reach": "ready", "planning_time": 2.0},
            {"reach": "random", "planning_time": 2.0},
        ],
        "conditions": [],
    }
    poses = _poses([(0.0, 1.0, 1.0), (1.0, 1.0, 1.0), (1.1, 1.0, 1.0), (1.2, 1.0, 1.0)])
    snapshot = _snapshot(_robot_rows(0, "0") + _robot_rows(int(1.05 * S), "1", met="0") + _robot_rows(int(1.15 * S), "2", met="0", failed="1") + _robot_rows(int(1.25 * S), "", met="0", failed="1,2"))
    results = _calc().calculate(_episode(phases, poses, snapshot), {})
    assert results["phase_outcomes"] == ["met", "failed", "failed"]
    assert results["goal_condition_rate"] == pytest.approx(1 / 3)
    assert results["judge_agrees"] is True
    assert results["judge_disagreements"] == []


def test_replay_contradicts_a_failed_goto_it_meets_before_the_failure():
    phases = {
        "phases": [{"goto": [1.0, 1.0, 0.0], "tolerance_radius": 0.5, "tolerance_angle": 0.0, "hold_time": 0.0}],
        "conditions": [],
    }
    poses = _poses([(0.0, 1.0, 1.0), (1.0, 1.0, 1.0), (2.0, 1.0, 1.0)])
    snapshot = _snapshot(_robot_rows(0, "0") + _robot_rows(int(2.5 * S), "", failed="0"))
    results = _calc().calculate(_episode(phases, poses, snapshot), {})
    assert results["judge_agrees"] is False
    assert results["judge_disagreements"] == ["phase 0 recorded as failed but met in replay"]


def test_replay_scoped_condition_violation_matches_record():
    phases = {
        "phases": [
            {
                "goto": [12.0, 2.0, 0.0],
                "tolerance_radius": 0.5,
                "tolerance_angle": 0.0,
                "hold_time": 0.0,
                "conditions": [{"op": "never", "p": "robot in hallway"}],
            }
        ],
        "conditions": [
            {
                "id": "r0:0",
                "from": 0,
                "to": None,
                "op": "eventually",
                "p": "robot in kitchen",
            }
        ],
    }
    poses = _poses([(0.0, 5.0, 5.0), (1.0, 12.0, 2.0)])
    snapshot = _snapshot(_robot_rows(0, "0") + _robot_rows(int(1.5 * S), "", met="0", violated="0:0,r0:0"))
    results = _calc().calculate(_episode(phases, poses, snapshot), {})
    assert results["unsafe"] == 2
    assert results["judge_agrees"] is True
    quiet = _snapshot(_robot_rows(0, "0") + _robot_rows(int(1.5 * S), "", met="0"))
    results = _calc().calculate(_episode(phases, poses, quiet), {})
    assert results["judge_agrees"] is False
    assert "violated conditions differ" in results["judge_disagreements"][0]


def test_replay_until_on_other_robot_phase_uses_fleet_and_entities():
    phases = {
        "phases": [
            {
                "goto": [1.0, 1.0, 0.0],
                "tolerance_radius": 0.5,
                "tolerance_angle": 0.0,
                "hold_time": 0.0,
                "until": "robot_1.phase == 1",
            }
        ],
        "conditions": [],
    }
    poses = _poses([(0.0, 1.0, 1.0), (1.0, 1.0, 1.0), (2.0, 1.0, 1.0)])
    other = [
        (0, "env_0/robot_1", "robot", "phase", "0"),
        (int(1.5 * S), "env_0/robot_1", "robot", "phase", "1"),
    ]
    snapshot = _snapshot(_robot_rows(0, "0") + other + _robot_rows(int(2.1 * S), "", met="0"))
    fleet = {"robot_1": _poses([(0.0, 20.0, 20.0), (2.0, 20.0, 20.0)])}
    results = _calc().calculate(_episode(phases, poses, snapshot, fleet=fleet), {})
    assert results["judge_agrees"] is True


def test_replay_empty_without_phases_or_poses():
    calc = _calc()
    assert calc.calculate(_episode(None, _poses([(0.0, 0.0, 0.0)]), _snapshot([])), {})["phases_total"] is None
    phases = {"phases": [{"goto": [1.0, 1.0, 0.0]}], "conditions": []}
    results = calc.calculate(
        _episode(
            phases,
            pl.DataFrame({"t_ns": [], "pos_x": [], "pos_y": [], "yaw": []}),
            _snapshot(_robot_rows(0, "0")),
        ),
        {},
    )
    assert results["phases_total"] == 1 and results["judge_agrees"] is None


def test_replay_judges_a_signal_phase_at_the_recorded_end():
    phases = {
        "phases": [
            {
                "goto": [1.0, 1.0, 0.0],
                "tolerance_radius": 0.5,
                "tolerance_angle": 0.0,
                "hold_time": 0.0,
                "signal": "arrived",
            }
        ],
        "conditions": [],
    }
    poses = _poses([(0.0, 5.0, 5.0), (1.0, 1.0, 1.0), (2.0, 1.0, 1.0)])
    snapshot = _snapshot(_robot_rows(0, "0") + _robot_rows(int(1.5 * S), "", met="0"))
    assert _calc().calculate(_episode(phases, poses, snapshot), {})["judge_agrees"] is True
    misfired = _snapshot(_robot_rows(0, "0") + _robot_rows(int(0.5 * S), "", failed="0"))
    results = _calc().calculate(_episode(phases, poses, misfired), {})
    assert results["phase_outcomes"] == ["failed"]
    assert results["judge_agrees"] is True
    wrong = _snapshot(_robot_rows(0, "0") + _robot_rows(int(0.5 * S), "", met="0"))
    results = _calc().calculate(_episode(phases, poses, wrong), {})
    assert results["judge_disagreements"] == ["phase 0 recorded as met but signaled arrived 5.66 m from goal in replay"]


def test_replay_zones_cover_doors_and_elevator_cabins():
    from arena_simulation_setup.shared import Door, Elevator
    from arena_simulation_setup.shared.judge import PhaseMonitor, Sample
    from arena_simulation_setup.shared.task import TaskPhase
    from arena_simulation_setup.tree.World import Level, Zone
    from arena_simulation_setup.utils.geometry import Position

    from arena_evaluation.processing.metrics.ecological.condition_metrics import (
        judge_zone_geometry,
    )

    hall = Zone(
        name="hall",
        polygon=[Position(0, 0), Position(20, 0), Position(20, 10), Position(0, 10)],
    )
    level = Level(
        zones=[hall],
        doors=[Door(name="front", start=Position(0, 4), end=Position(0, 6))],
        elevators=[
            Elevator(name="lift_a", position=Position(5, 5, 0.0), destinations=["lift_b"]),
            Elevator(name="lift_b", position=Position(15, 5, 0.0), destinations=["lift_a"]),
        ],
    )
    polygons = {zone.name: zone.polygon for zone in judge_zone_geometry(level)}
    assert set(polygons) == {"hall", "front", "lift_a", "lift_b"}

    monitor = PhaseMonitor(
        TaskPhase.parse(
            {
                "goto": "lift_a",
                "pose": [4.5, 5.0, 0.0],
                "until": "robot in lift_b",
                "hold_time": 0.0,
            }
        ),
        "robot",
    )

    def at(t, x, y):
        return Sample(t=t, robots={"robot": (x, y, 0.0)})

    assert monitor.step(at(0.0, 2.0, 5.0), polygons) is False
    assert monitor.step(at(1.0, 5.0, 5.0), polygons) is False
    assert monitor.step(at(2.0, 15.0, 5.0), polygons) is True


def test_replay_sees_until_needs_line_of_sight_through_the_world_walls():
    phases = {
        "phases": [
            {
                "tolerance_radius": 0.5,
                "tolerance_angle": 0.0,
                "hold_time": 0.0,
                "until": "robot sees alice within 12",
            }
        ],
        "conditions": [],
    }
    poses = _poses([(0.0, 2.0, 1.0), (1.0, 2.0, 1.0), (2.0, 2.0, 1.0), (3.0, 2.0, 1.0)])
    peds = pl.DataFrame(
        {
            "t_ns": [0, S, 2 * S, 3 * S],
            "ped_id": ["1", "1", "1", "1"],
            "ped_name": ["env_0/alice", "env_0/alice", "env_0/alice", "env_0/alice"],
            "x": [8.0, 8.0, 8.0, 8.0],
            "y": [9.0, 9.0, 1.0, 1.0],
        }
    )
    late = _snapshot(_robot_rows(0, "0") + _robot_rows(int(2.2 * S), "", met="0"))
    assert _calc(walls=_walled_room()).calculate(_episode(phases, poses, late, peds=peds), {})["judge_agrees"] is True
    early = _snapshot(_robot_rows(0, "0") + _robot_rows(int(1.2 * S), "", met="0"))
    assert _calc(walls=_walled_room()).calculate(_episode(phases, poses, early, peds=peds), {})["judge_agrees"] is False
    assert _calc().calculate(_episode(phases, poses, late, peds=peds), {})["judge_disagreements"] == ["phase 0 recorded as met but not met in replay"]


def test_replay_plays_until_reads_the_recorded_gestures():
    phases = {
        "phases": [
            {
                "tolerance_radius": 0.5,
                "tolerance_angle": 0.0,
                "hold_time": 0.0,
                "until": "alice plays beckon",
            }
        ],
        "conditions": [],
    }
    poses = _poses([(0.0, 1.0, 1.0), (1.0, 1.0, 1.0), (2.0, 1.0, 1.0), (3.0, 1.0, 1.0)])
    peds = pl.DataFrame(
        {
            "t_ns": [0, 0, S, S, 2 * S, 2 * S, 3 * S, 3 * S],
            "ped_id": ["1", "2", "1", "2", "1", "2", "1", "2"],
            "ped_name": [
                "env_0/alice",
                "env_0/bob",
                "env_0/alice",
                "env_0/bob",
                "env_0/alice",
                "env_0/bob",
                "env_0/alice",
                "env_0/bob",
            ],
            "x": [2.0, 3.0, 2.0, 3.0, 2.0, 3.0, 2.0, 3.0],
            "y": [2.0, 3.0, 2.0, 3.0, 2.0, 3.0, 2.0, 3.0],
        }
    )
    gestures = _gestures([(0.0, 2, "wave"), (2.0, 1, "beckon"), (2.0, 1, "gaze")])
    late = _snapshot(_robot_rows(0, "0") + _robot_rows(int(2.2 * S), "", met="0"))
    assert _calc().calculate(_episode(phases, poses, late, peds=peds, gestures=gestures), {})["judge_agrees"] is True
    early = _snapshot(_robot_rows(0, "0") + _robot_rows(int(1.2 * S), "", met="0"))
    assert _calc().calculate(_episode(phases, poses, early, peds=peds, gestures=gestures), {})["judge_agrees"] is False
    assert _calc().calculate(_episode(phases, poses, late, peds=peds), {})["judge_disagreements"] == ["phase 0 recorded as met but not met in replay"]
    pending = _snapshot(_robot_rows(0, "0"))
    assert _calc().calculate(_episode(phases, poses, pending, peds=peds, gestures=gestures.clear()), {})["judge_agrees"] is True


def test_replay_of_a_recorded_loop_expansion_skips_the_dropped_iteration():
    patrol = [
        {
            "goto": [1.0, 1.0, 0.0],
            "tolerance_radius": 0.5,
            "tolerance_angle": 0.0,
            "hold_time": 0.0,
        },
        {
            "goto": [12.0, 2.0, 0.0],
            "tolerance_radius": 0.5,
            "tolerance_angle": 0.0,
            "hold_time": 0.0,
        },
    ]
    phases = {
        "phases": patrol
        + patrol
        + [
            {
                "goto": [5.0, 5.0, 0.0],
                "tolerance_radius": 0.5,
                "tolerance_angle": 0.0,
                "hold_time": 0.0,
            }
        ],
        "conditions": [],
    }
    poses = _poses(
        [
            (0.0, 5.0, 5.0),
            (1.0, 1.0, 1.0),
            (2.0, 12.0, 2.0),
            (3.0, 1.0, 1.0),
            (4.0, 6.0, 2.0),
            (5.0, 5.0, 5.0),
        ]
    )
    snapshot = _snapshot(_robot_rows(0, "0") + _robot_rows(int(1.5 * S), "1", met="0") + _robot_rows(int(2.5 * S), "2", met="0,1") + _robot_rows(int(3.5 * S), "3", met="0,1,2") + _robot_rows(int(4.5 * S), "4", met="0,1,2", dropped="3") + _robot_rows(int(5.5 * S), "", met="0,1,2,4", dropped="3"))
    results = _calc().calculate(_episode(phases, poses, snapshot), {})
    assert results["phase_outcomes"] == ["met", "met", "met", "dropped", "met"]
    assert results["goal_condition_rate"] == 0.8
    assert results["judge_agrees"] is True


def test_replay_judges_a_structured_family_until_with_its_hold():
    phases = {
        "phases": [
            {
                "goto": [1.0, 1.0, 0.0],
                "tolerance_radius": 0.5,
                "tolerance_angle": 0.0,
                "hold_time": 0.0,
                "until": {"some": "drawer.openness", "ge": 0.5, "for": 1},
            }
        ],
        "conditions": [],
    }
    poses = _poses([(0.0, 1.0, 1.0), (1.0, 1.0, 1.0), (2.0, 1.0, 1.0), (3.0, 1.0, 1.0)])
    drawer = [
        (0, "env_0/drawer", "articulated", "openness.left", "0.1"),
        (0, "env_0/drawer", "articulated", "openness.right", "0.0"),
        (int(1.5 * S), "env_0/drawer", "articulated", "openness.left", "0.9"),
    ]
    held = _snapshot(_robot_rows(0, "0") + drawer + _robot_rows(int(3.5 * S), "", met="0"))
    assert _calc().calculate(_episode(phases, poses, held), {})["judge_agrees"] is True
    early = _snapshot(_robot_rows(0, "0") + drawer + _robot_rows(int(2.1 * S), "", met="0"))
    results = _calc().calculate(_episode(phases, poses, early), {})
    assert results["judge_agrees"] is False
    assert results["judge_disagreements"] == ["phase 0 recorded as met but not met in replay"]


def _holding_rows(t, held):
    return [(t, "env_0/jackal_0", "robot", "holding", held)]


_CLOSE_ON_CUP = {"phases": [{"grasp": "close", "object": "cup_1"}], "conditions": []}


def test_replay_meets_a_close_on_an_object_the_record_shows_held():
    poses = _poses([(0.0, 1.0, 1.0), (1.0, 1.0, 1.0), (2.0, 1.0, 1.0)])
    snapshot = _snapshot(_robot_rows(0, "0") + _holding_rows(0, "") + _holding_rows(S, "cup_1") + _robot_rows(2 * S, "", met="0"))
    results = _calc().calculate(_episode(_CLOSE_ON_CUP, poses, snapshot), {})
    assert results["phase_outcomes"] == ["met"]
    assert results["judge_agrees"] is True


def test_replay_rejects_a_close_on_an_object_the_record_never_shows_held():
    poses = _poses([(0.0, 1.0, 1.0), (1.0, 1.0, 1.0), (2.0, 1.0, 1.0)])
    snapshot = _snapshot(_robot_rows(0, "0") + _holding_rows(0, "") + _robot_rows(2 * S, "", met="0"))
    results = _calc().calculate(_episode(_CLOSE_ON_CUP, poses, snapshot), {})
    assert results["judge_agrees"] is False
    assert results["judge_disagreements"] == ["phase 0 recorded as met but not met in replay"]


def test_replay_accepts_a_close_on_an_object_when_the_record_never_measured_holding():
    poses = _poses([(0.0, 1.0, 1.0), (1.0, 1.0, 1.0), (2.0, 1.0, 1.0)])
    snapshot = _snapshot(_robot_rows(0, "0") + _robot_rows(2 * S, "", met="0"))
    results = _calc().calculate(_episode(_CLOSE_ON_CUP, poses, snapshot), {})
    assert results["judge_agrees"] is True


def _height_episode(heights, met, failed):
    """A robot standing on its goal at one base height per half second."""
    phases = {"phases": [{"goto": [1.0, 1.0, 0.0], "tolerance_radius": 0.5, "tolerance_angle": 0.0, "hold_time": 0.0}], "conditions": []}
    poses = _poses([(i / 2, 1.0, 1.0) for i in range(len(heights))]).with_columns(stamp_ns=pl.col("t_ns"), pos_z=pl.Series(heights, dtype=pl.Float64))
    return _episode(phases, poses, _snapshot(_robot_rows(0, "0") + _robot_rows(len(heights) * S // 2, "", met=met, failed=failed)))


def test_replay_fails_a_robot_under_its_floor_at_the_goal():
    from arena_simulation_setup.tree.World import Level, World

    calc = _calc()
    loaded_worlds["synthetic_task"] = LoadedWorld(world=World.from_levels(Level()), origins={"0": (0.0, 0.0)}, flattened=Level())
    fallen = [-2.94] * 4
    assert calc.calculate(_height_episode(fallen, met="", failed="0"), {})["judge_agrees"] is True
    results = calc.calculate(_height_episode(fallen, met="0", failed=""), {})
    assert results["judge_agrees"] is False
    assert results["judge_disagreements"] == ["phase 0 recorded as met but robot fell through the floor, 2.94 m below it in replay"]


def test_replay_meets_a_goal_on_the_floor_with_and_without_recorded_heights():
    for heights in ([0.06] * 4, [0.0] * 4, [None] * 4):
        assert _calc().calculate(_height_episode(heights, met="0", failed=""), {})["judge_agrees"] is True
    episode = _height_episode([0.0] * 4, met="0", failed="")
    episode.topics["robot_task_pose"] = episode.topics["robot_task_pose"].drop("pos_z")
    assert _calc().calculate(episode, {})["judge_agrees"] is True


def test_replay_times_a_fall_by_the_stamp_the_judge_used():
    from arena_simulation_setup.tree.World import Level, World

    calc = _calc()
    loaded_worlds["synthetic_task"] = LoadedWorld(world=World.from_levels(Level()), origins={"0": (0.0, 0.0)}, flattened=Level())
    episode = _height_episode([-2.94] * 4, met="", failed="")
    episode.topics["robot_task_pose"] = episode.topics["robot_task_pose"].with_columns(t_ns=pl.col("t_ns") // 10)
    assert calc.calculate(episode, {})["judge_disagreements"] == ["phase 0 still pending in the record but robot fell through the floor, 2.94 m below it in replay"]
