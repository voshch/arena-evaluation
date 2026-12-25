import dataclasses
import os

import numpy as np
import pytest
from robot_params_factory import make_robot_params

pytest.importorskip("polars")
pytest.importorskip("arena_simulation_setup.shared.conditions")

import polars as pl

from arena_simulation_setup.shared.conditions import parse_atom
from arena_simulation_setup.shared.judge import operator_verdict

from arena_evaluation.processing.metrics.common.events import (
    reconstruct_events as _reconstruct_events,
)
from arena_evaluation.processing.metrics.common.zones import (
    ZoneGeometry as _ZoneGeometry,
)
from arena_evaluation.processing.metrics.common.caching import (
    world_cache,
)
from arena_evaluation.processing.metrics.ecological.condition_metrics import (
    ConditionComplianceCalculator,
    _EvalContext,
    _entity_roster,
    _node_series,
    _ped_roster,
    _wall_cache,
    clips_on_axis,
    robot_holding_series,
)
from arena_evaluation.processing.pedestrian_frames import frames_of
from arena_evaluation.storage.schemas import AlignedEpisodeBundle, RunMetadata
from snapshot_rows import snapshot_frame
from arena_evaluation.processing.metrics.ecological.condition_metrics import _resample_fleet
from arena_evaluation.processing.metrics.ecological.condition_metrics import _clause_verdict
from arena_simulation_setup.shared.conditions import parse_node
from arena_evaluation.processing.metrics.ecological.condition_metrics import load_wall_grid
from arena_evaluation.processing.metrics.common.caching import loaded_worlds
from arena_evaluation.processing.metrics.ecological.condition_metrics import load_zone_geometry
from arena_evaluation.processing.metrics.base import Direction
from arena_evaluation.processing.metrics.common.context import value_at
from arena_evaluation.processing.metrics.common.rosters import strip_env


def _calc():
    return ConditionComplianceCalculator(make_robot_params(robot_radius=0.2, laser_min_range=0.0, laser_max_range=10.0))


def _start_pos(data):
    if data is not None and "x" in data.columns and len(data) > 0:
        return [data["x"][0], data["y"][0], data["yaw"][0]]
    return []


def _episode(data, semantic_snapshot=None, conditions=None):
    return AlignedEpisodeBundle(
        episode_id=1,
        data=data,
        start_pos=_start_pos(data),
        goal_pos=[],
        semantic_snapshot=semantic_snapshot,
        conditions=conditions,
    )


def _square(name):
    import shapely

    return _ZoneGeometry(
        name=name,
        polygon=shapely.Polygon([(0, 0), (0, 4), (4, 4), (4, 0)]),
        max_speed=None,
        quiet=False,
        restricted=False,
    )


def _ctx(t_ns, pos_x=None, pos_y=None, snapshot=None, data=None, peds=None, zones=None):
    n = len(t_ns)
    time_arr = np.asarray(t_ns, dtype=np.int64)
    pos_x = np.zeros(n) if pos_x is None else np.asarray(pos_x, dtype=float)
    pos_y = np.zeros(n) if pos_y is None else np.asarray(pos_y, dtype=float)
    zones = zones or []
    data_df = data if data is not None else pl.DataFrame({"t_ns": list(t_ns)})
    peds_df = peds
    if peds_df is None and data is not None and "ped_name" in data.columns:
        peds_df = data
    peds_frames = frames_of(peds_df) if peds_df is not None and len(peds_df) > 0 else []
    peds_times = np.array([int(frame["t_ns"][0]) for frame in peds_frames], dtype=np.int64)
    return _EvalContext(
        events=_reconstruct_events(snapshot),
        t_ns=time_arr,
        pos_x=pos_x,
        pos_y=pos_y,
        data=data_df,
        zones_by_name={z.name: z for z in zones},
        entity_roster=_entity_roster(snapshot),
        ped_roster=_ped_roster(peds_df),
        peds_frames=peds_frames,
        peds_times=peds_times,
    )


def test_strip_env_removes_only_leading_env_segment():
    assert strip_env("env_0/ward_a_door") == "ward_a_door"
    assert strip_env("env_12/ward_a_door/0") == "ward_a_door/0"
    assert strip_env("blocker_1") == "blocker_1"


def test_value_at_holds_seed_value_before_and_after_first_recorded_time():
    times = np.array([2_000_000_000, 4_000_000_000])
    values = ["open", "closed"]
    assert value_at(times, values, 0) == "open"
    assert value_at(times, values, 2_000_000_000) == "open"
    assert value_at(times, values, 5_000_000_000) == "closed"


@pytest.mark.parametrize(
    ("operator", "samples", "verdict"),
    [
        ("always", [True, True], True),
        ("always", [True, False], False),
        ("never", [False, False], True),
        ("never", [False, True], False),
        ("eventually", [False, True], True),
        ("eventually", [False, False], False),
    ],
)
def test_unary_operator_verdicts(operator, samples, verdict):
    assert operator_verdict(operator, np.array(samples), True, None, False) is verdict


def test_unary_operator_unknown_when_atom_unresolvable():
    assert operator_verdict("always", None, False, None, False) is None
    assert operator_verdict("never", None, False, None, False) is None
    assert operator_verdict("eventually", None, False, None, False) is None


@pytest.mark.parametrize(
    ("operator", "p", "q", "verdict"),
    [
        pytest.param(
            "before",
            [False, True, False],
            [False, False, True],
            True,
            id="before_p_first",
        ),
        pytest.param("before", [False, True], [False, False], True, id="before_q_never_occurs"),
        pytest.param("before", [False, False], [True, True], False, id="before_p_never_occurs"),
        pytest.param(
            "before",
            [False, True, False],
            [False, True, False],
            False,
            id="before_simultaneous_first_sample",
        ),
        pytest.param(
            "never_during",
            [True, False, False],
            [False, False, True],
            True,
            id="never_during_no_cooccurrence",
        ),
        pytest.param(
            "never_during",
            [False, True, False],
            [False, True, False],
            False,
            id="never_during_cooccurrence",
        ),
    ],
)
def test_binary_operator_verdicts(operator, p, q, verdict):
    assert operator_verdict(operator, np.array(p), True, np.array(q), True) is verdict


def test_before_unknown_when_either_atom_unresolvable():
    p = np.array([True, False])
    assert operator_verdict("before", p, True, None, False) is None
    assert operator_verdict("before", None, False, p, True) is None


def test_never_during_unknown_when_atom_unresolvable():
    p = np.array([True, False])
    assert operator_verdict("never_during", p, True, None, False) is None


def test_entity_atom_true_after_recorded_change():
    snapshot = snapshot_frame(
        [
            (0, "env_0/door_1", "door", "open", "predicate", False),
            (2_000_000_000, "env_0/door_1", "door", "open", "predicate", True),
        ]
    )
    ctx = _ctx([0, 1_000_000_000, 3_000_000_000], snapshot=snapshot)
    series, ok = _node_series(parse_atom("door_1.open == true"), ctx)

    assert ok is True
    assert list(series) == [False, False, True]


def test_entity_atom_holds_seed_value_when_never_changed():
    snapshot = snapshot_frame(
        [
            (0, "env_0/door_1", "door", "open", "predicate", False),
        ]
    )
    ctx = _ctx([0, 2_000_000_000], snapshot=snapshot)
    series, ok = _node_series(parse_atom("door_1.open == false"), ctx)

    assert ok is True
    assert list(series) == [True, True]


def test_entity_atom_unresolvable_unknown_entity():
    snapshot = snapshot_frame(
        [
            (1_000_000_000, "env_0/door_1", "door", "state", "discrete", "open"),
        ]
    )
    ctx = _ctx([0, 2_000_000_000], snapshot=snapshot)
    series, ok = _node_series(parse_atom("ghost.open == true"), ctx)

    assert series is None
    assert ok is False


def test_entity_atom_unresolvable_field_not_registered():
    snapshot = snapshot_frame(
        [
            (1_000_000_000, "env_0/door_1", "door", "state", "discrete", "open"),
        ]
    )
    ctx = _ctx([0, 2_000_000_000], snapshot=snapshot)
    series, ok = _node_series(parse_atom("door_1.nonsense == x"), ctx)

    assert series is None
    assert ok is False


def test_entity_roster_drops_ambiguous_bare_names():
    snapshot = snapshot_frame(
        [
            (0, "env_0/door_1", "door", "state", "discrete", "open"),
            (0, "env_1/door_1", "door", "state", "discrete", "open"),
        ]
    )
    roster = _entity_roster(snapshot)

    assert "door_1" not in roster


def test_entity_atom_resolves_multi_kind_entity_and_drops_env_duplicate():
    snapshot = snapshot_frame(
        [
            (0, "env_0/main_door/0", "door", "open", "predicate", False),
            (2_000_000_000, "env_0/main_door/0", "door", "open", "predicate", True),
            (0, "env_0/main_door/0", "gate", "locked", "predicate", True),
            (2_000_000_000, "env_0/main_door/0", "gate", "locked", "predicate", False),
            (0, "env_0/x/0", "door", "open", "predicate", True),
            (0, "env_1/x/0", "door", "open", "predicate", True),
        ]
    )
    ctx = _ctx([0, 3_000_000_000], snapshot=snapshot)

    open_series, open_ok = _node_series(parse_atom("main_door/0.open == true"), ctx)
    locked_series, locked_ok = _node_series(parse_atom("main_door/0.locked == false"), ctx)
    dup_series, dup_ok = _node_series(parse_atom("x/0.open == true"), ctx)

    assert open_ok is True and list(open_series) == [False, True]
    assert locked_ok is True and list(locked_series) == [False, True]
    assert dup_series is None and dup_ok is False


def test_entity_atom_resolves_a_world_entity_without_its_level_suffix():
    snapshot = snapshot_frame(
        [
            (0, "env_0/ward/0", "zone", "quiet", "predicate", True),
            (2_000_000_000, "env_0/ward/0", "zone", "quiet", "predicate", False),
            (0, "env_0/lift/0", "elevator", "open", "predicate", True),
            (0, "env_0/lift/1", "elevator", "open", "predicate", True),
            (0, "env_0/jackal", "robot", "phase", "discrete", "0"),
            (0, "env_0/jackal/0", "door", "open", "predicate", True),
        ]
    )
    ctx = _ctx([0, 3_000_000_000], snapshot=snapshot)

    quiet_series, quiet_ok = _node_series(parse_atom("ward.quiet == false"), ctx)
    lift_series, lift_ok = _node_series(parse_atom("lift.open == true"), ctx)

    assert quiet_ok is True and list(quiet_series) == [False, True]
    assert lift_series is None and lift_ok is False
    assert _entity_roster(snapshot)["jackal"] == "env_0/jackal"


def test_entity_roster_names_a_world_object_without_its_world_prefix_unless_taken():
    snapshot = snapshot_frame(
        [
            (
                0,
                "env_0/world_wardrobe",
                "articulated",
                "openness.door",
                "continuous",
                0.0,
            ),
            (0, "env_0/world_table", "articulated", "openness.leaf", "continuous", 0.0),
            (0, "env_0/table", "articulated", "openness.leaf", "continuous", 1.0),
        ]
    )
    roster = _entity_roster(snapshot)

    assert roster["wardrobe"] == "env_0/world_wardrobe"
    assert roster["world_wardrobe"] == "env_0/world_wardrobe"
    assert roster["table"] == "env_0/table"


def test_robot_zone_membership_inside_and_outside():
    ctx = _ctx(
        [0, 1_000_000_000],
        pos_x=[1.0, 10.0],
        pos_y=[1.0, 10.0],
        zones=[_square("lobby")],
    )
    series, ok = _node_series(parse_atom("robot in lobby"), ctx)

    assert ok is True
    assert list(series) == [True, False]


def test_robot_zone_unresolvable_when_zone_not_annotated():
    ctx = _ctx([0, 1_000_000_000], pos_x=[1.0, 1.0], pos_y=[1.0, 1.0], zones=[_square("lobby")])
    series, ok = _node_series(parse_atom("robot in pharmacy"), ctx)

    assert series is None
    assert ok is False


def test_robot_zone_unresolvable_without_pose_anchor():
    ctx = _ctx([0, 1_000_000_000], pos_x=[1.0, 1.0], pos_y=[1.0, 1.0], zones=[_square("lobby")])
    ctx = dataclasses.replace(ctx, pose_valid=False)
    series, ok = _node_series(parse_atom("robot in lobby"), ctx)

    assert series is None
    assert ok is False

    ped_data = _ped_data([0, 1_000_000_000], [["walker"], ["walker"]], [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
    ctx = _ctx([0, 1_000_000_000], data=ped_data, zones=[_square("lobby")])
    ctx = dataclasses.replace(ctx, pose_valid=False)
    series, ok = _node_series(parse_atom("walker in lobby"), ctx)

    assert ok is True
    assert list(series) == [True, True]


def _ped_data(t_ns, names, positions):
    rows = []
    for t, n_list, p_list in zip(t_ns, names, positions):
        pts = []
        if p_list and isinstance(p_list[0], (list, tuple)):
            pts = [(p[0], p[1]) for p in p_list]
        elif p_list:
            for j in range(0, len(p_list), 3):
                if j + 1 < len(p_list):
                    pts.append((p_list[j], p_list[j + 1]))
        for idx, (name, (x, y)) in enumerate(zip(n_list, pts)):
            rows.append(
                {
                    "t_ns": int(t),
                    "ped_id": f"ped_{idx}",
                    "ped_name": str(name),
                    "x": float(x),
                    "y": float(y),
                }
            )
    if rows:
        return pl.DataFrame(
            rows,
            schema={
                "t_ns": pl.Int64,
                "ped_id": pl.Utf8,
                "ped_name": pl.Utf8,
                "x": pl.Float64,
                "y": pl.Float64,
            },
        )
    return pl.DataFrame(
        schema={
            "t_ns": pl.Int64,
            "ped_id": pl.Utf8,
            "ped_name": pl.Utf8,
            "x": pl.Float64,
            "y": pl.Float64,
        }
    )


def test_ped_zone_zero_order_hold_and_before_first_sample_false():
    data = _ped_data(
        [0, 1_000_000_000, 2_000_000_000],
        [[], ["env_0/blocker_1"], ["env_0/blocker_1"]],
        [[], [1.0, 1.0, 0.0], [10.0, 10.0, 0.0]],
    )
    ctx = _ctx([0, 1_000_000_000, 2_000_000_000], data=data, zones=[_square("lobby")])
    series, ok = _node_series(parse_atom("blocker_1 in lobby"), ctx)

    assert ok is True
    assert list(series) == [False, True, False]


def test_ped_zone_resolves_level_suffixed_names_by_authored_name():
    data = _ped_data(
        [0, 1_000_000_000],
        [
            ["env_1/queuer_1/0", "env_1/queuer_2/0"],
            ["env_1/queuer_1/0", "env_1/queuer_2/0"],
        ],
        [[10.0, 10.0, 0.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 10.0, 10.0, 0.0]],
    )
    ctx = _ctx([0, 1_000_000_000], data=data, zones=[_square("lobby")])

    assert _ped_roster(data) == {
        "queuer_1/0": "env_1/queuer_1/0",
        "queuer_1": "env_1/queuer_1/0",
        "queuer_2/0": "env_1/queuer_2/0",
        "queuer_2": "env_1/queuer_2/0",
    }
    series, ok = _node_series(parse_atom("queuer_1 in lobby"), ctx)
    assert ok is True
    assert list(series) == [False, True]


def test_ped_roster_drops_authored_names_shared_across_levels():
    data = _ped_data([0], [["env_0/rider/0", "env_0/rider/1"]], [[1.0, 1.0, 0.0, 2.0, 2.0, 0.0]])
    assert _ped_roster(data) == {"rider/0": "env_0/rider/0", "rider/1": "env_0/rider/1"}


def test_ped_zone_unresolvable_when_ped_not_recorded():
    data = _ped_data(
        [0, 1_000_000_000],
        [["env_0/blocker_1"], ["env_0/blocker_1"]],
        [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
    )
    ctx = _ctx([0, 1_000_000_000], data=data, zones=[_square("lobby")])
    series, ok = _node_series(parse_atom("intruder in lobby"), ctx)

    assert series is None
    assert ok is False


def test_ped_zone_unresolvable_without_pedestrian_rows():
    data = pl.DataFrame({"t_ns": [], "ped_name": []}, schema={"t_ns": pl.Int64, "ped_name": pl.String})
    ctx = _ctx([0, 1_000_000_000], data=data, zones=[_square("lobby")])

    assert _ped_roster(data) == {}
    series, ok = _node_series(parse_atom("blocker_1 in lobby"), ctx)

    assert series is None
    assert ok is False


def test_node_series_dispatches_membership_and_entity():
    snapshot = snapshot_frame(
        [
            (0, "env_0/door_1", "door", "open", "predicate", False),
            (2_000_000_000, "env_0/door_1", "door", "open", "predicate", True),
        ]
    )
    ctx = _ctx(
        [0, 3_000_000_000],
        pos_x=[1.0, 1.0],
        pos_y=[1.0, 1.0],
        snapshot=snapshot,
        zones=[_square("lobby")],
    )

    robot_series, robot_ok = _node_series(parse_atom("robot in lobby"), ctx)
    entity_series, entity_ok = _node_series(parse_atom("door_1.open == true"), ctx)

    assert robot_ok is True and list(robot_series) == [True, True]
    assert entity_ok is True and list(entity_series) == [False, True]


def test_clause_verdict_scores_valid_clause():
    ctx = _ctx(
        [0, 1_000_000_000],
        pos_x=[1.0, 10.0],
        pos_y=[1.0, 10.0],
        zones=[_square("lobby")],
    )

    assert _clause_verdict({"op": "eventually", "p": "robot in lobby"}, ctx) is True
    assert _clause_verdict({"op": "always", "p": "robot in lobby"}, ctx) is False


def test_clause_verdict_unknown_on_malformed_dict():
    ctx = _ctx([0, 1_000_000_000], zones=[_square("lobby")])

    assert _clause_verdict({"op": "bogus", "p": "robot in lobby"}, ctx) is None
    assert _clause_verdict({"op": "before", "p": "robot in lobby"}, ctx) is None
    assert _clause_verdict({"op": "always", "p": "not an atom"}, ctx) is None
    assert _clause_verdict({"p": "robot in lobby"}, ctx) is None


def test_condition_outputs_declare_their_better_side():
    assert ConditionComplianceCalculator.DIRECTIONS == {
        "condition_success": Direction.HIGHER,
        "clauses_passed": Direction.HIGHER,
        "clauses_failed": Direction.LOWER,
        "clauses_unknown": Direction.LOWER,
    }
    assert "clauses_total" not in ConditionComplianceCalculator.DIRECTIONS
    assert set(ConditionComplianceCalculator.PRIMARY_OUTPUTS) <= set(ConditionComplianceCalculator.DIRECTIONS)


def test_calculate_all_none_without_conditions():
    calc = _calc()
    data = pl.DataFrame(
        {
            "t_ns": [0, 1_000_000_000],
            "x": [0.0, 0.0],
            "y": [0.0, 0.0],
            "yaw": [0.0, 0.0],
        }
    )

    results = calc.calculate(_episode(data, conditions=None), {})

    assert all(v is None for v in results.values())
    assert set(results) == set(calc.output_keys())


def test_calculate_all_none_when_world_absent():
    calc = _calc()
    data = pl.DataFrame(
        {
            "t_ns": [0, 1_000_000_000],
            "x": [0.0, 0.0],
            "y": [0.0, 0.0],
            "yaw": [0.0, 0.0],
        }
    )
    conditions = [{"op": "never", "p": "robot in pharmacy"}]

    results = calc.calculate(_episode(data, conditions=conditions), {})

    assert all(v is None for v in results.values())


def test_calculate_false_dominates_unknown():
    calc = _calc()
    calc.world = "synthetic_conditions"
    world_cache["synthetic_conditions"] = [_square("pharmacy")]
    _wall_cache[("synthetic_conditions", None)] = None

    data = pl.DataFrame(
        {
            "t_ns": [0, 1_000_000_000],
            "x": [1.0, 1.0],
            "y": [1.0, 1.0],
            "yaw": [0.0, 0.0],
        }
    )
    conditions = [
        {"op": "never", "p": "robot in pharmacy"},
        {"op": "eventually", "p": "robot in ghost_zone"},
    ]

    results = calc.calculate(_episode(data, conditions=conditions), {})

    assert results["condition_success"] is False
    assert results["clauses_total"] == 2
    assert results["clauses_failed"] == 1
    assert results["clauses_unknown"] == 1
    assert results["clauses_passed"] == 0


def test_calculate_unknown_when_only_unknown_and_true():
    calc = _calc()
    calc.world = "synthetic_conditions2"
    world_cache["synthetic_conditions2"] = [_square("pharmacy")]
    _wall_cache[("synthetic_conditions2", None)] = None

    data = pl.DataFrame(
        {
            "t_ns": [0, 1_000_000_000],
            "x": [10.0, 10.0],
            "y": [10.0, 10.0],
            "yaw": [0.0, 0.0],
        }
    )
    conditions = [
        {"op": "never", "p": "robot in pharmacy"},
        {"op": "eventually", "p": "robot in ghost_zone"},
    ]

    results = calc.calculate(_episode(data, conditions=conditions), {})

    assert results["condition_success"] is None
    assert results["clauses_passed"] == 1
    assert results["clauses_unknown"] == 1
    assert results["clauses_failed"] == 0


def test_calculate_success_when_all_true():
    calc = _calc()
    calc.world = "synthetic_conditions3"
    world_cache["synthetic_conditions3"] = [_square("pharmacy")]
    _wall_cache[("synthetic_conditions3", None)] = None

    data = pl.DataFrame(
        {
            "t_ns": [0, 1_000_000_000],
            "x": [10.0, 10.0],
            "y": [10.0, 10.0],
            "yaw": [0.0, 0.0],
        }
    )
    conditions = [{"op": "never", "p": "robot in pharmacy"}]

    results = calc.calculate(_episode(data, conditions=conditions), {})

    assert results["condition_success"] is True
    assert results["clauses_passed"] == 1
    assert results["clauses_total"] == 1

    assert set(results) == set(calc.output_keys())


def test_recorded_occluder_height_changes_sees_replay(tmp_path):
    world = "follow_occluder_replay"
    world_dir = tmp_path / "worlds" / world
    world_dir.mkdir(parents=True)
    (world_dir / "world.yaml").write_text(
        """\
format: arena-world/2
levels:
- id: '0'
  zones:
  - {name: room, polygon: [[0, 0], [4, 0], [4, 4], [0, 4]]}
  objects:
  - name: furniture
    model: unused
    pose: [2, 2]
    extra: {bbox: [[-0.2, 0.2], [-0.8, 0.8], [0, 1.8]]}
"""
    )
    calc = _calc()
    calc.world = world
    data = pl.DataFrame({"t_ns": [0], "x": [1.0], "y": [2.0], "yaw": [0.0]})
    episode = _episode(data, conditions=[{"op": "always", "p": "robot sees nurse within 12"}])
    episode.topics = {"pedestrian_arena_peds": _ped_data([0], [["env_0/nurse"]], [[[3.0, 2.0]]])}
    episode.run = RunMetadata(
        benchmark_id="test",
        planner="nav2",
        map=world,
        stage="test",
        recording_started_at="",
        python_version="",
        ros_distro="",
        modes={"robots": ["scenario"], "obstacles": ["random"]},
        params={},
    )
    previous = os.environ.get("ARENA_ASSETS_DIR_LOCAL")
    os.environ["ARENA_ASSETS_DIR_LOCAL"] = str(tmp_path)
    try:
        assert calc.calculate(episode, {})["condition_success"] is True
        episode.run.params["task.scenario.sees.occluder_height"] = 1.5
        assert calc.calculate(episode, {})["condition_success"] is False
        episode.run.params["task.scenario.sees.occluder_height"] = -1.0
        assert calc.calculate(episode, {})["condition_success"] is True
        assert (world, None) in _wall_cache and (world, 1.5) in _wall_cache
    finally:
        if previous is None:
            del os.environ["ARENA_ASSETS_DIR_LOCAL"]
        else:
            os.environ["ARENA_ASSETS_DIR_LOCAL"] = previous


def _gestures(rows):
    return pl.DataFrame(
        {
            "t_ns": [t for t, _, _ in rows],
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


def test_clips_on_axis_holds_the_peds_message_and_names_every_pedestrian_in_it():
    peds = pl.DataFrame(
        {
            "t_ns": [1_000_000_000, 1_000_000_000, 3_000_000_000],
            "ped_name": ["env_0/alice", "env_0/bob", "env_0/alice"],
            "ped_id": ["1", "2", "1"],
            "x": [1.0, 2.0, 1.0],
            "y": [1.0, 2.0, 1.0],
        }
    )
    gestures = _gestures(
        [
            (1_000_000_000, "2", "wave"),
            (3_000_000_000, "1", "beckon"),
            (3_000_000_000, "1", "gaze"),
        ]
    )
    axis = np.array([0, 1_000_000_000, 2_000_000_000, 3_000_000_000, 4_000_000_000])

    assert clips_on_axis(peds, gestures, axis) == [
        {},
        {"alice": frozenset(), "bob": frozenset({"wave"})},
        {"alice": frozenset(), "bob": frozenset({"wave"})},
        {"alice": frozenset({"beckon", "gaze"})},
        {"alice": frozenset({"beckon", "gaze"})},
    ]
    assert clips_on_axis(peds, gestures.clear(), axis) == [
        {},
        {"alice": frozenset(), "bob": frozenset()},
        {"alice": frozenset(), "bob": frozenset()},
        {"alice": frozenset()},
        {"alice": frozenset()},
    ]
    assert clips_on_axis(peds, None, axis) is None
    assert clips_on_axis(peds.drop("ped_id"), gestures, axis) is None
    assert clips_on_axis(None, gestures, axis) is None


def test_calculate_plays_atom_from_the_recorded_gestures():
    calc = _calc()
    calc.world = "synthetic_conditions4"
    world_cache["synthetic_conditions4"] = [_square("pharmacy")]
    _wall_cache[("synthetic_conditions4", None)] = None
    times = [0, 1_000_000_000, 2_000_000_000]
    data = pl.DataFrame({"t_ns": times, "x": [1.0] * 3, "y": [1.0] * 3, "yaw": [0.0] * 3})
    peds = pl.DataFrame(
        {
            "t_ns": times,
            "ped_name": ["env_0/alice"] * 3,
            "ped_id": ["1"] * 3,
            "x": [2.0] * 3,
            "y": [2.0] * 3,
        }
    )
    gestures = _gestures([(2_000_000_000, "1", "beckon")])
    conditions = [
        {"op": "eventually", "p": "alice plays beckon"},
        {"op": "always", "p": "not alice plays wave"},
        {"op": "eventually", "p": "bob plays beckon"},
    ]

    episode = _episode(data, conditions=conditions)
    episode.topics = {"pedestrian_arena_peds": peds, "pedestrian_gestures": gestures}
    results = calc.calculate(episode, {})

    assert results["clauses_passed"] == 2
    assert results["clauses_unknown"] == 1
    assert results["condition_success"] is None

    episode.topics = {
        "pedestrian_arena_peds": peds,
        "pedestrian_gestures": gestures.clear(),
    }
    results = calc.calculate(episode, {})

    assert results["condition_success"] is False
    assert results["clauses_failed"] == 1
    assert results["clauses_passed"] == 1
    assert results["clauses_unknown"] == 1

    episode.topics = {}
    results = calc.calculate(episode, {})

    assert results["clauses_unknown"] == 3


def test_zone_and_wall_loaders_answer_from_their_caches():
    world_cache["synthetic_cached"] = [_square("pharmacy")]
    assert load_zone_geometry("synthetic_cached") == world_cache["synthetic_cached"]
    loaded_worlds["synthetic_missing"] = None
    assert load_wall_grid("synthetic_missing") is None
    assert load_zone_geometry("synthetic_missing") is None
    assert _wall_cache[("synthetic_missing", None)] is None and world_cache["synthetic_missing"] is None


def _wardrobe_snapshot():
    return snapshot_frame(
        [
            (
                0,
                "env_0/wardrobe",
                "articulated",
                "openness.door_left",
                "continuous",
                0.1,
            ),
            (
                0,
                "env_0/wardrobe",
                "articulated",
                "openness.door_right",
                "continuous",
                0.0,
            ),
            (0, "env_0/wardrobe", "articulated", "q.door_left", "continuous", 0.2),
            (0, "env_0/wardrobe", "articulated", "state", "discrete", "closed"),
            (
                2_000_000_000,
                "env_0/wardrobe",
                "articulated",
                "openness.door_left",
                "continuous",
                0.9,
            ),
            (2_000_000_000, "env_0/wardrobe", "articulated", "state", "discrete", ""),
        ]
    )


def test_family_at_reads_the_members_held_at_an_instant():
    ctx = _ctx([0, 1_000_000_000, 3_000_000_000], snapshot=_wardrobe_snapshot())

    assert ctx.family_at("wardrobe", "openness", 1_000_000_000) == {
        "door_left": "0.1",
        "door_right": "0.0",
    }
    assert ctx.family_at("wardrobe", "openness", 3_000_000_000) == {
        "door_left": "0.9",
        "door_right": "0.0",
    }
    assert ctx.family_at("wardrobe", "q", 3_000_000_000) == {"door_left": "0.2"}
    assert ctx.family_at("wardrobe", "setting", 3_000_000_000) == {}
    assert ctx.family_at("ghost", "openness", 3_000_000_000) is None
    assert ctx.sample(2).family("wardrobe", "openness") == {
        "door_left": "0.9",
        "door_right": "0.0",
    }


def test_node_series_judges_field_and_family_tests():
    ctx = _ctx([0, 1_000_000_000, 3_000_000_000], snapshot=_wardrobe_snapshot())

    field_series, field_ok = _node_series(parse_node({"field": "wardrobe.openness.door_left", "ge": 0.8}), ctx)
    some_series, some_ok = _node_series(parse_node({"some": "wardrobe.openness", "ge": 0.5}), ctx)
    each_series, each_ok = _node_series(parse_node({"each": "wardrobe.openness", "ge": 0.5}), ctx)
    empty_series, empty_ok = _node_series(parse_node({"some": "wardrobe.setting", "eq": "off"}), ctx)
    ghost_series, ghost_ok = _node_series(parse_node({"some": "ghost.openness", "ge": 0.5}), ctx)
    text_series, text_ok = _node_series(parse_node("wardrobe.openness.door_left == 0.9"), ctx)

    assert field_ok and list(field_series) == [False, False, True]
    assert some_ok and list(some_series) == [False, False, True]
    assert each_ok and list(each_series) == [False, False, False]
    assert empty_ok and list(empty_series) == [False, False, False]
    assert ghost_series is None and not ghost_ok
    assert text_ok and list(text_series) == [False, False, True]


def test_node_series_times_holds_across_the_samples():
    ctx = _ctx([0, 2_000_000_000, 3_000_000_000, 4_000_000_000], snapshot=_wardrobe_snapshot())

    series, ok = _node_series(parse_node({"field": "wardrobe.openness.door_left", "ge": 0.8, "for": 2}), ctx)

    assert ok and list(series) == [False, False, False, True]


def test_clause_verdict_scores_structured_p_and_q():
    ctx = _ctx(
        [0, 1_000_000_000, 3_000_000_000, 4_000_000_000],
        pos_x=[10.0, 1.0, 1.0, 1.0],
        pos_y=[10.0, 1.0, 1.0, 1.0],
        snapshot=_wardrobe_snapshot(),
        zones=[_square("lobby")],
    )

    assert (
        _clause_verdict(
            {
                "op": "eventually",
                "p": {"some": "wardrobe.openness", "ge": 0.5, "for": 1},
            },
            ctx,
        )
        is True
    )
    assert (
        _clause_verdict(
            {
                "op": "eventually",
                "p": {"some": "wardrobe.openness", "ge": 0.5, "for": 5},
            },
            ctx,
        )
        is False
    )
    assert (
        _clause_verdict(
            {
                "op": "before",
                "p": {"subject": "robot", "in": "lobby"},
                "q": {"field": "wardrobe.openness.door_left", "ge": 0.8},
            },
            ctx,
        )
        is True
    )
    assert (
        _clause_verdict(
            {
                "op": "never_during",
                "p": {"subject": "robot", "in": "lobby"},
                "q": {"each": "wardrobe.openness", "lt": 0.5},
            },
            ctx,
        )
        is False
    )
    assert (
        _clause_verdict(
            {
                "op": "always",
                "p": {"field": "wardrobe.openness.door_left", "within": [0.0, 1.0]},
            },
            ctx,
        )
        is True
    )
    assert _clause_verdict({"op": "always", "p": {"field": "wardrobe.state", "ge": 0.5}}, ctx) is None
    assert _clause_verdict({"op": "always", "p": {"field": "wardrobe.state", "ge": "half"}}, ctx) is None


def _fleet_pose_frame(x_m: float) -> pl.DataFrame:
    """Two judge-pose samples of one other robot standing at `x_m`."""
    return pl.DataFrame(
        {
            "t_ns": np.array([0, 1_000_000_000], dtype=np.int64),
            "pos_x": np.array([x_m, x_m], dtype=np.float64),
            "pos_y": np.zeros(2, dtype=np.float64),
            "yaw": np.zeros(2, dtype=np.float64),
        }
    )


def test_resample_fleet_publishes_bare_names_and_excludes_the_ego_by_full_identity():
    t_ns = np.array([0, 1_000_000_000], dtype=np.int64)
    fleet = {
        "env_0_jackal": _fleet_pose_frame(9.0),
        "env_1_jackal": _fleet_pose_frame(1.0),
    }

    resampled = _resample_fleet(fleet, t_ns, ego="env_0_jackal")

    assert set(resampled) == {"jackal"}
    assert resampled["jackal"][0].tolist() == [1.0, 1.0]


def test_a_robot_relative_condition_resolves_across_envs_instead_of_being_unknown():
    t_ns = np.array([0, 1_000_000_000], dtype=np.int64)
    ctx = _ctx(
        [0, 1_000_000_000],
        pos_x=[10.0, 10.0],
        pos_y=[10.0, 10.0],
        zones=[_square("lobby")],
    )
    ctx = dataclasses.replace(
        ctx,
        fleet=_resample_fleet({"env_1_jackal": _fleet_pose_frame(1.0)}, t_ns, ego="env_0_jackal"),
    )

    sample = ctx.sample(0)
    series, ok = _node_series(parse_atom("jackal in lobby"), ctx)

    assert "jackal" in sample.robots
    assert sample.point("jackal", "robot") == (1.0, 0.0)
    assert ok is True
    assert list(series) == [True, True]


def _holding_rows(*changes):
    return snapshot_frame([(t, "env_0/jackal_0", "robot", "holding", "discrete", held) for t, held in changes])


def test_robot_holding_series_reads_the_robot_entity_field_by_bare_name():
    snapshot = snapshot_frame(
        [
            (0, "env_0/jackal_0", "robot", "holding", "discrete", ""),
            (2_000_000_000, "env_0/jackal_0", "robot", "holding", "discrete", "cup_1"),
            (0, "env_0/jackal_0", "robot", "phase", "discrete", "0"),
            (0, "env_0/jackal_1", "robot", "holding", "discrete", "crate"),
        ]
    )
    times, values = robot_holding_series(_reconstruct_events(snapshot), "jackal_0")
    assert times.tolist() == [0, 2_000_000_000]
    assert values == ["", "cup_1"]
    assert robot_holding_series(_reconstruct_events(snapshot), "ghost") is None
    assert robot_holding_series(_reconstruct_events(None), "jackal_0") is None


def test_sample_holding_follows_the_recorded_series_and_splits_several_objects():
    snapshot = _holding_rows((0, ""), (1_000_000_000, "cup_1,tray"), (3_000_000_000, ""))
    axis = [0, 1_000_000_000, 2_000_000_000, 3_000_000_000]
    ctx = dataclasses.replace(_ctx(axis), holding=robot_holding_series(_reconstruct_events(snapshot), "jackal_0"))
    assert [ctx.sample(i).holding for i in range(4)] == [
        {"robot": frozenset()},
        {"robot": frozenset({"cup_1", "tray"})},
        {"robot": frozenset({"cup_1", "tray"})},
        {"robot": frozenset()},
    ]


def test_sample_holding_is_unmeasured_without_a_recorded_series():
    assert _ctx([0, 1_000_000_000]).sample(0).holding is None


def test_calculate_holds_atom_from_the_recorded_holding():
    calc = _calc()
    calc.world = "synthetic_conditions5"
    world_cache["synthetic_conditions5"] = [_square("pharmacy")]
    _wall_cache[("synthetic_conditions5", None)] = None
    times = [0, 1_000_000_000, 2_000_000_000]
    data = pl.DataFrame({"t_ns": times, "x": [1.0] * 3, "y": [1.0] * 3, "yaw": [0.0] * 3})
    conditions = [{"op": "eventually", "p": "robot holds cup_1"}, {"op": "never", "p": "robot holds crate"}, {"op": "eventually", "p": "robot holds crate"}]
    episode = _episode(data, semantic_snapshot=_holding_rows((0, ""), (1_000_000_000, "cup_1"), (2_000_000_000, "")), conditions=conditions)
    episode.robot_name = "env_0_jackal_0"
    results = calc.calculate(episode, {})
    assert (results["clauses_passed"], results["clauses_failed"], results["clauses_unknown"]) == (2, 1, 0)
    assert results["condition_success"] is False


def test_calculate_holds_atom_is_unknown_when_the_recording_never_measured_holding():
    calc = _calc()
    calc.world = "synthetic_conditions6"
    world_cache["synthetic_conditions6"] = [_square("pharmacy")]
    _wall_cache[("synthetic_conditions6", None)] = None
    times = [0, 1_000_000_000]
    data = pl.DataFrame({"t_ns": times, "x": [1.0] * 2, "y": [1.0] * 2, "yaw": [0.0] * 2})
    episode = _episode(data, conditions=[{"op": "eventually", "p": "robot holds cup_1"}])
    episode.robot_name = "env_0_jackal_0"
    results = calc.calculate(episode, {})
    assert (results["clauses_passed"], results["clauses_failed"], results["clauses_unknown"]) == (0, 0, 1)
    assert results["condition_success"] is None
