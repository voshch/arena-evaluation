from __future__ import annotations

import asyncio
import pathlib
import subprocess
import threading
import time
import typing

import pytest

rclpy = pytest.importorskip("rclpy")

from arena_evaluation.benchmark import runner_impl  # noqa: E402
from arena_evaluation.benchmark.config import Contestant, Contest, Suite  # noqa: E402
from arena_rclpy_mixins.Time import Time  # noqa: E402
from arena_evaluation.benchmark.runner import (  # noqa: E402
    ARENA_NODE_FQN,
    BenchmarkRunner,
)
from arena_evaluation.benchmark.runner_impl import _probe_clock  # noqa: E402
from arena_evaluation.benchmark.runner_plan import _SimDied  # noqa: E402
from arena_evaluation.benchmark.state import Manifest, RunDir  # noqa: E402
from arena_evaluation.benchmark.step import Step, StepErrorKind, StepResult  # noqa: E402
from arena_evaluation_msgs.srv import RecordEpisode  # noqa: E402
from arena_runtime.env.stream_watch import EnvFault  # noqa: E402
from arena_runtime_msgs.action import RunEpisode  # noqa: E402
from arena_runtime_msgs.msg import (  # noqa: E402
    EnvRecord,
    EnvRegistry,
    EpisodeRecord,
    HoldEntry,
    HoldRegistry,
    LockstepStatus,
    SimState,
)
from arena_runtime_msgs.srv import LifecycleHold, QueueEpisode  # noqa: E402
from rclpy.action import ActionServer  # noqa: E402
from rclpy.callback_groups import ReentrantCallbackGroup  # noqa: E402
from rclpy.executors import Executor, MultiThreadedExecutor, SingleThreadedExecutor  # noqa: E402
from rosgraph_msgs.msg import Clock  # noqa: E402

T = typing.TypeVar("T")

PATIENCE_S = 60.0


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0
        self.reads = 0

    def monotonic(self) -> float:
        self.reads += 1
        return self.now

    def time(self) -> float:
        return self.now


async def _until(condition: typing.Callable[[], bool]) -> None:
    async with asyncio.timeout(PATIENCE_S):
        while not condition():
            await asyncio.sleep(0.01)


def _stage(name: str = "s1", *, timeout_peds: float | None = None, config: dict | None = None) -> Suite.Stage:
    return Suite.Stage(
        name=name,
        episodes=1,
        robot="jackal",
        map="map_empty",
        modes={"robots": "random", "obstacles": "random"},
        config={"random": {"dynamic": {"min": 2, "max": 3}}} if config is None else config,
        seed=3,
        timeout=45.0,
        timeout_peds=timeout_peds,
    )


def _step(
    name: str = "dwb",
    episodes: int = 1,
    reference_type: str | None = None,
    timeout_peds: float | None = None,
    config: dict | None = None,
) -> Step:
    return Step(
        contestant=Contestant(name=name, args={}),
        stage=_stage(timeout_peds=timeout_peds, config=config),
        episodes=episodes,
        is_reference=reference_type is not None,
        reference_type=reference_type,
    )


def _run_dir(tmp_path: pathlib.Path) -> RunDir:
    manifest = Manifest(
        run_id="run",
        created_at="2026-10-13T00:00:00+00:00",
        arena_git_sha=None,
        arena_git_dirty=False,
        cli_args=[],
        env_n=1,
        headless=True,
        config_hash="0" * 40,
        simulator=None,
        scale_episodes=1.0,
        suite_name="suite",
        contest_name="contest",
        suite={},
        contest=[],
        steps=[],
    )
    return RunDir.create(tmp_path, "run", manifest)


def _drive(
    tmp_path: pathlib.Path,
    body: typing.Callable[[BenchmarkRunner], typing.Awaitable[T]],
    **kwargs: object,
) -> T:
    async def main() -> T:
        suite = Suite(name="suite", stages=[_stage()])
        contest = Contest(
            name="contest",
            description=None,
            contestants=[Contestant(name="dwb", args={})],
        )
        runner = BenchmarkRunner(
            suite,
            contest,
            simulator=None,
            physics=None,
            scale_episodes=1.0,
            env_n=1,
            run_id="run",
            headless=True,
            run_dir=_run_dir(tmp_path),
            **kwargs,
        )
        try:
            return await body(runner)
        finally:
            runtime = _runtimes.pop(runner, None)
            if runtime is not None:
                runtime.close()
            runner.destroy_node()

    return asyncio.run(main())


def _registry(*env_ids: int) -> EnvRegistry:
    return EnvRegistry(envs=[EnvRecord(env_id=i, fqn=f"/arena/env_{i}", ready=True) for i in env_ids])


def _dead(reason: str, sec: int = 0) -> SimState:
    msg = SimState(alive=False, reason=reason)
    msg.header.stamp.sec = sec
    return msg


class _Runtime:
    """Spins the runner and the nodes of the runtime it talks to, each on its own thread."""

    def __init__(self, runner: BenchmarkRunner) -> None:
        self.release = threading.Event()
        self._served: dict[rclpy.node.Node, tuple[Executor, threading.Thread]] = {}
        self._spin(runner)

    def _spin(self, node: rclpy.node.Node, executor: Executor | None = None) -> None:
        executor = executor or SingleThreadedExecutor()
        executor.add_node(node)
        thread = threading.Thread(target=executor.spin, daemon=True)
        thread.start()
        self._served[node] = (executor, thread)

    def serve(self, node: rclpy.node.Node, executor: Executor | None = None) -> None:
        self._spin(node, executor)

    def stop(self, node: rclpy.node.Node) -> None:
        executor, thread = self._served.pop(node)
        executor.shutdown()
        thread.join(timeout=5.0)

    def close(self) -> None:
        self.release.set()
        for node in list(self._served):
            self.stop(node)


_runtimes: dict[BenchmarkRunner, _Runtime] = {}


def _runtime(runner: BenchmarkRunner) -> _Runtime:
    if runner not in _runtimes:
        _runtimes[runner] = _Runtime(runner)
    return _runtimes[runner]


class _HoldServer:
    """The runtime's hold service on its own node, answering the first `unanswered` releases only after a later release arrives."""

    def __init__(self, runner: BenchmarkRunner, unanswered: int = 0) -> None:
        self.holds: set[tuple[str, str]] = set()
        self.acquired = 0
        self.releases = 0
        self._unanswered = unanswered
        self._retried = threading.Event()
        self._runtime = _runtime(runner)
        self._node = rclpy.create_node("hold_server")
        self._node.create_service(LifecycleHold, "/arena/sim_lifecycle/hold", self._on_hold, callback_group=ReentrantCallbackGroup())
        self._runtime.serve(self._node, MultiThreadedExecutor(num_threads=2))

    def _on_hold(self, request: LifecycleHold.Request, response: LifecycleHold.Response) -> LifecycleHold.Response:
        key = (request.caller_id, request.reason)
        if request.action == LifecycleHold.Request.ACQUIRE:
            self.acquired += 1
            self.holds.add(key)
        else:
            self.releases += 1
            if self.releases <= self._unanswered:
                self._retried.wait(PATIENCE_S)
            else:
                self.holds.discard(key)
                self._retried.set()
        response.paused = bool(self.holds)
        response.hold_count = len(self.holds)
        return response

    async def ready(self, runner: BenchmarkRunner) -> None:
        async with asyncio.timeout(10.0):
            while not runner._hold_client.client.service_is_ready():
                await asyncio.sleep(0.05)

    async def held(self) -> None:
        async with asyncio.timeout(10.0):
            while not self.holds:
                await asyncio.sleep(0.05)

    def close(self) -> None:
        self._retried.set()
        self._runtime.stop(self._node)
        self._node.destroy_node()


async def _settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


class _EnvServer:
    """An env's parameter and queue_episode services, the latter never answering."""

    def __init__(self, runner: BenchmarkRunner, env_id: int) -> None:
        self._runtime = _runtime(runner)
        self._node = rclpy.create_node(f"env_{env_id}", namespace="/arena", parameter_overrides=[rclpy.Parameter("tf_namespace", value=f"/arena/env_{env_id}")], automatically_declare_parameters_from_overrides=True)
        self._node.create_service(QueueEpisode, f"/arena/env_{env_id}/config/queue_episode", self._on_queue)
        self._runtime.serve(self._node)

    def _on_queue(self, request: QueueEpisode.Request, response: QueueEpisode.Response) -> QueueEpisode.Response:
        self._runtime.release.wait()
        return response

    def destroy(self) -> None:
        self._node.destroy_node()


async def _with_env_clients(runner: BenchmarkRunner, env_id: int) -> None:
    server = _EnvServer(runner, env_id)
    _env_servers.append(server)
    await runner._setup_env_clients(env_id, f"/arena/env_{env_id}", "jackal")


_env_servers: list[_EnvServer] = []


@pytest.fixture(autouse=True)
def _close_env_servers():
    yield
    while _env_servers:
        _env_servers.pop().destroy()


def test_env_registry_reveals_new_envs_and_releases_waits_on_vanished_ones(
    tmp_path: pathlib.Path,
):
    async def body(runner: BenchmarkRunner) -> tuple[bool, bool, bool]:
        appear = asyncio.create_task(runner._await_env_visible(2))
        await _settle()
        runner._on_envs(_registry(1, 2))
        await asyncio.wait_for(appear, 5.0)
        await runner._await_env_visible(1)
        gone = asyncio.create_task(runner._wait_env_gone(1, timeout=5.0))
        await _settle()
        runner._on_envs(_registry(2))
        return (
            await asyncio.wait_for(gone, 5.0),
            await runner._wait_env_gone(7, timeout=5.0),
            await runner._wait_env_gone(2, timeout=0.05),
        )

    assert _drive(tmp_path, body) == (True, True, False)


def test_sim_state_latches_death_and_ignores_alive_and_stale_reports(
    tmp_path: pathlib.Path,
):
    async def body(runner: BenchmarkRunner) -> list[tuple[bool, str]]:
        seen = []
        runner._on_sim_state(SimState(alive=True))
        seen.append((runner._sim_dead.is_set(), runner._sim_dead_reason))
        runner._stamp_runtime_start()
        started = int(time.time())
        runner._on_sim_state(_dead("old crash", sec=started - 50))
        seen.append((runner._sim_dead.is_set(), runner._sim_dead_reason))
        runner._on_sim_state(_dead("", sec=started + 50))
        seen.append((runner._sim_dead.is_set(), runner._sim_dead_reason))
        runner._on_sim_state(_dead("gz segfault", sec=started + 51))
        seen.append((runner._sim_dead.is_set(), runner._sim_dead_reason))
        return seen

    assert _drive(tmp_path, body) == [
        (False, ""),
        (False, ""),
        (True, "sim reported dead"),
        (True, "gz segfault"),
    ]


def test_only_foreign_holders_count_as_env_holds(tmp_path: pathlib.Path):
    async def body(runner: BenchmarkRunner) -> list[bool]:
        seen = []
        runner._on_holders(HoldRegistry(holds=[HoldEntry(caller_id=ARENA_NODE_FQN, reason="reset", count=1)]))
        seen.append(runner._env_holds)
        runner._on_holders(
            HoldRegistry(
                holds=[
                    HoldEntry(caller_id=ARENA_NODE_FQN),
                    HoldEntry(caller_id="/arena/env_0/arena_env_node"),
                ]
            )
        )
        seen.append(runner._env_holds)
        runner._on_holders(HoldRegistry(holds=[HoldEntry(caller_id=runner.get_fully_qualified_name(), reason="recorder_0", count=1)]))
        seen.append(runner._env_holds)
        return seen

    assert _drive(tmp_path, body) == [False, True, False]


def test_lockstep_status_reaches_the_monitor(tmp_path: pathlib.Path):
    async def body(runner: BenchmarkRunner) -> bool:
        runner._on_lockstep(LockstepStatus(active=True))
        runner._lockstep.open("k", time.time())
        return runner._lockstep.close("k", time.time()).active

    assert _drive(tmp_path, body) is True


@pytest.mark.parametrize("method", ["_await_hb", "_await_activity"])
def test_cancelling_a_wait_cancels_the_awaited_task(tmp_path: pathlib.Path, method: str):
    async def body(runner: BenchmarkRunner) -> bool:
        inner = asyncio.ensure_future(asyncio.Event().wait())
        outer = asyncio.create_task(getattr(runner, method)(inner, "never"))
        await _settle()
        outer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await outer
        await _settle()
        return inner.cancelled()

    assert _drive(tmp_path, body) is True


def test_episode_budget_uses_the_ped_timeout_only_for_ped_references(
    tmp_path: pathlib.Path,
):
    async def body(_runner: BenchmarkRunner) -> list[float]:
        return [
            BenchmarkRunner._episode_budget(_step()),
            BenchmarkRunner._episode_budget(
                _step(
                    "unhindered_peds",
                    reference_type="unhindered_peds",
                    timeout_peds=90.0,
                )
            ),
            BenchmarkRunner._episode_budget(_step("unhindered_peds", reference_type="unhindered_peds")),
            BenchmarkRunner._episode_budget(_step(reference_type="unobstructed_robot", timeout_peds=90.0)),
        ]

    assert _drive(tmp_path, body) == [45.0, 90.0, 45.0, 45.0]


def test_fail_remaining_drains_the_queue_and_reports_an_abort(tmp_path: pathlib.Path):
    flushed: list[StepResult] = []

    def flush(res: StepResult) -> bool:
        flushed.append(res)
        return res.key == "b/s1"

    async def body(runner: BenchmarkRunner) -> tuple[bool, bool]:
        q: asyncio.Queue[Step] = asyncio.Queue()
        for name in ("a", "b", "c"):
            q.put_nowait(
                Step(
                    contestant=Contestant(name=name, args={}),
                    stage=_stage(),
                    episodes=2,
                )
            )
        return runner._fail_remaining(q, 4, "spawn_env failed", flush), q.empty()

    assert _drive(tmp_path, body) == (True, True)
    assert [(r.key, r.status, r.env_id, r.error_kind, r.error_detail, r.episodes_total) for r in flushed] == [
        ("a/s1", "failed", 4, StepErrorKind.ENV_SETUP, "spawn_env failed", 2),
        ("b/s1", "failed", 4, StepErrorKind.ENV_SETUP, "spawn_env failed", 2),
        ("c/s1", "failed", 4, StepErrorKind.ENV_SETUP, "spawn_env failed", 2),
    ]


def test_spent_sim_death_budget_aborts_without_restarting(tmp_path: pathlib.Path):
    async def body(runner: BenchmarkRunner) -> tuple[tuple[bool, bool], int, int]:
        verdict = await runner._spend_sim_death("gz crashed", "dwb/s1")
        await runner._recover_sim("late worker", generation=5)
        return verdict, runner._retry_budget.sim_deaths, runner._sim_generation

    assert _drive(tmp_path, body, max_sim_deaths=1) == ((False, True), 1, 0)


def test_a_restart_for_a_failed_spawn_ends_the_step_in_flight_on_another_env(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(runner_impl, "time", _Clock())

    async def body(runner: BenchmarkRunner) -> None:
        runtime = subprocess.Popen(["sh", "-c", "trap '' INT TERM; echo ready; exec sleep 600"], stdout=subprocess.PIPE, text=True, start_new_session=True)
        assert runtime.stdout is not None
        assert runtime.stdout.readline().strip() == "ready"
        runner._watch_arena(runtime)
        in_flight = asyncio.ensure_future(runner._await_alive(asyncio.Event().wait(), env_id=0, what="run_episode result on env 0"))
        await _settle()
        restart = asyncio.ensure_future(runner._recover_sim("spawn_env failed on a used runtime", runner._sim_generation))
        try:
            await asyncio.wait_for(in_flight, timeout=PATIENCE_S)
        finally:
            restart.cancel()
            await asyncio.gather(restart, return_exceptions=True)
            runtime.kill()
            runtime.wait()

    with pytest.raises(_SimDied, match="spawn_env failed on a used runtime"):
        _drive(tmp_path, body)


def test_group_queue_aborts_when_the_sim_is_dead_before_the_env_spawns(
    tmp_path: pathlib.Path,
):
    flushed: list[StepResult] = []

    async def body(runner: BenchmarkRunner) -> tuple[bool, int, int]:
        runner._open_progress(1)
        runner._mark_sim_dead("sim dead: gz exited")
        q: asyncio.Queue[Step] = asyncio.Queue()
        q.put_nowait(_step())
        aborted = await runner._run_group_queue(_step(), q, 0, lambda res: flushed.append(res) or False)
        return aborted, q.qsize(), runner._completed_groups

    assert _drive(tmp_path, body, max_sim_deaths=1) == (True, 1, 1)
    assert flushed == []


def test_env_teardown_releases_every_client_and_setup_is_idempotent(
    tmp_path: pathlib.Path,
):
    async def body(runner: BenchmarkRunner) -> list[int]:
        await _with_env_clients(runner, 3)
        await runner._setup_env_clients(3, "/arena/env_3", "jackal")
        runner._teardown_env_clients(3)
        runner._teardown_env_clients(3)
        tables = (
            runner._episode_action_clients,
            runner._queue_clients,
            runner._param_clients,
            runner._param_get_clients,
            runner._recorder_clients,
            runner._env_subs,
            runner._tf_namespaces,
            runner._triggered_episodes,
            runner._episode_records,
        )
        return [len(t) for t in tables]

    assert _drive(tmp_path, body) == [0] * 9


def test_pending_steps_come_from_the_run_state(tmp_path: pathlib.Path):
    async def body(runner: BenchmarkRunner) -> list[str]:
        runner._run_dir.state.write({"dwb/s1": StepResult("dwb/s1", "ok", 0, 0.0, 1.0, None, None)})
        return [s.key for s in runner._build_pending()]

    assert _drive(tmp_path, body) == []


def test_despawning_an_env_the_registry_no_longer_lists_only_tears_down_clients(
    tmp_path: pathlib.Path,
):
    async def body(runner: BenchmarkRunner) -> list[int]:
        await _with_env_clients(runner, 3)
        await runner._despawn_env(3)
        await runner.teardown()
        return sorted(runner._queue_clients)

    assert _drive(tmp_path, body) == []


def test_despawn_on_a_dead_sim_only_tears_down_clients(tmp_path: pathlib.Path):
    async def body(runner: BenchmarkRunner) -> list[int]:
        await _with_env_clients(runner, 3)
        runner._on_envs(_registry(3))
        runner._mark_sim_dead("gone")
        await runner._despawn_env(3)
        return sorted(runner._queue_clients)

    assert _drive(tmp_path, body) == []


def test_stage_config_on_an_env_without_clients_fails_the_step(tmp_path: pathlib.Path):
    async def body(runner: BenchmarkRunner) -> StepResult:
        return await runner._run_step(_step(episodes=3), 9, 0)

    res = _drive(tmp_path, body)

    assert (res.key, res.status, res.env_id, res.error_kind, res.episodes_total) == (
        "dwb/s1",
        "failed",
        9,
        StepErrorKind.ENV_SETUP,
        3,
    )
    assert res.error_detail.startswith("stage config failed: ")


@pytest.mark.parametrize(
    ("reference_type", "config", "key"),
    [
        (None, None, "dwb/s1"),
        ("unobstructed_robot", None, "dwb_unobstructed_robot/s1"),
        ("unobstructed_robot", {"random": "preset"}, "dwb_unobstructed_robot/s1"),
    ],
)
def test_env_vanishing_during_stage_config_fails_the_step(tmp_path: pathlib.Path, reference_type: str | None, config: dict | None, key: str):
    async def body(runner: BenchmarkRunner) -> StepResult:
        await _with_env_clients(runner, 3)
        runner._on_envs(_registry(3))
        task = asyncio.create_task(runner._run_step(_step(reference_type=reference_type, config=config), 3, 0))
        await _settle()
        runner._on_envs(_registry())
        return await asyncio.wait_for(task, 5.0)

    res = _drive(tmp_path, body)

    assert (res.key, res.status, res.error_kind) == (
        key,
        "failed",
        StepErrorKind.ENV_SETUP,
    )
    assert "while waiting for queue_episode on env 3" in res.error_detail


def test_step_without_episodes_is_failed(tmp_path: pathlib.Path):
    async def body(runner: BenchmarkRunner) -> StepResult:
        await _with_env_clients(runner, 3)
        return await runner._run_episodes(_step(episodes=0), 3)

    res = _drive(tmp_path, body)

    assert (
        res.status,
        res.error_kind,
        res.episodes_run,
        res.episodes_total,
        res.lockstep,
    ) == ("failed", None, 0, 0, None)


def test_env_vanishing_before_the_episode_goal_is_accepted_fails_the_step(
    tmp_path: pathlib.Path,
):
    async def body(runner: BenchmarkRunner) -> StepResult:
        await _with_env_clients(runner, 3)
        runner._open_progress(1)
        runner._on_envs(_registry(3))
        task = asyncio.create_task(runner._run_episodes(_step(episodes=2), 3, slot_index=0))
        await _settle()
        assert runner._progress.active_slots[0]["state"] == "RUNNING"
        runner._on_envs(_registry())
        return await asyncio.wait_for(task, 5.0)

    res = _drive(tmp_path, body)

    assert (
        res.status,
        res.error_kind,
        res.episodes_run,
        res.episodes_failed,
        res.episodes_total,
    ) == ("failed", StepErrorKind.ENV_SETUP, 0, 0, 2)
    assert "run_episode goal on env 3" in res.error_detail
    assert res.lockstep is not None


@pytest.mark.parametrize("unanswered", [0, 1])
def test_env_vanishing_before_its_recorder_starts_releases_the_recorder_hold(tmp_path: pathlib.Path, unanswered: int):
    async def body(runner: BenchmarkRunner) -> tuple[StepResult, int, set[tuple[str, str]], set[int], bool]:
        server = _HoldServer(runner, unanswered)
        try:
            await _with_env_clients(runner, 3)
            runner._open_progress(1)
            runner._on_envs(_registry(3))
            await server.ready(runner)
            task = asyncio.create_task(runner._run_episodes(_step(episodes=2), 3, slot_index=0))
            await server.held()
            runner._on_envs(_registry())
            result = await asyncio.wait_for(task, PATIENCE_S)
            return result, server.acquired, set(server.holds), set(runner._recorder_held), runner._sim_dead.is_set()
        finally:
            server.close()

    result, acquired, holds, held, sim_dead = _drive(tmp_path, body)

    assert (result.status, result.error_kind) == ("failed", StepErrorKind.ENV_SETUP)
    assert (acquired, holds, held, sim_dead) == (1, set(), set(), False)


class _EpisodeServer:
    """An env's run_episode action on its own node, ending every episode FATAL with `info`."""

    def __init__(self, runner: BenchmarkRunner, env_id: int, info: str) -> None:
        self._info = info
        self._runtime = _runtime(runner)
        self._node = rclpy.create_node(f"episodes_{env_id}")
        self._server = ActionServer(self._node, RunEpisode, f"/arena/env_{env_id}/lifecycle/run_episode", self._run)
        self._runtime.serve(self._node)

    def _run(self, goal_handle: typing.Any) -> RunEpisode.Result:
        goal_handle.succeed()
        return RunEpisode.Result(state=RunEpisode.Result.FATAL, info=self._info)

    def close(self) -> None:
        self._runtime.stop(self._node)
        self._server.destroy()
        self._node.destroy_node()


@pytest.mark.parametrize(
    ("info", "kind"),
    [(str(EnvFault("robot 'jackal': its pose has not updated for 10 sim s")), StepErrorKind.ENV_FAULT), ("robot launch failed", StepErrorKind.ROBOT_SETUP)],
)
def test_a_fatal_episode_fails_its_step_with_the_kind_its_reason_names(tmp_path: pathlib.Path, info: str, kind: StepErrorKind):
    async def body(runner: BenchmarkRunner) -> StepResult:
        await _with_env_clients(runner, 3)
        runner._open_progress(1)
        runner._on_envs(_registry(3))
        server = _EpisodeServer(runner, 3, info)
        try:
            return await asyncio.wait_for(runner._run_episodes(_step(episodes=2), 3, slot_index=0), 20.0)
        finally:
            server.close()

    res = _drive(tmp_path, body)

    assert (res.status, res.error_kind, res.episodes_run) == ("failed", kind, 0)
    assert info in res.error_detail


class _RecorderServer:
    """An env's recorder service on its own node, answering each call with the next verdict and the last one from then on."""

    def __init__(self, runner: BenchmarkRunner, env_id: int, *verdicts: bool) -> None:
        self.calls: list[tuple[int, int]] = []
        self._verdicts = list(verdicts)
        self._runtime = _runtime(runner)
        self._node = rclpy.create_node(f"recorder_{env_id}")
        self._node.create_service(RecordEpisode, f"/arena/env_{env_id}/start_episode", self._on_call)
        self._runtime.serve(self._node)

    def _on_call(self, request: RecordEpisode.Request, response: RecordEpisode.Response) -> RecordEpisode.Response:
        self.calls.append((request.command, request.episode_id))
        response.success = self._verdicts.pop(0) if len(self._verdicts) > 1 else self._verdicts[0]
        return response

    def close(self) -> None:
        self._runtime.stop(self._node)
        self._node.destroy_node()


async def _recorder_process(runner: BenchmarkRunner, env_id: int, *, alive: bool) -> asyncio.subprocess.Process:
    process = await asyncio.create_subprocess_exec("sleep", "120")
    if not alive:
        process.kill()
        await process.wait()
    runner._recorder_procs[env_id] = process
    return process


_START = RecordEpisode.Request.COMMAND_START
_STOP = RecordEpisode.Request.COMMAND_STOP


@pytest.mark.parametrize(("verdicts", "calls"), [((True,), [(_START, 7)]), ((False, True), [(_START, 7), (_START, 7)])])
def test_recorder_start_is_repeated_until_a_recorder_that_serves_late_confirms_a_writer(tmp_path: pathlib.Path, verdicts: tuple[bool, ...], calls: list[tuple[int, int]]):
    async def body(runner: BenchmarkRunner) -> tuple[list[tuple[int, int]], set[int]]:
        await _with_env_clients(runner, 3)
        process = await _recorder_process(runner, 3, alive=True)
        start = asyncio.create_task(runner._start_recorder_and_release(3, 7))
        await asyncio.sleep(1.5)
        server = _RecorderServer(runner, 3, *verdicts)
        try:
            await asyncio.wait_for(start, 20.0)
            return server.calls, runner._recorder_started.get(3, set())
        finally:
            server.close()
            process.kill()
            await process.wait()

    assert _drive(tmp_path, body) == (calls, {7})


def test_recorder_start_gives_up_at_once_when_the_recorder_process_is_gone(tmp_path: pathlib.Path):
    async def body(runner: BenchmarkRunner) -> tuple[list[tuple[int, int]], set[int]]:
        await _with_env_clients(runner, 3)
        await _recorder_process(runner, 3, alive=False)
        server = _RecorderServer(runner, 3, True)
        try:
            await runner._recorder_clients[3].ensure(timeout_sec=PATIENCE_S)
            await asyncio.wait_for(runner._start_recorder_and_release(3, 7), PATIENCE_S)
            return server.calls, runner._recorder_started.get(3, set())
        finally:
            server.close()

    assert _drive(tmp_path, body) == ([], set())


@pytest.mark.parametrize(
    ("verdict", "started", "alive", "recorded"),
    [
        (True, False, True, True),
        (False, True, True, False),
        (None, True, True, True),
        (None, False, True, False),
        (None, True, False, False),
    ],
)
def test_stop_recording_tells_whether_the_recorder_holds_the_episode(tmp_path: pathlib.Path, verdict: bool | None, started: bool, alive: bool, recorded: bool):
    async def body(runner: BenchmarkRunner) -> tuple[bool, list[tuple[int, int]]]:
        await _with_env_clients(runner, 3)
        process = await _recorder_process(runner, 3, alive=alive)
        if started:
            runner._recorder_started[3] = {7}
        server = None if verdict is None else _RecorderServer(runner, 3, verdict)
        try:
            if server is not None:
                await runner._recorder_clients[3].ensure(timeout_sec=10.0)
            record = EpisodeRecord(episode_id=7, outcome_state=EpisodeRecord.FAILED, outcome_info="timeout")
            return await runner._stop_recording(3, 7, record), [] if server is None else server.calls
        finally:
            if server is not None:
                server.close()
            if alive:
                process.kill()
                await process.wait()

    assert _drive(tmp_path, body) == (recorded, [] if verdict is None else [(_STOP, 7)])


def _write_after(path: pathlib.Path, lines: list[tuple[float, str, str]]) -> typing.Awaitable[str]:
    async def writer() -> str:
        for delay, mode, text in lines:
            await asyncio.sleep(delay)
            with path.open(mode) as fh:
                fh.write(text)
        return "spawned"

    return writer()


def test_activity_wait_keeps_going_while_the_log_shows_progress(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    clock = _Clock()
    monkeypatch.setattr(runner_impl, "time", clock)

    async def body(runner: BenchmarkRunner) -> str:
        log = runner._run_dir.log_path
        lines = [
            ("a", "[gz] loading world\n"),
            ("w", "x\n"),
            ("a", "waiting on env_0\n"),
            ("a", "waiting on env_0\n[gz] spawned robot\n"),
            ("a", ""),
        ]

        async def writer() -> str:
            for mode, text in lines:
                seen = clock.reads
                clock.now += 0.1
                with log.open(mode) as fh:
                    fh.write(text)
                await _until(lambda: clock.reads > seen)
            return "spawned"

        return await runner._await_activity(
            writer(),
            "spawn_env",
            inactivity_timeout=0.25,
            max_total_timeout=10.0,
            check_interval=0.05,
        )

    assert _drive(tmp_path, body) == "spawned"


def test_activity_wait_has_a_hard_ceiling_even_with_progress(tmp_path: pathlib.Path):
    async def body(runner: BenchmarkRunner) -> None:
        log = runner._run_dir.log_path
        lines = [(0.02, "a", f"[gz] step {i}\n") for i in range(100)]
        await runner._await_activity(
            _write_after(log, lines),
            "spawn_env",
            inactivity_timeout=10.0,
            max_total_timeout=0.2,
            check_interval=0.05,
        )

    with pytest.raises(TimeoutError, match="spawn_env exceeded max timeout of 0s"):
        _drive(tmp_path, body)


def test_runtime_exit_marks_the_sim_dead(tmp_path: pathlib.Path):
    async def body(runner: BenchmarkRunner) -> str:
        await runner._watch_arena_proc(subprocess.Popen(["sh", "-c", "exit 3"]))
        return runner._sim_dead_reason

    assert _drive(tmp_path, body) == "arena_runtime exited rc=3"


def test_noexit_shutdown_leaves_the_runtime_running(tmp_path: pathlib.Path):
    async def body(runner: BenchmarkRunner) -> tuple[bool, bool, object]:
        proc = subprocess.Popen(["sleep", "30"], start_new_session=True)
        runner._watch_arena(proc)
        await _settle()
        await runner._shutdown_arena()
        alive = proc.poll() is None
        proc.kill()
        proc.wait()
        return alive, runner._sim_dead.is_set(), runner._arena_watch

    assert _drive(tmp_path, body, noexit=True) == (True, False, None)


class _ClockSource:
    """Publishes sim time on /clock from its own node until closed, from `seconds` on, `step` further each 50 ms."""

    def __init__(self, seconds: float, step: float = 0.0) -> None:
        self._node = rclpy.create_node("clock_source")
        publisher = self._node.create_publisher(Clock, "/clock", 10)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._publish, args=(publisher, seconds, step), daemon=True)
        self._thread.start()

    def _publish(self, publisher: typing.Any, seconds: float, step: float) -> None:
        message = Clock()
        while not self._stop.wait(0.05):
            message.clock.sec, message.clock.nanosec = int(seconds), round((seconds % 1) * 1e9)
            publisher.publish(message)
            seconds += step

    def close(self) -> None:
        self._stop.set()
        self._thread.join()
        self._node.destroy_node()


@pytest.fixture
def clock_at_42():
    source = _ClockSource(42.5)
    yield
    source.close()


@pytest.fixture
def clock_running():
    source = _ClockSource(100.0, step=0.05)
    yield
    source.close()


def test_a_fresh_participant_hears_the_sim_clock(clock_at_42):
    assert _probe_clock(10.0) == 42.5


def test_a_clock_not_past_the_runners_own_is_no_transport_loss(tmp_path: pathlib.Path, clock_at_42):
    async def body(runner: BenchmarkRunner) -> str:
        await runner._exit_if_transport_lost(42.5)
        await runner._exit_if_transport_lost(100.0)
        return "still running"

    assert _drive(tmp_path, body) == "still running"


def test_a_clock_that_moves_on_for_the_runner_too_is_no_transport_loss(tmp_path: pathlib.Path, clock_running):
    async def body(runner: BenchmarkRunner) -> str:
        async def tick() -> None:
            seconds = 50.0
            while True:
                runner.note_sim_time(Time.from_float(seconds))
                seconds += 0.1
                await asyncio.sleep(0.1)

        ticking = asyncio.create_task(tick())
        await asyncio.sleep(0.2)
        try:
            await runner._exit_if_transport_lost(runner.sim_time.to_seconds())
        finally:
            ticking.cancel()
        return "still running"

    assert _drive(tmp_path, body) == "still running"


class _LosesFirstResult:
    """An action client whose first result request is never answered, as when its reply is lost."""

    def __init__(self) -> None:
        self.asked = 0
        self.first_asked = asyncio.Event()
        self.asked_again = asyncio.Event()

    async def await_result(self, goal_handle: object) -> RunEpisode.Impl.GetResultService.Response:
        self.asked += 1
        if self.asked == 1:
            self.first_asked.set()
            await asyncio.Event().wait()
        self.asked_again.set()
        return RunEpisode.Impl.GetResultService.Response(status=4)


def test_a_lost_episode_result_is_asked_for_again(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    async def body(runner: BenchmarkRunner) -> int:
        clock = _Clock()
        monkeypatch.setattr(runner_impl, "time", clock)
        client = _LosesFirstResult()
        pending = asyncio.create_task(runner._await_episode_result(typing.cast(typing.Any, client), typing.cast(typing.Any, None), 0))
        await asyncio.wait_for(client.first_asked.wait(), timeout=45.0)
        clock.now += runner_impl._RESULT_RETRY_S
        await asyncio.wait_for(client.asked_again.wait(), timeout=45.0)
        response = await asyncio.wait_for(pending, timeout=45.0)
        return response.status

    assert _drive(tmp_path, body) == 4
