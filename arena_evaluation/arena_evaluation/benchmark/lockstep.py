"""Per-window lockstep bookkeeping from /arena/state/lockstep, and the soak verdict."""

from __future__ import annotations

import dataclasses
import threading
import typing

if typing.TYPE_CHECKING:
    from arena_runtime_msgs.msg import LockstepStatus

STALL_FAIL_S = 5.0
# the scheduler publishes a stall only after this long at the gate, so observed stalls start late by it
STALL_REPORT_LAG_S = 1.0
BEAT_PREFIXES = ("nav/", "planner/", "rosnav/")


@dataclasses.dataclass(frozen=True)
class LockstepSummary:
    active: bool = False
    stalls: int = 0
    stall_s: float = 0.0
    max_stall_s: float = 0.0
    rtf: float = 0.0
    channels: tuple[str, ...] = ()
    stalled_on: tuple[str, ...] = ()
    ticks: int = 0
    beats: int = 0
    beats_due: int = 0
    # whether a GoTo goal was active, True when unknown
    goal: bool = True
    sim_s: float = 0.0
    wall_s: float = 0.0

    @property
    def beat_channels(self) -> tuple[str, ...]:
        return tuple(ch for ch in self.channels if ch.startswith(BEAT_PREFIXES))

    @property
    def beat_seen(self) -> bool:
        return bool(self.beat_channels)

    @property
    def verdict(self) -> str:
        if not self.active:
            return "inactive"
        if self.max_stall_s >= STALL_FAIL_S or self.ticks == 0:
            return "fail"
        if self.beat_seen and self.beats > 0:
            return "pass"
        return "fail" if self.goal or self.beats_due > 0 else "idle"

    def merge(self, other: LockstepSummary) -> LockstepSummary:
        both = (self, other)
        sim_s = self.sim_s + other.sim_s
        wall_s = self.wall_s + other.wall_s
        if any(s.rtf > 0.0 and s.wall_s <= 0.0 for s in both):
            rtfs = [s.rtf for s in both if s.rtf > 0.0]
            rtf = sum(rtfs) / len(rtfs)
        else:
            rtf = sim_s / wall_s if wall_s > 0.0 else 0.0
        return LockstepSummary(
            active=self.active or other.active,
            stalls=self.stalls + other.stalls,
            stall_s=self.stall_s + other.stall_s,
            max_stall_s=max(self.max_stall_s, other.max_stall_s),
            rtf=rtf,
            channels=tuple(sorted(set(self.channels) | set(other.channels))),
            stalled_on=tuple(sorted(set(self.stalled_on) | set(other.stalled_on))),
            ticks=self.ticks + other.ticks,
            beats=self.beats + other.beats,
            beats_due=self.beats_due + other.beats_due,
            goal=self.goal or other.goal,
            sim_s=sim_s,
            wall_s=wall_s,
        )

    def short(self) -> str:
        channels = ",".join(self.beat_channels) or "-"
        return f"lockstep {self.verdict}: stalls={self.stalls} max={self.max_stall_s:.1f}s rtf={self.rtf:.2f} ticks={self.ticks} beats={self.beats}/{self.beats_due} beat_channels={channels}"

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> LockstepSummary:
        return cls(
            active=bool(d.get("active", False)),
            stalls=int(d.get("stalls", 0)),
            stall_s=float(d.get("stall_s", 0.0)),
            max_stall_s=float(d.get("max_stall_s", 0.0)),
            rtf=float(d.get("rtf", 0.0)),
            channels=tuple(d.get("channels", ())),
            stalled_on=tuple(d.get("stalled_on", ())),
            ticks=int(d.get("ticks", 0)),
            beats=int(d.get("beats", 0)),
            beats_due=int(d.get("beats_due", 0)),
            goal=bool(d.get("goal", True)),
            sim_s=float(d.get("sim_s", 0.0)),
            wall_s=float(d.get("wall_s", 0.0)),
        )


@dataclasses.dataclass
class _Counters:
    ticks: int = 0
    due: dict[str, int] = dataclasses.field(default_factory=dict)
    received: dict[str, int] = dataclasses.field(default_factory=dict)

    @classmethod
    def from_msg(cls, msg: LockstepStatus) -> _Counters:
        return cls(
            ticks=int(msg.gated_ticks),
            due={c.topic: int(c.due) for c in msg.counts},
            received={c.topic: int(c.received) for c in msg.counts},
        )

    def precedes(self, later: _Counters) -> bool:
        """False when later belongs to a new scheduler run."""
        if later.ticks < self.ticks:
            return False
        return all(later.due.get(t, -1) >= n for t, n in self.due.items()) and all(later.received.get(t, -1) >= n for t, n in self.received.items())

    def plus(self, later: _Counters, base: _Counters) -> _Counters:
        """self + (later - base), per topic."""
        topics = set(self.due) | set(later.due)
        return _Counters(
            ticks=self.ticks + later.ticks - base.ticks,
            due={t: self.due.get(t, 0) + later.due.get(t, 0) - base.due.get(t, 0) for t in topics},
            received={t: self.received.get(t, 0) + later.received.get(t, 0) - base.received.get(t, 0) for t in topics},
        )


def _in_env(topic: str, env: str) -> bool:
    e = env.strip("/")
    return not e or topic.strip("/").startswith(e + "/")


@dataclasses.dataclass
class _Window:
    active: bool = False
    stalls: int = 0
    stall_s: float = 0.0
    max_stall_s: float = 0.0
    opened: float = 0.0
    sim_ns: int = 0
    tick_ns: int | None = None
    channels: set[str] = dataclasses.field(default_factory=set)
    stalled_on: set[str] = dataclasses.field(default_factory=set)
    stall_since: float | None = None
    env: str = ""
    base: _Counters = dataclasses.field(default_factory=_Counters)
    folded: _Counters = dataclasses.field(default_factory=_Counters)

    def end_stall(self, now: float) -> None:
        if self.stall_since is None:
            return
        duration = now - self.stall_since + STALL_REPORT_LAG_S
        self.stall_s += duration
        self.max_stall_s = max(self.max_stall_s, duration)
        self.stall_since = None


class LockstepMonitor:
    """Feed every LockstepStatus with its wall time, open a window per episode, close it for a summary.
    A window opened mid-stall inherits the stall from its open time."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._windows: dict[object, _Window] = {}
        self._active = False
        self._channels: set[str] = set()
        self._waiting: set[str] = set()
        self._counters = _Counters()
        self._names: dict[str, str] = {}
        self._tick_ns: int | None = None

    def observe(self, msg: LockstepStatus, now: float) -> None:
        waiting = set(msg.waiting_on)
        channels = {ch.name for reg in msg.registrations for ch in reg.channels if ch.hard}
        counters = _Counters.from_msg(msg)
        tick_ns = msg.tick.sec * 10**9 + msg.tick.nanosec or None
        with self._lock:
            self._tick_ns = tick_ns or self._tick_ns
            self._active = bool(msg.active)
            self._channels = channels
            self._waiting = waiting
            if not self._counters.precedes(counters):
                for w in self._windows.values():
                    w.folded = w.folded.plus(self._counters, w.base)
                    w.base = _Counters()
            self._counters = counters
            self._names.update({c.topic: c.name for c in msg.counts})
            for w in self._windows.values():
                w.active = w.active or bool(msg.active)
                w.channels |= channels
                if tick_ns is not None:
                    if msg.active and w.tick_ns is not None and tick_ns > w.tick_ns:
                        w.sim_ns += tick_ns - w.tick_ns
                    w.tick_ns = tick_ns
                if waiting:
                    w.stalled_on |= waiting
                    if w.stall_since is None:
                        w.stall_since = now
                        w.stalls += 1
                else:
                    w.end_stall(now)

    def open(self, key: object, now: float, env: str = "") -> None:
        """env scopes the beat counts to channels whose topic lies under that namespace."""
        with self._lock:
            w = _Window(
                active=self._active,
                channels=set(self._channels),
                env=env,
                base=self._counters,
                opened=now,
                tick_ns=self._tick_ns,
            )
            if self._waiting:
                w.stalled_on |= self._waiting
                w.stall_since = now
                w.stalls = 1
            self._windows[key] = w

    def close(self, key: object, now: float) -> LockstepSummary:
        with self._lock:
            w = self._windows.pop(key)
            w.end_stall(now)
            delta = w.folded.plus(self._counters, w.base)
            beat_topics = [t for t in delta.due if _in_env(t, w.env) and self._names.get(t, "").startswith(BEAT_PREFIXES)]
            sim_s = w.sim_ns / 1e9
            wall_s = max(now - w.opened, 0.0) if w.active else 0.0
            return LockstepSummary(
                active=w.active,
                stalls=w.stalls,
                stall_s=w.stall_s,
                max_stall_s=w.max_stall_s,
                rtf=sim_s / wall_s if wall_s > 0.0 else 0.0,
                channels=tuple(sorted(w.channels)),
                stalled_on=tuple(sorted(w.stalled_on)),
                ticks=delta.ticks,
                beats=sum(delta.received[t] for t in beat_topics),
                beats_due=sum(delta.due[t] for t in beat_topics),
                sim_s=sim_s,
                wall_s=wall_s,
            )


def format_table(header: typing.Sequence[str], table: typing.Sequence[typing.Sequence[str]]) -> str:
    """Aligned, left-justified column printer shared by the lockstep and efficacy reports."""
    widths = [max(len(str(r[i])) for r in (header, *table)) for i in range(len(header))]
    lines = ["  ".join(str(c).ljust(w) for c, w in zip(row, widths, strict=True)).rstrip() for row in (header, *table)]
    return "\n".join(lines)


def format_report(rows: typing.Sequence[tuple[str, str, LockstepSummary]]) -> str:
    """One line per (contestant, stage): verdict, stalls, longest stall, sim over wall rtf, gated ticks, beats received/due, beat channels, stalled channels."""
    header = (
        "contestant",
        "stage",
        "verdict",
        "stalls",
        "max_stall_s",
        "rtf",
        "ticks",
        "beats",
        "beat_channels",
        "stalled_on",
    )
    table = [
        (
            contestant,
            stage,
            s.verdict,
            str(s.stalls),
            f"{s.max_stall_s:.1f}",
            f"{s.rtf:.2f}",
            str(s.ticks),
            f"{s.beats}/{s.beats_due}",
            ",".join(s.beat_channels) or "-",
            ",".join(s.stalled_on) or "-",
        )
        for contestant, stage, s in rows
    ]
    return format_table(header, table)
