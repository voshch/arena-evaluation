from __future__ import annotations

import typing
from typing import Final

import numpy as np
import polars as pl

from arena_evaluation.processing.metrics.base import (
    NULL_REASON_SUFFIX,
    BaseMetricCalculator,
    Direction,
    ScopeSlice,
)
from arena_evaluation.processing.metrics.safety.contact_attribution import (
    CONTACT_MERGE_GAP_S,
    PEDESTRIAN_KIND,
    ROBOT_COLLISION_CONTACTS_TOPIC,
    ROBOT_COLLISION_EVENTS_TOPIC,
    detect_contact_events,
)
from arena_evaluation.processing.metrics.social.interaction_common import (
    NS_PER_S,
    extract_episode_ped_tracks,
    resolve_robot_trajectory,
)
from arena_evaluation.processing.outcome import UNRESOLVED, outcome_verdict
from arena_evaluation.storage.registry import MetricScope, NullReason, define_metric
from arena_evaluation.storage.schemas import AlignedEpisodeBundle

# Any collision fails unless the suite sets max_collisions.
DEFAULT_MAX_COLLISIONS: Final[int] = 1
_COUNTS: Final[tuple[tuple[str, str, str | None], ...]] = (
    ("collision_amount", "event_count", None),
    ("collision_amount_wall", "wall_count", "wall"),
    ("collision_amount_static", "static_count", "static"),
    ("collision_amount_pedestrian", "ped_count", PEDESTRIAN_KIND),
)

COLLISION_AMOUNT = define_metric(
    "collision_amount",
    pl.Int64,
    scopes=(MetricScope.ROBOT, MetricScope.ENCOUNTER, MetricScope.CONTACT),
    unit="",
    description="Contacts with their onset in the scope window, the contacts of fact_contacts; NULL when the robot_collision_events stream or its count was not recorded.",
    null_reason=True,
)
COLLISION_AMOUNT_PEDESTRIAN = define_metric(
    "collision_amount_pedestrian",
    pl.Int64,
    scopes=(MetricScope.ROBOT, MetricScope.ENCOUNTER),
    unit="",
    description="Contacts with a pedestrian with their onset in the scope window; NULL when the pedestrian count was not recorded.",
    null_reason=True,
)
COLLISION_AMOUNT_STATIC = define_metric(
    "collision_amount_static",
    pl.Int64,
    scopes=(MetricScope.ROBOT, MetricScope.ENCOUNTER),
    unit="",
    description="Contacts with a static obstacle with their onset in the scope window; NULL when the static count was not recorded.",
    null_reason=True,
)
COLLISION_AMOUNT_WALL = define_metric(
    "collision_amount_wall",
    pl.Int64,
    scopes=(MetricScope.ROBOT, MetricScope.ENCOUNTER, MetricScope.CONTACT),
    unit="",
    description="Contacts with a wall with their onset in the scope window; NULL when the wall count was not recorded.",
    null_reason=True,
)
SUCCESS = define_metric(
    "success",
    pl.Boolean,
    scopes=(MetricScope.ROBOT,),
    unit="",
    description="Robot success: runtime verdict SUCCESS and fewer collisions than max_collisions (default 1).",
    null_reason=True,
)


class CollisionMetricsCalculator(BaseMetricCalculator):
    """Contacts of the robot, its windows and contacts, and the runtime's success verdict."""

    NAME = "collision_metrics"
    CATEGORY = "performance"
    DEPENDS_ON = []
    REQUIRED_TOPICS = ["robot_collision_events", ("robot_tracks", "robot_odom")]

    OUTPUTS = (
        COLLISION_AMOUNT,
        COLLISION_AMOUNT_WALL,
        COLLISION_AMOUNT_STATIC,
        COLLISION_AMOUNT_PEDESTRIAN,
        SUCCESS,
    )
    CHILD_OUTPUTS = ("collision_obstacles", "collisions")
    DIRECTIONS = {
        "collision_amount": Direction.LOWER,
        "success": Direction.HIGHER,
    }
    PRIMARY_OUTPUTS = ["success", "collision_amount"]

    @classmethod
    def required_topics_for_scope(cls, scope: MetricScope) -> tuple[str | tuple[str, ...], ...]:
        return () if scope in (MetricScope.ENCOUNTER, MetricScope.CONTACT) else super().required_topics_for_scope(scope)

    @staticmethod
    def _collision_frame(episode: AlignedEpisodeBundle) -> pl.DataFrame | None:
        """The native robot_collision_events stream; None when the recording carries none."""
        if episode.topics is not None and ROBOT_COLLISION_EVENTS_TOPIC in episode.topics:
            return episode.topics[ROBOT_COLLISION_EVENTS_TOPIC].sort("t_ns")
        return None

    @classmethod
    def _recorded(cls, episode: AlignedEpisodeBundle, column: str) -> bool:
        """Whether the native stream carries a value of the count column."""
        frame = cls._collision_frame(episode)
        if frame is None or column not in frame.columns:
            return False
        return not np.isnan(frame[column].to_numpy().astype(float)).all()

    def _contact_onsets(self, episode: AlignedEpisodeBundle) -> list[tuple[int, str]] | None:
        """Onset and collider kind of every detected contact of the episode, None without a robot track."""
        robot, _yaw = resolve_robot_trajectory(self, episode)
        if len(robot.t_ns) == 0:
            return None
        merge_gap_s = float(self.metrics_config.get("contact_merge_gap_s", CONTACT_MERGE_GAP_S))
        contacts = detect_contact_events(episode, robot, extract_episode_ped_tracks(episode), merge_gap_ns=int(round(merge_gap_s * NS_PER_S)))
        return [(contact.t0_ns, contact.obstacle_kind) for contact in contacts]

    @classmethod
    def _stream_onsets(cls, episode: AlignedEpisodeBundle, column: str) -> list[int]:
        """Stamps at which the count column of the native stream rises above zero."""
        frame = cls._collision_frame(episode)
        if frame is None:
            return []
        active = (pl.col(column).cast(pl.Float64) > 0.0).fill_null(False)
        return frame.filter(active & ~active.shift(1, fill_value=False)).get_column("t_ns").cast(pl.Int64).to_list()

    @staticmethod
    def _hit_obstacles(episode: AlignedEpisodeBundle) -> list[str]:
        contacts = episode.topics.get(ROBOT_COLLISION_CONTACTS_TOPIC) if episode.topics else None
        if contacts is None or len(contacts) == 0:
            return []
        return sorted({str(obstacle) for obstacle in contacts["obstacle_id"].drop_nulls() if obstacle})

    def _collision_counts(self, episode: AlignedEpisodeBundle, window: tuple[int, int] | None = None) -> dict[str, int | None]:
        """Detected contacts of each kind, with their onset in the window when given, or the stream's own onsets without a robot track."""
        contacts = self._contact_onsets(episode)
        counts: dict[str, int | None] = {}
        for name, column, kind in _COUNTS:
            if not self._recorded(episode, column):
                counts[name] = None
                continue
            onsets = self._stream_onsets(episode, column) if contacts is None else [t_ns for t_ns, contact_kind in contacts if kind is None or contact_kind == kind]
            counts[name] = sum(1 for t_ns in onsets if window is None or window[0] <= t_ns <= window[1])
        return counts

    def _contact_result(self, scope_slice: ScopeSlice) -> dict[str, typing.Any]:
        """One contact's own collision counts and its subject actor."""
        episode = scope_slice.full_episode
        return {
            "collision_amount": 1 if self._recorded(episode, "event_count") else None,
            "collision_amount_wall": int(scope_slice.identity.get("collider_kind") == "wall") if self._recorded(episode, "wall_count") else None,
            "collision_obstacles": [str(scope_slice.identity["obstacle_id"])],
            "collisions": [],
        }

    def calculate_for_scope(
        self,
        episode: AlignedEpisodeBundle,
        prior_results: dict[str, typing.Any],
        scope_slice: ScopeSlice | None = None,
    ) -> dict[str, typing.Any]:
        del prior_results
        if scope_slice is None or scope_slice.scope == MetricScope.ROBOT:
            return self.calculate(episode, {})
        if scope_slice.scope == MetricScope.ENCOUNTER:
            return {
                **self._collision_counts(scope_slice.full_episode, (scope_slice.t_start_ns, scope_slice.t_end_ns)),
                "collision_obstacles": self._hit_obstacles(episode),
            }
        if scope_slice.scope == MetricScope.CONTACT:
            return self._contact_result(scope_slice)
        raise ValueError(f"collision_metrics does not serve the {scope_slice.scope.value} scope")

    def calculate(self, episode: AlignedEpisodeBundle, prior_results: dict[str, typing.Any]) -> dict[str, typing.Any]:
        del prior_results
        result, success = outcome_verdict(episode.outcome_state, episode.outcome_info)
        counts = self._collision_counts(episode)
        collision_amount = counts["collision_amount"]
        max_collisions = int(self.metrics_config.get("max_collisions", DEFAULT_MAX_COLLISIONS))
        if result == UNRESOLVED:
            success_value: bool | None = None
            success_reason: str | None = NullReason.NOT_RECORDED.value
        elif collision_amount is None:
            success_value = None
            success_reason = NullReason.NO_SAMPLES.value
        else:
            success_value = success and collision_amount < max_collisions
            success_reason = None
        return {
            "collision_amount": counts["collision_amount"],
            "collision_amount_wall": counts["collision_amount_wall"],
            "collision_amount_static": counts["collision_amount_static"],
            "collision_amount_pedestrian": counts["collision_amount_pedestrian"],
            "success": success_value,
            f"success{NULL_REASON_SUFFIX}": success_reason,
            "collision_obstacles": self._hit_obstacles(episode),
            "collisions": [],
        }
