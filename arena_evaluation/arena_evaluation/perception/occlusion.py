"""How much of a person the robot cannot see: sight lines blocked by walls (the map) or by other people."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from nav_msgs.msg import OccupancyGrid
from shapely.geometry import LineString, Point

SIGHT_LINES = 5  # spread across the person's width
OCCUPIED = 50  # occupancy value from which a map cell is a wall


@dataclass
class Grid:
    occupied: np.ndarray  # (rows, cols) bool
    resolution: float
    origin_x: float
    origin_y: float

    @classmethod
    def from_msg(cls, msg: OccupancyGrid) -> Grid:
        cells = np.array(msg.data, dtype=np.int16).reshape(msg.info.height, msg.info.width)
        return cls(cells >= OCCUPIED, msg.info.resolution, msg.info.origin.position.x, msg.info.origin.position.y)

    def blocks(self, start: tuple[float, float], end: tuple[float, float]) -> bool:
        """Whether a wall cell lies on the straight line from start to end."""
        steps = int(math.dist(start, end) / self.resolution) + 1
        xs = np.linspace(start[0], end[0], steps)
        ys = np.linspace(start[1], end[1], steps)
        cols = ((xs - self.origin_x) / self.resolution).astype(int)
        rows = ((ys - self.origin_y) / self.resolution).astype(int)
        inside = (rows >= 0) & (rows < self.occupied.shape[0]) & (cols >= 0) & (cols < self.occupied.shape[1])
        return bool(self.occupied[rows[inside], cols[inside]].any())


def occlusion(robot: tuple[float, float], person: tuple[float, float], radius: float, others: list[tuple[float, float]], grid: Grid | None) -> float:
    """Fraction (0 to 1) of the sight lines from the robot to points across the person that are blocked."""
    dx, dy = person[0] - robot[0], person[1] - robot[1]
    length = math.hypot(dx, dy)
    if length == 0:
        return 0.0
    side_x, side_y = -dy / length, dx / length  # unit vector across the person, seen from the robot
    nearer = [Point(o) for o in others if math.dist(robot, o) < length]
    blocked = 0
    for offset in np.linspace(-radius, radius, SIGHT_LINES):
        target = (person[0] + offset * side_x, person[1] + offset * side_y)
        line = LineString([robot, target])
        hidden_by_wall = grid is not None and grid.blocks(robot, target)
        hidden_by_person = False
        for other in nearer:
            if line.distance(other) < radius:
                hidden_by_person = True
        if hidden_by_wall or hidden_by_person:
            blocked += 1
    return blocked / SIGHT_LINES
