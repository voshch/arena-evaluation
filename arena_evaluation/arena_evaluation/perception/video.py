"""Top-down video of one recorded episode: the map, the robot, the simulator's people and the robot's estimate."""

from __future__ import annotations

import math
import pathlib

import matplotlib

matplotlib.use("Agg")  # no display in the container

import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter

from arena_evaluation.perception.episodes import MAX_RANGE, perceived_topics, read_episode, read_map
from arena_evaluation.perception.metrics import FRONT_HALF_ANGLE, GATE, match

FPS = 10  # one video frame per perceived_peds message


def write_video(mcap: pathlib.Path, out: pathlib.Path, title: str) -> int:
    """Write out (.mp4) for the episode in mcap; returns the number of frames drawn."""
    topics = perceived_topics(mcap)
    frames = read_episode(mcap, 0, topics[0]) if topics else []
    if not frames:
        return 0
    grid = read_map(mcap)
    fig, ax = plt.subplots(figsize=(8, 8), dpi=100)
    writer = FFMpegWriter(fps=FPS)
    with writer.saving(fig, str(out), dpi=100):
        for frame in frames:
            ax.clear()
            if grid is not None:
                height, width = grid.occupied.shape
                extent = (grid.origin_x, grid.origin_x + width * grid.resolution, grid.origin_y, grid.origin_y + height * grid.resolution)
                ax.imshow(grid.occupied, origin="lower", extent=extent, cmap="Greys", vmin=0, vmax=1.5)
            x, y, yaw = frame.robot
            ax.add_patch(plt.Circle((x, y), MAX_RANGE, fill=False, linestyle=":", color="grey"))
            for side in (-1, 1):  # the camera's view
                ax.plot([x, x + MAX_RANGE * math.cos(yaw + side * FRONT_HALF_ANGLE)], [y, y + MAX_RANGE * math.sin(yaw + side * FRONT_HALF_ANGLE)], color="orange", linewidth=0.8)
            ax.plot(x, y, "o", markersize=10, color="tab:blue")
            ax.arrow(x, y, math.cos(yaw), math.sin(yaw), color="tab:blue", width=0.1, length_includes_head=True)
            found = {t for t, _, _ in match(frame)}
            for i, person in enumerate(frame.truth):
                ax.add_patch(plt.Circle((person.x, person.y), GATE, color="tab:green" if i in found else "tab:red", alpha=0.35))
            for person in frame.estimate:
                ax.plot(person.x, person.y, "kx", markersize=8)
                ax.arrow(person.x, person.y, person.vx, person.vy, color="black", width=0.02, length_includes_head=True)
                ax.annotate(str(person.id), (person.x, person.y), textcoords="offset points", xytext=(5, 5), fontsize=8)
            ax.set_xlim(x - MAX_RANGE - 1, x + MAX_RANGE + 1)  # follow the robot
            ax.set_ylim(y - MAX_RANGE - 1, y + MAX_RANGE + 1)
            ax.set_aspect("equal")
            ax.set_title(f"{title}   t = {frame.stamp - frames[0].stamp:4.1f} s\ngreen: person found, red: missed, x: estimate with id and velocity (1 s)")
            writer.grab_frame()
    plt.close(fig)
    return len(frames)
