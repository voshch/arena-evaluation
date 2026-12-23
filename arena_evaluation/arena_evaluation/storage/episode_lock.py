"""The lock a recorder holds on the directory of the episode it writes, gone with its process."""

from __future__ import annotations

import contextlib
import fcntl
import os
import pathlib


def hold(episode_dir: pathlib.Path) -> int:
    """Lock an episode directory as being recorded until the returned descriptor is closed."""
    descriptor = os.open(episode_dir, os.O_RDONLY | os.O_DIRECTORY)
    with contextlib.suppress(OSError):
        fcntl.flock(descriptor, fcntl.LOCK_SH)
    return descriptor


def is_recording(episode_dir: pathlib.Path) -> bool:
    """True while a live recorder writes the episode."""
    descriptor = os.open(episode_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:
        return False
    finally:
        os.close(descriptor)
    return False
