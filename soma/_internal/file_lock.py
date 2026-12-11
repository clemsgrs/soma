"""An exclusive ``flock`` that independent launches share, and that records its holder."""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import socket
from datetime import datetime
from pathlib import Path
from typing import Iterator

logger = logging.getLogger("soma.lock")

#: The lock files this process holds: taking one of them again runs at once.
_HELD: set[str] = set()


@contextlib.contextmanager
def exclusive_lock(path: Path | str, *, name: str) -> Iterator[None]:
    """Run the block holding an exclusive ``flock`` on ``path``, created if missing.

    When another process holds the lock, this one logs one line that names ``name`` and
    the holder (its host, process id and the time it took the lock), waits with no
    timeout, and logs one line when it gets the lock. The holder writes those three
    values into the file, and clears them when it lets go. The kernel releases the lock
    when its holder dies, so a killed process leaves no lock behind. Where the file
    system refuses the lock, a warning is logged and the block runs without it. A
    process that already holds ``path`` runs the block at once.
    """
    path = Path(path)
    key = os.path.abspath(path)
    if key in _HELD:
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        if not _acquire(fd, path, name):
            yield
            return
        _HELD.add(key)
        try:
            _record_holder(fd)
            yield
        finally:
            _HELD.discard(key)
            with contextlib.suppress(OSError):
                os.ftruncate(fd, 0)
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _acquire(fd: int, path: Path, name: str) -> bool:
    """Take the lock, waiting for its holder; False when the file system refuses it."""
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        pass
    except OSError as exc:
        _refused(path, exc)
        return False
    logger.info("Waiting for %s, held by %s.", name, _holder(fd))
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
    except OSError as exc:
        _refused(path, exc)
        return False
    logger.info("Got %s.", name)
    return True


def _refused(path: Path, exc: OSError) -> None:
    logger.warning("Could not lock %s (%s); going on without the lock.", path, exc)


def _record_holder(fd: int) -> None:
    record = {
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "since": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    with contextlib.suppress(OSError):
        os.ftruncate(fd, 0)
        os.pwrite(fd, (json.dumps(record) + "\n").encode("utf-8"), 0)


def _holder(fd: int) -> str:
    """The holder the lock file names, as a phrase."""
    try:
        record = json.loads(os.pread(fd, 4096, 0).decode("utf-8"))
        return f"process {int(record['pid'])} on {record['host']} (since {record['since']})"
    except (OSError, ValueError, KeyError, TypeError):
        return "another process, which has not recorded itself yet"
