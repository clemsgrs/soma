"""The lock a launch holds while it writes a cache entry (ADR 0032).

A launch reads an entry without the lock. Only when the entry lacks some of its samples
does it take the entry's lock, resolve the entry again under it, and write what is still
missing. A launch that finds the lock taken waits for its holder, then gets a cache hit,
or resumes what a holder that died left.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from pathlib import Path

from soma._internal.file_lock import exclusive_lock

#: The lock file inside each cache entry, next to ``cache_metadata.json``. A directory that
#: holds only this file is no entry.
ENTRY_LOCK_NAME = "entry.lock"


def entry_lock(cache_dir: Path | str, *, kind: str) -> AbstractContextManager[None]:
    """Hold the lock of the ``kind`` cache entry at ``cache_dir`` while writing it."""
    cache_dir = Path(cache_dir)
    return exclusive_lock(cache_dir / ENTRY_LOCK_NAME, name=f"the {kind} cache entry {cache_dir}")
