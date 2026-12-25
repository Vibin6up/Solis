"""Stdlib-only cross-process ``flock``, atomic file I/O, and Unix socket helpers.

This leaf module intentionally imports only Python standard-library packages so
``localrsi.solis.identity``, ``localrsi.daemon.solisd``, and
``localrsi.sleep.sleep_runner`` can share locking and permission primitives
without circular imports.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import socket
import stat
import struct
import threading

_TLS = threading.local()


def _lock_table() -> dict[str, list[object]]:
    table = getattr(_TLS, "locks", None)
    if table is None:
        table = {}
        _TLS.locks = table
    return table


def ensure_state_dir(path: str | Path) -> Path:
    """Create a state directory and restrict permissions to owner-only (``0o700``)."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(p, 0o700)
    except OSError:
        pass
    return p


def chmod_private(path: str | Path, mode: int = 0o600) -> None:
    """Apply restrictive file permissions (default ``0o600``), ignoring missing files."""
    try:
        os.chmod(path, mode)
    except FileNotFoundError:
        pass


def atomic_write_bytes(path: str | Path, data: bytes, mode: int = 0o600) -> None:
    """Atomically write bytes via temp file + ``chmod`` + ``fsync`` + ``os.replace``."""
    target = Path(path)
    tmp = target.parent / f".{target.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        chmod_private(tmp, mode)
        os.replace(tmp, target)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def atomic_write_text(path: str | Path, text: str, mode: int = 0o600) -> None:
    """Atomically write UTF-8 text via temp file + ``chmod`` + ``fsync`` + ``os.replace``."""
    atomic_write_bytes(path, text.encode("utf-8"), mode=mode)


@contextmanager
def state_lock(
    state_dir: str | Path,
    exclusive: bool = True,
    nonblocking: bool = False,
) -> Iterator[None]:
    """Acquire ``.solis.lock`` via ``fcntl.flock`` with per-thread re-entrancy.

    Separate threads and separate OS processes open independent file
    descriptions so ``flock`` strictly serializes across both threads and
    processes. Same-thread nested calls (for example ``SleepRunner.run_once``
    calling ``store.save`` and ``inbox.clear_ids``) increment a depth counter
    instead of self-deadlocking.
    """
    sdir = ensure_state_dir(state_dir)
    lock_path = sdir / ".solis.lock"
    key = os.path.realpath(str(lock_path))
    table = _lock_table()

    existing = table.get(key)
    if existing is not None:
        held_exclusive = bool(existing[1])
        if exclusive and not held_exclusive:
            raise RuntimeError(f"Cannot upgrade shared state_lock to exclusive on {lock_path}")
        existing[2] = int(existing[2]) + 1
        try:
            yield
        finally:
            existing[2] = int(existing[2]) - 1
        return

    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    chmod_private(lock_path, 0o600)
    flags = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    if nonblocking:
        flags |= fcntl.LOCK_NB
    try:
        fcntl.flock(fd, flags)
    except BaseException:
        os.close(fd)
        raise

    entry: list[object] = [fd, exclusive, 1]
    table[key] = entry
    try:
        yield
    finally:
        table.pop(key, None)
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


class DaemonInstanceLock:
    """Exclusive non-blocking ``.daemon.lock`` preventing duplicate ``solisd`` processes."""

    def __init__(self, state_dir: str | Path) -> None:
        self.state_dir = ensure_state_dir(state_dir)
        self.lock_path = self.state_dir / ".daemon.lock"
        self._fd: int | None = None

    def acquire(self) -> None:
        if self._fd is not None:
            return
        ensure_state_dir(self.state_dir)
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        chmod_private(self.lock_path, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(fd)
            raise RuntimeError(
                f"Another solisd daemon is already running for {self.state_dir}"
            ) from exc
        except BaseException:
            os.close(fd)
            raise
        try:
            os.ftruncate(fd, 0)
            os.write(fd, f"{os.getpid()}\n".encode("ascii"))
        except OSError:
            pass
        self._fd = fd

    def release(self) -> None:
        fd = self._fd
        self._fd = None
        if fd is None:
            return
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def __enter__(self) -> DaemonInstanceLock:
        self.acquire()
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.release()


def peer_uid(conn: socket.socket) -> int | None:
    """Return remote peer UID via Linux ``SO_PEERCRED``, or ``None`` if unavailable."""
    if not hasattr(socket, "SO_PEERCRED"):
        return None
    raw = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
    _pid, uid, _gid = struct.unpack("3i", raw)
    return int(uid)


def validate_socket_path_for_bind(sock_path: Path) -> None:
    """Ensure ``sock_path`` can be safely bound without clobbering foreign or regular files."""
    sock_path.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(sock_path):
        st = os.lstat(sock_path)
        if st.st_uid != os.geteuid():
            raise PermissionError(
                f"Refusing to overwrite socket not owned by current UID: {sock_path}"
            )
        if not stat.S_ISSOCK(st.st_mode):
            raise PermissionError(f"Refusing to unlink non-socket path: {sock_path}")
        sock_path.unlink()


__all__ = [
    "DaemonInstanceLock",
    "atomic_write_bytes",
    "atomic_write_text",
    "chmod_private",
    "ensure_state_dir",
    "peer_uid",
    "state_lock",
    "validate_socket_path_for_bind",
]
