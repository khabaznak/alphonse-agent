"""Shared SQLite configuration and schema migration bookkeeping for Alphonse v2."""

from __future__ import annotations

import os
import socket
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

DEFAULT_BUSY_TIMEOUT_MS = 5_000
DEFAULT_DATABASE_NAME = "alphonse-v2.sqlite3"
_LOCK_RETRY_COUNT = 0
_LOCK_RETRY_GUARD = threading.Lock()


# SQLite reports table/column accesses at statement preparation, including
# triggers. Keep a conservative union for each connection's lifetime so a
# cached statement never loses its dependencies on a later execution.
_Accesses = set[tuple[str, str | None]]
_OBSERVERS: dict[str, dict[socket.socket, _Accesses]] = {}
_OBSERVER_LOCK = threading.Lock()


def _track_writes(connection):
    writes: _Accesses = set()

    def record(action, table, column, database, source):
        if action == sqlite3.SQLITE_UPDATE:
            writes.add((table, column))
        elif action == sqlite3.SQLITE_INSERT or action == sqlite3.SQLITE_DELETE:
            writes.add((table, None))
        return sqlite3.SQLITE_OK

    connection.set_authorizer(record)
    return writes


@contextmanager
def observe_commits(db_path, monitor):
    """Wake a dedicated reader for commits touching its query dependencies.

    These are hints only. Keep an independent check for external writers,
    explicit SQL COMMIT, changes during discovery and lost notifications.
    """
    reads: _Accesses = set()

    def record(action, table, column, database, source):
        if action == sqlite3.SQLITE_READ:
            reads.add((table, None))  # Insert or delete can change membership.
            reads.add((table, column))
        return sqlite3.SQLITE_OK

    key = os.path.abspath(db_path)
    reader, writer = socket.socketpair()
    with reader, writer:
        writer.setblocking(False)
        monitor.set_authorizer(record)
        with _OBSERVER_LOCK:
            _OBSERVERS.setdefault(key, {})[writer] = reads
        try:
            yield reader
        finally:
            with _OBSERVER_LOCK:
                del _OBSERVERS[key][writer]
                if not _OBSERVERS[key]:
                    del _OBSERVERS[key]
            monitor.set_authorizer(None)


class AlphonseSQLiteConnection(sqlite3.Connection):
    """Connection with bounded telemetry-producing retries after SQLite's busy wait."""

    _path = ''
    _writes: _Accesses | None = None

    def _notify(self):
        with _OBSERVER_LOCK:
            targets = tuple(_OBSERVERS.get(self._path, {}).items())
        for writer, reads in targets:
            # Older connections have no write metadata. Always wake for them.
            if self._writes and reads and self._writes.isdisjoint(reads):
                continue
            try:
                writer.send(b'1')
            except OSError:
                pass  # Closed or a wake is already pending. Never block a writer.

    def commit(self):
        notify = bool(_OBSERVERS and self.in_transaction and self.total_changes)
        super().commit()
        if notify:
            self._notify()

    def __exit__(self, exc_type, exc, traceback):
        # sqlite3's context manager commits internally, bypassing commit().
        notify = bool(_OBSERVERS and exc_type is None and self.in_transaction and self.total_changes)
        result = super().__exit__(exc_type, exc, traceback)
        if notify:
            self._notify()
        return result

    def execute(self, sql: str, parameters=(), /):  # type: ignore[override]
        for attempt in range(3):
            try:
                return super().execute(sql, parameters)
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc).lower() or attempt == 2:
                    raise
                _record_lock_retry()
                time.sleep(0.025 * (2**attempt))
        raise AssertionError("unreachable")


def default_database_path() -> Path:
    configured = str(os.getenv("ALPHONSE_V2_DB_PATH") or "").strip()
    return Path(configured).expanduser() if configured else Path.home() / ".alphonse" / DEFAULT_DATABASE_NAME


def connect_database(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(
        path,
        timeout=DEFAULT_BUSY_TIMEOUT_MS / 1000,
        factory=AlphonseSQLiteConnection,
    )
    connection._path = os.path.abspath(path)
    configure_connection(connection, persistent=True)
    if connection._path in _OBSERVERS:
        connection._writes = _track_writes(connection)
    return connection


def configure_connection(connection: sqlite3.Connection, *, persistent: bool) -> sqlite3.Connection:
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute(f"PRAGMA busy_timeout = {DEFAULT_BUSY_TIMEOUT_MS}")
    if persistent:
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA synchronous = NORMAL")
    ensure_schema_migrations(connection)
    return connection


def ensure_schema_migrations(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS v2_schema_migrations (
          migration_id TEXT PRIMARY KEY,
          applied_at TEXT NOT NULL,
          details_json TEXT NOT NULL DEFAULT '{}'
        ) STRICT
        """
    )


def migration_applied(connection: sqlite3.Connection, migration_id: str) -> bool:
    row = connection.execute(
        "SELECT 1 FROM v2_schema_migrations WHERE migration_id = ?",
        (str(migration_id or "").strip(),),
    ).fetchone()
    return row is not None


def record_migration(connection: sqlite3.Connection, migration_id: str, *, details_json: str = "{}") -> None:
    connection.execute(
        """
        INSERT OR IGNORE INTO v2_schema_migrations (migration_id, applied_at, details_json)
        VALUES (?, ?, ?)
        """,
        (
            str(migration_id or "").strip(),
            datetime.now(timezone.utc).isoformat(),
            str(details_json or "{}"),
        ),
    )


def lock_retry_count() -> int:
    with _LOCK_RETRY_GUARD:
        return _LOCK_RETRY_COUNT


def _record_lock_retry() -> None:
    global _LOCK_RETRY_COUNT
    with _LOCK_RETRY_GUARD:
        _LOCK_RETRY_COUNT += 1


@contextmanager
def transaction(db_path: str | Path, *, immediate: bool = False) -> Iterator[sqlite3.Connection]:
    connection = connect_database(db_path)
    try:
        connection.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
