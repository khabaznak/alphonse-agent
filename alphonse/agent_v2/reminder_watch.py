"""Local revision streams for reminders and authorized workspace views."""
from __future__ import annotations

import hashlib
import json
import os
import select
import socket
import sqlite3
import stat
import threading
import time
from contextlib import closing, suppress
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .core.intelligence.simple_loop.owner_recovery_triage import active_owner_id
from .database import observe_commits
from .desktop_activity import ActivityIndex, ActivitySnapshot, view_wakes
from .owner_reminder_snapshot import reminder_snapshot
from .desktop_views import read_connection, validate_scope, watch_enabled, workspace_snapshot

_HEARTBEAT = 3.0
_MAX_WATCHES = 12  # Nine simultaneous views plus headroom during navigation.


def _identity(path):
    info = os.stat(path)
    return info.st_dev, info.st_ino


class _View:
    """Number distinct committed projections within one connection.

    A hint is never proof of a change. Compare only data the caller could
    read, including the access deadline. No durable cursor survives a restore.
    """

    def __init__(self, source, owner, name, scope, daemon):
        self.name = name
        self.scope = scope
        self.daemon = daemon
        self.source = source
        self.owner = owner
        self.identity = _identity(source.db_path)
        self.generation = uuid4().hex
        self.lock = threading.Lock()
        self.content_key = None
        self.activity_base: tuple[int, ActivityIndex] | None = None
        self.revision = 0
        self.expiry = None
        self.grant = None
        self.version = None

    def remaining(self):
        waits = [_HEARTBEAT]
        if self.expiry is not None:
            waits.append((self.expiry - datetime.now(timezone.utc)).total_seconds())
        if self.grant is not None:
            clock = getattr(getattr(self.daemon.runtime, 'queue', None), '_owner_schedule_clock', None)
            now = clock() if clock and self.name != 'conversation' else datetime.now(timezone.utc)
            waits.append((self.grant - now).total_seconds())
        return max(0, min(waits))

    def _project(self, monitor, base_revision):
        if self.name == 'reminders':
            result = reminder_snapshot(self.source, self.owner, watched=True, monitor=monitor)
            self.grant = datetime.fromisoformat(result['expires_at']) if 'expires_at' in result else None
            return result, result
        # Only the last response prepared for this registration can be a
        # base. A monitor observation never means the client applied a read.
        base = self.activity_base if self.activity_base and base_revision == self.activity_base[0] else None
        data, self.expiry, self.grant = workspace_snapshot(
            self.daemon, self.source.db_path, self.owner, self.name, self.scope, monitor, base)
        if isinstance(data, ActivitySnapshot):
            return dict(user=self.owner, view=self.name, scope=self.scope, data=data.data), data.index
        # Generation time is metadata. Including it would invalidate an
        # unchanged Household list on each unrelated database commit.
        content = {key: value for key, value in data.items() if key != 'generated_at'}
        result = dict(user=self.owner, view=self.name, scope=self.scope, data=data)
        if self.grant:
            result['expires_at'] = content['expires_at'] = self.grant.isoformat()
        return result, content

    def read(self, monitor=None, *, base_revision=None):
        with self.lock:
            if self.identity != _identity(self.source.db_path):
                raise ConnectionError
            if monitor is not None:
                # Sample *before* reading. A concurrent commit may cause an
                # extra comparison but cannot be mistaken for an applied one.
                version = monitor.execute('PRAGMA data_version').fetchone()[0]
                if self.name == 'activity':
                    daemon = self.daemon
                    version = (version, daemon._activity_event_sequence, daemon._ui_event_sequence,
                               len(daemon.runtime.activity_events), len(daemon.runtime.ui_events),
                               daemon.activity_status()['state'], daemon.active_work())
                elif self.name == 'session':
                    version = (version, self.daemon.desktop_delivery_revision(self.owner))
                if version == self.version and self.remaining() > 0:
                    if active_owner_id(monitor) != self.owner:
                        raise PermissionError
                    return self.revision
                self.version = version
            result, content = self._project(monitor, base_revision)
            if self.identity != _identity(self.source.db_path):
                raise ConnectionError
            key = content if isinstance(content, ActivityIndex) else hashlib.sha256(
                json.dumps(content, sort_keys=True).encode()).digest()
            if self.content_key != key:
                self.revision += 1
                self.content_key = key
            if monitor is not None:
                return self.revision
            if isinstance(content, ActivityIndex):
                self.activity_base = (self.revision, content)
            return dict(result, generation=self.generation, revision=self.revision)


def _send(connection, **notice):
    connection.sendall((json.dumps(notice, separators=(',', ':')) + '\n').encode())


class DesktopWatches:
    """Bound stream lifetime and backpressure independently of command IPC."""

    def __init__(self, daemon, authorize, current_source):
        self.daemon = daemon
        self.current_source = current_source
        self.authorize = authorize
        self.condition = threading.Condition()
        self.connections = set()
        self.views = {}
        self.listener = None
        self.thread = None
        self.identity = None

    def start(self, path):
        with self.condition:
            if self.listener:
                return
            self.path = Path(str(path) + '.watch')
            if self.path.exists():
                old = self.path.lstat()
                if not stat.S_ISSOCK(old.st_mode) or old.st_uid != os.getuid():
                    raise FileExistsError
                with socket.socket(socket.AF_UNIX) as probe:
                    probe.settimeout(0.2)
                    try:
                        probe.connect(str(self.path))
                    except ConnectionRefusedError:
                        if _identity(self.path) == (old.st_dev, old.st_ino):
                            self.path.unlink()
                    else:
                        raise FileExistsError
            listener = socket.socket(socket.AF_UNIX)
            try:
                listener.bind(str(self.path))
                self.identity = _identity(self.path)
                self.path.chmod(0o600)
                listener.listen(_MAX_WATCHES)
                listener.settimeout(0.5)
                self.listener = listener
                self.thread = threading.Thread(target=self._serve, args=(listener,), daemon=True)
                self.thread.start()
            except Exception:
                listener.close()
                self.listener = None
                self._unlink()
                raise

    def _unlink(self):
        with suppress(FileNotFoundError):
            if self.identity and _identity(self.path) == self.identity:
                self.path.unlink()
        self.identity = None

    def stop(self):
        with self.condition:
            if self.listener:
                self.listener.close()
                self.listener = None
            for connection in self.connections:
                with suppress(OSError):
                    connection.shutdown(socket.SHUT_RDWR)
            self._unlink()
        if self.thread and self.thread.is_alive():
            self.thread.join(1)

    def wait_quiescent(self, timeout):
        with self.condition:
            return self.condition.wait_for(lambda: not self.connections and not self.listener, timeout)

    def snapshot(self, source, owner, generation, name='reminders', scope=None, *, base_revision=None):
        with self.condition:
            view = self.views.get(generation) if isinstance(generation, str) else None
        if (not view or view.source is not source or view.owner != owner or view.name != name
                or view.scope != scope or not watch_enabled(name)):
            raise PermissionError('desktop_view_denied')
        result = view.read(base_revision=base_revision)
        with self.condition:
            if self.views.get(generation) is not view or not self.listener:
                raise PermissionError('desktop_view_retired')
        return result

    def _serve(self, listener):
        while listener is self.listener:
            try:
                connection, _ = listener.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with self.condition:
                if listener is not self.listener or len(self.connections) >= _MAX_WATCHES:
                    connection.close()
                    continue
                self.connections.add(connection)
                try:
                    threading.Thread(target=self._handle, args=(connection,), daemon=True).start()
                except RuntimeError:
                    self.connections.remove(connection)
                    connection.close()

    def _handle(self, connection):
        view = None
        try:
            connection.settimeout(1)
            with connection.makefile('rb') as reader:
                line = reader.readline(512)
                if not line.endswith(b'\n'):
                    return
                request = json.loads(line)
            if (not isinstance(request, dict) or set(request) != {'version', 'method', 'params'}
                    or type(request['version']) is not int or request['version'] != 1
                    or not isinstance(request['params'], dict)):
                raise PermissionError
            params = request['params']
            if request['method'] == 'watch_reminders' and set(params) == {'user'}:
                name, scope = 'reminders', None
            elif request['method'] == 'watch_view' and set(params) == {'view', 'user', 'scope'}:
                name, scope = params['view'], params['scope']
                validate_scope(name, scope)
            else:
                raise PermissionError
            owner, source = self.authorize(connection, name)
            if params['user'] != owner.user_id or not watch_enabled(name):
                raise PermissionError
            view = _View(source, owner.user_id, name, scope, self.daemon)
            with self.condition:
                self.views[view.generation] = view
            self._stream(connection, view)
        except PermissionError:
            with suppress(OSError):
                _send(connection, kind='denied')
        except (ValueError, RecursionError, OSError, sqlite3.Error):
            pass  # Malformed, stalled or uncertain connection. Reconnect with a fresh generation.
        finally:
            connection.close()
            with self.condition:
                if view:
                    self.views.pop(view.generation, None)
                self.connections.remove(connection)
                self.condition.notify_all()

    def _stream(self, connection, view):
        path = view.source.db_path
        with (closing(read_connection(path)) as monitor, observe_commits(path, monitor) as wake,
              view_wakes(self.daemon, view.name) as signals):
            last = None
            deadline = time.monotonic()
            while True:
                if self.current_source(view.name) is not view.source or not watch_enabled(view.name):
                    raise PermissionError
                revision = view.read(monitor)
                if revision != last or time.monotonic() >= deadline:
                    kind = 'ready' if last is None else 'changed' if last != revision else 'heartbeat'
                    _send(connection, kind=kind, generation=view.generation, revision=revision)
                    last = revision
                    deadline = time.monotonic() + _HEARTBEAT
                # Coalesce dense commit bursts. Never push back a heartbeat
                # or a grant deadline, and never delay a command.
                next_check = time.monotonic() + 0.05
                delay = max(0, min(deadline - time.monotonic(), view.remaining()))
                ready, _, _ = select.select([connection, wake, *signals], [], [], delay)
                if connection in ready:
                    return
                if ready:
                    delay = min(next_check - time.monotonic(), deadline - time.monotonic(), view.remaining())
                    if delay > 0 and select.select([connection], [], [], delay)[0]:
                        return
                    for signal in ready:
                        signal.recv(65536)
