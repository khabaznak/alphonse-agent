"""Local owner activity projections over the bounded, append-only event journals."""
from __future__ import annotations

import hashlib
import json
import socket
import threading
from contextlib import contextmanager
from dataclasses import dataclass


class ChangeSignal:
    """Non-blocking, content-free wakes for local view monitors."""

    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()
        self._listeners = set()

    def changed(self):
        with self._lock:
            listeners = tuple(self._listeners)
        for writer in listeners:
            try:
                writer.send(b'1')
            except OSError:
                pass  # The socket closed or another wake is already pending.

    def listen(self, writer, active):
        with self._lock:
            if active:
                self._listeners.add(writer)
            else:
                self._listeners.discard(writer)


class EventBuffer(ChangeSignal, list):
    """Keep the runtime's append sink and notify its watchers."""

    def append(self, event):
        super().append(event)
        self.changed()


@contextmanager
def view_wakes(daemon, view):
    if view == 'activity':
        buffers = [events for events in (daemon.runtime.activity_events, daemon.runtime.ui_events)
                   if isinstance(events, EventBuffer)]
    elif view == 'session':
        buffers = [daemon.desktop_session_signal]
    else:
        yield []
        return
    reader, writer = socket.socketpair()
    with reader, writer:
        writer.setblocking(False)
        for events in buffers:
            events.listen(writer, True)
        try:
            yield [reader]
        finally:
            for events in buffers:
                events.listen(writer, False)


@dataclass(frozen=True)
class ActivityIndex:
    """Revision identity within one generation. Never retain rendered cards."""
    daemon_id: str
    sequence: int
    status: dict
    tasks: dict[str, tuple[int, str, str, int]]
    order: tuple[str, ...]
    ui_sequences: tuple[int, ...]


@dataclass(frozen=True)
class ActivitySnapshot:
    index: ActivityIndex
    data: dict | None


def _request_positions(conn, owner, tasks):
    """One indexed join for all retained tasks, without loading request bodies."""
    if not tasks:
        return {}
    rows = conn.execute("""
        SELECT ids.value, e.created_at, e.sequence
        FROM json_each(?) ids CROSS JOIN v2_conversation_events e
        WHERE e.source_message_id='inbound:' || ids.value AND e.owner_user_id=?
    """, (json.dumps(list(tasks)), owner))
    return {task: (created, sequence) for task, created, sequence in rows}


def visible_activity(conn, owner, events):
    """Keep deleted requests out of the live journal, including after reconnect.

    Look up only retained IDs against the owner's deletion records. A task
    with no conversation entry can still have legitimate live activity.
    """
    if not events or not conn.execute(
            "SELECT 1 FROM v2_conversation_tombstones WHERE owner_user_id=? LIMIT 1", (owner,)).fetchone():
        return events
    tasks = {str(item.get('task_id') or '').strip() for item in events}
    by_digest = {hashlib.sha256((prefix + task).encode()).hexdigest(): task
                 for task in tasks if task for prefix in ('inbound:', 'outbound:owner:')}
    rows = conn.execute("""
        SELECT t.source_digest FROM json_each(?) d CROSS JOIN v2_conversation_tombstones t
        WHERE t.owner_user_id=? AND t.source_digest=d.value
    """, (json.dumps(list(by_digest)), owner))
    deleted = {by_digest[row[0]] for row in rows}
    return [item for item in events if str(item.get('task_id') or '').strip() not in deleted]


def activity_snapshot(daemon, reader, conn, owner, monitor, base):
    # Copy only visible references under the journal locks. Entries receive
    # unique, increasing sequences and leave the journals by prefix eviction.
    with daemon._event_lock:
        daemon._collect_activity_events()
        events = [item for item in daemon._activity_event_journal
                  if item['integration_id'] == 'desktop' and item['channel_target'] == owner
                  and item['user'] == owner]
    with daemon._ui_event_lock:
        daemon._collect_ui_events()
        ui = [item for item in daemon._ui_event_journal if not item['user'] or item['user'] == owner]

    events = visible_activity(conn, owner, events)
    latest, first = {}, {}
    for event in events:
        task = str(event.get('task_id') or '').strip()
        if task and event.get('progress'):
            first.setdefault(task, event["occurred_at"])
            latest[task] = event
    positions = _request_positions(conn, owner, latest)
    work = daemon.active_work()
    status = dict(activity={'state': daemon.activity_status().get('state', 'idle')},
                  active_work=work if work.get('user') == owner else {}, queue=reader._inbound_queue_status())
    index = ActivityIndex(daemon.daemon_id, events[-1]['sequence'] if events else 0, status,
                          {task: (item['sequence'], first[task], *positions.get(task, ('', 0))) for task, item in latest.items()},
                          tuple(latest), tuple(item['sequence'] for item in ui))
    if monitor:
        return ActivitySnapshot(index, None)

    data = dict(daemon_id=index.daemon_id, status=status, events=events[-1:],
                next_sequence=index.sequence, next_ui_sequence=ui[-1]['sequence'] if ui else 0)
    if base is not None:
        revision, previous = base
        data.update(base_revision=revision, removed_tasks=[task for task in previous.tasks if task not in latest],
                    reuse_ui=index.ui_sequences == previous.ui_sequences)
        # Evicting the first of several events for a task can move its
        # insertion position even when its last progress event is unchanged.
        order = [task for task in previous.order if task in latest]
        order.extend(task for task in latest if task not in previous.tasks)
        if tuple(order) != index.order:
            data['task_order'] = index.order
        latest = {task: item for task, item in latest.items() if previous.tasks.get(task) != index.tasks[task]}

    # The compatibility poll's progress cursors are independent of this reader.
    reader._desktop_progress_surfaces = {}
    reader._desktop_progress_closures = {}
    updates = [dict(item, progress=dict(item['progress'], first_activity_at=first[task]))
               for task, item in latest.items()]
    progress = reader._a2ui_task_progress_events(updates, client_id='watch', user=owner,
                                                 project_id='', request_positions=positions)
    cards = [] if data.get('reuse_ui') else reader._a2ui_scheduled_task_events(ui, project_id='')
    data.update(progress_count=len(progress), ui_events=progress + cards)
    return ActivitySnapshot(index, data)
