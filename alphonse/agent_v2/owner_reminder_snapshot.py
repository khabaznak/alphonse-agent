"""Read-only owner widget projection. Never claim a cue or send an alert here."""
from __future__ import annotations

import json
from datetime import datetime, timezone

from .desktop_reminder_series import open_rows
from .core.scheduled_tasks import OWNER_TELEGRAM_REMINDER
from .core.intelligence.simple_loop.owner_recovery_triage import active_owner_id
from .core.intelligence.simple_loop.owner_telegram_reminders import visible_reminder_locked


def schedule_deadline(result, deadlines, *fields):
    """Expose an access deadline only for rows in the returned range and page."""
    if deadlines:
        expiry = min((deadlines[row['scheduled_task_id']] for field in fields for row in result[field]
                      if row['scheduled_task_id'] in deadlines), default=None)
        if expiry:
            result['expires_at'] = expiry.isoformat()
    return result


def visible_schedule(runtime, actor, task, grant_deadlines):
    """An unswept delegated schedule must not outlive the widget's authority."""
    if (task.status != 'active' or task.job_kind != OWNER_TELEGRAM_REMINDER
            or 'reminder_grant' not in task.origin_channel):
        return True
    if actor != task.owner_user_id:
        return False
    clock = getattr(getattr(runtime, 'queue', None), '_owner_schedule_clock', None)
    now = clock() if clock else datetime.now(timezone.utc)
    with runtime.schedule_store._connect() as conn:
        try:
            reminder = visible_reminder_locked(conn, task.scheduled_task_id, now)
            if not reminder or not reminder['delegated'] or reminder['owner_id'] != actor:
                return False
            row = conn.execute('SELECT expires_at FROM v2_owner_reminder_grants WHERE owner_id=? AND version=?',
                               (actor, task.origin_channel['reminder_grant'])).fetchone()
            if not row:
                return False
            if row['expires_at'] is not None:
                grant_deadlines[task.scheduled_task_id] = datetime.fromisoformat(row['expires_at'])
        except (ValueError, TypeError, KeyError, OverflowError):
            return False
    return True


def _telegram(conn, owner, now):
    for row in conn.execute("""SELECT t.scheduled_task_id,t.origin_channel_json,o.request_message_id
            FROM v2_scheduled_tasks t JOIN v2_owner_schedule_telegram_origins o
                ON o.scheduled_task_id=t.scheduled_task_id
            WHERE t.owner_user_id=? AND t.status='active' AND t.job_kind=?
            ORDER BY t.next_run_at,t.scheduled_task_id""", (owner, OWNER_TELEGRAM_REMINDER)):
        key = row['scheduled_task_id']
        try:
            reminder = visible_reminder_locked(conn, key, now)
            if not reminder:
                continue
        except (ValueError, TypeError, KeyError, OverflowError):
            continue
        item = dict(id=key, channel='telegram', due_at=reminder['due_at'], message=reminder['text'],
                    state=reminder['delivery'], delegated=reminder['delegated'])
        expires = None
        if reminder['delegated']:
            version = json.loads(row['origin_channel_json'])['reminder_grant']
            grant = conn.execute('SELECT activity,expires_at FROM v2_owner_reminder_grants WHERE owner_id=? AND version=?',
                                 (owner, version)).fetchone()
            item['activity'] = grant['activity']
            expires = grant['expires_at']
        yield item, row['request_message_id'], expires


def reminder_snapshot(queue, owner_id, *, watched=False, monitor=None):
    """Keep operation state, grants and current address authorization on the same SQLite snapshot."""
    if not queue.experimental_claim_fencing or not owner_id:
        raise PermissionError('owner_reminder_snapshot_unavailable')
    # The watch owns an existing read-only connection. End each transaction
    # here, before waiting for a socket or the next commit.
    with (monitor if monitor is not None else queue._connect()) as conn:
        conn.execute('BEGIN')
        if owner_id != active_owner_id(conn):
            raise PermissionError('owner_reminder_snapshot_unavailable')
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        deadlines = []
        items = []
        origins = {}
        if 'owner_desktop_reminders' in tables:
            for row in open_rows(conn, owner_id, limit=-1):
                items.append(dict(id=row['id'], channel='desktop', message=row['message'], due_at=row['due_at'],
                                  state='paused' if row.get('paused') else row['state']))
                if watched:
                    items[-1]['series_id'] = row.get('series_id')
            if items and 'v2_conversation_events' in tables:
                origins = dict(conn.execute("""SELECT id,request_id FROM owner_desktop_reminders
                    WHERE owner_id=? AND state IN ('pending','offered')""", (owner_id,)))
        if {'v2_owner_schedule_telegram_origins', 'v2_owner_telegram_replies', 'v2_scheduled_tasks'} <= tables:
            for item, request_id, expires in _telegram(conn, owner_id, queue._owner_schedule_clock()):
                if expires:
                    deadlines.append(expires)
                items.append(item)
                origins[item['id']] = request_id
        if origins and 'v2_conversation_events' in tables:
            events = {(row[0], row[1]): row[2] for row in conn.execute("""SELECT source, source_message_id, created_at
                FROM v2_conversation_events WHERE owner_user_id=? AND speaker_id=? AND role='user'
                  AND visibility='private' AND shared_with='[]' AND provenance='recorded'
                  AND source_message_id IN (SELECT value FROM json_each(?))""",
                (owner_id, owner_id, json.dumps(['inbound:' + mid for mid in origins.values()])))}
            for item in items:
                request = 'inbound:' + origins.get(item['id'], '')
                if (item['channel'], request) in events:
                    item['origin_at'] = events[item['channel'], request]
        items.sort(key=lambda item: (item['due_at'], item['id']))
        result = {'owner_id': owner_id, 'items': items}
        if watched and deadlines:
            result['expires_at'] = min(deadlines)
        return result
