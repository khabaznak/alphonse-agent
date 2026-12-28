"""Read-only local workspace projections. No delivery, provider calls or mutation."""
from __future__ import annotations

import json
import os
from contextlib import closing, nullcontext
from copy import copy
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from .agenda import agenda
from .desktop_activity import activity_snapshot
from .core.intelligence.simple_loop.owner_recovery_triage import active_owner_id
from .household import household_overview
from .work_dashboard import work_dashboard


OWNER_VIEWS = ('conversation', 'activity', 'questions', 'owner_work', 'session')
WORKSPACES = ('household', 'work', 'agenda', *OWNER_VIEWS)


def watch_enabled(name):
    return name in (*WORKSPACES, 'reminders') and os.getenv(
        'ALPHONSE_V2_' + ('REMINDER' if name == 'reminders' else name.upper()) + '_WATCH') != '0'


def validate_scope(name, scope):
    if not isinstance(scope, dict):
        raise PermissionError('desktop_view_scope_denied')
    if name == 'household' and set(scope) == {'include_personal'} and type(scope['include_personal']) is bool:
        return
    if name == 'conversation' and set(scope) == {'local_date'}:
        try:
            if date.fromisoformat(scope['local_date']).isoformat() == scope['local_date']:
                return
        except (ValueError, TypeError):
            pass
    if name in ('work', 'questions', 'activity', 'owner_work', 'session') and not scope:
        return
    if name == 'agenda' and set(scope) == {'start_day', 'end_day'}:
        try:
            start, end = date.fromisoformat(scope['start_day']), date.fromisoformat(scope['end_day'])
            if (start.isoformat() == scope['start_day'] and end.isoformat() == scope['end_day']
                    and 0 < (end - start).days <= 42):
                return
        except (TypeError, ValueError):
            pass
    raise PermissionError('desktop_view_scope_denied')


class _ReadSnapshot(sqlite3.Connection):
    """History readers share the outer transaction, including their nested BEGINs."""

    def execute(self, sql, parameters=(), /):
        if sql == 'BEGIN' and self.in_transaction:
            return self.cursor()
        return super().execute(sql, parameters)


def read_connection(path):
    uri = Path(path).resolve().as_uri() + '?mode=ro'
    conn = sqlite3.connect(uri, uri=True, timeout=1, factory=_ReadSnapshot)
    conn.row_factory = sqlite3.Row
    return conn


def _bound(store, path, conn):
    """Reuse the existing store queries inside one read transaction.

    Give each projection a private facade. Nested store contexts must neither
    open independent snapshots nor commit the outer transaction.
    """
    if not os.path.samefile(path, store.db_path):
        raise PermissionError('desktop_view_store_mismatch')
    bound = copy(store)
    bound._connect = lambda: nullcontext(conn)
    return bound


def _projection(daemon, path, conn, owner, name, scope):
    runtime = daemon.runtime
    stores = SimpleNamespace(user_store=_bound(runtime.user_store, path, conn),
                             project_store=_bound(runtime.project_store, path, conn))
    private = name != 'household' or scope['include_personal']
    if private:
        stores.schedule_store = _bound(runtime.schedule_store, path, conn)
    if private and name != 'agenda':
        stores.question_store = _bound(runtime.question_store, path, conn)

    stores.queue = getattr(runtime, 'queue', None)
    deadlines = []
    if private and name != 'agenda':
        # Check before projecting so a deadline crossed mid-read cannot be
        # missed. A shared project may include another member's waiting task.
        condition = '' if name == 'work' else 'AND (originator_user_id=? OR respondent_user_id=?)'
        values = () if name == 'work' else (owner, owner)
        first = conn.execute(f"""SELECT min(expires_at) FROM v2_questions
            WHERE status='pending' AND expires_at > ? {condition}""",
            (datetime.now(timezone.utc).isoformat(), *values)).fetchone()[0]
        if first:
            deadlines.append(datetime.fromisoformat(first))
    if name == 'household':
        result = household_overview(stores, actor=owner, read_only=True, **scope)
        tomorrow = date.fromisoformat(result['day']) + timedelta(days=1)
        deadlines.append(datetime.combine(tomorrow, time.min, ZoneInfo(result['timezone'])))
    elif name == 'work':
        events = getattr(daemon, 'event_store', None)
        result = work_dashboard(stores, _bound(events, path, conn) if events is not None else None,
                                actor=owner)
        result['project_checks_available'] = getattr(daemon, 'experimental_owner_only', False) is not True
    else:
        # Calendar observations use their own explicit IPC call and cadence.
        result = agenda(stores, actor=owner, **scope)
    grant = datetime.fromisoformat(result.pop('expires_at')) if 'expires_at' in result else None
    return result, min(deadlines, default=None), grant


def history_deadline(conn, owner):
    """Bound private history by the next change to this owner's personal read grants.

    Multiple grants can affect which account is eligible. Check before rendering
    so a grant expiring during the read cannot leave a card without a deadline.
    """
    from .accounts import account_grant_is_live

    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_account_grants'").fetchone():
        return None
    now = datetime.now(timezone.utc)
    deadlines = []
    for (raw,) in conn.execute("SELECT definition FROM v2_account_grants"):
        try:
            grant = json.loads(raw)
            if (grant['grantor_user_id'] == owner == grant['beneficiary_user_id']
                    and grant['recipient_user_ids'] == [owner] and grant['project_id'] is None
                    and grant['expires_at'] and account_grant_is_live(grant, now)):
                deadlines.append(datetime.fromisoformat(grant['expires_at']))
        except (KeyError, TypeError, ValueError, OverflowError):
            continue  # Invalid grants are ineligible in the history readers.
    return min(deadlines, default=None)


def _conversation_projection(daemon, path, conn, owner, name, scope, monitor, activity_base):
    if name in ('owner_work', 'questions'):
        from .desktop_owner_views import owner_view
        data, deadline = owner_view(daemon, conn, owner, name, monitor=monitor)
        return data, deadline, None

    # Bind only the projection's stores. The real worker keeps its own connections.
    reader = copy(daemon)
    reader.runtime = copy(daemon.runtime)
    if name == 'session':
        reader.runtime.question_store = _bound(daemon.runtime.question_store, path, conn)
        revision = daemon.desktop_delivery_revision(owner)
        waiting = daemon.active_owner_waiting_id(owner)
        readback = daemon.active_owner_readback_id(owner)
        mascot = reader.desktop_appearance_context(owner)
        # A claim or source authorization can expire without another write.
        active = waiting or readback or mascot['task_id']
        deadline = datetime.now(timezone.utc) + timedelta(seconds=3) if active else None
        return dict(daemon_id=daemon.daemon_id, active_owner_waiting_message_id=waiting,
                    active_owner_readback_message_id=readback, mascot=mascot,
                    delivery_revision=revision), deadline, None
    for key in ('user_store', 'queue', 'conversation_store'):
        setattr(reader.runtime, key, _bound(getattr(daemon.runtime, key), path, conn))
    if name == 'conversation':
        deadline = history_deadline(conn, owner)
        messages = reader.desktop_conversation_history(
            user=owner, local_date=scope['local_date'], limit=500, include_verified_private_cards=True)
        return dict(messages=messages, private_cards_checked=True), None, deadline

    return activity_snapshot(daemon, reader, conn, owner, monitor, activity_base), None, None


def workspace_snapshot(daemon, path, owner, name, scope, monitor, activity_base=None):
    with (nullcontext(monitor) if monitor is not None else closing(read_connection(path))) as conn, conn:
        conn.execute('BEGIN')
        if active_owner_id(conn) != owner:
            raise PermissionError('desktop_view_denied')
        if name in OWNER_VIEWS:
            return _conversation_projection(daemon, path, conn, owner, name, scope, monitor is not None, activity_base)
        return _projection(daemon, path, conn, owner, name, scope)
