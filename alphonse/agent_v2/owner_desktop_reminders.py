"""Owner-authorized Desktop reminders, including recurring local alerts."""
from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

from alphonse.agent_v2.database import connect_database
from alphonse.agent_v2 import desktop_reminder_series as series

_CREATE_REMINDERS = '''CREATE TABLE IF NOT EXISTS owner_desktop_reminders (
    id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, request_id TEXT NOT NULL,
    message TEXT NOT NULL, due_at TEXT NOT NULL,
    state TEXT NOT NULL CHECK(state IN ('pending','offered','acknowledged','cancelled')),
    token_hash TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL,
    offered_at TEXT NOT NULL DEFAULT '', acknowledged_at TEXT NOT NULL DEFAULT '',
    UNIQUE(owner_id, request_id, message, due_at)) STRICT'''
_REMINDER_COLUMNS = 'id, owner_id, request_id, message, due_at, state, token_hash, created_at, offered_at, acknowledged_at'
_TABLE_QUERY = "SELECT sql FROM sqlite_master WHERE type='table' AND name='owner_desktop_reminders'"


class OwnerDesktopReminders:
    """A local poll claims each reminder at most once, even across restart.

    A crash after claim and before acknowledgement is intentionally reported as
    uncertain. It is never automatically replayed or counted as human receipt.
    """

    def __init__(self, path: str):
        if not path or path == ':memory:':
            raise ValueError('owner_reminders_persistent_store_required')
        self.path = str(Path(path).expanduser())
        with connect_database(self.path) as conn:
            self.ensure_table(conn)

    @staticmethod
    def ensure_table(conn):
        series.ensure_tables(conn)
        table = conn.execute(_TABLE_QUERY).fetchone()
        if table is None:
            conn.execute(_CREATE_REMINDERS)
        elif 'UNIQUE(owner_id, request_id)' in table[0]:
            if not conn.in_transaction:
                conn.execute('BEGIN IMMEDIATE')
                if 'UNIQUE(owner_id, request_id)' not in conn.execute(_TABLE_QUERY).fetchone()[0]:
                    return  # Another opener already migrated the table.
            # Replace the original request-level key without changing existing
            # receipt IDs, delivery tokens, or acknowledgement state.
            conn.execute('SAVEPOINT owner_reminder_key_migration')
            try:
                conn.execute('ALTER TABLE owner_desktop_reminders RENAME TO owner_desktop_reminders_legacy')
                conn.execute(_CREATE_REMINDERS)
                conn.execute(f'INSERT INTO owner_desktop_reminders ({_REMINDER_COLUMNS}) '
                             f'SELECT {_REMINDER_COLUMNS} FROM owner_desktop_reminders_legacy')
                conn.execute('DROP TABLE owner_desktop_reminders_legacy')
            except BaseException:
                conn.execute('ROLLBACK TO owner_reminder_key_migration')
                raise
            finally:
                conn.execute('RELEASE owner_reminder_key_migration')

    @staticmethod
    def _owner(conn, owner):
        return bool(owner and conn.execute('''SELECT 1 FROM v2_users u
            JOIN v2_user_settings s ON s.key='admin_user_id' AND s.value=u.user_id
            WHERE u.user_id=? AND u.role IN ('admin','owner') AND u.is_active=1''', (owner,)).fetchone())

    def create(self, owner, message, due_at, request_id, *, now=None):
        with connect_database(self.path) as conn:
            conn.execute('BEGIN IMMEDIATE')
            return self.create_locked(conn, owner, message, due_at, request_id, now=now)

    @staticmethod
    def create_locked(conn, owner, message, due_at, request_id, *, now=None, multiple=False):
        """Create in the caller's transaction; caller owns commit and rollback."""
        if (not isinstance(message, str) or not message.strip() or len(message) > 500
                or not isinstance(request_id, str) or len(request_id) != 32
                or any(c not in '0123456789abcdef' for c in request_id)
                or not isinstance(due_at, str)):
            raise ValueError('owner_reminder_invalid')
        current = now or datetime.now(timezone.utc)
        try:
            due = datetime.fromisoformat(due_at)
            if due.tzinfo is None:
                raise ValueError
            due = due.astimezone(timezone.utc)
        except (ValueError, TypeError, OverflowError):
            raise ValueError('owner_reminder_time_invalid') from None
        if current.tzinfo is None:
            raise ValueError('owner_reminder_time_invalid')
        due_text, text = due.isoformat(), message.strip()
        if not OwnerDesktopReminders._owner(conn, owner):
            raise PermissionError('owner_reminder_unavailable')
        OwnerDesktopReminders.ensure_table(conn)
        if conn.execute('SELECT 1 FROM owner_reminder_commands WHERE owner_id=? AND request_id=?',
                        (owner, request_id)).fetchone():
            raise ValueError('owner_reminder_request_conflict')
        rows = conn.execute('SELECT id,message,due_at,state FROM owner_desktop_reminders WHERE owner_id=? AND request_id=?',
                            (owner, request_id)).fetchall()
        existing = next((row for row in rows if row[1] == text and row[2] == due_text), None)
        if existing is not None:
            return {'id': existing[0], 'due_at': due_text, 'state': existing[3]}
        if rows and not multiple:
            raise ValueError('owner_reminder_request_conflict')
        if not current < due <= current + timedelta(days=366):
            raise ValueError('owner_reminder_time_invalid')
        reminder_id = uuid4().hex
        conn.execute('''INSERT INTO owner_desktop_reminders
                (id,owner_id,request_id,message,due_at,state,created_at) VALUES (?,?,?,?,?,'pending',?)''',
                (reminder_id, owner, request_id, text, due_text, current.astimezone(timezone.utc).isoformat()))
        return {'id': reminder_id, 'due_at': due_text, 'state': 'pending'}

    @staticmethod
    def _zone(conn, owner):
        row = conn.execute('SELECT timezone FROM v2_user_timezones WHERE user_id=?', (owner,)).fetchone()
        fallback = conn.execute("SELECT value FROM v2_user_settings WHERE key='timezone'").fetchone()
        return (row and row[0]) or (fallback and fallback[0]) or 'UTC'

    def preview_monthly(self, owner, reminder_id, local_time, month_day, *, now=None):
        stamp = now or datetime.now(timezone.utc)
        with connect_database(self.path) as conn:
            conn.execute('BEGIN')
            if not self._owner(conn, owner):
                raise PermissionError('owner_reminder_unavailable')
            if reminder_id is None:
                zone = self._zone(conn, owner)
                due_at = series.next_slot(local_time, [], zone, stamp, month_day=month_day)
            else:
                rule = series.current_series(conn, owner, reminder_id)
                if not rule:
                    raise ValueError('owner_reminder_control_invalid')
                zone = rule['timezone']
                due_at = series.replacement_slot(conn, rule, local_time, [], month_day, stamp)
            return {'due_at': due_at, 'timezone': zone}

    def create_series(self, owner, message, local_time, weekdays, request_id, *, now=None, month_day=None, preview=None):
        with connect_database(self.path) as conn:
            conn.execute('BEGIN IMMEDIATE')
            return self.create_series_locked(conn, owner, message, local_time, weekdays, request_id,
                                             now=now, month_day=month_day, preview=preview)

    @staticmethod
    def create_series_locked(conn, owner, message, local_time, weekdays, request_id, *,
                             now=None, month_day=None, zone=None, preview=None):
        """The caller owns the transaction, including retiring any legacy schedule."""
        if not conn.in_transaction:
            raise RuntimeError('owner_reminder_transaction_required')
        if not OwnerDesktopReminders._owner(conn, owner):
            raise PermissionError('owner_reminder_unavailable')
        OwnerDesktopReminders.ensure_table(conn)

        def save():
            stamp = now or datetime.now(timezone.utc)
            tz = OwnerDesktopReminders._zone(conn, owner) if zone is None else zone
            due_at = series.next_slot(local_time, weekdays, tz, stamp, month_day=month_day)
            if preview is not None and preview != {'due_at': due_at, 'timezone': tz}:
                raise ValueError('owner_reminder_preview_changed')
            receipt = OwnerDesktopReminders.create_locked(conn, owner, message, due_at, request_id, now=stamp)
            receipt['series_id'] = series.attach(conn, owner, receipt['id'], message.strip(),
                                                  due_at, tz, weekdays, local_time, month_day=month_day)
            return receipt

        payload = ['create', message, local_time, weekdays]
        if month_day is not None or zone is not None:
            payload.extend([month_day, zone, preview])
        return series.command(conn, owner, request_id, payload, save)

    def control(self, owner, reminder_id, action, values, request_id, *, now=None):
        with connect_database(self.path) as conn:
            conn.execute('BEGIN IMMEDIATE')
            if not self._owner(conn, owner):
                raise PermissionError('owner_reminder_unavailable')
            stamp = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
            return series.command(conn, owner, request_id, ['control', reminder_id, action, values],
                                  lambda: series.control(conn, owner, reminder_id, action, values, stamp))

    def take_due(self, owner, *, now=None):
        stamp = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        current = stamp.isoformat()
        with connect_database(self.path) as conn:
            conn.execute('BEGIN IMMEDIATE')
            if not self._owner(conn, owner):
                raise PermissionError('owner_reminder_unavailable')
            series.reconcile(conn, owner, stamp)
            row = conn.execute('''SELECT id,message,due_at FROM owner_desktop_reminders
                WHERE owner_id=? AND state='pending' AND due_at<=?
                AND id NOT IN (SELECT current_id FROM owner_reminder_series WHERE paused=1 AND current_id IS NOT NULL)
                ORDER BY due_at,id LIMIT 1''',
                (owner, current)).fetchone()
            if row is None:
                return {'reminder': None}
            token = secrets.token_hex(32)
            digest = hashlib.sha256(token.encode()).hexdigest()
            changed = conn.execute('''UPDATE owner_desktop_reminders SET state='offered',token_hash=?,offered_at=?
                WHERE id=? AND owner_id=? AND state='pending' ''', (digest, current, row[0], owner))
            if changed.rowcount != 1:
                raise RuntimeError('owner_reminder_unavailable')
            rule = series.current_series(conn, owner, row[0])
            if rule:
                series.advance(conn, rule, stamp)
            return {'reminder': {'id': row[0], 'message': row[1], 'due_at': row[2], 'acknowledgement_token': token}}

    def acknowledge(self, owner, reminder_id, token, *, now=None):
        if not isinstance(reminder_id, str) or not isinstance(token, str) or len(token) != 64:
            raise ValueError('owner_reminder_ack_invalid')
        digest = hashlib.sha256(token.encode()).hexdigest()
        current = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat()
        with connect_database(self.path) as conn:
            conn.execute('BEGIN IMMEDIATE')
            if not self._owner(conn, owner):
                raise PermissionError('owner_reminder_unavailable')
            row = conn.execute('SELECT state,token_hash FROM owner_desktop_reminders WHERE id=? AND owner_id=?',
                               (reminder_id, owner)).fetchone()
            if row is None or row[0] not in ('offered', 'acknowledged') or not hmac.compare_digest(row[1], digest):
                raise ValueError('owner_reminder_ack_invalid')
            if row[0] == 'offered':
                conn.execute("UPDATE owner_desktop_reminders SET state='acknowledged',acknowledged_at=? WHERE id=? AND owner_id=?",
                             (current, reminder_id, owner))
            return {'status': 'client_acknowledged'}

    def list_open(self, owner, *, after=None, limit=-1):
        with connect_database(self.path) as conn:
            conn.execute('BEGIN')
            if not self._owner(conn, owner):
                raise PermissionError('owner_reminder_unavailable')
            return series.open_rows(conn, owner, after=after, limit=limit)

    def list_page(self, owner, cursor=None):
        """Bound each Desktop response, even for many reminders due at the same time."""
        after = None
        if cursor is not None:
            if (not isinstance(cursor, dict) or set(cursor) != {'due_at', 'id'}
                    or any(not isinstance(value, str) or not 1 <= len(value) <= 128 for value in cursor.values())):
                raise ValueError('owner_reminder_cursor_invalid')
            after = (cursor['due_at'], cursor['id'])
        rows = self.list_open(owner, after=after, limit=101)
        next_cursor = None
        if len(rows) > 100:
            rows.pop()
            next_cursor = {key: rows[-1][key] for key in ('due_at', 'id')}
        return {'reminders': rows, 'next_cursor': next_cursor}

    def lookup(self, owner, request_id):
        if (not isinstance(request_id, str) or len(request_id) != 32
                or any(c not in '0123456789abcdef' for c in request_id)):
            raise ValueError('owner_reminder_request_invalid')
        with connect_database(self.path) as conn:
            conn.execute('BEGIN')
            if not self._owner(conn, owner):
                raise PermissionError('owner_reminder_unavailable')
            rows = conn.execute('SELECT id,message,due_at,state FROM owner_desktop_reminders WHERE owner_id=? AND request_id=? LIMIT 2',
                                (owner, request_id)).fetchall()
            if len(rows) > 1:
                raise ValueError('owner_reminder_request_has_multiple_effects')
            if rows and conn.execute('SELECT 1 FROM owner_reminder_occurrences WHERE id=?', (rows[0][0],)).fetchone():
                raise ValueError('owner_reminder_request_conflict')
            return {'reminder': None if not rows else
                    dict(zip(('id', 'message', 'due_at', 'state'), rows[0]))}

    def cancel(self, owner, reminder_id):
        if not isinstance(reminder_id, str):
            raise ValueError('owner_reminder_cancel_invalid')
        with connect_database(self.path) as conn:
            conn.execute('BEGIN IMMEDIATE')
            if not self._owner(conn, owner):
                raise PermissionError('owner_reminder_unavailable')
            if series.current_series(conn, owner, reminder_id):
                raise ValueError('owner_reminder_control_invalid')
            changed = conn.execute("UPDATE owner_desktop_reminders SET state='cancelled' WHERE id=? AND owner_id=? AND state='pending'", (reminder_id, owner))
            if changed.rowcount != 1:
                raise ValueError('owner_reminder_not_pending')
            return {'status': 'cancelled'}

    def resolve_unconfirmed(self, owner, reminder_id):
        """An authenticated owner explicitly clears a previously offered item."""
        if not isinstance(reminder_id, str):
            raise ValueError('owner_reminder_resolve_invalid')
        current = datetime.now(timezone.utc).isoformat()
        with connect_database(self.path) as conn:
            conn.execute('BEGIN IMMEDIATE')
            if not self._owner(conn, owner):
                raise PermissionError('owner_reminder_unavailable')
            changed = conn.execute("UPDATE owner_desktop_reminders SET state='acknowledged',acknowledged_at=? WHERE id=? AND owner_id=? AND state='offered'", (current, reminder_id, owner))
            if changed.rowcount != 1:
                raise ValueError('owner_reminder_not_unconfirmed')
            return {'status': 'owner_resolved'}
