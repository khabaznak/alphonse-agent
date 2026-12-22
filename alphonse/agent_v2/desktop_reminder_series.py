"""Weekly and monthly wall-time rules for the private Desktop reminder inbox.

Keep one pending occurrence per series. Advancing the rule and offering its
current occurrence share a transaction. Old occurrences retain their identity
and evidence even when a control supersedes one.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import re
from uuid import uuid4
from zoneinfo import ZoneInfo

from alphonse.agent_v2.core.scheduled_tasks import compute_next_run_at


DAYS = ('MO', 'TU', 'WE', 'TH', 'FR', 'SA', 'SU')


def _has_month_day(conn):
    return any(row[1] == 'month_day' for row in conn.execute('PRAGMA table_info(owner_reminder_series)'))


def ensure_tables(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS owner_reminder_series (
        id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, message TEXT NOT NULL, timezone TEXT NOT NULL,
        local_time TEXT NOT NULL, weekdays TEXT NOT NULL, slot TEXT NOT NULL, current_id TEXT UNIQUE,
        paused INTEGER NOT NULL DEFAULT 0, month_day INTEGER) STRICT""")
    if not _has_month_day(conn):
        if not conn.in_transaction:
            conn.execute('BEGIN IMMEDIATE')
        if not _has_month_day(conn):
            conn.execute('ALTER TABLE owner_reminder_series ADD COLUMN month_day INTEGER')
    conn.execute("""CREATE TABLE IF NOT EXISTS owner_reminder_occurrences (
        id TEXT PRIMARY KEY, series_id TEXT NOT NULL REFERENCES owner_reminder_series(id),
        slot TEXT NOT NULL, disposition TEXT NOT NULL DEFAULT '') STRICT""")
    conn.execute("""CREATE TABLE IF NOT EXISTS owner_reminder_commands (
        owner_id TEXT NOT NULL, request_id TEXT NOT NULL, command TEXT NOT NULL,
        result TEXT NOT NULL, PRIMARY KEY(owner_id,request_id)) STRICT""")


def next_slot(local_time, weekdays, zone, after, *, month_day=None):
    """Reuse the scheduler's DST policy. Skip gaps and use the first fold."""
    if (not isinstance(local_time, str) or not re.fullmatch(r'(?:[01][0-9]|2[0-3]):[0-5][0-9]', local_time)
            or not isinstance(zone, str) or not zone.strip() or after.tzinfo is None):
        raise ValueError('owner_reminder_time_invalid')
    hour, minute = map(int, local_time.split(':'))
    if month_day is not None:
        if weekdays != [] or type(month_day) is not int or not (month_day == -1 or 1 <= month_day <= 31):
            raise ValueError('owner_reminder_time_invalid')
        rule = f'FREQ=MONTHLY;BYMONTHDAY={month_day}'
    else:
        if (not isinstance(weekdays, list) or not weekdays
                or any(type(i) is not int or not 0 <= i <= 6 for i in weekdays)
                or len(weekdays) != len(set(weekdays))):
            raise ValueError('owner_reminder_time_invalid')
        rule = 'FREQ=WEEKLY;BYDAY=' + ','.join(DAYS[i] for i in weekdays)
    schedule = {'kind': 'rrule', 'rrule': f'{rule};BYHOUR={hour};BYMINUTE={minute};BYSECOND=0'}
    return compute_next_run_at(schedule=schedule, timezone_name=zone, after=after)


def command(conn, owner, request_id, payload, apply):
    if not isinstance(request_id, str) or not re.fullmatch('[0-9a-f]{32}', request_id):
        raise ValueError('owner_reminder_request_invalid')
    data = json.dumps(payload, sort_keys=True, allow_nan=False)
    existing = conn.execute('SELECT command,result FROM owner_reminder_commands WHERE owner_id=? AND request_id=?',
                            (owner, request_id)).fetchone()
    if existing:
        if existing[0] != data:
            raise ValueError('owner_reminder_request_conflict')
        return json.loads(existing[1])
    if conn.execute('SELECT 1 FROM owner_desktop_reminders WHERE owner_id=? AND request_id=?',
                    (owner, request_id)).fetchone():
        raise ValueError('owner_reminder_request_conflict')
    result = apply()
    conn.execute('INSERT INTO owner_reminder_commands VALUES (?,?,?,?)',
                 (owner, request_id, data, json.dumps(result)))
    return result


def _message(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 500:
        raise ValueError('owner_reminder_invalid')
    return value.strip()


def attach(conn, owner, reminder_id, message, due_at, zone, weekdays, local_time, *, month_day=None):
    series_id = uuid4().hex
    conn.execute("""INSERT INTO owner_reminder_series
        (id,owner_id,message,timezone,local_time,weekdays,slot,current_id,month_day) VALUES (?,?,?,?,?,?,?,?,?)""",
        (series_id, owner, message, zone, local_time, json.dumps(sorted(weekdays)), due_at, reminder_id, month_day))
    _link(conn, series_id, reminder_id, due_at)
    return series_id


def _link(conn, series_id, reminder_id, slot):
    conn.execute('INSERT INTO owner_reminder_occurrences(id,series_id,slot) VALUES (?,?,?)',
                 (reminder_id, series_id, slot))


def _insert(conn, owner, message, due_at, now):
    reminder_id = uuid4().hex
    conn.execute("""INSERT INTO owner_desktop_reminders
        (id,owner_id,request_id,message,due_at,state,created_at) VALUES (?,?,?,?,?,'pending',?)""",
        (reminder_id, owner, uuid4().hex, _message(message), due_at, now.isoformat()))
    return reminder_id


def _replace(conn, series, now, *, due_at=None, message=None):
    new_id = _insert(conn, series['owner_id'], message or series['message'], due_at or series['slot'], now)
    _link(conn, series['id'], new_id, series['slot'])
    conn.execute("""UPDATE owner_reminder_series SET current_id=?, slot=?, message=?,
        weekdays=?, local_time=?, month_day=?, paused=? WHERE id=? AND owner_id=?""",
        (new_id, series['slot'], series['message'], series['weekdays'], series['local_time'],
         series['month_day'], series['paused'], series['id'], series['owner_id']))


def _next(series, after):
    return next_slot(series['local_time'], json.loads(series['weekdays']), series['timezone'], after,
                     month_day=series['month_day'])


def replacement_slot(conn, series, local_time, weekdays, month_day, now):
    """A clock rollback or early offer must never re-arm a delivered slot."""
    if (series['month_day'] is None) != (month_day is None):
        raise ValueError('owner_reminder_control_invalid')
    last = conn.execute("""SELECT max(o.slot) FROM owner_reminder_occurrences o
        JOIN owner_desktop_reminders r ON o.id=r.id
        WHERE o.series_id=? AND r.offered_at!=''""", (series['id'],)).fetchone()[0]
    after = max(now, datetime.fromisoformat(last)) if last else now
    return next_slot(local_time, weekdays, series['timezone'], after, month_day=month_day)


def _retire(conn, reminder_id, reason):
    conn.execute("UPDATE owner_desktop_reminders SET state='cancelled' WHERE id=? AND state='pending'", (reminder_id,))
    conn.execute('UPDATE owner_reminder_occurrences SET disposition=? WHERE id=?', (reason, reminder_id))


def current_series(conn, owner, reminder_id):
    row = conn.execute('SELECT * FROM owner_reminder_series WHERE current_id=? AND owner_id=?',
                       (reminder_id, owner)).fetchone()
    return dict(row) if row else None


def advance(conn, series, now):
    series['slot'] = _next(series, max(now, datetime.fromisoformat(series['slot'])))
    _replace(conn, series, now)


def reconcile(conn, owner, now):
    """Skip expired local days without suppressing a due occurrence today."""
    rows = conn.execute("""SELECT s.*, r.due_at FROM owner_reminder_series s
        JOIN owner_desktop_reminders r ON r.id=s.current_id AND r.owner_id=s.owner_id
        WHERE s.owner_id=? AND s.paused=0 AND r.state='pending' AND r.due_at<=?""",
        (owner, now.isoformat())).fetchall()
    for row in rows:
        zone = ZoneInfo(row['timezone'])
        local = now.astimezone(zone)
        if datetime.fromisoformat(row['due_at']).astimezone(zone).date() < local.date():
            _retire(conn, row['current_id'], 'missed')
            start = local.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc)
            advance(conn, dict(row), start - timedelta(seconds=1))


def open_rows(conn, owner, *, after=None, limit=101):
    """Shared read-only projection for the owner tool and Desktop, including old stores."""
    installed = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='owner_reminder_series'").fetchone()
    extras = ',s.id AS series_id,s.weekdays,s.local_time,s.timezone,s.paused,s.message AS series_message' if installed else ''
    if installed:
        extras += ',s.month_day' if _has_month_day(conn) else ',NULL'
    join = 'LEFT JOIN owner_reminder_series s ON s.current_id=r.id AND s.owner_id=r.owner_id' if installed else ''
    position = 'AND (r.due_at, r.id) > (?, ?)' if after else ''
    rows = conn.execute(f"""SELECT r.id,r.message,r.due_at,r.state{extras} FROM owner_desktop_reminders r
        {join} WHERE r.owner_id=? AND r.state IN ('pending','offered') {position}
        ORDER BY r.due_at,r.id LIMIT ?""", (owner, *(after or ()), limit))
    result = []
    for row in rows:
        item = dict(zip(('id', 'message', 'due_at', 'state'), row[:4]))
        if installed and row[4]:
            item.update(series_id=row[4], weekdays=json.loads(row[5]), local_time=row[6],
                        timezone=row[7], paused=bool(row[8]), series_message=row[9])
            if row[10] is not None:
                item['month_day'] = row[10]
        result.append(item)
    return result


def control(conn, owner, reminder_id, action, values, now):
    fields = {'pause': set(), 'resume': set(), 'skip': set(), 'cancel_series': set(),
              'edit_series': {'message', 'local_time', 'weekdays'}, 'edit': {'message', 'due_at'},
              'snooze': {'minutes'}}
    if isinstance(values, dict) and 'month_day' in values:
        fields['edit_series'].add('month_day')
        if 'preview' in values:
            fields['edit_series'].add('preview')
    if (not isinstance(action, str) or not isinstance(values, dict) or fields.get(action) != set(values)
            or not isinstance(reminder_id, str)):
        raise ValueError('owner_reminder_control_invalid')
    row = conn.execute('SELECT * FROM owner_desktop_reminders WHERE id=? AND owner_id=?',
                       (reminder_id, owner)).fetchone()
    series = current_series(conn, owner, reminder_id)
    if not row or not (row['state'] == 'pending' or (row['state'] == 'offered' and action == 'snooze')):
        raise ValueError('owner_reminder_control_invalid')
    if action in ('snooze', 'edit'):
        message = row['message']
        if action == 'snooze':
            minutes = values['minutes']
            if type(minutes) is not int or not 1 <= minutes <= 366 * 24 * 60:
                raise ValueError('owner_reminder_time_invalid')
            due = max(now, datetime.fromisoformat(row['due_at'])) + timedelta(minutes=minutes)
        else:
            message = _message(values['message'])
            try:
                due = datetime.fromisoformat(values['due_at'])
                if due.tzinfo is None or not now < due <= now + timedelta(days=366):
                    raise ValueError
                due = due.astimezone(timezone.utc)
            except (TypeError, ValueError, OverflowError):
                raise ValueError('owner_reminder_time_invalid') from None
        _retire(conn, reminder_id, action)
        if series:
            if series['paused'] or due >= datetime.fromisoformat(_next(series, datetime.fromisoformat(series['slot']))):
                raise ValueError('owner_reminder_control_invalid')
            _replace(conn, series, now, due_at=due.isoformat(), message=message)
        else:
            if row['state'] == 'offered':
                conn.execute("UPDATE owner_desktop_reminders SET state='acknowledged',acknowledged_at=? WHERE id=?",
                             (now.isoformat(), reminder_id))
            _insert(conn, owner, message, due.isoformat(), now)
    elif not series:
        raise ValueError('owner_reminder_control_invalid')
    else:
        _retire(conn, reminder_id, action)
        if action == 'cancel_series':
            conn.execute('UPDATE owner_reminder_series SET current_id=NULL WHERE id=?', (series['id'],))
        elif action == 'skip' and not series['paused']:
            advance(conn, series, now)
        elif action == 'pause' and not series['paused']:
            series['paused'] = 1
            _replace(conn, series, now, due_at=row['due_at'], message=row['message'])
        elif action == 'resume' and series['paused']:
            series['paused'] = 0
            if datetime.fromisoformat(row['due_at']) <= now:
                advance(conn, series, now)
            else:
                _replace(conn, series, now, due_at=row['due_at'], message=row['message'])
        elif action == 'edit_series':
            series['message'] = _message(values['message'])
            series['local_time'] = values['local_time']
            series['slot'] = replacement_slot(conn, series, values['local_time'], values['weekdays'],
                                               values.get('month_day'), now)
            if 'preview' in values and values['preview'] != {'due_at': series['slot'], 'timezone': series['timezone']}:
                raise ValueError('owner_reminder_preview_changed')
            series['month_day'] = values.get('month_day')
            series['weekdays'] = json.dumps(sorted(values['weekdays']))
            _replace(conn, series, now)
        else:
            raise ValueError('owner_reminder_control_invalid')
    return {'status': 'updated'}
