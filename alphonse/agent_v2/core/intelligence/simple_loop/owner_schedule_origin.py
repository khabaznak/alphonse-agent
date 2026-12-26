"""Provenance for owner-created schedules, distinct from local-owner ingress.

These helpers use the caller's transaction. They do not dispatch work or grant
authority to an occurrence; an occurrence needs a separate claim and fence.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timedelta, timezone
from uuid import uuid4
from zoneinfo import ZoneInfo

from alphonse.agent_v2.core.scheduled_tasks import OWNER_TELEGRAM_REMINDER, compute_next_run_at


_FIELDS = ('scheduled_task_id', 'owner_user_id', 'project_id', 'name', 'description', 'prompt',
           'schedule_json', 'origin_channel_json', 'timezone', 'delivery_mode', 'idempotency_key',
           'job_kind', 'job_version', 'payload_json', 'created_at')


def _digest(row, exchange=None):
    content = [row[field] for field in _FIELDS]
    if exchange is not None:
        content.append(exchange.sha256)
    return hashlib.sha256(json.dumps(content, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def telegram_schedule_matches_digest(row):
    """Check only the original immutable fields, never grant access to a schedule."""
    return row['schedule_sha256'] == _digest(row)


def ensure_schedule_origin_schema(conn):
    if not conn.in_transaction:
        raise ValueError('owner_schedule_origin_transaction_required')
    conn.execute('''CREATE TABLE IF NOT EXISTS v2_owner_schedule_origins (
        scheduled_task_id TEXT PRIMARY KEY, owner_id TEXT NOT NULL,
        request_message_id TEXT NOT NULL UNIQUE, request_payload_sha256 TEXT NOT NULL,
        schedule_sha256 TEXT NOT NULL) STRICT''')
    # Older databases allowed one execution per schedule. Preserve every
    # occurrence, including outstanding queue claims and delivery identifiers.
    primary_key = [row[1] for row in conn.execute('PRAGMA table_info(v2_owner_schedule_occurrences)') if row[5]]
    if primary_key == ['schedule_id']:
        conn.execute('ALTER TABLE v2_owner_schedule_occurrences RENAME TO v2_owner_once_occurrences')
    conn.execute('''CREATE TABLE IF NOT EXISTS v2_owner_schedule_occurrences (
        schedule_id TEXT NOT NULL, owner_id TEXT NOT NULL,
        message_id TEXT NOT NULL UNIQUE, due_at TEXT NOT NULL,
        payload_sha256 TEXT NOT NULL,
        state TEXT NOT NULL CHECK(state IN ('queued','completed','cancelled','failed')),
        PRIMARY KEY(schedule_id, due_at)) STRICT''')
    if primary_key == ['schedule_id']:
        conn.execute('''INSERT INTO v2_owner_schedule_occurrences
            SELECT schedule_id,owner_id,message_id,due_at,payload_sha256,state FROM v2_owner_once_occurrences''')
        conn.execute('DROP TABLE v2_owner_once_occurrences')
    conn.execute('''CREATE TABLE IF NOT EXISTS v2_owner_schedule_clarifications (
        scheduled_task_id TEXT PRIMARY KEY, prior_message_id TEXT NOT NULL UNIQUE,
        exchange_sha256 TEXT NOT NULL) STRICT''')
    conn.execute('''CREATE TABLE IF NOT EXISTS v2_owner_schedule_telegram_origins (
        scheduled_task_id TEXT PRIMARY KEY, request_message_id TEXT NOT NULL UNIQUE) STRICT''')


def create_schedule_origin_locked(conn, task, schedule_record, *, exchange=None):
    """Bind an exact newly inserted schedule to the current owner request.

    Caller must already hold the verified owner claim transaction. All writes
    roll back with it. The function never authenticates a standalone caller.
    """
    if not conn.in_transaction:
        raise ValueError('owner_schedule_origin_transaction_required')
    ensure_schedule_origin_schema(conn)
    schedule_id = getattr(schedule_record, 'scheduled_task_id', None)
    source_id = getattr(task, 'message_id', None)
    owner = getattr(task, 'user', None)
    row = conn.execute('SELECT * FROM v2_scheduled_tasks WHERE scheduled_task_id=?', (schedule_id,)).fetchone()
    local_table = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_trusted_owner_ingress'").fetchone()
    source = conn.execute('''SELECT o.owner_id,o.peer_uid,o.payload_sha256,q.prompt
        FROM v2_trusted_owner_ingress o JOIN v2_inbound_messages q ON q.message_id=o.message_id
        JOIN v2_user_settings s ON s.key='admin_user_id' AND s.value=o.owner_id
        JOIN v2_users u ON u.user_id=o.owner_id AND u.role IN ('admin','owner') AND u.is_active=1
        WHERE o.message_id=?''', (source_id,)).fetchone() if local_table else None
    telegram = None
    if source is None:
        from .owner_telegram_ingress import verified_telegram_origin_locked
        telegram = verified_telegram_origin_locked(conn, source_id)
        if telegram is not None:
            source = conn.execute('''SELECT o.owner_id,o.payload_sha256,q.prompt
                FROM v2_owner_telegram_ingress o JOIN v2_inbound_messages q ON q.message_id=o.message_id
                WHERE o.message_id=?''', (source_id,)).fetchone()
    if (row is None or source is None or (telegram is None and source['peer_uid'] != os.getuid())
            or not isinstance(owner, str) or source['owner_id'] != owner or row['owner_user_id'] != owner
            or row['idempotency_key'] != 'owner-schedule:' + source_id
            or source['prompt'] != getattr(task, 'goal', None)
            or row['prompt'] != (source['prompt'] if exchange is None else exchange.prior_user_message)
            or (exchange is not None and (telegram is not None or exchange.reply_message_id != source_id))
            or row['status'] != 'active' or row['job_version'] != 1):
        raise ValueError('owner_schedule_origin_invalid')
    schedule = json.loads(row['schedule_json'])
    if schedule.get('kind') != 'once':
        if (telegram is not None or exchange is not None or not _daily_slot(row, schedule)
                or schedule['dtstart'] != row['next_run_at']):
            raise ValueError('owner_schedule_origin_invalid')
    job = (row['job_kind'], row['delivery_mode'])
    if job != ('prompt', 'pdca') and (telegram is None or job != (OWNER_TELEGRAM_REMINDER, 'direct')):
        raise ValueError('owner_schedule_origin_invalid')
    if exchange is not None:
        conn.execute('''INSERT INTO v2_owner_schedule_clarifications
            (scheduled_task_id,prior_message_id,exchange_sha256) VALUES (?,?,?)''',
            (schedule_id, exchange.prior_message_id, exchange.sha256))
    conn.execute('''INSERT INTO v2_owner_schedule_origins
        (scheduled_task_id,owner_id,request_message_id,request_payload_sha256,schedule_sha256)
        VALUES (?,?,?,?,?)''', (schedule_id, owner, source_id, source['payload_sha256'], _digest(row, exchange)))
    if telegram is not None:
        conn.execute('INSERT INTO v2_owner_schedule_telegram_origins VALUES (?,?)', (schedule_id, source_id))


def verified_schedule_origin_locked(conn, schedule_id):
    """Return the current owner-created schedule if provenance remains intact.

    This is a read under the caller's transaction, not authorization to run it.
    """
    telegram_table = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_owner_schedule_telegram_origins'").fetchone()
    telegram = conn.execute('SELECT request_message_id FROM v2_owner_schedule_telegram_origins WHERE scheduled_task_id=?',
                            (schedule_id,)).fetchone() if telegram_table else None
    if telegram is not None:
        row = conn.execute('''SELECT t.*,o.owner_id AS origin_owner,o.request_message_id,
            o.request_payload_sha256,o.schedule_sha256,i.owner_id AS request_owner,
            i.payload_sha256 AS current_request_sha256
            FROM v2_owner_schedule_origins o JOIN v2_scheduled_tasks t ON t.scheduled_task_id=o.scheduled_task_id
            JOIN v2_owner_telegram_ingress i ON i.message_id=o.request_message_id
            WHERE o.scheduled_task_id=?''', (schedule_id,)).fetchone()
        if (row is None or telegram['request_message_id'] != row['request_message_id']
                or row['origin_owner'] != row['owner_user_id'] or row['request_owner'] != row['origin_owner']
                or row['request_payload_sha256'] != row['current_request_sha256'] or not telegram_schedule_matches_digest(row)):
            return None
        from .owner_telegram_ingress import verified_telegram_origin_locked
        if verified_telegram_origin_locked(conn, row['request_message_id']) is None:
            from .owner_telegram_handoff import verify_finalized_telegram_reply_locked
            if not verify_finalized_telegram_reply_locked(conn, row['request_message_id']):
                return None
        return row
    local_table = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_trusted_owner_ingress'").fetchone()
    if not local_table:
        return None
    row = conn.execute('''SELECT t.*,o.owner_id AS origin_owner,
        o.request_message_id,o.request_payload_sha256,o.schedule_sha256,
        i.owner_id AS request_owner,i.peer_uid,i.payload_sha256 AS current_request_sha256
        FROM v2_owner_schedule_origins o JOIN v2_scheduled_tasks t ON t.scheduled_task_id=o.scheduled_task_id
        JOIN v2_trusted_owner_ingress i ON i.message_id=o.request_message_id
        JOIN v2_user_settings s ON s.key='admin_user_id' AND s.value=o.owner_id
        JOIN v2_users u ON u.user_id=o.owner_id AND u.role IN ('admin','owner') AND u.is_active=1
        WHERE o.scheduled_task_id=?''', (schedule_id,)).fetchone()
    if (row is None or row['origin_owner'] != row['owner_user_id'] or row['request_owner'] != row['origin_owner']
            or row['peer_uid'] != os.getuid() or row['request_payload_sha256'] != row['current_request_sha256']):
        return None
    from .owner_schedule_clarification import stored_schedule_clarification
    try:
        exchange = stored_schedule_clarification(conn, row)
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    if row['schedule_sha256'] != _digest(row, exchange):
        return None
    return row if exchange is None else {**dict(row),
        'clarification_reply_sha256': hashlib.sha256(exchange.owner_reply.encode('utf-8')).hexdigest()}


def consumed_schedule_question_locked(conn, owner, message_id):
    """A timing question is consumed only by its verified same-owner schedule."""
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_owner_schedule_clarifications'").fetchone():
        return False
    record = conn.execute('''SELECT c.scheduled_task_id FROM v2_owner_schedule_clarifications c
        JOIN v2_owner_schedule_origins o ON o.scheduled_task_id=c.scheduled_task_id
        WHERE c.prior_message_id=? AND o.owner_id=?''', (message_id, owner)).fetchone()
    return record is not None and verified_schedule_origin_locked(conn, record['scheduled_task_id']) is not None


def verified_telegram_schedule_destination_locked(conn, schedule_id):
    """Resolve a currently authorized Telegram schedule's original private chat."""
    table = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_owner_schedule_telegram_origins'").fetchone()
    if not table:
        return None
    bound = conn.execute('SELECT request_message_id FROM v2_owner_schedule_telegram_origins WHERE scheduled_task_id=?',
                         (schedule_id,)).fetchone()
    if bound is None or verified_schedule_origin_locked(conn, schedule_id) is None:
        return None
    row = conn.execute('''SELECT owner_id,integration_id,provider_user_id,chat_id,provider_message_id
        FROM v2_owner_telegram_ingress WHERE message_id=?''', (bound['request_message_id'],)).fetchone()
    return ({**dict(row), 'request_message_id': bound['request_message_id']} if row is not None else None)


def _queue_digest(row, *, daily_slot=None):
    fields = ('message_id', 'timestamp', 'prompt', 'user_id', 'project_id', 'tag',
              'correlation_id', 'memory_session_id', 'metadata_json')
    payload = [row[key] for key in fields]
    if daily_slot is not None:
        # A valid prompt from a previous day cannot serve as this day's work.
        payload.append(daily_slot)
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def _daily_slot(row, schedule):
    """Check the mutable due cursor against the owner's immutable local-time rule."""
    if (set(schedule) != {'kind', 'rrule', 'dtstart'} or schedule['kind'] != 'rrule'
            or schedule['rrule'] != 'FREQ=DAILY'):
        return False
    zone = ZoneInfo(row['timezone'])
    start = datetime.fromisoformat(schedule['dtstart'])
    due = datetime.fromisoformat(row['next_run_at'])
    if start.tzinfo != timezone.utc or due.tzinfo != timezone.utc or due < start:
        return False
    local = due.astimezone(zone)
    return (not local.fold
            and local.time() == start.astimezone(zone).time() and due.isoformat() == row['next_run_at'])


def _next_daily_locked(conn, row, schedule, after):
    gaps = []
    next_run = compute_next_run_at(schedule=schedule, timezone_name=row['timezone'], after=after, on_gap=gaps.append)
    if not next_run:
        raise ValueError('owner_schedule_origin_unavailable')
    conn.executemany("INSERT OR IGNORE INTO v2_scheduled_task_gaps VALUES (?, ?, ?, 'nonexistent_local_time')",
                     [(row['scheduled_task_id'], value, row['timezone']) for value in gaps])
    return next_run


def finish_schedule_locked(conn, schedule_id, owner, outcome, *, now):
    """Advance a daily schedule in the transaction that publishes its result."""
    row = verified_schedule_origin_locked(conn, schedule_id)
    if (not conn.in_transaction or row is None or row['status'] != 'active' or row['owner_user_id'] != owner
            or outcome not in {'completed', 'failed'}):
        raise ValueError('owner_schedule_origin_unavailable')
    schedule = json.loads(row['schedule_json'])
    next_run = None
    if schedule.get('kind') != 'once':
        if not _daily_slot(row, schedule):
            raise ValueError('owner_schedule_origin_unavailable')
        next_run = _next_daily_locked(conn, row, schedule, datetime.fromisoformat(row['next_run_at']))
    stamp = now.astimezone(timezone.utc).isoformat()
    return conn.execute('''UPDATE v2_scheduled_tasks SET status=?, next_run_at=?,
        last_run_at=?,updated_at=? WHERE scheduled_task_id=? AND owner_user_id=? AND status='active' ''',
        ('active' if next_run else outcome, next_run, stamp, stamp, schedule_id, owner))


def _skip_elapsed_days_locked(conn, row, schedule, today):
    """Resume with the current local day, without replaying past actions in a burst."""
    schedule_id = row['scheduled_task_id']
    prior = conn.execute('''SELECT x.message_id, q.status, q.lease_expires_at
        FROM v2_owner_schedule_occurrences x LEFT JOIN v2_inbound_messages q ON q.message_id=x.message_id
        WHERE x.schedule_id=? AND x.due_at=? AND x.state='queued' ''',
        (schedule_id, row['next_run_at'])).fetchone()
    if prior and prior['status'] == 'processing' and prior['lease_expires_at']:
        # Queue leases use the host clock, independently of the schedule clock.
        lease = datetime.fromisoformat(prior['lease_expires_at'])
        if lease.tzinfo is None or lease > datetime.now(timezone.utc):
            return None
    midnight = today.replace(hour=0, minute=0, second=0, microsecond=0, fold=0)
    due = _next_daily_locked(conn, row, schedule, midnight.astimezone(timezone.utc) - timedelta(seconds=1))
    if prior:
        conn.execute("UPDATE v2_owner_schedule_occurrences SET state='failed' WHERE message_id=?",
                     (prior['message_id'],))
        conn.execute("DELETE FROM v2_inbound_messages WHERE message_id=? AND status='pending'",
                     (prior['message_id'],))
    # Retain the start of the gap. Failed delivery alone proves nothing
    # about actions an interrupted worker may already have performed.
    start = datetime.fromisoformat(row['next_run_at']).astimezone(today.tzinfo)
    reason = 'execution_uncertain' if prior and prior['status'] != 'pending' else 'missed_daily_window'
    conn.execute("INSERT OR IGNORE INTO v2_scheduled_task_gaps VALUES (?, ?, ?, ?)",
                 (schedule_id, start.isoformat(), row['timezone'], reason))
    conn.execute('UPDATE v2_scheduled_tasks SET next_run_at=? WHERE scheduled_task_id=?', (due, schedule_id))
    return datetime.fromisoformat(due)


def stage_due_occurrence_locked(conn, schedule_id, *, now):
    """Atomically queue each due provenance-bound occurrence at most once.

    A queue row is not a local-owner ingress and no worker may execute it until
    it has its own scheduled-origin claim fence. Caller owns the transaction.
    """
    if not conn.in_transaction:
        raise ValueError('owner_schedule_origin_transaction_required')
    if not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset() is None:
        raise ValueError('owner_schedule_clock_invalid')
    ensure_schedule_origin_schema(conn)
    row = verified_schedule_origin_locked(conn, schedule_id)
    if row is None or row['status'] != 'active' or row['job_kind'] != 'prompt' or not row['next_run_at']:
        raise ValueError('owner_schedule_origin_unavailable')
    schedule = json.loads(row['schedule_json'])
    daily = _daily_slot(row, schedule)
    if not daily and (schedule.get('kind') != 'once' or schedule.get('run_at') != row['next_run_at']):
        raise ValueError('owner_schedule_origin_unavailable')
    due = datetime.fromisoformat(row['next_run_at'])
    if due.tzinfo is None or due.utcoffset() is None or now.astimezone(timezone.utc) < due.astimezone(timezone.utc):
        raise ValueError('owner_schedule_not_due')
    timing = ''
    if daily:
        zone = ZoneInfo(row['timezone'])
        today = now.astimezone(zone)
        if due.astimezone(zone).date() < today.date():
            due = _skip_elapsed_days_locked(conn, row, schedule, today)
            if due is None or due > now:
                return None
        local = due.astimezone(zone)
        timing = (f"This daily occurrence is for {local:%A}, {local.isoformat()} ({zone}). "
                  "Use this local date to select the work for this occurrence. If the request refers to a "
                  "prior plan, retrieve it from the owner's conversation history. A scheduled delivery "
                  "does not establish that the owner performed the activity.\n")
    prior = conn.execute('SELECT * FROM v2_owner_schedule_occurrences WHERE schedule_id=? AND due_at=?',
                         (schedule_id, due.isoformat())).fetchone()
    if prior is not None:
        return prior['message_id']
    message_id = uuid4().hex
    timestamp = now.astimezone(timezone.utc).isoformat()
    prompt = ('This scheduled task is due now. Carry out the original request now; '
              'do not schedule it again. Your response is the task result intended for delivery; '
              'delivery is handled separately and is not guaranteed. If the request was to remind '
              'or notify the owner, express the requested reminder or notification in your response now. '
              'For other requests, do the available work and report the outcome or what remains uncertain.\n'
              + (f"The owner confirmed the run time as {due.isoformat()}. "
                 "Use this time in place of the earlier schedule timing.\n"
                 if isinstance(row, dict) and 'clarification_reply_sha256' in row else '')
              + timing + 'Original request:\n' + row['prompt'])
    metadata = json.dumps({'intelligence_engine': 'single_loop_experimental',
        'intelligence_schema_version': 1, 'routing_disposition': 'pdca_task'}, sort_keys=True)
    conn.execute('''INSERT INTO v2_inbound_messages
        (message_id,sequence,timestamp,prompt,user_id,project_id,tag,correlation_id,memory_session_id,
         metadata_json,queued_at,status) VALUES (?,?,?,?,?,?,?,?,?,?,?,'pending')''',
        (message_id, time.time_ns(), timestamp, prompt, row['owner_user_id'], '', '', '', '', metadata, timestamp))
    queued = conn.execute('SELECT * FROM v2_inbound_messages WHERE message_id=?', (message_id,)).fetchone()
    slot = (schedule_id, due.isoformat()) if daily else None
    conn.execute('''INSERT INTO v2_owner_schedule_occurrences
        (schedule_id,owner_id,message_id,due_at,payload_sha256,state) VALUES (?,?,?,?,?,'queued')''',
        (schedule_id, row['owner_user_id'], message_id, due.isoformat(), _queue_digest(queued, daily_slot=slot)))
    return message_id


def verified_occurrence_locked(conn, message_id, *, now):
    """Verify scheduled provenance and queued payload; caller must fence a claim."""
    if not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset() is None:
        return False
    occurrence = conn.execute('''SELECT * FROM v2_owner_schedule_occurrences WHERE message_id=?''', (message_id,)).fetchone()
    if occurrence is None or occurrence['state'] != 'queued':
        return False
    row = verified_schedule_origin_locked(conn, occurrence['schedule_id'])
    if (row is None or row['status'] != 'active' or row['owner_user_id'] != occurrence['owner_id']
            or row['next_run_at'] != occurrence['due_at']):
        return False
    try:
        due = datetime.fromisoformat(occurrence['due_at'])
        schedule = json.loads(row['schedule_json'])
        daily = _daily_slot(row, schedule)
        if not daily and schedule != {'kind': 'once', 'run_at': occurrence['due_at']}:
            return False
        if due.tzinfo is None or due.utcoffset() is None or now.astimezone(timezone.utc) < due.astimezone(timezone.utc):
            return False
    except (ValueError, TypeError):
        return False
    queued = conn.execute('SELECT * FROM v2_inbound_messages WHERE message_id=?', (message_id,)).fetchone()
    slot = (occurrence['schedule_id'], occurrence['due_at']) if daily else None
    return bool(queued is not None and queued['user_id'] == occurrence['owner_id']
                and _queue_digest(queued, daily_slot=slot) == occurrence['payload_sha256'])


def daily_conversation_anchor(queue, receipt, task):
    """Resolve only the original Desktop input for a currently claimed daily occurrence.

    The original input stays excluded from historical evidence. Never substitute
    another channel's most recent messages for a missing conversation binding.
    """
    from alphonse.agent_v2.core.messages.sqlite_queue import finalized_owner_history_matches

    with queue.trusted_scheduled_owner_claim_transaction(receipt, task) as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='v2_trusted_owner_ingress'").fetchone():
            return None
        row = conn.execute("""SELECT o.request_message_id,i.history_event_id,c.task_state_json
            FROM v2_owner_schedule_occurrences x
            JOIN v2_owner_schedule_origins o ON o.scheduled_task_id=x.schedule_id
            JOIN v2_scheduled_tasks t ON t.scheduled_task_id=x.schedule_id
            JOIN v2_trusted_owner_ingress i ON i.message_id=o.request_message_id AND i.owner_id=o.owner_id
            JOIN v2_task_checkpoints c ON c.task_id=i.message_id AND c.owner_id=i.owner_id
            WHERE x.message_id=? AND x.owner_id=? AND i.history_version=1
              AND json_extract(t.schedule_json,'$.rrule')='FREQ=DAILY'""",
            (task.message_id, task.user)).fetchone()
        if not row:
            return None
        raw = json.loads(row['task_state_json'])
        if (raw['metadata'].get('separate_conversation')
                or not finalized_owner_history_matches(conn, row['request_message_id'], task.user, raw)):
            return None
        return row['request_message_id'], row['history_event_id']
