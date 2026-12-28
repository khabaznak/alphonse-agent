"""Read owner recovery records and persist their review visibility."""

from __future__ import annotations

import json
import sqlite3
from itertools import islice

from alphonse.agent_v2.core.scheduled_tasks import OWNER_TELEGRAM_REMINDER


DISMISSIBLE_STATUSES = frozenset({
    'action_unconfirmed',
    'started_unconfirmed',
    'telegram_delivery_unconfirmed',
    'telegram_reply_unavailable',
    'telegram_reconciliation_required',
    'effect_committed',
})
_UNREVIEWED_SOURCE_LIMIT = 50
MAX_TRIAGE_SELECTION = _UNREVIEWED_SOURCE_LIMIT * 3


def active_owner_id(conn: sqlite3.Connection) -> str | None:
    owner = conn.execute("""SELECT u.user_id FROM v2_user_settings s
        JOIN v2_users u ON u.user_id=s.value AND u.role IN ('admin','owner') AND u.is_active=1
        WHERE s.key='admin_user_id'""").fetchone()
    return owner['user_id'] if owner else None


def _has_reviewed_status(conn: sqlite3.Connection) -> bool:
    return conn.execute("""SELECT 1 FROM pragma_table_info('v2_owner_recovery_triage')
        WHERE name='reviewed_status'""").fetchone() is not None


def recovery_rows(
    conn: sqlite3.Connection, owner_id: str, peer_uid: int, *, message_ids: list[str] | None = None,
) -> dict[str, list[sqlite3.Row]]:
    """Limit untouched notices per source and retain previously reviewed rows separately."""
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    has_triage = 'v2_owner_recovery_triage' in tables
    reviewed_status = 'review.reviewed_status' if has_triage and _has_reviewed_status(conn) else 'NULL'

    def unresolved(row):
        # A terminal loop record can outlive the worker that held the lease.
        # Check it before counting the row against the recovery page. Never
        # hide a separate receipt for a committed scheduling effect.
        if row['status'] != 'processing' or '"cancelled"' not in (row['task_state_json'] or ''):
            return True
        from alphonse.agent_v2.core.messages.sqlite_queue import finalized_owner_history_matches
        from .owner_failure_recovery import confirmed_owner_cancellation

        key = row['message_id']
        try:
            raw = json.loads(row['task_state_json'])
            return not (raw['message_id'] == raw['task_id'] == key
                        and conn.execute("""SELECT 1 FROM v2_trusted_owner_ingress
                            WHERE message_id=? AND history_version=1""", (key,)).fetchone()
                        and finalized_owner_history_matches(conn, key, owner_id, raw)
                        and confirmed_owner_cancellation(conn, raw)
                        and not ('v2_owner_schedule_cancellations' in tables and conn.execute(
                            'SELECT 1 FROM v2_owner_schedule_cancellations WHERE request_id=? AND owner_id=?',
                            (key, owner_id)).fetchone()))
        except (AttributeError, KeyError, TypeError, ValueError, sqlite3.Error):
            return True

    def read(source: str, parameters: tuple, *, desktop=False) -> list[sqlite3.Row]:
        triage = '''LEFT JOIN v2_owner_recovery_triage review
            ON review.owner_id=source.owner_id AND review.message_id=source.message_id''' if has_triage else ''
        dismissed = 'review.dismissed' if has_triage else 'NULL'
        query = (f'SELECT source.*, {dismissed} AS dismissed, {reviewed_status} AS reviewed_status'
                 f' FROM ({source}) source {triage}')
        order = ' ORDER BY source.sequence DESC'
        if message_ids is not None:
            placeholders = ','.join('?' for _ in message_ids)
            return conn.execute(f'{query} WHERE source.message_id IN ({placeholders}){order}',
                                (*parameters, *message_ids)).fetchall()
        unreviewed = f'{query} WHERE review.message_id IS NULL' if has_triage else query
        if desktop:
            candidates = conn.execute(f'{unreviewed}{order}', parameters)
            rows = list(islice(filter(unresolved, candidates), _UNREVIEWED_SOURCE_LIMIT))
        else:
            rows = conn.execute(f'{unreviewed}{order} LIMIT ?', (*parameters, _UNREVIEWED_SOURCE_LIMIT)).fetchall()
        if has_triage:
            reviewed = conn.execute(f'{query} WHERE review.message_id IS NOT NULL{order}', parameters)
            rows.extend(filter(unresolved, reviewed) if desktop else reviewed)
        return rows

    desktop = read("""SELECT q.message_id,q.user_id AS owner_id,q.sequence,q.prompt,q.timestamp AS requested_at,
            q.status,q.lease_expires_at,q.lease_owner,q.claim_generation,c.task_state_json
        FROM v2_inbound_messages q
        JOIN v2_trusted_owner_ingress o ON o.message_id=q.message_id AND o.owner_id=q.user_id
        LEFT JOIN v2_task_checkpoints c ON c.task_id=q.message_id AND c.owner_id=q.user_id
        WHERE q.user_id=? AND o.peer_uid=? AND q.status IN ('pending','processing')
        """, (owner_id, peer_uid), desktop=True) if 'v2_trusted_owner_ingress' in tables else []
    if 'v2_owner_telegram_replies' not in tables:
        return {'desktop': desktop, 'telegram_replies': [], 'telegram_requests': []}

    has_history = {'v2_owner_telegram_ingress', 'v2_conversation_events'} <= tables
    history_join = """LEFT JOIN v2_conversation_events e ON e.event_id=o.history_event_id
        AND e.owner_user_id=o.owner_id AND e.speaker_id=o.owner_id
        AND e.role='user' AND e.visibility='private' AND e.provenance='recorded'
        AND e.source='telegram' AND e.source_message_id='inbound:' || o.message_id""" if has_history else ''
    excerpt = 'substr(e.content,1,240)' if has_history else 'NULL'
    observed_at = 'e.observed_at' if has_history else 'NULL'
    reply_origin = '''LEFT JOIN v2_owner_telegram_ingress o
        ON o.message_id=r.message_id AND o.owner_id=r.owner_id''' if has_history else ''
    has_schedules = 'v2_scheduled_tasks' in tables
    reminders = ("""LEFT JOIN v2_scheduled_tasks t ON t.scheduled_task_id=r.message_id
        AND t.owner_user_id=r.owner_id AND t.job_kind=?""" if has_schedules else '')
    reminder_prompt = ("""CASE WHEN t.scheduled_task_id IS NOT NULL THEN 'Telegram reminder · ' || substr(r.text,1,220)
        ELSE 'Telegram response' END""" if has_schedules else "'Telegram response'")
    reminder_time = 't.created_at' if has_schedules else 'NULL'
    reminder_due = 't.next_run_at' if has_schedules else 'NULL'
    pending_reminder = "OR t.status='active'" if has_schedules else ''
    replies = read(f"""SELECT r.message_id,r.owner_id,r.rowid AS sequence,r.status,
            {reminder_prompt} AS prompt,{excerpt} AS original_prompt,{reminder_due} AS reminder_due_at,
            COALESCE({observed_at},q.timestamp,{reminder_time}) AS requested_at
        FROM v2_owner_telegram_replies r
        LEFT JOIN v2_inbound_messages q ON q.message_id=r.message_id AND q.user_id=r.owner_id
        {reply_origin} {history_join} {reminders}
        WHERE r.owner_id=? AND (r.status='started_unconfirmed'
            OR (r.status='provider_accepted' AND (q.message_id IS NOT NULL {pending_reminder})))
        """, (OWNER_TELEGRAM_REMINDER, owner_id) if has_schedules else (owner_id,))
    requests = read(f"""SELECT q.message_id,q.user_id AS owner_id,q.sequence,q.status,q.lease_expires_at,
            'Telegram request' AS prompt,{excerpt} AS original_prompt,
            COALESCE({observed_at},q.timestamp) AS requested_at
        FROM v2_inbound_messages q
        JOIN v2_owner_telegram_ingress o ON o.message_id=q.message_id AND o.owner_id=q.user_id
        LEFT JOIN v2_owner_telegram_replies r ON r.message_id=q.message_id
        {history_join}
        WHERE q.user_id=? AND (r.message_id IS NULL OR (r.owner_id=o.owner_id AND r.status='pending'))
            AND (q.status='failed' OR (q.status='processing' AND datetime(q.lease_expires_at)<=datetime('now')))
        """, (owner_id,)) if 'v2_owner_telegram_ingress' in tables else []
    return {'desktop': desktop, 'telegram_replies': replies, 'telegram_requests': requests}


def dismiss_recovery_statuses(conn: sqlite3.Connection, owner_id: str, statuses: dict[str, str]) -> None:
    conn.execute("""CREATE TABLE IF NOT EXISTS v2_owner_recovery_triage (
        owner_id TEXT NOT NULL REFERENCES v2_users(user_id) ON DELETE CASCADE,
        message_id TEXT NOT NULL,
        dismissed INTEGER NOT NULL CHECK (dismissed IN (0,1)),
        reviewed_status TEXT,
        PRIMARY KEY (owner_id,message_id)
    ) STRICT""")
    if not _has_reviewed_status(conn):
        # A legacy dismissal has no status evidence and leaves the notice visible.
        conn.execute('ALTER TABLE v2_owner_recovery_triage ADD COLUMN reviewed_status TEXT')
    conn.executemany("""INSERT INTO v2_owner_recovery_triage (owner_id,message_id,dismissed,reviewed_status)
        VALUES (?,?,1,?) ON CONFLICT (owner_id,message_id) DO UPDATE
        SET dismissed=1, reviewed_status=excluded.reviewed_status""",
        ((owner_id, message_id, status) for message_id, status in statuses.items()))


def restore_recovery_notices(conn: sqlite3.Connection, owner_id: str, message_ids: list[str]) -> None:
    # Keep the marker so a retry is idempotent and older notices stay visible.
    placeholders = ','.join('?' for _ in message_ids)
    restored = conn.execute(f"""UPDATE v2_owner_recovery_triage SET dismissed=0
        WHERE owner_id=? AND message_id IN ({placeholders})""", (owner_id, *message_ids))
    if restored.rowcount != len(message_ids):
        raise ValueError('owner_recovery_triage_unavailable')
