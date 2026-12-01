"""Deliver saved Telegram reminders independently of conversation processing."""

from datetime import datetime, timezone
import json
import sqlite3

from alphonse.agent_v2.core.scheduled_tasks import OWNER_TELEGRAM_REMINDER
from .owner_schedule_origin import verified_telegram_schedule_destination_locked
from .owner_telegram_delivery import TelegramReplyUnavailable, dispatch_once, stage_locked


def _due_reply_locked(conn, schedule_id, now):
    row = conn.execute('''SELECT owner_user_id, next_run_at, schedule_json, payload_json
        FROM v2_scheduled_tasks WHERE scheduled_task_id=? AND status='active'
        AND job_kind=? AND job_version=1 AND delivery_mode='direct' ''',
        (schedule_id, OWNER_TELEGRAM_REMINDER)).fetchone()
    if row is None or not row['next_run_at']:
        return None
    schedule = json.loads(row['schedule_json'])
    if schedule != {'kind': 'once', 'run_at': row['next_run_at']}:
        return None
    due = datetime.fromisoformat(row['next_run_at'])
    if due.tzinfo is None or now < due:
        return None
    destination = verified_telegram_schedule_destination_locked(conn, schedule_id)
    if destination is None or destination['owner_id'] != row['owner_user_id']:
        return None
    payload = json.loads(row['payload_json'])
    if (not isinstance(payload, dict) or set(payload) != {'message'} or not isinstance(payload['message'], str)
            or not 1 <= len(payload['message'].strip()) <= 1000):
        return None
    return {key: destination[key] for key in ('owner_id', 'integration_id', 'provider_user_id', 'chat_id',
                                              'provider_message_id')} | {
        'message_id': schedule_id, 'text': payload['message']}


def _deliver(queue, conversation, schedule_id, *, send, stopping):
    def verify(conn, candidate):
        return not stopping() and _due_reply_locked(conn, schedule_id, queue._owner_schedule_clock()) == candidate

    with queue._connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        reply = _due_reply_locked(conn, schedule_id, queue._owner_schedule_clock())
        if reply is None or stopping():
            return
        stage_locked(conn, reply, verify=verify)

    # The ledger prevents replay after a send began, even across a restart.
    if dispatch_once(queue.db_path, schedule_id, verify=verify, send=send) != 'provider_accepted':
        return

    with queue._connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        if _due_reply_locked(conn, schedule_id, queue._owner_schedule_clock()) != reply:
            return
        stamp = datetime.now(timezone.utc).isoformat()
        event = conversation.record(owner_user_id=reply['owner_id'], role='assistant', content=reply['text'],
            source='scheduled', source_message_id=f'outbound:scheduled:{schedule_id}', connection=conn)
        if event is None:
            raise TelegramReplyUnavailable('telegram_reminder_history_unavailable')
        conn.execute('''UPDATE v2_scheduled_tasks SET status='completed', next_run_at=NULL,
            last_run_at=?, updated_at=? WHERE scheduled_task_id=?''', (stamp, stamp, schedule_id))


def deliver_due_reminders(queue, conversation, *, integration_id, send, stopping):
    now = queue._owner_schedule_clock().astimezone(timezone.utc).isoformat()
    with queue._connect() as conn:
        rows = conn.execute('''SELECT t.scheduled_task_id FROM v2_scheduled_tasks t
            JOIN v2_owner_schedule_telegram_origins o ON o.scheduled_task_id=t.scheduled_task_id
            JOIN v2_owner_telegram_ingress i ON i.message_id=o.request_message_id
            LEFT JOIN v2_owner_telegram_replies r ON r.message_id=t.scheduled_task_id
            WHERE i.integration_id=? AND t.job_kind=? AND t.status='active' AND t.next_run_at<=?
              AND (r.status IS NULL OR r.status IN ('pending','provider_accepted'))
            ORDER BY t.next_run_at, t.created_at''', (integration_id, OWNER_TELEGRAM_REMINDER, now)).fetchall() if conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_owner_schedule_telegram_origins'"
            ).fetchone() else []
    for row in rows:
        if stopping():
            return
        try:
            _deliver(queue, conversation, row['scheduled_task_id'], send=send, stopping=stopping)
        except (TelegramReplyUnavailable, sqlite3.OperationalError, ValueError, TypeError):
            # Invalid or interrupted work cannot stall other due reminders.
            # A still-pending ledger row is safe to revisit on the next scan.
            continue
