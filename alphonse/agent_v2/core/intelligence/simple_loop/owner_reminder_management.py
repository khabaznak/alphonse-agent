"""Change an unsent delegated reminder under its original private-chat grant.

The caller holds the fenced Telegram owner transaction. The approved target
and the live schedule must match. A revision cancels the immutable old row
and seals its replacement in the same transaction. A staged delivery retains
its old identity and must recheck that row before it can start.
"""
from __future__ import annotations

from datetime import datetime
import json

from alphonse.agent_v2.core.scheduled_tasks import OWNER_TELEGRAM_REMINDER
from alphonse.agent_v2.owner_media import request_matches

from .owner_reminder_grants import conflicting_check, current_grant
from .owner_schedule_create import owner_schedule_timezone_locked, telegram_reminder_arguments, validate_schedule_request
from .owner_schedule_origin import create_schedule_origin_locked, verified_schedule_origin_locked
from .owner_telegram_ingress import verified_telegram_origin_locked
from .owner_telegram_reminders import change_review_current_locked, visible_reminder_locked
from .prerequisite import ActionRejected


def _creation(args):
    """Retain the initiating update, destination grant and normal creation constraints."""
    return {key: args[key] for key in ('request_quote', 'run_at', 'reminder', 'reminder_grant')}


def management_target_locked(conn, task, proposed, now):
    """Return only reviewable facts about an earlier check in this exact chat."""
    from .owner_telegram_ingress import direct_telegram_request_locked
    fields = {'operation', 'scheduled_task_id', 'request_quote', 'reminder_grant'}
    if proposed.get('operation') == 'revise':
        fields.update(('run_at', 'reminder'))
    if (not conn.in_transaction or proposed.get('operation') not in ('revise', 'retire')
            or set(proposed) != fields or not isinstance(proposed['scheduled_task_id'], str)
            or not request_matches(task, proposed['request_quote'])
            or not direct_telegram_request_locked(conn, task.message_id)):
        raise ActionRejected('owner_schedule_request_invalid')
    grant = current_grant(conn, task, now)
    if (not grant or grant.get('managed') is not True or grant['version'] != proposed['reminder_grant']):
        raise ActionRejected('owner_schedule_request_invalid')
    key = proposed['scheduled_task_id']
    origin = verified_telegram_origin_locked(conn, task.message_id)
    reminder = visible_reminder_locked(conn, key, now)
    # visible_reminder_locked checks the sealed version against the active
    # grant for the original destination. Both messages must name that chat.
    if (not origin or not reminder or not reminder['delegated']
            or any(reminder[k] != origin[k] for k in ('owner_id', 'integration_id', 'provider_user_id', 'chat_id'))):
        raise ActionRejected('owner_schedule_reconcile')
    if reminder['delivery'] != 'pending':
        raise ActionRejected('owner_reminder_dispatch_started')
    earlier = conn.execute("""SELECT 1 FROM v2_owner_schedule_telegram_origins s
        JOIN v2_owner_telegram_ingress old ON old.message_id=s.request_message_id
        JOIN v2_owner_telegram_ingress current ON current.message_id=?
        JOIN v2_conversation_events a ON a.event_id=old.history_event_id
        JOIN v2_conversation_events b ON b.event_id=current.history_event_id
        WHERE s.scheduled_task_id=? AND a.sequence < b.sequence""", (task.message_id, key)).fetchone()
    if not earlier:
        raise ActionRejected('owner_schedule_reconcile')
    return {'scheduled_task_id': key, 'reminder': reminder['text'], 'run_at': reminder['due_at'],
            'grant_version': grant['version']}


def manage_locked(conn, task, args, now, *, store, reviewed_commitments, reviewed_grant, reviewed_target):
    """Recheck just before changing the schedule. Exceptions must roll back the transaction."""
    from .owner_atomic_checkpoint import observation_digest

    target = management_target_locked(conn, task, args, now)
    key = target['scheduled_task_id']
    if (target != reviewed_target or current_grant(conn, task, now) != reviewed_grant
            or not change_review_current_locked(conn, task.user, key, reviewed_commitments, now)):
        raise ActionRejected('owner_schedule_reconcile')
    revise = args['operation'] == 'revise'
    if revise:
        zone = owner_schedule_timezone_locked(conn, task.user)
        try:
            due = validate_schedule_request(task, _creation(args), zone, observed_at=now.isoformat(), now=now)
            reminder = telegram_reminder_arguments(args, optional_draft=True)
            if not reminder:
                raise ValueError
            # An optional conversational draft can never become an alert.
            payload = {'message': reminder['message']}
        except (ValueError, TypeError):
            raise ActionRejected('owner_schedule_request_invalid') from None
        expiry = reviewed_grant['expires_at']
        if expiry and datetime.fromisoformat(due) >= datetime.fromisoformat(expiry):
            raise ActionRejected('owner_schedule_request_invalid')
        if ((due == target['run_at'] and payload['message'] == target['reminder'])
                or conflicting_check(conn, task, due, exclude_id=key)
                or conn.execute('SELECT 1 FROM v2_owner_schedule_origins WHERE request_message_id=?',
                                (task.message_id,)).fetchone()):
            raise ActionRejected('owner_schedule_reconcile')

    changed = conn.execute("""UPDATE v2_scheduled_tasks SET status='cancelled', next_run_at=NULL, updated_at=?
        WHERE scheduled_task_id=? AND owner_user_id=? AND status='active'
        AND NOT EXISTS (SELECT 1 FROM v2_owner_telegram_replies WHERE message_id=? AND status!='pending')""",
        (now.isoformat(), key, task.user, key))
    if changed.rowcount != 1:
        raise ActionRejected('owner_reminder_dispatch_started')
    effect = {'id': key, 'status': 'revised' if revise else 'retired',
              'previous_reminder': target['reminder'], 'previous_run_at': target['run_at']}
    if revise:
        replacement = store.create_task(owner_user_id=task.user, name=payload['message'][:100], prompt=task.goal,
            schedule_kind='once', run_at=due, timezone_name=zone, idempotency_key='owner-schedule:' + task.message_id,
            job_kind=OWNER_TELEGRAM_REMINDER, origin_channel={'reminder_grant': reviewed_grant['version']},
            payload=payload, delivery_mode='direct', now=now, connection=conn)
        create_schedule_origin_locked(conn, task, replacement)
        effect.update(replacement_id=replacement.scheduled_task_id, run_at=due, reminder=payload['message'])

    # Keep the original schedule and the exact reviewed effect recoverable
    # without copying either message into another text column.
    conn.execute("""CREATE TABLE IF NOT EXISTS v2_owner_reminder_changes (
        prior_id TEXT PRIMARY KEY, request_message_id TEXT NOT NULL, replacement_id TEXT UNIQUE,
        changed_at TEXT NOT NULL, arguments_sha256 TEXT NOT NULL, effect_sha256 TEXT NOT NULL) STRICT""")
    conn.execute("""INSERT INTO v2_owner_reminder_changes
        (prior_id, request_message_id, replacement_id, changed_at, arguments_sha256, effect_sha256)
        VALUES (?, ?, ?, ?, ?, ?)""", (key, task.message_id, effect.get('replacement_id'), now.isoformat(),
                                       observation_digest(args), observation_digest(effect)))
    return effect


def valid_change_locked(conn, actor, args, effect, *, task, historical):
    """Verify the change receipt and both sealed origins on restore and handoff."""
    from .owner_atomic_checkpoint import observation_digest
    from .owner_schedule_create import valid_schedule_locked
    if (actor != task.user or not request_matches(task, args['request_quote'])
            or effect['id'] != args['scheduled_task_id']):
        return False
    receipt = conn.execute("""SELECT * FROM v2_owner_reminder_changes
        WHERE prior_id=? AND request_message_id=?""", (effect['id'], task.message_id)).fetchone()
    old = verified_schedule_origin_locked(conn, effect['id'])
    if (not receipt or receipt['arguments_sha256'] != observation_digest(args)
            or receipt['effect_sha256'] != observation_digest(effect)
            or not old or old['owner_user_id'] != actor or old['job_kind'] != OWNER_TELEGRAM_REMINDER
            or old['status'] != 'cancelled' or old['next_run_at'] is not None
            or json.loads(old['origin_channel_json']) != {'reminder_grant': args['reminder_grant']}
            or json.loads(old['schedule_json']) != {'kind': 'once', 'run_at': effect['previous_run_at']}
            or json.loads(old['payload_json']) != {'message': effect['previous_reminder']}):
        return False
    if args['operation'] == 'retire':
        return effect['status'] == 'retired' and receipt['replacement_id'] is None
    replacement = {'id': effect['replacement_id'], 'run_at': effect['run_at'],
                   'prompt': task.goal, 'reminder': effect['reminder']}
    return (effect['status'] == 'revised' and receipt['replacement_id'] == replacement['id']
            and valid_schedule_locked(conn, actor, _creation(args), replacement, task=task, historical=historical))
