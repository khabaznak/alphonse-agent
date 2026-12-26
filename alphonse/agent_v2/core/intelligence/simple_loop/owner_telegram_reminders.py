"""Deliver saved Telegram reminders independently of conversation processing."""

from datetime import datetime, timezone
import json
import sqlite3

from alphonse.agent_v2.core.scheduled_tasks import OWNER_TELEGRAM_REMINDER
from .owner_schedule_origin import verified_schedule_origin_locked, verified_telegram_schedule_destination_locked
from .owner_telegram_delivery import TelegramReplyUnavailable, dispatch_once, reminder_receipt_digest, stage_locked


def _reminder_locked(conn, schedule_id, now, *, reconcile=False, include_completed=False):
    """Verify the immutable reminder, destination, grant and any dispatch receipt.

    Completed rows are only for reconciliation or read-only delivery evidence.
    The worker and active views never include them.
    """
    row = conn.execute('''SELECT owner_user_id, next_run_at, schedule_json, payload_json, origin_channel_json, status
        FROM v2_scheduled_tasks WHERE scheduled_task_id=? AND status IN ('active','completed')
        AND job_kind=? AND job_version=1 AND delivery_mode='direct' ''',
        (schedule_id, OWNER_TELEGRAM_REMINDER)).fetchone()
    if row is None:
        return None
    schedule = json.loads(row['schedule_json'])
    due_at = row['next_run_at']
    if row['status'] == 'completed':
        if not include_completed or reconcile or due_at is not None:
            return None
        due_at = schedule.get('run_at') if isinstance(schedule, dict) else None
    if not due_at or schedule != {'kind': 'once', 'run_at': due_at}:
        return None
    due = datetime.fromisoformat(due_at)
    if due.tzinfo is None:
        return None
    destination = verified_telegram_schedule_destination_locked(conn, schedule_id)
    if destination is None or destination['owner_id'] != row['owner_user_id']:
        return None
    payload = json.loads(row['payload_json'])
    if (not isinstance(payload, dict) or set(payload) != {'message'} or not isinstance(payload['message'], str)
            or not 1 <= len(payload['message'].strip()) <= 1000):
        return None
    reminder = {key: destination[key] for key in ('owner_id', 'integration_id', 'provider_user_id', 'chat_id',
                                              'provider_message_id')} | {
        'message_id': schedule_id, 'text': payload['message'], 'due_at': due_at,
        'delegated': 'reminder_grant' in json.loads(row['origin_channel_json'])}

    receipt = conn.execute('SELECT * FROM v2_owner_telegram_replies WHERE message_id=?', (schedule_id,)).fetchone()
    state = 'pending'
    if receipt:
        if any(receipt[key] != reminder[key] for key in (
                'owner_id', 'integration_id', 'provider_user_id', 'chat_id', 'provider_message_id', 'text')):
            return None
        if receipt['status'] == 'started_unconfirmed':
            state = 'unconfirmed'
        elif receipt['status'] in ('provider_accepted', 'finalized'):
            # Legacy receipts establish acceptance without identifying the
            # alert by provider ID. A contradictory modern binding invalidates
            # acceptance even for time-only reads. Never reopen dispatch.
            provider_id = receipt['reply_provider_message_id']
            binding = receipt['reminder_receipt_sha256']
            verified = binding is None or binding == reminder_receipt_digest(receipt, provider_id)
            state = 'accepted' if provider_id.strip() and verified else 'unconfirmed'
            if reconcile and state != 'accepted':
                return None
    if row['status'] == 'completed' and state != 'accepted':
        return None
    from .owner_reminder_grants import valid_at_dispatch
    if not valid_at_dispatch(conn, row['origin_channel_json'], destination, now):
        # Only a previously accepted receipt may finish reconciliation after
        # withdrawal. It never authorizes projecting the message or sending it.
        if not (reconcile and state == 'accepted' and receipt['status'] == 'provider_accepted'):
            return None
    return {**reminder, 'delivery': state}


def change_review_current_locked(conn, owner, target_id, reviewed, now):
    """Only an expected delivery of a different check can leave the reviewed list."""
    from .owner_schedule_create import active_commitments_locked

    current = active_commitments_locked(conn, owner)
    if current == reviewed:
        return True
    if not reviewed or len(current) >= len(reviewed):
        return False
    remaining = {item['scheduled_task_id'] for item in current}
    if [item for item in reviewed if item['scheduled_task_id'] in remaining] != current:
        return False
    for item in reviewed:
        key = item['scheduled_task_id']
        if key in remaining:
            continue
        if key == target_id or item['status'] != 'active' or item['last_result_due_at'] is not None:
            return False
        # Revalidate the original schedule, destination, grant and delivery receipt
        # under the same transaction as the change to the still-pending target.
        check = _reminder_locked(conn, key, now, include_completed=True)
        if (not check or check['owner_id'] != owner or check['delivery'] != 'accepted'
                or check['due_at'] != item['next_run_at'] or datetime.fromisoformat(check['due_at']) > now):
            return False
        row = conn.execute("""SELECT prompt, schedule_json, timezone FROM v2_scheduled_tasks
            WHERE scheduled_task_id=? AND status='completed'""", (key,)).fetchone()
        if not row or any(row[field] != item[field] for field in ('prompt', 'schedule_json', 'timezone')):
            return False
    return True


def visible_reminder_locked(conn, schedule_id, now):
    """Shared privacy and delivery checks for the planner and widget."""
    return _reminder_locked(conn, schedule_id, now)


def receipt_subjects_locked(conn, task, now, ids, subjects):
    """Verify each owner-supplied Telegram ID independently, without exposing past alert text.

    The time projection cannot distinguish simultaneous alerts. A receipt
    with its own dispatch binding can, even outside that projection. Never
    match by list order, infer a missing ID by elimination or expose a
    completed reminder as a target for an action.
    """
    from .owner_schedules import mentions_subject
    from .owner_telegram_ingress import direct_telegram_request_locked, verified_telegram_origin_locked

    origin = verified_telegram_origin_locked(conn, task.message_id)
    if not origin or origin['owner_id'] != task.user or not direct_telegram_request_locked(conn, task.message_id):
        raise ValueError('owner_schedules_unavailable')
    # Reject duplicate IDs in this destination, including collisions with an
    # ordinary reply, before filtering for completed scheduled sends.
    rows = conn.execute("""WITH unique_ids AS (
            SELECT reply_provider_message_id, min(message_id) AS message_id
            FROM v2_owner_telegram_replies WHERE integration_id=:integration_id AND chat_id=:chat_id
              AND reply_provider_message_id IN (SELECT value FROM json_each(:ids))
            GROUP BY reply_provider_message_id HAVING count(*)=1)
        SELECT r.*, e.content FROM unique_ids u
        JOIN v2_owner_telegram_replies r ON r.message_id=u.message_id
        JOIN v2_scheduled_tasks t ON t.scheduled_task_id=r.message_id
        JOIN v2_conversation_events e ON e.source_message_id='outbound:scheduled:' || r.message_id
        JOIN v2_conversation_events anchor ON anchor.source_message_id='inbound:' || :message_id
        WHERE anchor.owner_user_id=:owner_id AND e.owner_user_id=:owner_id AND e.sequence<anchor.sequence
          AND e.role='assistant' AND e.source='scheduled' AND e.visibility='private' AND e.provenance='recorded'
          AND t.status='completed' AND t.job_kind=:kind AND t.owner_user_id=:owner_id
          AND r.owner_id=:owner_id AND r.provider_user_id=:provider_user_id""",
        dict(origin, ids=json.dumps(ids), kind=OWNER_TELEGRAM_REMINDER))
    matches = {}
    for row in rows:
        key = row['reply_provider_message_id']
        if row['reminder_receipt_sha256'] is None:
            continue
        try:
            check = _reminder_locked(conn, row['message_id'], now, include_completed=True)
            if (not check or check['delivery'] != 'accepted' or check['text'] != row['content']
                    or check['due_at'] != row['scheduled_due_at'] or datetime.fromisoformat(check['due_at']) > now):
                continue
        except (ValueError, TypeError, OverflowError):
            continue
        matches[key] = [subject for subject in subjects if mentions_subject(check['text'], subject)]
    receipts = []
    for key in ids:
        labels = matches.get(key, ())
        if len(labels) == 1 and sum(labels[0] in other for other in matches.values()) == 1:
            receipts.append({'id': key, 'verification': 'accepted', 'subject': labels[0]})
        else:
            receipts.append({'id': key, 'verification': 'inconclusive'})
    return receipts


def _delivery_evidence_locked(conn, origin, now, zone, schedule_read, *, target=None):
    """Report unambiguous acceptance times in this private chat.

    Normally only sends since the previous inbound turn are relevant. A
    successful schedule read can also recover earlier groups. Keep the latest
    group first and distinct so an older receipt cannot stand in for a lost
    recent one. Both groups share the existing projection budget.

    The scheduled event locates the send. Only a matching, still authorized
    ledger entry proves acceptance. This never exposes a completed check as
    actionable or reconstructs old alert text for a new turn. Reuse the
    schedule projection budget to bound provenance checks under the claim
    transaction. A truncated window must not be used to rule out a send.
    """
    from .owner_schedules import MAX_SCHEDULES

    # Bind the unique inbound event once under the same claim. Correlating
    # the previous-turn lookup with each send rescans the chat for every row.
    anchor = conn.execute("""SELECT sequence FROM v2_conversation_events
        WHERE source_message_id='inbound:' || :message_id AND owner_user_id=:owner_id""", dict(origin)).fetchone()
    if not anchor:
        return {}
    candidates = """SELECT t.scheduled_task_id, e.content, e.sequence, e.created_at,
            r.scheduled_due_at, r.acceptance_observed_at
        FROM v2_conversation_events e
        JOIN v2_scheduled_tasks t ON t.scheduled_task_id=substr(e.source_message_id, length('outbound:scheduled:')+1)
        JOIN v2_owner_schedule_telegram_origins o ON o.scheduled_task_id=t.scheduled_task_id
        JOIN v2_owner_telegram_ingress dest ON dest.message_id=o.request_message_id
        LEFT JOIN v2_owner_telegram_replies r ON r.message_id=t.scheduled_task_id
        WHERE e.sequence < :current_turn AND e.owner_user_id=:owner_id
          AND dest.owner_id=:owner_id AND dest.integration_id=:integration_id
          AND dest.provider_user_id=:provider_user_id AND dest.chat_id=:chat_id
          AND e.source_message_id='outbound:scheduled:' || t.scheduled_task_id
          AND e.role='assistant' AND e.source='scheduled'
          AND e.visibility='private' AND e.provenance='recorded'
          AND t.owner_user_id=e.owner_user_id AND t.job_kind=:kind AND t.status='completed'
        """
    params = dict(origin, kind=OWNER_TELEGRAM_REMINDER, window=MAX_SCHEDULES + 1, lookup=schedule_read,
                  current_turn=anchor['sequence'], before=anchor['sequence'])
    if schedule_read:
        latest = conn.execute(candidates + ' ORDER BY e.sequence DESC LIMIT 1', params).fetchone()
        if not latest:
            return {}
        # Selecting the last *eligible* history event alone could silently
        # rewind to an older group if the newest event were removed. Require
        # the independently staged send ledger to agree on the last alert.
        staged = conn.execute("""SELECT r.message_id FROM v2_owner_telegram_replies r
            JOIN v2_owner_schedule_telegram_origins o ON o.scheduled_task_id=r.message_id
            JOIN v2_owner_telegram_ingress i ON i.message_id=o.request_message_id
            WHERE i.owner_id=:owner_id AND i.integration_id=:integration_id
              AND i.provider_user_id=:provider_user_id AND i.chat_id=:chat_id
            ORDER BY r.rowid DESC LIMIT 1""", params).fetchone()
        if not staged or staged['message_id'] != latest['scheduled_task_id']:
            return {'accepted_window_incomplete': True}
        params['before'] = latest['sequence']
        # A blank provider ID must not displace a verifiable earlier receipt.
        order = """EXISTS (SELECT 1 FROM v2_owner_telegram_replies r
                    WHERE r.message_id=send.scheduled_task_id AND r.status IN ('provider_accepted','finalized')
                    AND length(trim(r.reply_provider_message_id))>0) DESC, send.sequence DESC"""
    else:
        order = 'send.sequence DESC'
    groups = f"""SELECT send.*, send.sequence > (
            SELECT max(prior.sequence) FROM v2_conversation_events prior
            JOIN v2_owner_telegram_ingress i ON i.history_event_id=prior.event_id
            WHERE prior.sequence < :before AND i.owner_id=:owner_id
              AND i.integration_id=:integration_id AND i.provider_user_id=:provider_user_id AND i.chat_id=:chat_id) AS recent
        FROM ({candidates}) send"""
    events = conn.execute(groups + f""" WHERE :lookup OR recent
        ORDER BY recent DESC, {order} LIMIT :window""", params).fetchall()
    recent, earlier = [], []
    observed = {}
    incomplete = len(events) > MAX_SCHEDULES
    events = events[:MAX_SCHEDULES]
    if target is not None and schedule_read and incomplete:
        # One explicitly selected instant can be checked beyond the ordinary
        # projection. The collision check below covers every matching row,
        # including a second one outside the window.
        extra = conn.execute(groups + """ JOIN v2_scheduled_tasks t USING(scheduled_task_id)
            WHERE json_valid(t.schedule_json) AND json_extract(t.schedule_json, '$.run_at')=:target
            LIMIT 1""", dict(params, target=target.isoformat())).fetchone()
        if extra and not any(row['scheduled_task_id'] == extra['scheduled_task_id'] for row in events):
            events.append(extra)
    for event in events:
        if not event['recent'] and not recent:
            # No verified anchor in the latest group. Never silently rewind.
            return {'accepted_window_incomplete': True}
        try:
            check = _reminder_locked(conn, event['scheduled_task_id'], now, include_completed=True)
            if not check and not verified_schedule_origin_locked(conn, event['scheduled_task_id']):
                # A changed schedule can hide a collision by moving its original
                # due time. A damaged receipt alone leaves the schedule intact.
                return {'accepted_window_incomplete': True}
            if (not check or check['delivery'] != 'accepted' or check['text'] != event['content']
                    or any(check[k] != origin[k] for k in ('owner_id', 'integration_id', 'provider_user_id', 'chat_id'))):
                incomplete = True
                continue
            due = datetime.fromisoformat(check['due_at'])
            if event['scheduled_due_at'] is not None and event['scheduled_due_at'] != check['due_at']:
                return {'accepted_window_incomplete': True}
            if due <= now:
                (recent if event['recent'] else earlier).append(due)
                if event['acceptance_observed_at'] and event['scheduled_due_at']:
                    stamp = datetime.fromisoformat(event['acceptance_observed_at'])
                    if (stamp.tzinfo == timezone.utc and due <= stamp <= now
                            and stamp <= datetime.fromisoformat(event['created_at'])):
                        observed[due] = stamp.astimezone(zone).isoformat()
            else:
                incomplete = True
        except (TypeError, ValueError, OverflowError):
            return {'accepted_window_incomplete': True}
    evidence = {'accepted_window_incomplete': True} if incomplete else {}
    if not recent:
        return evidence

    # The sole locator visible to Planner is a due instant. Even a blank
    # receipt, missing event or row outside the sample can make it ambiguous.
    # Match equivalent ISO offsets and precision even outside the sample.
    # SQLite's millisecond resolution conservatively withholds close ties.
    # Legacy sends have no independent staged clock. A shifted time on
    # even one omitted row could hide a collision. Stream just this legacy
    # subset through the original digest check without expanding the
    # projection or conferring access to any earlier content.
    from .owner_schedule_origin import telegram_schedule_matches_digest
    legacy = conn.execute("""SELECT t.*, src.schedule_sha256 FROM v2_scheduled_tasks t
        JOIN v2_owner_schedule_telegram_origins o ON o.scheduled_task_id=t.scheduled_task_id
        JOIN v2_owner_telegram_ingress i ON i.message_id=o.request_message_id
        LEFT JOIN v2_owner_schedule_origins src ON src.scheduled_task_id=t.scheduled_task_id
        LEFT JOIN v2_owner_telegram_replies r ON r.message_id=t.scheduled_task_id
        WHERE t.owner_user_id=:owner_id AND t.job_kind=:kind AND t.status='completed'
          AND i.owner_id=:owner_id AND i.integration_id=:integration_id
          AND i.provider_user_id=:provider_user_id AND i.chat_id=:chat_id
          AND julianday(r.scheduled_due_at) IS NULL""", params)
    if any(not telegram_schedule_matches_digest(row) for row in legacy):
        return {'accepted_window_incomplete': True}
    params['verified'] = json.dumps([due.isoformat() for due in recent + earlier])
    shared = {row[0] for row in conn.execute("""
        WITH verified AS (SELECT value, julianday(value) AS instant FROM json_each(:verified)),
        schedules AS (
            SELECT t.scheduled_task_id, julianday(r.scheduled_due_at) AS staged,
                   CASE WHEN json_valid(t.schedule_json)
                        THEN julianday(json_extract(t.schedule_json, '$.run_at')) END AS current_due
            FROM v2_scheduled_tasks t
            JOIN v2_owner_schedule_telegram_origins o ON o.scheduled_task_id=t.scheduled_task_id
            JOIN v2_owner_telegram_ingress i ON i.message_id=o.request_message_id
            LEFT JOIN v2_owner_telegram_replies r ON r.message_id=t.scheduled_task_id
            WHERE t.owner_user_id=:owner_id AND t.job_kind=:kind AND t.status IN ('active', 'completed')
              AND i.owner_id=:owner_id AND i.integration_id=:integration_id
              AND i.provider_user_id=:provider_user_id AND i.chat_id=:chat_id),
        collisions AS (
            SELECT instant FROM (
                SELECT scheduled_task_id, staged AS instant FROM schedules WHERE staged IN (SELECT instant FROM verified)
                UNION SELECT scheduled_task_id, current_due FROM schedules WHERE current_due IN (SELECT instant FROM verified))
            GROUP BY instant HAVING count(*)>1)
        SELECT value FROM verified WHERE instant IS NULL OR instant IN (SELECT instant FROM collisions)""", params)}
    if shared and (target is None or target.isoformat() in shared):
        evidence['ambiguous_receipt_time'] = True
    for key, dates in [('accepted_due_local', recent), ('earlier_accepted_due_local', earlier)]:
        visible = [due for due in dates if due.isoformat() not in shared and (target is None or target == due)]
        times = [due.astimezone(zone).isoformat() for due in visible]
        if times:
            evidence[key] = times
        for due in visible:
            if due in observed:
                evidence.setdefault('acceptance_observed_local', {})[due.astimezone(zone).isoformat()] = observed[due]
    return evidence


def planning_checks_locked(conn, task, now, zone, *, schedule_read=False, target=None):
    """Snapshot active checks in this verified chat. Never infer receipt or permission."""
    from .owner_schedules import MAX_SCHEDULES
    from .owner_telegram_ingress import verified_telegram_origin_locked, direct_telegram_request_locked
    from .owner_reminder_grants import current_grant

    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_owner_schedule_telegram_origins'").fetchone():
        return {}
    origin = verified_telegram_origin_locked(conn, task.message_id)
    if not origin or origin['owner_id'] != task.user or not direct_telegram_request_locked(conn, task.message_id):
        return {}
    if target is not None:
        return _delivery_evidence_locked(conn, origin, now, zone, schedule_read, target=target)
    grant = current_grant(conn, task, now)
    rows = conn.execute("""SELECT t.scheduled_task_id
        FROM v2_scheduled_tasks t
        JOIN v2_owner_schedule_telegram_origins o ON o.scheduled_task_id=t.scheduled_task_id
        JOIN v2_owner_telegram_ingress i ON i.message_id=o.request_message_id
        WHERE t.owner_user_id=? AND t.job_kind=? AND t.status='active'
          AND i.integration_id=? AND i.provider_user_id=? AND i.chat_id=?
        ORDER BY t.next_run_at, t.created_at LIMIT ?""",
        (task.user, OWNER_TELEGRAM_REMINDER, origin['integration_id'], origin['provider_user_id'],
         origin['chat_id'], MAX_SCHEDULES + 1)).fetchall()
    checks = []
    incomplete = len(rows) > MAX_SCHEDULES
    for row in rows[:MAX_SCHEDULES]:
        try:
            reminder = visible_reminder_locked(conn, row['scheduled_task_id'], now)
        except (ValueError, TypeError, OverflowError):
            reminder = None
        if not reminder or any(reminder[k] != origin[k] for k in (
                'owner_id', 'integration_id', 'provider_user_id', 'chat_id')):
            incomplete = True
            continue
        due = datetime.fromisoformat(reminder['due_at'])
        check = {'due_local': due.astimezone(zone).isoformat(), 'time_elapsed': due <= now,
                 'message': reminder['text'], 'delegated': reminder['delegated'],
                 'delivery': reminder['delivery']}
        if due > now and reminder['delivery'] == 'pending':
            check['scheduled_task_id'] = row['scheduled_task_id']
            if reminder['delegated'] and grant and grant['managed']:
                check['managed'] = True
        checks.append(check)
    facts = {'same_chat_checks': checks, 'incomplete': incomplete} if checks or incomplete else {}
    facts.update(_delivery_evidence_locked(conn, origin, now, zone, schedule_read))
    return facts


def _due_reply_locked(conn, schedule_id, now):
    reminder = _reminder_locked(conn, schedule_id, now, reconcile=True)
    if reminder is None or now < datetime.fromisoformat(reminder.pop('due_at')):
        return None
    del reminder['delegated'], reminder['delivery']
    return reminder


def _deliver(queue, conversation, schedule_id, *, send, stopping):
    def verify(conn, candidate):
        return not stopping() and _due_reply_locked(conn, schedule_id, queue._owner_schedule_clock()) == candidate

    with queue._connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        now = queue._owner_schedule_clock()
        reply = _due_reply_locked(conn, schedule_id, now)
        if reply is None:
            from .owner_reminder_grants import retire_expired_locked
            retire_expired_locked(conn, schedule_id, now)
            return
        if stopping():
            return
        stage_locked(conn, reply, verify=verify)
        # Keep the verified due instant across later damage to schedule_json.
        # Never backfill an in-flight or previously acknowledged legacy send.
        conn.execute("""UPDATE v2_owner_telegram_replies SET scheduled_due_at=(
            SELECT next_run_at FROM v2_scheduled_tasks WHERE scheduled_task_id=?)
            WHERE message_id=? AND status='pending' AND scheduled_due_at IS NULL""", (schedule_id, schedule_id))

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
