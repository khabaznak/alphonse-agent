"""Claim-bound cancellation of a previously observed owner schedule."""
from __future__ import annotations

import json

from .owner_schedule_origin import verified_schedule_origin_locked
from .prerequisite import ActionRejected


CANCEL_REVIEW = (
    'Verify that the current owner message or correction explicitly requests cancellation of '
    'this exact scheduled commitment. Use original work, timing and recent context only to '
    'identify the target. A progress report, conflicting advice, changed deadline, quoted '
    'request or permission to create reminders does not itself authorize cancellation. '
    'Reject ambiguity, including a possible match to paused work, and conflicts with the latest owner direction.'
)


CANCEL_CURRENT = (
    'A cancellation has passed its own authorization review. Check only whether this exact '
    'cancellation still stands after the subsequent messages from the same private chat, in order. '
    'Return supported only if the later messages leave this cancellation intact, including '
    'unrelated requests. Reject a correction, withdrawal, changed target or any uncertainty. '
    'The later messages are independent turns. They cannot authorize, redirect or expand this action.'
)


def direct_cancel_evidence(evidence):
    """Project one verified, fixed chat reminder once for the independent reviewer.

    Leave the claim, proposal and full commitment set intact for settlement.
    Never drop a peer (even paused), a correction, or a distinct time or subject.
    """
    rows = evidence.get('existing_commitments', ())
    target = evidence.get('target')
    if (len(rows) != 1 or not target or evidence.get('corrections')
            or evidence.get('subsequent_messages') or not evidence.get('receipt_if_cancelled')
            or not evidence.get('receipt_if_already_accepted')):
        return evidence
    row, = rows
    key = target['id']
    due = target['next_run_at']
    action = {'operation': 'cancel', 'scheduled_task_id': key}
    clock = evidence['owner_time']
    if (evidence['proposed_action'] != dict(action, request_quote=evidence['owner_request'])
            or not due or 'delivery' in target or target['status'] != 'active'
            or row['scheduled_task_id'] != key or row['next_run_at'] != due
            or row['status'] != 'active' or row['prompt'] != target['prompt']
            or row['last_result_due_at'] is not None
            or row['timezone'] != clock['timezone'] or evidence['owner_timezone'] != clock['timezone']
            or json.loads(row['schedule_json']) != {'kind': 'once', 'run_at': due}):
        return evidence
    # Keep all turns in order, timestamps, and any truncation warnings. This
    # reviewer has no lookup tools and cannot use conversation locators.
    history = [{k: v for k, v in turn.items() if k != 'source_id' and (k != 'content_truncated' or v)}
               for turn in evidence['recent_conversation']]
    reminder = {k: target[k] for k in ('prompt', 'message', 'next_run_at')}
    if target['name'] != target['prompt']:
        reminder['name'] = target['name']
    # sampled_local already renders observed_at in the owner's timezone.
    # wait_from_local rounds the receipt for creating a future wait only.
    omitted = {'existing_commitments', 'target', 'corrections', 'owner_timezone', 'observed_at'}
    return {k: v for k, v in evidence.items() if k not in omitted} | {
        'proposed_action': action, 'only_pending_reminder': reminder,
        'owner_time': {k: v for k, v in clock.items() if k != 'wait_from_local'},
        'recent_conversation': history,
    }


class CancellationSuperseded(ActionRejected):
    """The reviewed cancellation was fully replaced, with no other request left."""

    def __init__(self):
        super().__init__('owner_cancel_new_input')


def sole_active_target(commitments, target_id):
    """Check receipt eligibility only. Review still sees all work, including paused rows."""
    active = []
    for item in commitments or ():
        if item['status'] == 'active':
            active.append(item['scheduled_task_id'])
        elif item['status'] != 'paused' or item['next_run_at'] is not None:
            return False
    return active == [target_id]


def cancellation_confirmation(language):
    """A fixed draft for the sole direct reminder. Never repeat private alert text."""
    return {
        'en': 'I cancelled the reminder before it was sent.',
        'es': 'Cancelé el recordatorio antes de enviarlo.',
    }.get((language or '').split('-')[0])


def late_cancellation_notice(language):
    """Use only after matching a provider acceptance to the reviewed reminder."""
    return {
        'en': 'It was too late to cancel. Telegram already accepted the reminder. Please disregard it if it arrives.',
        'es': 'Ya era tarde para cancelarlo. Telegram ya aceptó el aviso. Si te llega, puedes ignorarlo.',
    }.get((language or '').split('-')[0])


def late_cancellation_receipt_locked(conn, task, key, now):
    """Bind a single, direct reminder to the exact send, including across finalization."""
    from .owner_schedule_create import active_commitments_locked
    from .owner_telegram_reminders import _reminder_locked

    try:
        if subsequent_updates_locked(conn, task):
            return None
    except ActionRejected:
        return None
    current = chat_cancel_snapshot_locked(conn, task, key, now, include_dispatch=True)
    if not current or current['schedules'][0].get('delivery') != 'accepted':
        return None
    # A second commitment may have appeared while the reviewer was working.
    if any(item['scheduled_task_id'] != key for item in active_commitments_locked(conn, task.user)):
        return None
    check = _reminder_locked(conn, key, now, include_completed=True)
    if not check or check['delegated']:
        return None
    # The snapshot also accepts older records for recovery. Require the
    # verified provider-ID binding and scheduled instant for this fast path.
    receipt = conn.execute('''SELECT reminder_receipt_sha256, scheduled_due_at
        FROM v2_owner_telegram_replies WHERE message_id=?''', (key,)).fetchone()
    if receipt and receipt['reminder_receipt_sha256'] and receipt['scheduled_due_at'] == check['due_at']:
        return dict(target=key, receipt=receipt['reminder_receipt_sha256'], due=check['due_at'])
    return None


def overlapping_hold_locked(conn, task):
    """Find a verified hold sent while this correction was already queued.

    Never treat a hold from a previous conversation as covering a new
    request. An intervening reply ends the group, even if its proof is bad.
    """
    from .owner_telegram_handoff import verify_finalized_telegram_reply_locked
    from .single_loop_checkpoint import STATE_KEY

    row = conn.execute("""SELECT prior.message_id, c.task_state_json
        FROM v2_owner_telegram_ingress current
        JOIN v2_conversation_events incoming ON incoming.event_id=current.history_event_id
        JOIN v2_owner_telegram_ingress prior ON prior.owner_id=current.owner_id
          AND prior.integration_id=current.integration_id AND prior.provider_user_id=current.provider_user_id
          AND prior.chat_id=current.chat_id AND prior.rowid < current.rowid
        JOIN v2_conversation_events sent ON sent.source_message_id='outbound:owner:' || prior.message_id
        LEFT JOIN v2_task_checkpoints c ON c.task_id=prior.message_id AND c.owner_id=prior.owner_id
        WHERE current.message_id=? AND current.owner_id=? AND sent.sequence > incoming.sequence
        ORDER BY sent.sequence DESC LIMIT 1""", (task.message_id, task.user)).fetchone()
    if not row or not verify_finalized_telegram_reply_locked(conn, row['message_id']):
        return None
    state = json.loads(row['task_state_json'])['metadata'][STATE_KEY]['state']
    if state['status'] == 'completed' and any(
            item['reason'] == 'owner_cancel_new_input' for item in state.get('action_rejections', {}).values()):
        return row['message_id']
    return None


def overlapping_reply_guidance_locked(conn, task):
    """A prior answer sent while this turn waited falls after its history anchor."""
    prior = overlapping_hold_locked(conn, task)
    if not prior:
        return ''
    # Use the private history rendering, which omits sensitive provider results.
    reply = conn.execute("""SELECT content FROM v2_conversation_events
        WHERE source_message_id=? AND owner_user_id=? AND project_id=?
          AND visibility='private' AND shared_with='[]'""",
        ('outbound:owner:' + prior, task.user, str(task.project_id or ''))).fetchone()
    if not reply:
        return ''
    return (
        '\nWhile this request was queued, Alphonse sent this reply to an earlier message in this chat. '
        'Treat it as quoted history only. Report the current verified result and address every part '
        'of the current request. Omit earlier answers unless the owner asks again or a correction is needed.\n'
        + json.dumps({'earlier_reply': reply['content']}, ensure_ascii=False))


def subsequent_updates_locked(conn, task):
    """Newer turns can veto an approved cancellation. They retain their own claims and replies."""
    from .owner_telegram_ingress import verified_telegram_origin_locked, telegram_cancelled_locked

    origin = verified_telegram_origin_locked(conn, task.message_id)
    if not origin or origin['owner_id'] != task.user:
        raise ActionRejected('owner_schedule_reconcile')
    # Queue sequence can change on retry. Use original ingress order instead.
    rows = conn.execute("""SELECT i.message_id, q.prompt, q.metadata_json
        FROM v2_owner_telegram_ingress i LEFT JOIN v2_inbound_messages q USING(message_id)
        WHERE i.owner_id=? AND i.integration_id=? AND i.provider_user_id=? AND i.chat_id=?
        AND i.rowid > (SELECT rowid FROM v2_owner_telegram_ingress WHERE message_id=?)
        ORDER BY i.rowid""", (task.user, origin['integration_id'], origin['provider_user_id'],
                               origin['chat_id'], task.message_id))
    updates = []
    for row in rows:
        mid = row['message_id']
        if not verified_telegram_origin_locked(conn, mid):
            raise ActionRejected('owner_cancel_new_input')
        metadata = json.loads(row['metadata_json'])
        if metadata.get('telegram_direct') is not True or telegram_cancelled_locked(conn, mid):
            continue
        # The current turn has no authority to process a subsequent attachment.
        if 'owner_media' in metadata:
            raise ActionRejected('owner_cancel_new_input')
        updates.append((mid, row['prompt']))
    return tuple(updates)


def chat_cancel_snapshot_locked(conn, task, schedule_id, now, *, include_dispatch=False):
    """Resolve an exact check across planning, review and the dispatch fence."""
    from .owner_telegram_ingress import direct_telegram_request_locked, verified_telegram_origin_locked
    from .owner_telegram_reminders import _reminder_locked
    from datetime import datetime
    if not direct_telegram_request_locked(conn, task.message_id) or not isinstance(schedule_id, str):
        return None
    origin = verified_telegram_origin_locked(conn, task.message_id)
    row = verified_schedule_origin_locked(conn, schedule_id)
    if not row or row['owner_user_id'] != task.user or origin['owner_id'] != task.user:
        return None
    check = _reminder_locked(conn, schedule_id, now, include_completed=include_dispatch)
    if not check or any(check[k] != origin[k] for k in ('owner_id', 'integration_id', 'provider_user_id', 'chat_id')):
        return None
    target = dict(id=schedule_id, name=row['name'], prompt=row['prompt'], status=row['status'],
                  execution='owner_worker', next_run_at=row['next_run_at'], message=check['text'])
    due = datetime.fromisoformat(check['due_at'])
    if due <= now:
        if not include_dispatch:
            return None
        # Only an owner request received before the deadline can follow its
        # target across it. Staging alone does not start a send. Keep the
        # pending snapshot stable until dispatch claims the ledger entry.
        received = conn.execute('SELECT timestamp FROM v2_inbound_messages WHERE message_id=? AND user_id=?',
                                (task.message_id, task.user)).fetchone()
        if not received or datetime.fromisoformat(received[0]) >= due:
            return None
    if check['delivery'] != 'pending':
        if due > now:
            return None
        target.update(delivery=check['delivery'], due_at=check['due_at'])
    return {'status': 'complete', 'schedules': [target]}


def cancel_race_reason(task, args, snapshot, current):
    """Bind a refusal to the reviewed target without recording a cancellation effect."""
    if (not current or not isinstance(snapshot, dict) or snapshot.get('status') != 'complete'
            or set(args) != {'operation', 'scheduled_task_id', 'request_quote'}
            or args['operation'] != 'cancel' or args['request_quote'] != task.goal):
        return None
    target, = current['schedules']
    if 'delivery' not in target:
        return None
    matches = [item for item in snapshot.get('schedules', []) if item.get('id') == args['scheduled_task_id']]
    if len(matches) != 1:
        return None
    prior = matches[0]
    if (any(prior.get(key) != target[key] for key in ('id', 'name', 'prompt', 'execution'))
            or prior.get('message', target['message']) != target['message']
            or prior.get('due_at', prior.get('next_run_at')) != target['due_at']):
        return None
    return {'accepted': 'owner_cancel_provider_accepted',
            'unconfirmed': 'owner_cancel_dispatch_unconfirmed'}[target['delivery']]


def cancel_schedule_locked(conn, task, arguments, snapshot):
    """Cancel the exact owner schedule from a complete, current observation.

    The caller must hold the owner's fenced transaction and cancellation lock.
    The model interprets the request; the host checks identity, provenance,
    exact target and whether execution might already have started.
    """
    if (not conn.in_transaction or not isinstance(arguments, dict)
            or set(arguments) != {'operation', 'scheduled_task_id', 'request_quote'}
            or arguments['operation'] != 'cancel' or arguments['request_quote'] != task.goal
            or not isinstance(arguments['scheduled_task_id'], str)
            or not isinstance(snapshot, dict) or snapshot.get('status') != 'complete'):
        raise ValueError('owner_schedule_cancel_unavailable')
    schedule_id = arguments['scheduled_task_id']
    matches = [item for item in snapshot.get('schedules', [])
               if isinstance(item, dict) and item.get('id') == schedule_id]
    row = verified_schedule_origin_locked(conn, schedule_id)
    if (len(matches) != 1 or row is None or row['owner_user_id'] != task.user
            or row['status'] not in {'active', 'paused'}
            or matches[0].get('execution') != 'owner_worker'
            or matches[0].get('status') != row['status']
            or matches[0].get('prompt') != row['prompt']
            or matches[0].get('name') != row['name']
            or matches[0].get('next_run_at') != row['next_run_at']):
        raise ValueError('owner_schedule_cancel_unavailable')
    occurrence = conn.execute('''SELECT x.message_id,q.status AS queue_status
        FROM v2_owner_schedule_occurrences x LEFT JOIN v2_inbound_messages q ON q.message_id=x.message_id
        WHERE x.schedule_id=? AND x.owner_id=? AND x.state='queued' ''', (schedule_id, task.user)).fetchone()
    running = occurrence is not None and occurrence['queue_status'] != 'pending'
    from alphonse.agent_v2.core.scheduled_tasks import OWNER_TELEGRAM_REMINDER
    if row['job_kind'] == OWNER_TELEGRAM_REMINDER:
        reply = conn.execute("SELECT status FROM v2_owner_telegram_replies WHERE message_id=?", (schedule_id,)).fetchone()
        if reply is not None and reply['status'] != 'pending':
            # Dispatch has crossed its no-replay fence. Leave the schedule and
            # ledger intact for recovery or finalization of a late receipt.
            from .prerequisite import ActionRejected
            raise ActionRejected('owner_reminder_dispatch_started')
    changed = conn.execute("""UPDATE v2_scheduled_tasks SET status='cancelled', next_run_at=NULL
        WHERE scheduled_task_id=? AND owner_user_id=? AND status IN ('active','paused')""", (schedule_id, task.user))
    if changed.rowcount != 1:
        raise ValueError('owner_schedule_cancel_unavailable')
    if occurrence is not None:
        conn.execute("UPDATE v2_owner_schedule_occurrences SET state='cancelled' WHERE schedule_id=? AND state='queued'", (schedule_id,))
        if not running:
            conn.execute("DELETE FROM v2_inbound_messages WHERE message_id=? AND status='pending'", (occurrence['message_id'],))
    conn.execute('''CREATE TABLE IF NOT EXISTS v2_owner_schedule_cancellations (
        request_id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, schedule_id TEXT NOT NULL,
        execution_may_have_started INTEGER NOT NULL CHECK(execution_may_have_started IN (0,1)),
        observed_schedule_sha256 TEXT NOT NULL, source_observation_sha256 TEXT NOT NULL) STRICT''')
    from .owner_atomic_checkpoint import observation_digest
    conn.execute('''INSERT INTO v2_owner_schedule_cancellations
        (request_id,owner_id,schedule_id,execution_may_have_started,observed_schedule_sha256,source_observation_sha256)
        VALUES (?,?,?,?,?,?)''', (task.message_id, task.user, schedule_id, int(running), observation_digest(matches[0]), observation_digest(snapshot)))
    return {'id': schedule_id, 'status': 'cancelled', 'execution_may_have_started': running,
            'observed_schedule': matches[0], 'source_observation_sha256': observation_digest(snapshot)}


def valid_cancel_locked(conn, actor, arguments, observation, *, task):
    try:
        from alphonse.agent_v2.core.scheduled_tasks import OWNER_TELEGRAM_REMINDER
        from .owner_atomic_checkpoint import observation_digest
        from .owner_schedule_origin import verified_telegram_schedule_destination_locked
        if (set(arguments) != {'operation', 'scheduled_task_id', 'request_quote'}
                or arguments['operation'] != 'cancel' or arguments['request_quote'] != task.goal
                or set(observation) != {'id', 'status', 'execution_may_have_started', 'observed_schedule', 'source_observation_sha256'}
                or observation['id'] != arguments['scheduled_task_id'] or observation['status'] != 'cancelled'
                or type(observation['execution_may_have_started']) is not bool):
            return False
        receipt = conn.execute('''SELECT * FROM v2_owner_schedule_cancellations
            WHERE request_id=? AND owner_id=? AND schedule_id=?''',
            (task.message_id, actor, observation['id'])).fetchone()
        row = verified_schedule_origin_locked(conn, observation['id'])
        # Recheck the send fence for every cancellation receipt, including
        # recovery and a previously staged answer awaiting dispatch.
        if row and row['job_kind'] == OWNER_TELEGRAM_REMINDER:
            delivery = conn.execute('SELECT * FROM v2_owner_telegram_replies WHERE message_id=?',
                                    (observation['id'],)).fetchone()
            if delivery:
                destination = verified_telegram_schedule_destination_locked(conn, observation['id'])
                if (not destination or delivery['status'] != 'pending' or delivery['reply_provider_message_id']
                        or delivery['acceptance_observed_at'] is not None or delivery['reminder_receipt_sha256'] is not None
                        or delivery['text'] != json.loads(row['payload_json'])['message']
                        or any(delivery[k] != destination[k] for k in (
                            'owner_id', 'integration_id', 'provider_user_id', 'chat_id', 'provider_message_id'))):
                    return False
        return bool(receipt and row and row['owner_user_id'] == actor and row['status'] == 'cancelled'
                    and receipt['execution_may_have_started'] == observation['execution_may_have_started']
                    and receipt['observed_schedule_sha256'] == observation_digest(observation['observed_schedule'])
                    and receipt['source_observation_sha256'] == observation['source_observation_sha256'])
    except Exception:
        return False


def valid_cancel_observation(actor, arguments, observation, *, context):
    try:
        if context.task.user != actor or context.cancellation_checker() is not False:
            return False
        with context.messages._connect() as conn:
            conn.execute('BEGIN')
            return valid_cancel_locked(conn, actor, arguments, observation, task=context.task)
    except Exception:
        return False


def committed_cancel_for_recovery(queue, message_id, owner):
    """Expose a verified committed effect without replaying it or its response."""
    import json
    import os
    from types import SimpleNamespace
    from .owner_atomic_checkpoint import observation_digest
    try:
        with queue._connect() as conn:
            conn.execute('BEGIN')
            exists = conn.execute("SELECT 1 FROM sqlite_master WHERE name='v2_owner_schedule_cancellations'").fetchone()
            if not exists:
                return None
            row = conn.execute('''SELECT q.prompt,c.task_state_json FROM v2_trusted_owner_ingress o
                JOIN v2_user_settings s ON s.key='admin_user_id' AND s.value=o.owner_id
                JOIN v2_users u ON u.user_id=o.owner_id AND u.role IN ('admin','owner') AND u.is_active=1
                JOIN v2_task_checkpoints c ON c.task_id=o.message_id AND c.owner_id=o.owner_id
                LEFT JOIN v2_inbound_messages q ON q.message_id=o.message_id AND q.user_id=o.owner_id
                WHERE o.message_id=? AND o.owner_id=? AND o.peer_uid=?''', (message_id, owner, os.getuid())).fetchone()
            if row is None:
                return None
            raw = json.loads(row['task_state_json'])
            if raw.get('task_id') != message_id or raw.get('user') != owner:
                return None
            if row['prompt'] is None:
                from alphonse.agent_v2.core.messages.sqlite_queue import finalized_owner_history_matches
                if not finalized_owner_history_matches(conn, message_id, owner, raw):
                    return None
            goal = row['prompt'] if row['prompt'] is not None else raw.get('goal')
            bindings = raw['metadata']['owner_read_observations']
            for binding in bindings.values():
                args = binding.get('arguments', {})
                effect = binding.get('schedule_observation')
                if (binding.get('actor') == owner and binding.get('tool_id') == 'native.scheduled_task'
                        and args.get('operation') == 'cancel' and isinstance(effect, dict)
                        and binding.get('observation_sha256') == observation_digest(effect)
                        and valid_cancel_locked(conn, owner, args, effect,
                                                task=SimpleNamespace(goal=goal, message_id=message_id))):
                    return {'kind': 'scheduled_task_cancelled', 'schedule_id': effect['id'],
                            'name': effect['observed_schedule']['name'],
                            'execution_may_have_started': effect['execution_may_have_started']}
    except Exception:
        return None
    return None
