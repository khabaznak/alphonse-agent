"""Authenticated local conversation lists. Never acquire a claim, send, or acknowledge."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os

from .core.intelligence.simple_loop.owner_recovery_triage import active_owner_id
from .owner_composer_drafts import OwnerComposerDrafts
from .owner_steering import _list_steering_locked


def delivered_questions_locked(conn, actor):
    """Share the legacy command's exact question and reply authorization checks."""
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_clarification import (
        owner_question_has_reply, owner_question_is_dismissed, resolve_owner_question,
    )
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_origin import consumed_schedule_question_locked
    from alphonse.agent_v2.monitor import list_monitor_questions_locked

    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_trusted_owner_ingress'").fetchone() is None:
        return []
    rows = conn.execute("""SELECT c.task_id FROM v2_task_checkpoints c
        JOIN v2_trusted_owner_ingress o ON o.message_id=c.task_id
        JOIN v2_conversation_events e ON e.source_message_id=('outbound:owner:' || c.task_id)
        WHERE c.owner_id=? AND o.owner_id=? AND o.peer_uid=? AND e.owner_user_id=?
        ORDER BY e.sequence DESC LIMIT 50""", (actor, actor, os.getuid(), actor)).fetchall()
    result = []
    for row in rows:
        try:
            _, question, digest = resolve_owner_question(conn, actor, row['task_id'])
        except ValueError:
            continue
        if (owner_question_is_dismissed(conn, actor, row['task_id'], digest)
                or consumed_schedule_question_locked(conn, actor, row['task_id'])):
            continue
        result.append({'message_id': row['task_id'], 'question': question,
                       'waiting_for_reply': not owner_question_has_reply(conn, actor, row['task_id'], digest)})
        if len(result) >= 10:
            break
    return list_monitor_questions_locked(conn, actor) + result


def _work_status(daemon, conn, owner, message_id):
    """An advisory label only. The status command can rebind a claim after
    restart, so a subscription must never call it to decorate a list.
    """
    row = conn.execute("""SELECT q.status, q.lease_owner, q.lease_expires_at,
        CASE WHEN json_valid(c.task_state_json) THEN
            json_extract(c.task_state_json, '$.metadata.owner_read_desktop_pickup_started.status')
        END AS pickup
        FROM v2_trusted_owner_ingress o LEFT JOIN v2_inbound_messages q
            ON q.message_id=o.message_id AND q.user_id=o.owner_id
        LEFT JOIN v2_task_checkpoints c ON c.task_id=q.message_id AND c.owner_id=o.owner_id
        WHERE o.owner_id=? AND o.peer_uid=? AND o.message_id=?""",
        (owner, os.getuid(), message_id)).fetchone()
    if row is None:
        return 'unavailable'
    with daemon._owner_status_lock:
        status = daemon._owner_statuses.get(message_id)
    if status in {'failed', 'abandoned', 'started_unconfirmed', 'client_acknowledged'}:
        return status
    # Observe a committed pickup even before the worker has published the
    # corresponding in-memory state, including after a service interruption.
    if row['pickup'] == 'started_unconfirmed':
        return 'started_unconfirmed'
    if row['status'] == 'pending':
        return 'pending'
    if row['status'] != 'processing':
        return 'unavailable'
    if status in {'deferred', 'continuation_paused'}:
        return status
    if row['lease_owner'] == daemon.daemon_id:
        try:
            if datetime.fromisoformat(row['lease_expires_at']) > daemon._owner_claim_clock():
                return 'ready' if status == 'ready' else 'pending'
        except (TypeError, ValueError):
            pass
    return 'unavailable'


def owner_view(daemon, conn, owner, name, *, monitor: bool):
    """The same authorized, transaction-bound projection drives changes and reads."""
    queue = daemon.runtime.queue
    if (daemon.experimental_owner_only is not True or active_owner_id(conn) != owner
            or not os.path.samefile(queue.db_path, daemon.runtime.user_store.db_path)):
        raise PermissionError('desktop_view_denied')
    if name == 'questions':
        return {'questions': delivered_questions_locked(conn, owner)}, None
    if name != 'owner_work':
        raise PermissionError('desktop_view_denied')
    uid = os.getuid()
    store = OwnerComposerDrafts(queue, owner, uid)
    # Do not bootstrap lazily created tables while observing a new installation.
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    drafts = store._list_drafts_locked(conn)['items'] if 'v2_owner_composer_drafts' in tables else []
    held = store._list_locked(conn)['items'] if 'v2_owner_held_followups' in tables else []
    steering = _list_steering_locked(conn, owner, uid)['items'] if 'v2_owner_steering' in tables else []

    statuses = {}

    def status(message_id):
        if message_id not in statuses:
            statuses[message_id] = _work_status(daemon, conn, owner, message_id)
        return statuses[message_id]

    interrupted = {'failed', 'unavailable', 'abandoned', 'started_unconfirmed'}
    for item in held:
        if item['status'] == 'queued' and item['predecessor_active']:
            if status(item['predecessor_message_id']) in interrupted:
                item['status'] = 'needs_attention'
        elif item['status'] == 'released':
            item['request_status'] = status(item['id'])
            if item['request_status'] in interrupted:
                item['status'] = 'needs_attention'
    for item in steering:
        item['request_status'] = status(item['active_message_id'])
        if item['status'] == 'accepted' and item['request_status'] in interrupted:
            item['status'] = 'needs_attention'

    # In-memory worker state can change without a database write. Refresh only
    # while the list refers to a live request. This is not a client access TTL.
    live = any(item['request_active'] for item in steering) or any(
        item.get('predecessor_active') or 'request_status' in item for item in held)
    check_at = datetime.now(timezone.utc) + timedelta(seconds=3) if live else None
    return {'drafts': drafts, 'steering': steering, 'followups': held}, check_at
