"""Validate a selected owner-loop draft for Telegram one-shot delivery.

Requires a checkpoint whose transaction and recovery paths support genuine
Telegram claims. This module does not start a listener or authorize tools.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from uuid import uuid4

from alphonse.agent_v2.core.messages.claim_fence import _read_claim, _time
from alphonse.agent_v2.core.messages.experimental_claim_checkpoint import _claim_digest
from .owner_atomic_checkpoint import OwnerAtomicCheckpoint, _decision_digest, valid_tool_outcome_binding
from .owner_authority_bridge import context_authority_active
from .owner_clock import display_response
from .owner_gmail_search import OWNER_GMAIL_SEARCH_TOOL_ID, format_telegram_gmail_search, valid_owner_gmail_search_locked
from .owner_read_recovery import restore_owner_read_observations
from .owner_mcp_reply import unresolved_delivery_usage, valid_write_reply
from .owner_telegram_delivery import TelegramReplyUnavailable, dispatch_once, stage_locked
from .owner_telegram_ingress import telegram_cancelled_locked, telegram_owner_claim_transaction, verified_telegram_origin_locked, _allowed, _digest


_FAILURE_REPLY = 'I couldn’t finish this request or confirm the outcome.'
_RECIPIENT = ('message_id', 'owner_id', 'integration_id', 'provider_user_id', 'chat_id', 'provider_message_id')


def _mcp_failure_text(conn, raw, actor, message_id):
    from .owner_failure_recovery import _opening_reply_language
    from .owner_mcp import MCP_NOT_DISPATCHED, MCP_RECONCILIATION_REQUIRED
    from .owner_mcp_effect_fence import unresolved_write_for_turn
    from .single_loop_checkpoint import STATE_KEY
    from .task_budget import TaskBudget

    envelope = raw['metadata'].get(STATE_KEY, {})
    state = envelope.get('state', {})
    if state.get('status') != 'blocked':
        return None
    blocker = state.get('blocker')
    if blocker not in {MCP_NOT_DISPATCHED, MCP_RECONCILIATION_REQUIRED, 'candidate_mcp_effect_unconfirmed'}:
        return None
    language = _opening_reply_language(raw, TaskBudget.from_dict(envelope['budget']))
    spanish = language is not None and language.split('-')[0] == 'es'
    if unresolved_write_for_turn(conn, actor, message_id):
        return ('Intenté enviar la solicitud y no pude confirmar el resultado. '
                'Revisa el estado directamente en el servicio conectado antes de pedir que lo intente de nuevo.' if spanish else
                'I attempted the request and couldn’t confirm its outcome. '
                'Check the state directly in the connected service before asking me to try again.')
    if blocker == MCP_RECONCILIATION_REQUIRED:
        return ('No envié esta solicitud porque sigue pendiente confirmar una acción anterior '
                'en la misma conexión. El resultado de esta solicitud sigue sin verificar. '
                'Consulta el estado directamente en el servicio conectado o habilita una opción de solo lectura '
                'en Integraciones de Alphonse en la app de escritorio.' if spanish else
                'I didn’t send this request because an earlier action on the same connection still needs verification. '
                'This request’s result is unverified. Check the state directly in the connected service '
                'or enable a read-only option in Alphonse’s Desktop Integrations settings.')
    if blocker == MCP_NOT_DISPATCHED:
        return ('No envié esta solicitud. El permiso actual no permite esta consulta y '
                'el resultado sigue sin verificar. Revisa los permisos en Integraciones de Alphonse '
                'en la app de escritorio o consulta el valor directamente en el servicio conectado.' if spanish else
                'I didn’t send this request. The current permission doesn’t allow this '
                'request and the result is unverified. Check Alphonse’s Desktop Integrations settings '
                'or check the value directly in the connected service.')
    return None


def _telegram_text(response, observations, *, legacy=False, history=False):
    from . import owner_mcp
    searches = [item for item in observations.values() if item.get('tool_id') == OWNER_GMAIL_SEARCH_TOOL_ID]
    if searches:
        return format_telegram_gmail_search(response, searches)
    for binding in observations.values():
        tool = binding.get('tool_id')
        if tool == owner_mcp.READ_TOOL or tool == owner_mcp.WRITE_TOOL:
            # Send the selected summary or narrow control receipt. The full
            # provider payload is never pasted into the chat.
            return response
    # Keep verified clock evidence available in private Desktop history.
    # Never strip model-authored text or a safety warning by string matching.
    return display_response(response, observations, telegram=not legacy, include_clock=legacy or history)


def _telegram_history_text(response, observations, *, legacy=False):
    from . import owner_mcp
    if any(binding.get('tool_id') == OWNER_GMAIL_SEARCH_TOOL_ID for binding in observations.values()):
        return 'A Gmail search result was sent privately in Telegram.'
    if any(binding.get('tool_id') == owner_mcp.READ_TOOL
            or binding.get('tool_id') == owner_mcp.WRITE_TOOL
               and owner_mcp.is_lookup_result(binding.get('mcp_observation'))
           for binding in observations.values()):
        return 'An MCP result was sent privately in Telegram.'
    return _telegram_text(response, observations, legacy=legacy, history=True)


def _reply_locked(conn, checkpoint, context, *, include_language=False):
    """Recheck origin, current claim, exact selected draft and sensitive sources."""
    if (type(checkpoint) is not OwnerAtomicCheckpoint or context.messages is not checkpoint.queue
            or context.claim_receipt is not checkpoint.receipt or not context_authority_active(context)
            or not callable(context.cancellation_checker) or context.cancellation_checker() is not False):
        raise TelegramReplyUnavailable('telegram_handoff_unavailable')
    receipt, task = checkpoint.receipt, checkpoint.task
    _read_claim(conn, receipt, _time(checkpoint.clock()))
    origin = verified_telegram_origin_locked(conn, receipt.message_id)
    queued = conn.execute('SELECT * FROM v2_inbound_messages WHERE message_id=?', (receipt.message_id,)).fetchone()
    if (origin is None or queued is None or origin['owner_id'] != receipt.user_id
            or task.task_id != receipt.message_id or task.message_id != receipt.message_id
            or task.user != receipt.user_id or task.goal != queued['prompt']
            or task.intelligence_engine != 'single_loop_experimental'
            or type(task.intelligence_schema_version) is not int or task.intelligence_schema_version != 1
            or any(getattr(task, key, None) != queued[key] for key in ('project_id', 'tag', 'correlation_id', 'memory_session_id'))
            or json.dumps(task.metadata, sort_keys=True) != queued['metadata_json']):
        raise TelegramReplyUnavailable('telegram_handoff_unavailable')
    _, raw, state, budget = checkpoint._load(conn, checkpoint.version)
    md, observations = raw['metadata'], raw['metadata'].get('owner_read_observations')
    selected = md.get('owner_read_selected_draft')
    ready = md.get('owner_read_ready_handoff')
    if (state.status not in {'completed', 'waiting_user'} or not state.response.strip() or state.inflight
            or budget.usage()['in_flight'] or unresolved_delivery_usage(budget)
            or 'owner_read_pending_decision' in md or 'owner_read_pending_action' in md
            or 'owner_read_desktop_pickup_started' in md or not isinstance(selected, dict)
            or selected.get('schema_version') != 1 or selected.get('claim_digest') != _claim_digest(receipt)
            or selected.get('kind') != ('answer' if state.status == 'completed' else 'question')
            or selected.get('answer_sha256') != hashlib.sha256(state.response.encode('utf-8')).hexdigest()
            or selected.get('evidence_refs') != state.evidence_sources or not isinstance(observations, dict)
            or set(observations) != set(state.evidence_sources)
            or selected.get('evidence_bindings_sha256') != _decision_digest(observations)
            or ready != {'schema_version': 1, 'claim_digest': _claim_digest(receipt),
                         'selected_sha256': _decision_digest(selected)}):
        raise TelegramReplyUnavailable('telegram_handoff_unavailable')
    from .owner_gmail import OWNER_GMAIL_TOOL_ID, valid_owner_gmail_locked
    from .owner_reminder_create import OWNER_REMINDER_CREATE_TOOL_ID, valid_reminder_locked
    from .owner_schedule_create import SCHEDULED_TASK_TOOL_ID, valid_schedule_locked
    from .owner_schedule_cancel import valid_cancel_locked
    from .owner_schedules import OWNER_SCHEDULES_TOOL_ID, telegram_receipts_locked
    from .owner_knowledge_snapshot import OWNER_KNOWLEDGE_TOOL_ID, matches_owner_knowledge_locked
    from . import owner_mcp
    for binding in observations.values():
        if not isinstance(binding, dict):
            raise TelegramReplyUnavailable('telegram_handoff_unavailable')
        tool, args = binding.get('tool_id'), binding.get('arguments')
        if tool == OWNER_SCHEDULES_TOOL_ID and args:
            from .owner_atomic_checkpoint import observation_digest
            current = telegram_receipts_locked(conn, task, args, checkpoint.queue._owner_schedule_clock())
            if binding.get('actor') != task.user or binding.get('observation_sha256') != observation_digest(current):
                raise TelegramReplyUnavailable('telegram_handoff_source_unavailable')
        if tool == SCHEDULED_TASK_TOOL_ID and isinstance(args, dict) and 'reminder_grant' in args:
            from .owner_reminder_grants import valid_at_dispatch
            if not valid_at_dispatch(conn, json.dumps({'reminder_grant': args['reminder_grant']}),
                                     origin, checkpoint.queue._owner_schedule_clock()):
                raise TelegramReplyUnavailable('telegram_handoff_source_unavailable')
        if 'tool_outcome' in binding:
            if (tool != owner_mcp.WRITE_TOOL or binding['tool_outcome'] != owner_mcp.RECONCILIATION_DENIAL
                    or not isinstance(args, dict) or not isinstance(args.get('tool_name'), str)
                    or not owner_mcp.is_live_context(args['tool_name'])
                    or not valid_tool_outcome_binding(binding, task.user, context)):
                raise TelegramReplyUnavailable('telegram_handoff_source_unavailable')
            continue
        if tool in owner_mcp.MCP_TOOLS:
            observation = binding.get('mcp_observation')
            if (not owner_mcp.valid_binding_locked(conn, tool, args, observation, task, context, telegram=True)
                    or tool == owner_mcp.READ_TOOL and observation['status'] == 'unavailable'
                       and (state.status != 'completed' or state.response != owner_mcp.read_unavailable_response(observation))
                    or tool == owner_mcp.WRITE_TOOL and not owner_mcp.is_lookup_result(observation)
                       and (state.status != 'completed' or not valid_write_reply(state.response, observation, selected, budget))):
                raise TelegramReplyUnavailable('telegram_handoff_source_unavailable')
        if (tool == OWNER_KNOWLEDGE_TOOL_ID and (args != {} or not matches_owner_knowledge_locked(
                conn, task, binding.get('knowledge_snapshot_digest'), cancellation_checker=context.cancellation_checker, clock=checkpoint.clock))
                or tool == OWNER_GMAIL_TOOL_ID and (state.status != 'completed' or not valid_owner_gmail_locked(
                    conn, task.user, binding.get('gmail_observation'), context=context))
                or tool == OWNER_GMAIL_SEARCH_TOOL_ID and (state.status != 'completed' or not valid_owner_gmail_search_locked(
                    conn, task.user, args, binding.get('gmail_search_observation'), context=context, telegram_origin=origin))
                or tool == OWNER_REMINDER_CREATE_TOOL_ID and not valid_reminder_locked(
                    conn, task.user, args, binding.get('reminder_observation'), task=task)
                or tool == SCHEDULED_TASK_TOOL_ID and not (valid_cancel_locked if isinstance(args, dict)
                    and args.get('operation') == 'cancel' else valid_schedule_locked)(
                    conn, task.user, args, binding.get('schedule_observation'), task=task)):
            raise TelegramReplyUnavailable('telegram_handoff_source_unavailable')
    reply = {key: origin[key] for key in _RECIPIENT} | {'text': _telegram_text(state.response, observations)}
    if include_language:
        from .owner_failure_recovery import _opening_reply_language
        return reply, _opening_reply_language(raw, budget)
    return reply


def stage_telegram_reply(checkpoint, context):
    """Stage a selected draft under the checkpoint's fenced claim transaction."""
    restore_owner_read_observations(checkpoint, context, expected_version=checkpoint.version, allow_completed=True)
    with checkpoint._transaction() as conn:
        reply = _reply_locked(conn, checkpoint, context)
        stage_locked(conn, reply, verify=lambda c, candidate: _reply_locked(c, checkpoint, context) == candidate)
    return reply['message_id']


def dispatch_telegram_reply(checkpoint, context, *, send, prepare_send=None):
    """Reauthorize sources and destination; dispatch at most once."""
    restore_owner_read_observations(checkpoint, context, expected_version=checkpoint.version, allow_completed=True)
    selected = None
    if prepare_send is not None:
        # Render outside the write transaction. dispatch_once rechecks the
        # exact answer, sources, owner and cancellation after rendering.
        with checkpoint._transaction() as conn:
            row = conn.execute('SELECT status FROM v2_owner_telegram_replies WHERE message_id=?',
                               (checkpoint.receipt.message_id,)).fetchone()
            if row is None:
                raise TelegramReplyUnavailable('telegram_reply_unavailable')
            if row['status'] != 'pending':
                return row['status']
            selected, language = _reply_locked(conn, checkpoint, context, include_language=True)
        send = prepare_send(selected['text'], language=language)
    return dispatch_once(checkpoint.queue.db_path, checkpoint.receipt.message_id,
        verify=lambda conn, candidate: (selected is None or selected == candidate)
        and _reply_locked(conn, checkpoint, context) == candidate, send=send)


def finalize_telegram_reply(checkpoint, context):
    """Record provider acceptance and history, then consume the fenced claim.

    Never finalize uncertain sends or send again. An accepted send whose claim
    expired, whose source was revoked, or whose finalization crashed needs
    explicit reconciliation; this function does not infer successful delivery.
    """
    if verify_finalized_telegram_reply(checkpoint.queue, checkpoint.task.message_id):
        return
    restore_owner_read_observations(checkpoint, context, expected_version=checkpoint.version, allow_completed=True)
    committed = None
    def finish_claim(conn):
        if committed is None:
            raise TelegramReplyUnavailable('telegram_finalize_unavailable')
        row = conn.execute('SELECT status FROM v2_owner_telegram_replies WHERE message_id=?',
                           (checkpoint.receipt.message_id,)).fetchone()
        if row is None or row[0] != 'finalized':
            raise TelegramReplyUnavailable('telegram_finalize_unavailable')
        deleted = conn.execute('''DELETE FROM v2_inbound_messages WHERE message_id=? AND user_id=?
            AND status='processing' AND lease_owner=? AND claim_generation=?''',
            (checkpoint.receipt.message_id, checkpoint.receipt.user_id,
             checkpoint.receipt.lease_owner, checkpoint.receipt.claim_generation))
        if deleted.rowcount != 1:
            raise TelegramReplyUnavailable('telegram_finalize_unavailable')
    with checkpoint._transaction(_finalize=finish_claim) as conn:
        reply = _reply_locked(conn, checkpoint, context)
        row = conn.execute('SELECT * FROM v2_owner_telegram_replies WHERE message_id=?', (reply['message_id'],)).fetchone()
        if (row is None or row['status'] != 'provider_accepted' or not row['reply_provider_message_id']
                or any(row[key] != reply[key] for key in reply)):
            raise TelegramReplyUnavailable('telegram_finalize_unavailable')
        checkpoint_row, raw, state, budget = checkpoint._load(conn, checkpoint.version)
        from alphonse.agent_v2.conversations import SQLiteConversationStore
        event = SQLiteConversationStore._record(conn, event_id=str(uuid4()),
            owner=reply['owner_id'], project='', session='', role='assistant',
            message=_telegram_history_text(state.response, raw['metadata']['owner_read_observations']),
            source='telegram', source_id=f"outbound:owner:{reply['message_id']}", timestamp=datetime.now(timezone.utc).isoformat())
        if event is None:
            raise TelegramReplyUnavailable('telegram_finalize_unavailable')
        if 'owner_telegram_finalized' in raw['metadata']:
            raise TelegramReplyUnavailable('telegram_finalize_unavailable')
        raw['metadata']['owner_telegram_finalized'] = {
            'schema_version': 2, 'reply_sha256': hashlib.sha256(reply['text'].encode()).hexdigest(),
            'outgoing_event_id': event.event_id,
            'provider_message_id': row['reply_provider_message_id'],
            'claim_digest': _claim_digest(checkpoint.receipt),
        }
        committed = checkpoint.store._write(conn, checkpoint_row, raw, state, budget)
        changed = conn.execute("UPDATE v2_owner_telegram_replies SET status='finalized' WHERE message_id=? AND status='provider_accepted'", (reply['message_id'],))
        if changed.rowcount != 1:
            raise TelegramReplyUnavailable('telegram_finalize_unavailable')
    checkpoint.version = committed.version


def verify_finalized_telegram_reply_locked(conn, message_id):
    """Verify a finalized Telegram origin on the caller's transaction."""
    try:
        origin = conn.execute('SELECT * FROM v2_owner_telegram_ingress WHERE message_id=?', (message_id,)).fetchone()
        reply = conn.execute('SELECT * FROM v2_owner_telegram_replies WHERE message_id=?', (message_id,)).fetchone()
        if (origin is None or reply is None or reply['status'] != 'finalized' or not reply['reply_provider_message_id']
                or conn.execute('SELECT 1 FROM v2_inbound_messages WHERE message_id=?', (message_id,)).fetchone() is not None):
            return False
        owner = _allowed(conn, origin['integration_id'], origin['provider_user_id'], origin['chat_id'])
        if (owner is None or owner['user_id'] != origin['owner_id'] or owner['address_id'] != origin['address_id']
                or owner['credential_generation'] != origin['credential_generation']
                or owner['address_updated_at'] != origin['address_updated_at']
                or owner['integration_updated_at'] != origin['integration_updated_at']
                or any(reply[key] != origin[key] for key in ('message_id', 'owner_id', 'integration_id', 'provider_user_id', 'chat_id', 'provider_message_id'))):
            return False
        incoming = conn.execute('SELECT * FROM v2_conversation_events WHERE event_id=?', (origin['history_event_id'],)).fetchone()
        row = conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=? AND owner_id=?',
                           (message_id, origin['owner_id'])).fetchone()
        if incoming is None or row is None:
            return False
        raw = json.loads(row[0]); md = raw['metadata']
        from .single_loop_candidate import CandidateState
        from .single_loop_checkpoint import STATE_KEY
        from .task_budget import TaskBudget
        state = CandidateState.restore(md[STATE_KEY]['state'])
        budget = TaskBudget.from_dict(md[STATE_KEY]['budget'])
        selected, observations, marker = md['owner_read_selected_draft'], md['owner_read_observations'], md['owner_telegram_finalized']
        metadata = {key: md[key] for key in ('intelligence_engine', 'intelligence_schema_version', 'routing_disposition')}
        for key in ('owner_media', 'telegram_direct'):
            if key in md:
                metadata[key] = md[key]
        payload = [message_id, incoming['created_at'], raw['goal'], raw['user'], raw['project_id'], raw['tag'],
                   raw['correlation_id'], raw['memory_session_id'], json.dumps(metadata, sort_keys=True)]
        expected = _digest([payload, origin['integration_id'], origin['provider_user_id'], origin['chat_id'],
                            origin['provider_message_id'], origin['update_id'], origin['address_id'],
                            origin['address_updated_at'], origin['integration_updated_at'],
                            origin['credential_generation'], origin['history_event_id']])
        expected_update = _digest([origin['integration_id'], origin['update_id'], origin['provider_user_id'],
                                   origin['chat_id'], origin['provider_message_id'], raw['goal']])
        outgoing = conn.execute('SELECT * FROM v2_conversation_events WHERE event_id=?', (marker['outgoing_event_id'],)).fetchone()
        return bool(origin['payload_sha256'] == expected and origin['update_sha256'] == expected_update
            and raw['task_id'] == raw['message_id'] == message_id and raw['intelligence_engine'] == 'single_loop_experimental'
            and type(raw['intelligence_schema_version']) is int and raw['intelligence_schema_version'] == 1
            and raw['user'] == origin['owner_id'] and incoming['owner_user_id'] == origin['owner_id']
            and incoming['source'] == 'telegram' and incoming['role'] == 'user'
            and incoming['source_message_id'] == f'inbound:{message_id}' and incoming['content'] == raw['goal']
            and incoming['project_id'] == raw['project_id'] and incoming['visibility'] == 'private'
            and state.status in {'completed', 'waiting_user'} and state.task_id == message_id and state.actor == origin['owner_id']
            and not state.inflight and not budget.usage()['in_flight'] and not unresolved_delivery_usage(budget)
            and 'owner_read_pending_decision' not in md and 'owner_read_pending_action' not in md
            and 'owner_read_desktop_pickup_started' not in md
            and selected['kind'] == ('answer' if state.status == 'completed' else 'question')
            and selected['claim_digest'] == marker['claim_digest']
            and md['owner_read_ready_handoff'] == {'schema_version': 1, 'claim_digest': marker['claim_digest'],
                                                   'selected_sha256': _decision_digest(selected)}
            and selected['answer_sha256'] == hashlib.sha256(state.response.encode()).hexdigest()
            and selected['evidence_refs'] == state.evidence_sources and set(observations) == set(state.evidence_sources)
            and selected['evidence_bindings_sha256'] == _decision_digest(observations)
            and marker['schema_version'] in (1, 2) and marker['reply_sha256'] == hashlib.sha256(reply['text'].encode()).hexdigest()
            and marker['provider_message_id'] == reply['reply_provider_message_id']
            and reply['text'] == _telegram_text(state.response, observations, legacy=marker['schema_version'] == 1)
            and outgoing is not None and outgoing['source'] == 'telegram' and outgoing['role'] == 'assistant'
            and outgoing['owner_user_id'] == origin['owner_id']
            and outgoing['content'] == _telegram_history_text(state.response, observations, legacy=marker['schema_version'] == 1)
            and outgoing['visibility'] == 'private' and outgoing['project_id'] == raw['project_id']
            and outgoing['source_message_id'] == f'outbound:owner:{message_id}')
    except Exception:
        return False


def verify_finalized_telegram_reply(queue, message_id):
    """Read-only proof of a prior local finalization, never proof of a read."""
    try:
        with queue._connect() as conn:
            conn.execute('BEGIN')
            return verify_finalized_telegram_reply_locked(conn, message_id)
    except Exception:
        return False


def previous_telegram_turn(queue, receipt, task, context):
    """Recover a verified question or private lookup from the same chat."""
    with telegram_owner_claim_transaction(queue, receipt, task) as conn:
        current = verified_telegram_origin_locked(conn, receipt.message_id)
        row = conn.execute('''SELECT o.message_id, incoming.content AS request, r.text, c.task_state_json
            FROM v2_owner_telegram_ingress o
            JOIN v2_conversation_events incoming ON incoming.event_id=o.history_event_id
            JOIN v2_owner_telegram_ingress current_origin ON current_origin.message_id=?
            JOIN v2_conversation_events anchor ON anchor.event_id=current_origin.history_event_id
            LEFT JOIN v2_owner_telegram_replies r ON r.message_id=o.message_id AND r.status='finalized'
            LEFT JOIN v2_conversation_events outgoing ON outgoing.source_message_id='outbound:owner:' || r.message_id
                AND outgoing.sequence < anchor.sequence
            LEFT JOIN v2_task_checkpoints c ON c.task_id=o.message_id AND outgoing.event_id IS NOT NULL
            WHERE o.owner_id=? AND o.integration_id=? AND o.provider_user_id=? AND o.chat_id=?
              AND incoming.sequence < anchor.sequence
            ORDER BY incoming.sequence DESC LIMIT 1''',
            (receipt.message_id, current['owner_id'], current['integration_id'],
             current['provider_user_id'], current['chat_id'])).fetchone()
        if (row is None or row['task_state_json'] is None
                or not verify_finalized_telegram_reply_locked(conn, row['message_id'])):
            return None
        metadata = json.loads(row['task_state_json'])['metadata']
        observations = metadata['owner_read_observations']
        from . import owner_mcp
        tools = [item for item in observations.values()
                 if item['tool_id'] in owner_mcp.MCP_TOOLS and 'mcp_observation' in item]
        if any(not owner_mcp.valid_binding_locked(conn, item['tool_id'], item['arguments'],
                item['mcp_observation'], task, context, telegram=True) for item in tools):
            return None
        kind = metadata['owner_read_selected_draft']['kind']
        lookup = any(owner_mcp.is_lookup_result(item['mcp_observation']) for item in tools)
        if kind == 'question' or lookup:
            return row['request'], row['text'], kind
        return None


def _saved_telegram_schedule(conn, message_id):
    from .owner_schedule_origin import verified_schedule_origin_locked
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='v2_owner_schedule_telegram_origins'").fetchone():
        return None
    link = conn.execute('SELECT scheduled_task_id FROM v2_owner_schedule_telegram_origins WHERE request_message_id=?',
                        (message_id,)).fetchone()
    return verified_schedule_origin_locked(conn, link[0]) if link else None


def _withdrawn_reminder_text(conn, task, raw, now):
    """Report only a verified disposition. A review locator never proves a send or save."""
    from alphonse.agent_v2.core.scheduled_tasks import OWNER_TELEGRAM_REMINDER
    from .owner_failure_recovery import _opening_reply_language
    from .owner_reminder_grants import withdrawn_grant_locked
    from .owner_schedule_origin import verified_schedule_origin_locked, verified_telegram_schedule_destination_locked
    from .owner_telegram_ingress import direct_telegram_request_locked
    from .single_loop_checkpoint import STATE_KEY
    from .task_budget import TaskBudget

    md = raw['metadata']
    review = md.get('owner_reminder_grant_review')
    if (not isinstance(review, dict) or set(review) != {'reservation_id', 'target', 'version', 'binding'}
            or raw.get('message_id') != task.message_id or raw.get('user') != task.user
            or raw.get('goal') != task.goal or not direct_telegram_request_locked(conn, task.message_id)):
        return None
    locator = {k: v for k, v in review.items() if k != 'binding'}
    if review['binding'] != _decision_digest([task.message_id, task.user, locator]):
        return None
    budget = TaskBudget.from_dict(md[STATE_KEY]['budget'])
    reservation = budget.to_dict()['reservations'].get(review['reservation_id'], {})
    if reservation.get('kind') != 'model' or reservation.get('status') != 'settled':
        return None
    origin = verified_telegram_origin_locked(conn, task.message_id)
    version = review['version']
    if (not origin or origin['owner_id'] != task.user
            or not withdrawn_grant_locked(conn, origin, version, now)):
        return None
    language = _opening_reply_language(raw, budget)
    spanish = language and language.split('-')[0] == 'es'
    # A committed revision has a separate replacement bound to this request.
    # Inspect it first, since the retired original says nothing about its send.
    saved = _saved_telegram_schedule(conn, task.message_id)
    target = review['target']
    if target is not None and conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name='v2_owner_reminder_changes'").fetchone():
        change = conn.execute("""SELECT request_message_id, replacement_id FROM v2_owner_reminder_changes
            WHERE prior_id=?""", (target,)).fetchone()
        if change and (change['request_message_id'] != task.message_id
                       or change['replacement_id'] != (saved['scheduled_task_id'] if saved else None)):
            return None
    row = saved or (verified_schedule_origin_locked(conn, target) if isinstance(target, str) else None)
    if row is None:
        if target is not None:
            return None
        result = ('No pude confirmar que haya quedado un aviso activo.' if spanish else
                  'I couldn’t verify an active reminder.')
    else:
        key = row['scheduled_task_id']
        destination = verified_telegram_schedule_destination_locked(conn, key)
        if (not destination or row['job_kind'] != OWNER_TELEGRAM_REMINDER
                or json.loads(row['origin_channel_json']) != {'reminder_grant': version}
                or any(destination[k] != origin[k] for k in ('owner_id', 'integration_id', 'provider_user_id', 'chat_id'))):
            return None
        delivery = None
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name='v2_owner_telegram_replies'").fetchone():
            delivery = conn.execute('SELECT * FROM v2_owner_telegram_replies WHERE message_id=?', (key,)).fetchone()
        if delivery and (delivery['text'] != json.loads(row['payload_json'])['message']
                or any(delivery[k] != destination[k] for k in _RECIPIENT if k != 'message_id')):
            return None
        if (row['status'] in ('active', 'completed') and delivery and delivery['status'] == 'provider_accepted'
                and delivery['reply_provider_message_id'].strip()
                and datetime.fromisoformat(json.loads(row['schedule_json'])['run_at']) <= now):
            return ('Cambió el permiso para recordatorios. Telegram ya aceptó el aviso. '
                    'No puedo confirmar que llegó a tu dispositivo. Revisa este chat antes de pedir otro.' if spanish else
                    'Reminder permission changed. Telegram already accepted the alert. '
                    'I can’t confirm delivery to your device. Check this chat before requesting another.')
        if row['status'] == 'completed' or delivery and (
                delivery['status'] != 'pending' or delivery['reply_provider_message_id']):
            return ('Cambió el permiso para recordatorios. El aviso puede haber salido. '
                    'Revisa este chat antes de pedir otro.' if spanish else
                    'Reminder permission changed. The alert may already have gone out. '
                    'Check this chat before requesting another.')
        if row['status'] == 'cancelled' and row['next_run_at'] is None:
            if saved and target is not None:
                result = ('El aviso actualizado se canceló antes del envío.' if spanish else
                          'The updated reminder was cancelled before it was sent.')
            elif target is not None:
                result = ('Se canceló el aviso original antes del envío. No programé otro en esta solicitud.' if spanish else
                          'The original reminder was cancelled before it was sent. I didn’t schedule a replacement.')
            else:
                result = ('El aviso se canceló antes del envío.' if spanish else
                          'The reminder was cancelled before it was sent.')
        else:
            result = ('No cuentes con ese aviso.' if spanish else 'Don’t rely on that alert.')
    return (f'Cambió el permiso para recordatorios. {result} Si aún lo necesitas, pídeme un aviso puntual.' if spanish else
            f'Reminder permission changed. {result} If you still need it, ask me for a one-time reminder.')


def _cancelled_reminder_text(conn, checkpoint, task, now):
    """A failed final answer can still acknowledge one committed, unsent reminder cancellation."""
    from alphonse.agent_v2.core.scheduled_tasks import OWNER_TELEGRAM_REMINDER
    from .owner_atomic_checkpoint import observation_digest
    from .owner_failure_recovery import _opening_reply_language
    from .owner_reminder_grants import valid_at_dispatch
    from .owner_schedule_cancel import valid_cancel_locked
    from .owner_schedule_create import SCHEDULED_TASK_TOOL_ID
    from .owner_schedule_origin import verified_schedule_origin_locked, verified_telegram_schedule_destination_locked
    from .owner_telegram_ingress import direct_telegram_request_locked
    from .single_loop_candidate import CandidateState
    from .single_loop_checkpoint import ExperimentalCheckpointStore, STATE_KEY, SCHEMA_VERSION
    from .task_budget import TaskBudget

    raw = ExperimentalCheckpointStore._validate_identity(checkpoint, task.message_id, task.user, checkpoint['version'])
    md = raw['metadata']
    envelope = md[STATE_KEY]
    state = CandidateState.restore(envelope['state'])
    budget = TaskBudget.from_dict(envelope['budget'])
    observations = md['owner_read_observations']
    if (checkpoint['task_id'] != task.message_id or raw.get('message_id') != task.message_id
            or raw.get('goal') != task.goal or md.get('telegram_direct') is not True
            or type(envelope.get('schema_version')) is not int or envelope['schema_version'] != SCHEMA_VERSION
            or state.task_id != task.message_id
            or state.actor != task.user or state.status != 'blocked' or state.inflight or budget.usage()['in_flight']
            or len(observations) != 1 or list(observations) != state.evidence_sources
            or not direct_telegram_request_locked(conn, task.message_id)):
        return None
    ref, = state.evidence_sources
    binding = observations[ref]
    effect = binding['schedule_observation']
    key = effect['id']
    if (ref != 'owner-schedule-cancel:' + key or binding['actor'] != task.user
            or binding['tool_id'] != SCHEDULED_TASK_TOOL_ID or effect['execution_may_have_started'] is not False
            or binding['observation_sha256'] != observation_digest(effect)
            or not valid_cancel_locked(conn, task.user, binding['arguments'], effect, task=task)):
        return None
    origin = verified_telegram_origin_locked(conn, task.message_id)
    destination = verified_telegram_schedule_destination_locked(conn, key)
    row = verified_schedule_origin_locked(conn, key)
    if (not origin or not destination or not row or row['job_kind'] != OWNER_TELEGRAM_REMINDER
            or row['next_run_at'] is not None or origin['owner_id'] != task.user
            or any(destination[k] != origin[k] for k in ('owner_id', 'integration_id', 'provider_user_id', 'chat_id'))
            or not valid_at_dispatch(conn, row['origin_channel_json'], destination, now)):
        return None
    delivery = conn.execute('SELECT * FROM v2_owner_telegram_replies WHERE message_id=?', (key,)).fetchone()
    if delivery and (delivery['status'] != 'pending' or delivery['reply_provider_message_id']
            or delivery['acceptance_observed_at'] is not None
            or delivery['text'] != json.loads(row['payload_json'])['message']
            or any(delivery[k] != destination[k] for k in _RECIPIENT if k != 'message_id')):
        return None
    language = _opening_reply_language(raw, budget)
    return ('Cancelé el recordatorio antes de enviarlo.'
            if language and language.split('-')[0] == 'es' else
            'I cancelled the reminder before it was sent.')


def _interrupted_text(conn, raw, message_id, now):
    """Describe durable outcomes only. Never interpolate shell input or output."""
    from alphonse.agent_v2.core.scheduled_tasks import OWNER_TELEGRAM_REMINDER
    from .owner_failure_recovery import _opening_reply_language
    from .owner_reminder_grants import valid_at_dispatch
    from .single_loop_checkpoint import STATE_KEY
    from .task_budget import TaskBudget

    md = raw['metadata']
    language = _opening_reply_language(raw, TaskBudget.from_dict(md[STATE_KEY]['budget']))
    spanish = language and language.split('-')[0] == 'es'
    schedule = _saved_telegram_schedule(conn, message_id)
    saved = ''
    if (schedule and schedule['job_kind'] == OWNER_TELEGRAM_REMINDER and schedule['status'] in ('active', 'completed')
            and valid_at_dispatch(conn, schedule['origin_channel_json'], verified_telegram_origin_locked(conn, message_id), now)):
        saved = ('El recordatorio quedó guardado. ' if spanish else 'The reminder was saved. ')
    if md.get('owner_bash_dispatch_started'):
        return saved + ('Se interrumpió una operación en el Mac. No pude confirmar el resultado. '
                        'No la repetí. Revisa si hubo cambios antes de volver a intentarlo.' if spanish else
                        'An operation on the Mac was interrupted. I couldn’t verify its outcome. '
                        'I didn’t repeat it. Check for changes before trying again.')
    return saved + ('No pude terminar esta solicitud ni confirmar el resultado.' if spanish else _FAILURE_REPLY)


def send_failure_reply(queue, receipt, task, *, cancelled, send):
    """Send a minimal outcome on the existing one-shot reply ledger."""
    def failure_text(conn):
        row = conn.execute('SELECT * FROM v2_task_checkpoints WHERE task_id=? AND owner_id=?',
                           (receipt.message_id, receipt.user_id)).fetchone()
        if row is not None:
            try:
                raw = json.loads(row['task_state_json'])
                if reply := _mcp_failure_text(conn, raw, receipt.user_id, receipt.message_id):
                    return reply
                if reply := _withdrawn_reminder_text(conn, task, raw, queue._owner_schedule_clock()):
                    return reply
                observations = raw['metadata'].get('owner_read_observations', {})
                failed_check = raw['metadata'].get('owner_failed_reminder_review')
                if failed_check:
                    from .owner_schedule_cancel import chat_cancel_snapshot_locked
                    from .owner_failure_recovery import _opening_reply_language
                    from .single_loop_checkpoint import STATE_KEY
                    from .task_budget import TaskBudget
                    pending = chat_cancel_snapshot_locked(conn, task, failed_check, queue._owner_schedule_clock())
                    if pending:
                        language = _opening_reply_language(raw, TaskBudget.from_dict(raw['metadata'][STATE_KEY]['budget']))
                        if language and language.split('-')[0] == 'es':
                            return 'No pude verificar el cambio. El recordatorio original sigue activo y aún puede llegar.'
                        return 'I couldn’t verify the change. The original reminder is still active and may still arrive.'
                if any(item.get('tool_id') == OWNER_GMAIL_SEARCH_TOOL_ID
                       and item['arguments'].get('reply_language', '').split('-')[0].lower() == 'es'
                       for item in observations.values()):
                    return 'No pude verificar la entrega del resultado de Gmail en este chat.'
                if (not raw['metadata'].get('owner_bash_dispatch_started')
                        and any(ref.startswith('owner-schedule-cancel:') for ref in observations)):
                    if reply := _cancelled_reminder_text(conn, row, task, queue._owner_schedule_clock()):
                        return reply
                interrupted = _interrupted_text(conn, raw, receipt.message_id, queue._owner_schedule_clock())
                if not task.metadata.get('owner_media') or interrupted != _FAILURE_REPLY:
                    return interrupted
            except (AttributeError, KeyError, TypeError, ValueError):
                pass
        if task.metadata.get('owner_media'):
            return (_FAILURE_REPLY + ' Check for changes before retrying. Check Telegram media permissions '
                    'in Desktop settings, send a smaller attachment or describe it in text.')
        return _FAILURE_REPLY

    def verify(conn, candidate):
        if cancelled() or telegram_cancelled_locked(conn, receipt.message_id):
            return False
        _read_claim(conn, receipt, _time(datetime.now(timezone.utc)))
        origin = verified_telegram_origin_locked(conn, receipt.message_id)
        return (origin is not None and origin['owner_id'] == task.user
                and candidate == ({key: origin[key] for key in _RECIPIENT} | {'text': failure_text(conn)}))

    with telegram_owner_claim_transaction(queue, receipt, task) as conn:
        origin = verified_telegram_origin_locked(conn, receipt.message_id)
        reply = {key: origin[key] for key in _RECIPIENT} | {'text': failure_text(conn)}
        if not verify(conn, reply):
            raise TelegramReplyUnavailable('telegram_reply_unavailable')
        # A prepared response whose sources were revoked can be replaced
        # before dispatch. A started or accepted send must stay untouched.
        conn.execute("""UPDATE v2_owner_telegram_replies SET text=? WHERE message_id=? AND status='pending'
            AND owner_id=? AND integration_id=? AND provider_user_id=? AND chat_id=? AND provider_message_id=?""",
            (reply['text'], *(reply[key] for key in _RECIPIENT)))
        stage_locked(conn, reply, verify=verify)
    status = dispatch_once(queue.db_path, receipt.message_id, verify=verify, send=send)
    if status != 'provider_accepted':
        return status

    def finish_claim(conn):
        # A committed schedule authenticates its recipient through the original
        # inbound row or a verified successful handoff. Keep the former when
        # the rest of a multi-part request fails, without making it runnable.
        disposition = ("UPDATE v2_inbound_messages SET status='failed'"
                       if _saved_telegram_schedule(conn, receipt.message_id) is not None
                       else "DELETE FROM v2_inbound_messages")
        changed = conn.execute(disposition + """ WHERE message_id=? AND user_id=?
            AND status='processing' AND lease_owner=? AND claim_generation=?""",
            (receipt.message_id, receipt.user_id, receipt.lease_owner, receipt.claim_generation))
        if changed.rowcount != 1:
            raise TelegramReplyUnavailable('telegram_finalize_unavailable')

    with telegram_owner_claim_transaction(queue, receipt, task, _finalize=finish_claim) as conn:
        if not verify(conn, reply):
            raise TelegramReplyUnavailable('telegram_finalize_unavailable')
        from alphonse.agent_v2.conversations import SQLiteConversationStore
        timestamp = datetime.now(timezone.utc).isoformat()
        changed = conn.execute("""UPDATE v2_owner_telegram_replies SET status='finalized'
            WHERE message_id=? AND status='provider_accepted' AND text=? AND reply_provider_message_id<>''""",
            (receipt.message_id, reply['text']))
        if changed.rowcount != 1 or SQLiteConversationStore._record(conn, event_id=str(uuid4()),
                owner=receipt.user_id, project='', session='', role='assistant', message=reply['text'],
                source='telegram', source_id=f'outbound:owner-failure:{receipt.message_id}', timestamp=timestamp) is None:
            raise TelegramReplyUnavailable('telegram_finalize_unavailable')
        conn.execute("""UPDATE v2_task_checkpoints SET status='failed', version=version+1, updated_at=?
            WHERE task_id=? AND owner_id=? AND status='running'""", (timestamp, receipt.message_id, receipt.user_id))
    return status
