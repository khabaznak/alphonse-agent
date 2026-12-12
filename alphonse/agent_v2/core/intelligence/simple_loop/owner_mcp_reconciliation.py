"""Reconcile one interrupted Desktop power mutation without repeating it."""
from __future__ import annotations

from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3
from uuid import uuid4

from alphonse.agent_v2.core.messages.claim_fence import ClaimFenceUnavailable, _time
from alphonse.agent_v2.core.messages.experimental_claim_checkpoint import _claim_digest
from alphonse.agent_v2.core.messages.sqlite_queue import _row_to_message
from alphonse.agent_v2.integrations.mcp_management import McpManagement

from . import owner_mcp
from .owner_atomic_checkpoint import OwnerAtomicCheckpoint, _decision_digest, observation_digest
from .owner_claim_continuity import _expired_checkpoint, _has_other_work, _rebind
from .owner_deferred_work import _restorable_binding
from .owner_household_context import HOUSEHOLD_TOOL_ID, household_arguments
from .single_loop_candidate import CandidateState
from .single_loop_checkpoint import CheckpointConflict, SCHEMA_VERSION, STATE_KEY
from .task_budget import TaskBudget

_TABLE = 'v2_owner_mcp_dispatch_attempts'
_PENDING = 'owner_read_pending_action'
_SELECTION = 'owner_mcp_write_decision'
_OBSERVATIONS = 'owner_read_observations'


def _table_exists(connection):
    return connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (_TABLE,)).fetchone() is not None


def _attempt(connection, message_id):
    return connection.execute("""SELECT * FROM v2_owner_mcp_dispatch_attempts WHERE message_id=?""",
                              (message_id,)).fetchone() if _table_exists(connection) else None


def _pending_write(raw, state, budget, *, require_power=True):
    metadata = raw['metadata']
    pending, selection = metadata.get(_PENDING), metadata.get(_SELECTION)
    if (state.status != 'running' or not state.inflight
            or budget.usage()['unknown_usage'] or budget.usage()['in_flight'] != [state.inflight]
            or not isinstance(pending, dict) or pending.keys() != {
                'reservation_id', 'kind', 'tool_id', 'arguments', 'claim_digest'}
            or pending['reservation_id'] != state.inflight
            or pending['kind'] != 'tool' or pending['tool_id'] != owner_mcp.WRITE_TOOL
            or not owner_mcp._valid_argument_keys(pending['arguments'])
            or not isinstance(selection, dict) or selection.keys() != {
                'reservation_id', 'claim_digest', 'decision_sha256', 'projection_sha256'}
            or selection['claim_digest'] != pending['claim_digest']):
        raise CheckpointConflict('owner_mcp_reconciliation_unavailable')
    arguments = pending['arguments']
    if require_power and (not owner_mcp.expected_power_state(arguments['tool_name'])
                          or owner_mcp.power_target(arguments['arguments']) is None):
        raise CheckpointConflict('owner_mcp_reconciliation_unavailable')
    return pending, arguments


def supports_dispatch_record(checkpoint, service, arguments):
    return (isinstance(service, McpManagement) and not checkpoint.scheduled_origin and not checkpoint.telegram_origin
            and owner_mcp._valid_argument_keys(arguments)
            and bool(owner_mcp.expected_power_state(arguments['tool_name']))
            and owner_mcp.power_target(arguments['arguments']) is not None)


def _check_live_write(connection, checkpoint, context, reservation_id, arguments):
    _, raw, state, budget = checkpoint._load(connection, checkpoint.version)
    pending, saved_arguments = _pending_write(raw, state, budget, require_power=False)
    claim_digest = _claim_digest(checkpoint.receipt)
    service = context.owner_mcp_service
    if (context.is_cancelled() is not False
            or state.inflight != reservation_id or pending['claim_digest'] != claim_digest
            or saved_arguments != arguments or not service.valid_write_grant_locked(
                connection, checkpoint.task.user, server_id=arguments['server_id'],
                revision=arguments['revision'], tool_name=arguments['tool_name'])):
        raise CheckpointConflict('owner_mcp_reconciliation_unavailable')
    return claim_digest


def check_pending_effect(checkpoint, context, reservation_id, arguments):
    """Avoid even provider discovery if the reserved mutation is already fenced."""
    from .owner_mcp_effect_fence import UnreconciledMcpEffect, current_blocker, migrate_legacy_effects

    with checkpoint._transaction() as connection:
        _check_live_write(connection, checkpoint, context, reservation_id, arguments)
        migrate_legacy_effects(connection, checkpoint.task.user)
        blocked = current_blocker(connection, context.owner_mcp_service, checkpoint.task.user, arguments,
                                  task_id=checkpoint.task.message_id) is not None
    if blocked:
        raise UnreconciledMcpEffect('owner_mcp_effect_needs_reconciliation')


def record_dispatch_start(checkpoint, context, reservation_id, arguments):
    """Atomically admit one possible dispatch and retain its effect fence."""
    from .owner_mcp_effect_fence import before_write

    with checkpoint._transaction() as connection:
        claim_digest = _check_live_write(connection, checkpoint, context, reservation_id, arguments)
        before_write(connection, context.owner_mcp_service, checkpoint.task.user,
                     checkpoint.task.message_id, reservation_id, arguments)
        if not supports_dispatch_record(checkpoint, context.owner_mcp_service, arguments):
            return
        connection.execute("""CREATE TABLE IF NOT EXISTS v2_owner_mcp_dispatch_attempts (
            message_id TEXT PRIMARY KEY REFERENCES v2_inbound_messages(message_id) ON DELETE CASCADE,
            reservation_id TEXT NOT NULL, dispatch_claim TEXT NOT NULL, arguments_sha256 TEXT NOT NULL,
            successor_claim TEXT, read_tool TEXT,
            CHECK ((successor_claim IS NULL) = (read_tool IS NULL)))""")
        connection.execute("""INSERT INTO v2_owner_mcp_dispatch_attempts
            (message_id,reservation_id,dispatch_claim,arguments_sha256) VALUES(?,?,?,?)""",
            (checkpoint.task.message_id, reservation_id, claim_digest, _decision_digest(arguments)))


def _matches_attempt(attempt, pending, arguments):
    return (attempt is not None and attempt['reservation_id'] == pending['reservation_id']
            and attempt['dispatch_claim'] == pending['claim_digest']
            and attempt['arguments_sha256'] == _decision_digest(arguments))


def _restorable_read(connection, service, actor, item):
    if isinstance(item, dict) and item.get('tool_id') == HOUSEHOLD_TOOL_ID and 'tool_outcome' not in item:
        # _decode rechecks the saved page and defaults in this same transaction.
        return item.get('actor') == actor and household_arguments(item.get('arguments'))
    if not isinstance(item, dict) or item.get('tool_id') != owner_mcp.CATALOG_TOOL:
        return _restorable_binding(item)
    # Discovery is a Settings read. A previous page grants no authority for readback.
    page = item.get('mcp_observation')
    return (item.get('actor') == actor and observation_digest(page) == item.get('observation_sha256')
            and owner_mcp._catalog_page(service.approved_tools_locked(connection, actor), item['arguments']) == page)


def _decode(raw, task, connection, service):
    metadata = raw['metadata']
    envelope = metadata[STATE_KEY]
    if (set(envelope) != {'schema_version', 'state', 'budget'}
            or type(envelope['schema_version']) is not int or envelope['schema_version'] != SCHEMA_VERSION):
        raise CheckpointConflict('owner_mcp_reconciliation_unavailable')
    state = CandidateState.restore(envelope['state'])
    budget = TaskBudget.from_dict(envelope['budget'])
    observations = metadata[_OBSERVATIONS]
    required = set(task.metadata) | {STATE_KEY, _OBSERVATIONS, _PENDING, _SELECTION}
    if (state.task_id != task.message_id or state.actor != task.user
            or not required <= metadata.keys() <= required | {'owner_activity_intent', 'owner_household_view'}
            or not isinstance(observations, dict) or set(observations) != set(state.evidence_sources)
            or not all(_restorable_read(connection, service, state.actor, item) for item in observations.values())):
        raise CheckpointConflict('owner_mcp_reconciliation_unavailable')
    OwnerAtomicCheckpoint._check_household(connection, state.actor, metadata)
    return state, budget


def _approved_read(connection, service, actor, arguments):
    tools = [tool['name'] for tool in service.approved_tools_locked(connection, actor)
             if tool['server_id'] == arguments['server_id'] and tool['revision'] == arguments['revision']
             and tool['read_only'] is True and owner_mcp.is_live_context(tool['name'])]
    return tools[0] if len(tools) == 1 else None


def _eligible_readback(connection, queue, store, service, message_id, lease_owner, now):
    try:
        current = _expired_checkpoint(queue, store, connection, message_id, now)
        if current is None:
            return None
        prior, row, old, task, raw = current
        if old.claim_receipt.lease_owner == lease_owner:
            return None
        attempt = _attempt(connection, message_id)
        state, budget = _decode(raw, task, connection, service)
        pending, arguments = _pending_write(raw, state, budget)
        if (not _matches_attempt(attempt, pending, arguments)
                or attempt['successor_claim'] is not None
                or attempt['dispatch_claim'] != _claim_digest(old.claim_receipt)
                or _has_other_work(connection, message_id)):
            return None
        read_tool = _approved_read(connection, service, task.user, arguments)
        if read_tool is not None:
            return prior, row, task, read_tool
    except (CheckpointConflict, ClaimFenceUnavailable, PermissionError, KeyError, TypeError, ValueError):
        pass
    return None


def _probe_interrupted_mcp_claims(queue, store, service, lease_owner, now):
    # An idle probe must never open the configured writer connection, which
    # runs migration bookkeeping. Close the advisory snapshot before a rebind.
    path = Path(queue.db_path).expanduser().resolve(strict=True)
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=.1)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute('BEGIN')
        if not _table_exists(connection):
            return False, []
        candidates = connection.execute("""SELECT q.message_id, q.lease_expires_at
            FROM v2_owner_mcp_dispatch_attempts d
            JOIN v2_inbound_messages q ON q.message_id=d.message_id
            JOIN v2_task_checkpoints c ON c.task_id=q.message_id AND c.owner_id=q.user_id
            WHERE d.successor_claim IS NULL AND q.status='processing' AND q.lease_owner<>?
            AND json_valid(c.task_state_json)
            AND json_extract(c.task_state_json,'$.metadata.single_loop_checkpoint.state.status')='running'
            AND json_extract(c.task_state_json,'$.metadata.owner_read_pending_action.reservation_id')=d.reservation_id
            ORDER BY q.sequence""", (lease_owner,)).fetchall()
        eligible = [candidate['message_id'] for candidate in candidates
                    if candidate['lease_expires_at'] <= now.isoformat()
                    and _eligible_readback(connection, queue, store, service, candidate['message_id'], lease_owner, now)]
        return bool(candidates), eligible


def recover_interrupted_mcp_claim(queue, store, *, service, lease_owner, clock):
    """Return whether prior-daemon work remains and the newly acquired readback.

    The caller holds exclusive daemon ownership. Work started in this process
    may still be in the foreground provider call and cannot enter this lane.
    """
    if not isinstance(service, McpManagement):
        return False, None
    pending, candidates = _probe_interrupted_mcp_claims(queue, store, service, lease_owner, _time(clock()))
    for message_id in candidates:
        try:
            with queue._connect() as connection:
                connection.execute('BEGIN IMMEDIATE')
                now = _time(clock())
                current = _eligible_readback(connection, queue, store, service, message_id, lease_owner, now)
                if current is None:
                    continue
                prior, row, task, read_tool = current
                claim = _rebind(connection, prior, task, lease_owner, now)
                changed = connection.execute("""UPDATE v2_owner_mcp_dispatch_attempts
                    SET successor_claim=?, read_tool=? WHERE message_id=? AND successor_claim IS NULL""",
                    (_claim_digest(claim), read_tool, message_id))
                if changed.rowcount != 1:
                    raise CheckpointConflict('owner_mcp_reconciliation_unavailable')
                queued = connection.execute('SELECT * FROM v2_inbound_messages WHERE message_id=?',
                                            (message_id,)).fetchone()
                return True, (_row_to_message(queued, include_claim=True), row['version'])
        except (CheckpointConflict, ClaimFenceUnavailable):
            continue
    return pending, None


def unresolved_dispatch_claim(connection, message_id, worker_claim):
    """Use the old receipt for reporting while the successor owns only a read."""
    attempt = _attempt(connection, message_id)
    if attempt is not None and attempt['successor_claim'] == worker_claim:
        return attempt['dispatch_claim']
    return worker_claim


def _validate_readback(connection, checkpoint, service):
    row, raw, state, budget = checkpoint._load(connection, checkpoint.version)
    pending, arguments = _pending_write(raw, state, budget)
    attempt = _attempt(connection, checkpoint.task.message_id)
    if (not _matches_attempt(attempt, pending, arguments)
            or attempt['successor_claim'] != _claim_digest(checkpoint.receipt)
            or attempt['dispatch_claim'] == attempt['successor_claim']
            or _approved_read(connection, service, state.actor, arguments) != attempt['read_tool']):
        raise CheckpointConflict('owner_mcp_reconciliation_unavailable')
    return row, raw, state, budget, arguments, attempt['read_tool']


def readback_still_authorized(checkpoint, service):
    """Check live status under the same local fence as readback dispatch."""
    try:
        with checkpoint._transaction() as connection:
            _validate_readback(connection, checkpoint, service)
        return True
    except Exception:
        return False


def finish_interrupted_mcp_reply(checkpoint, context):
    """Collect the separately authorized observation and stage its original-turn draft."""
    def guard():
        if context.is_cancelled() is not False:
            raise PermissionError('owner_mcp_reconciliation_unavailable')
        with checkpoint._transaction() as connection:
            return _validate_readback(connection, checkpoint, context.owner_mcp_service)

    _, _, state, _, arguments, read_tool = guard()
    snapshot = context.owner_mcp_service.read_reconciliation_context(
        state.actor, server_id=arguments['server_id'], revision=arguments['revision'],
        tool_name=read_tool, guard=guard)
    readback = owner_mcp.observe_power_state(snapshot, owner_mcp.power_target(arguments['arguments']))
    if readback.get('status') != 'observed':
        raise CheckpointConflict('owner_mcp_reconciliation_unavailable')
    readback['expected'] = owner_mcp.expected_power_state(arguments['tool_name'])
    observation = {'status': 'unconfirmed', 'verification': readback, 'reconciliation_read_tool': read_tool}
    evidence_ref = 'evidence-' + uuid4().hex

    def settle():
        with checkpoint._transaction() as connection:
            row, raw, state, budget, current_arguments, current_tool = _validate_readback(
                connection, checkpoint, context.owner_mcp_service)
            if (current_arguments != arguments or current_tool != read_tool
                    or not owner_mcp.valid_binding_locked(connection, owner_mcp.WRITE_TOOL, arguments,
                                                          observation, checkpoint.task, context)):
                raise CheckpointConflict('owner_mcp_reconciliation_unavailable')
            metadata = raw['metadata']
            observations = metadata[_OBSERVATIONS]
            decision = metadata.pop(_SELECTION)
            del metadata[_PENDING]
            metadata.pop('owner_activity_intent', None)
            observations[evidence_ref] = {'actor': state.actor, 'tool_id': owner_mcp.WRITE_TOOL, 'arguments': arguments,
                                          'observation_sha256': observation_digest(observation),
                                          'mcp_observation': observation}
            state.evidence_sources.append(evidence_ref)
            # The original admitted MCP operation already covers verification.
            # Its mutation acknowledgement remains unconfirmed.
            from .owner_mcp_effect_fence import settle_write
            settle_write(connection, state.actor, state.task_id, state.inflight, arguments, observation)
            budget.settle(state.inflight, outcome='failure')
            state.inflight = ''
            state.status = 'completed'
            state.response = owner_mcp.write_response(observation)
            digest = _claim_digest(checkpoint.receipt)
            selected = {'schema_version': 1, 'kind': 'answer', 'claim_digest': digest,
                        'decision_sha256': decision['decision_sha256'],
                        'projection_sha256': decision['projection_sha256'],
                        'model_reservation_id': decision['reservation_id'],
                        'answer_sha256': sha256(state.response.encode()).hexdigest(),
                        'evidence_refs': list(state.evidence_sources), 'evidence_bindings_sha256': _decision_digest(observations)}
            metadata['owner_read_selected_draft'] = selected
            metadata['owner_read_ready_handoff'] = {'schema_version': 1, 'claim_digest': digest,
                                                    'selected_sha256': _decision_digest(selected)}
            saved = checkpoint.store._write(connection, row, raw, state, budget)
        checkpoint.version = saved.version

    context.owner_effect_commit(settle)
