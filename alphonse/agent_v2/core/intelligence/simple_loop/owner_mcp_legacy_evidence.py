"""Read older mutation receipts without acquiring their claims or granting access."""

import os
import re
from hashlib import sha256

from alphonse.agent_v2.core.intelligence.task_state import TaskState
from alphonse.agent_v2.core.messages.experimental_claim_checkpoint import _claim_digest
from alphonse.agent_v2.core.messages.sqlite_queue import _row_to_message, finalized_owner_history_matches

from .owner_atomic_checkpoint import _decision_digest, _finalized_owner_reply
from .owner_continuation_detached import _trusted_claim_identity
from .owner_mcp_reply import unresolved_delivery_usage
from .single_loop_candidate import CandidateState
from .single_loop_checkpoint import ExperimentalCheckpointStore, SCHEMA_VERSION, STATE_KEY
from .task_budget import TaskBudget


def legacy_effect_evidence(conn, row, actor):
    """Return a bound pending write or the sealed observations of one old turn."""
    message_id = row['task_id']
    prior = conn.execute('SELECT * FROM v2_inbound_messages WHERE message_id=?', (message_id,)).fetchone()
    if prior is None:
        abandoned = _archived_abandonment(conn, message_id, actor)
        if abandoned is not None:
            decoded = _decode_checkpoint(conn, row, actor)
            if decoded is None:
                return (), None
            md, state, budget, _ = decoded
            if md.get('owner_read_abandoned') != {
                    'status': 'abandoned', 'delivery_status': abandoned['delivery_status']}:
                return (), None
            marker = md.get('owner_read_desktop_pickup_started') or md.get('owner_read_ready_handoff')
            if not isinstance(marker, dict):
                return (), None
            return _selected_observations(message_id, md, state, budget, marker.get('claim_digest')), None
        finalized = _finalized_owner_reply(conn, message_id, owner=actor)
        return _sealed_observations(message_id, finalized), None
    queued = _row_to_message(prior, include_claim=True)
    task = TaskState.from_message(queued.message, message_id=message_id)
    task.task_id = message_id
    claim = queued.claim_receipt
    _trusted_claim_identity(conn, claim, task)
    decoded = _decode_checkpoint(conn, row, actor)
    if decoded is None:
        return (), None
    md, state, budget, raw = decoded
    digest = _claim_digest(claim)
    if state.inflight:
        return (), _pending_effect(conn, raw, state, budget, digest)
    return _selected_observations(message_id, md, state, budget, digest), None


def _archived_abandonment(conn, message_id, actor):
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_owner_abandoned'").fetchone() is None:
        return None
    return conn.execute("""SELECT a.delivery_status FROM v2_owner_abandoned a
        JOIN v2_trusted_owner_ingress o ON o.message_id=a.message_id AND o.owner_id=a.owner_id
        JOIN v2_user_settings s ON s.key='admin_user_id' AND s.value=a.owner_id
        JOIN v2_users u ON u.user_id=a.owner_id AND u.role IN ('admin','owner') AND u.is_active=1
        WHERE a.message_id=? AND a.owner_id=? AND o.peer_uid=?""", (message_id, actor, os.getuid())).fetchone()


def _decode_checkpoint(conn, row, actor):
    message_id = row['task_id']
    raw = ExperimentalCheckpointStore._validate_identity(
        row, message_id, actor, row['version'], allow_cancelled=row['status'] == 'cancelled')
    if raw.get('message_id') != message_id or not finalized_owner_history_matches(conn, message_id, actor, raw):
        return None
    md = raw['metadata']
    envelope = md[STATE_KEY]
    if type(envelope.get('schema_version')) is not int or envelope['schema_version'] != SCHEMA_VERSION:
        return None
    state = CandidateState.restore(envelope['state'])
    budget = TaskBudget.from_dict(envelope['budget'])
    if state.task_id != message_id or state.actor != actor:
        return None
    return md, state, budget, raw


def _pending_effect(conn, raw, state, budget, digest):
    from .owner_mcp_reconciliation import _attempt, _matches_attempt, _pending_write

    attempt = _attempt(conn, state.task_id)
    if attempt is None or digest != (attempt['successor_claim'] or attempt['dispatch_claim']):
        return None
    pending, arguments = _pending_write(raw, state, budget)
    if _matches_attempt(attempt, pending, arguments):
        return pending['reservation_id'], arguments
    return None


def _selected_observations(message_id, md, state, budget, digest):
    selected = md.get('owner_read_selected_draft')
    observations = md.get('owner_read_observations')
    if (not isinstance(digest, str) or re.fullmatch(r'[0-9a-f]{64}', digest) is None
            or state.status not in {'completed', 'waiting_user'} or not state.response.strip()
            or budget.usage()['in_flight'] or unresolved_delivery_usage(budget)
            or 'owner_read_pending_action' in md or 'owner_read_pending_decision' in md
            or not isinstance(selected, dict) or type(selected.get('schema_version')) is not int
            or selected['schema_version'] != 1 or selected.get('claim_digest') != digest
            or selected.get('kind') != ('answer' if state.status == 'completed' else 'question')
            or selected.get('answer_sha256') != sha256(state.response.encode()).hexdigest()
            or selected.get('evidence_refs') != state.evidence_sources or not isinstance(observations, dict)
            or selected.get('evidence_bindings_sha256') != _decision_digest(observations)):
        return ()
    ready = md.get('owner_read_ready_handoff')
    pickup = md.get('owner_read_desktop_pickup_started')
    if pickup is None:
        if (ready is not None and (not isinstance(ready, dict) or type(ready.get('schema_version')) is not int
                or ready != {'schema_version': 1, 'claim_digest': digest, 'selected_sha256': _decision_digest(selected)})):
            return ()
    elif (ready is not None or not isinstance(pickup, dict) or type(pickup.get('schema_version')) is not int
          or pickup.get('schema_version') != 1 or pickup.get('claim_digest') != digest
          or pickup.get('answer_sha256') != selected['answer_sha256'] or pickup.get('channel') != 'desktop'
          or pickup.get('status') != 'started_unconfirmed'
          or not isinstance(pickup.get('acknowledgement_sha256'), str)
          or re.fullmatch(r'[0-9a-f]{64}', pickup['acknowledgement_sha256']) is None):
        return ()
    return _sealed_observations(message_id, (state, observations))


def _sealed_observations(message_id, receipt):
    if receipt is None:
        return ()
    state, observations = receipt
    if set(state.evidence_sources) != observations.keys():
        return ()
    # A sealed observation is the stable identity after delivery removes the
    # queue's original reservation. Never use the synthetic ID to dispatch.
    return (('legacy-' + _decision_digest([message_id, ref]), binding) for ref, binding in observations.items())
