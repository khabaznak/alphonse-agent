"""Keep a verified conversation worker claim live independently of its work budget."""

from datetime import datetime, timedelta
from hashlib import sha256

from alphonse.agent_v2.core.intelligence.task_state import TaskState
from alphonse.agent_v2.core.messages.claim_fence import (
    ClaimFenceUnavailable, ClaimReceipt, _read_claim, _time, new_claim_generation,
)
from alphonse.agent_v2.core.messages.experimental_claim_checkpoint import _claim_digest
from alphonse.agent_v2.core.messages.sqlite_queue import _row_to_message

from .owner_continuation_detached import _identity, _trusted_claim_identity
from .candidate_decision_policy import OWNER_REPLY_LANGUAGE_KEY
from .owner_conversation_coverage import MODEL_VIEW_KEY
from .owner_deferred_work import RESUMED_KEY, _quiescent
from .owner_mcp_reply import unresolved_delivery_usage
from .single_loop_checkpoint import CheckpointConflict, SCHEMA_VERSION, STATE_KEY

OWNER_WORKER_LEASE = timedelta(seconds=180)
OWNER_WORKER_HEARTBEAT_SECONDS = 15
_RENEW_WHEN_REMAINING = OWNER_WORKER_LEASE / 2


def _ensure_claim_table(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS v2_owner_worker_claims (
        message_id TEXT PRIMARY KEY REFERENCES v2_inbound_messages(message_id) ON DELETE CASCADE,
        claim_digest TEXT NOT NULL, renewed_at TEXT NOT NULL)""")


def record_owner_worker_claim(conn, claim, now):
    """Bind an owner checkpoint to its current acquisition and clock sample."""
    _ensure_claim_table(conn)
    conn.execute("""INSERT INTO v2_owner_worker_claims(message_id,claim_digest,renewed_at) VALUES(?,?,?)
        ON CONFLICT(message_id) DO UPDATE SET claim_digest=excluded.claim_digest,renewed_at=excluded.renewed_at""",
        (claim.message_id, _claim_digest(claim), now.isoformat()))


def renew_owner_worker_claim(checkpoint):
    """Extend a live claim without advancing checkpoint, effect, or usage state."""
    receipt = checkpoint.receipt
    if checkpoint.scheduled_origin:
        raise CheckpointConflict('owner_worker_claim_unavailable')

    initialized = False

    def extend(conn):
        if not initialized:
            return
        now = _time(checkpoint.clock())
        expires = _read_claim(conn, receipt, now)
        current = conn.execute("SELECT processing_at FROM v2_inbound_messages WHERE message_id=?",
                               (receipt.message_id,)).fetchone()
        prior = conn.execute("""SELECT claim_digest,renewed_at FROM v2_owner_worker_claims
            WHERE message_id=?""", (receipt.message_id,)).fetchone()
        if checkpoint.telegram_origin and (prior is None or prior['claim_digest'] != _claim_digest(receipt)):
            raise CheckpointConflict('owner_worker_claim_unavailable')
        if (now < _time(datetime.fromisoformat(current['processing_at']))
                or (prior is not None and prior['claim_digest'] == _claim_digest(receipt)
                    and now < _time(datetime.fromisoformat(prior['renewed_at'])))):
            raise CheckpointConflict('owner_worker_claim_clock_reversed')
        if expires - now > _RENEW_WHEN_REMAINING:
            return
        cursor = conn.execute("""UPDATE v2_inbound_messages SET lease_expires_at=?
            WHERE message_id=? AND user_id=? AND status='processing' AND lease_owner=? AND claim_generation=?""",
            ((now + OWNER_WORKER_LEASE).isoformat(), receipt.message_id, receipt.user_id,
             receipt.lease_owner, receipt.claim_generation))
        if cursor.rowcount != 1:
            raise CheckpointConflict('owner_worker_claim_unavailable')
        record_owner_worker_claim(conn, receipt, now)

    with checkpoint._transaction(_finalize=extend) as conn:
        row = checkpoint.store._row(conn, receipt.message_id)
        if row is None:
            # Initialization has not committed. This claim has no work to extend.
            return
        checkpoint._load(conn, row['version'], allow_paused=True)
        # Older, restored tasks may predate owner worker continuity records.
        _ensure_claim_table(conn)
        initialized = True


def _expired_checkpoint(queue, store, conn, message_id, now, *, allow_live=False, inspect_cancelled=False):
    """Verify a predecessor claim. A committed handoff may precede lease expiry."""
    prior = conn.execute('SELECT * FROM v2_inbound_messages WHERE message_id=? AND status=?',
                         (message_id, 'processing')).fetchone()
    if prior is None or not queue.experimental_claim_fencing:
        return None
    expires = _time(datetime.fromisoformat(prior['lease_expires_at']))
    processing_at = _time(datetime.fromisoformat(prior['processing_at']))
    if (not allow_live and expires > now) or expires <= processing_at or now < processing_at:
        return None
    row = store._row(conn, message_id)
    if row is None:
        return None
    old = _row_to_message(prior, include_claim=True)
    task = TaskState.from_message(old.message, message_id=message_id)
    task.task_id = message_id
    authenticate = _trusted_claim_identity if inspect_cancelled else _identity
    authenticate(conn, old.claim_receipt, task)
    raw = store._validate_identity(row, message_id, task.user, row['version'])
    if (raw.get('goal') != task.goal or raw.get('message_id') != message_id
            or any(raw['metadata'].get(key) != value or type(raw['metadata'].get(key)) is not type(value)
                   for key, value in task.metadata.items())):
        return None
    return prior, row, old, task, raw


def _rebind(conn, prior, task, lease_owner, now):
    claim = ClaimReceipt(task.message_id, task.user, lease_owner, new_claim_generation())
    if claim.claim_generation == prior['claim_generation']:
        raise CheckpointConflict('owner_worker_generation_reused')
    changed = conn.execute("""UPDATE v2_inbound_messages SET lease_owner=?,claim_generation=?,processing_at=?,
        lease_expires_at=?,attempt_count=attempt_count+1
        WHERE message_id=? AND user_id=? AND status='processing' AND claim_generation=? AND lease_owner=?
        AND lease_expires_at=?""",
        (lease_owner, claim.claim_generation, now.isoformat(), (now + OWNER_WORKER_LEASE).isoformat(),
         task.message_id, task.user, prior['claim_generation'], prior['lease_owner'], prior['lease_expires_at']))
    if changed.rowcount != 1:
        raise CheckpointConflict('owner_worker_claim_unavailable')
    record_owner_worker_claim(conn, claim, now)
    return claim


def recover_quiescent_owner_claim(queue, store, *, lease_owner, clock):
    """Recover a read-only, settled checkpoint from an expired Desktop lease.

    The caller holds the daemon's database instance lock. A fresh generation
    only transfers ownership; the processor still revalidates each source
    and must stay within the saved work budget.
    """
    with queue._connect() as conn:
        exists = conn.execute("""SELECT 1 FROM sqlite_master
            WHERE type='table' AND name='v2_owner_worker_claims'
            AND EXISTS (SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_trusted_owner_ingress')""").fetchone()
        if exists is None:
            return None
        candidates = conn.execute("""SELECT q.message_id FROM v2_owner_worker_claims w
            JOIN v2_trusted_owner_ingress i ON i.message_id=w.message_id
            JOIN v2_inbound_messages q ON q.message_id=w.message_id
            JOIN v2_task_checkpoints c ON c.task_id=q.message_id AND c.owner_id=q.user_id
            WHERE q.status='processing' AND q.lease_expires_at<=? AND json_valid(c.task_state_json)
            AND json_extract(c.task_state_json,'$.metadata.single_loop_checkpoint.state.status')='running'
            AND json_extract(c.task_state_json,'$.metadata.single_loop_checkpoint.state.inflight')=''
            AND json_extract(c.task_state_json,'$.metadata.owner_read_pending_decision') IS NULL
            AND json_extract(c.task_state_json,'$.metadata.owner_deferred_work') IS NULL
            AND json_extract(c.task_state_json,'$.metadata.owner_continuation_pause') IS NULL
            ORDER BY q.sequence""", (_time(clock()).isoformat(),)).fetchall()
    for candidate in candidates:
        message_id = candidate['message_id']
        try:
            with queue._connect() as conn:
                conn.execute('BEGIN IMMEDIATE')
                now = _time(clock())
                current = _expired_checkpoint(queue, store, conn, message_id, now)
                if current is None:
                    continue
                prior, row, old, task, raw = current
                binding = conn.execute("""SELECT claim_digest,renewed_at FROM v2_owner_worker_claims
                    WHERE message_id=?""", (message_id,)).fetchone()
                if (binding is None or binding['claim_digest'] != _claim_digest(old.claim_receipt)
                        or now < _time(datetime.fromisoformat(binding['renewed_at']))):
                    continue
                metadata = raw['metadata']
                from .owner_budget import HOST_ACTION_LIMIT_KEY, HOST_TOKEN_LIMITS_KEY, respects_owner_budget_limits
                if set(metadata) - {'owner_household_view', MODEL_VIEW_KEY, HOST_ACTION_LIMIT_KEY, HOST_TOKEN_LIMITS_KEY, OWNER_REPLY_LANGUAGE_KEY} != set(task.metadata) | {STATE_KEY, 'owner_read_observations'}:
                    continue
                state, budget = store._decode(raw, message_id, task.user)
                if (not _quiescent(metadata, state, budget) or _has_other_work(conn, message_id)
                        or not respects_owner_budget_limits(budget, task.metadata, metadata)):
                    continue
                _rebind(conn, prior, task, lease_owner, now)
                queued = conn.execute('SELECT * FROM v2_inbound_messages WHERE message_id=?', (message_id,)).fetchone()
                return _row_to_message(queued, include_claim=True), row['version']
        except (CheckpointConflict, ClaimFenceUnavailable, KeyError, TypeError, ValueError):
            continue
    return None


def _has_other_work(conn, message_id):
    for table, column in (('v2_owner_steering', 'message_id'), ('v2_outbox', 'task_id'),
                          ('v2_scheduled_handoffs', 'message_id')):
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
            if conn.execute(f'SELECT 1 FROM {table} WHERE {column}=? LIMIT 1', (message_id,)).fetchone():
                return True
    return False


def _recover_unpicked_schedule_receipt(conn, task, metadata, state, selected, observations):
    """Upgrade only the older fixed confirmation of one verified Desktop creation.

    Called after authentication of the entire unpicked handoff. No other reply
    can lose a list dependency. All remaining sources still go through pickup.
    """
    from zoneinfo import ZoneInfo
    from .owner_atomic_checkpoint import _archive_schedule_reads, _decision_digest, observation_digest
    from .owner_schedule_create import SCHEDULED_TASK_TOOL_ID, valid_schedule_locked
    from .owner_schedules import OWNER_SCHEDULES_TOOL_ID

    if ('owner_schedule_prior_reads' in metadata or state.status != 'completed'
            or not any(b['tool_id'] == OWNER_SCHEDULES_TOOL_ID for b in observations.values())):
        return
    creation = observations[state.evidence_sources[-1]]
    effect = creation.get('schedule_observation')
    if (creation['tool_id'] != SCHEDULED_TASK_TOOL_ID or not isinstance(effect, dict)
            or set(effect) != {'id', 'prompt', 'run_at'} or creation['actor'] != task.user
            or creation['observation_sha256'] != observation_digest(effect)
            or creation['arguments'].get('operation', 'create') != 'create'
            or not valid_schedule_locked(conn, task.user, creation['arguments'], effect, task=task)):
        return
    zone = conn.execute('SELECT timezone FROM v2_scheduled_tasks WHERE scheduled_task_id=?',
                        (effect['id'],)).fetchone()[0]
    local = datetime.fromisoformat(effect['run_at']).astimezone(ZoneInfo(zone))
    if state.response != f'Task scheduled for {local.isoformat()} ({zone}).':
        return
    _archive_schedule_reads(metadata, state, observations)
    selected.update(evidence_refs=list(state.evidence_sources),
                    evidence_bindings_sha256=_decision_digest(observations))


def rebind_expired_owner_draft(queue, store, message_id, *, lease_owner, clock):
    """Give an expired, proven unpicked Desktop draft a fresh generation."""
    from .owner_atomic_checkpoint import _decision_digest
    from .owner_budget import HOST_ACTION_LIMIT_KEY, HOST_TOKEN_LIMITS_KEY, respects_owner_budget_limits
    from .single_loop_candidate import CandidateState
    from .task_budget import TaskBudget

    with queue._connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        now = _time(clock())
        current = _expired_checkpoint(queue, store, conn, message_id, now)
        if current is None:
            return
        prior, row, old, task, raw = current
        metadata = raw['metadata']
        allowed = set(task.metadata) | {STATE_KEY, 'owner_read_observations', 'owner_read_selected_draft',
                                         'owner_read_ready_handoff', 'owner_household_view', RESUMED_KEY,
                                         'owner_schedule_prior_reads',
                                         HOST_ACTION_LIMIT_KEY, HOST_TOKEN_LIMITS_KEY, OWNER_REPLY_LANGUAGE_KEY}
        if set(metadata) - allowed or _has_other_work(conn, message_id):
            return
        envelope = metadata.get(STATE_KEY)
        if (not isinstance(envelope, dict) or set(envelope) != {'schema_version', 'state', 'budget'}
                or type(envelope['schema_version']) is not int or envelope['schema_version'] != SCHEMA_VERSION):
            return
        state = CandidateState.restore(envelope['state'])
        budget = TaskBudget.from_dict(envelope['budget'])
        if not respects_owner_budget_limits(budget, task.metadata, metadata):
            return
        selected = metadata.get('owner_read_selected_draft')
        marker = metadata.get('owner_read_ready_handoff')
        observations = metadata.get('owner_read_observations')
        digest = _claim_digest(old.claim_receipt)
        if (state.status not in {'completed', 'waiting_user'} or state.inflight
                or state.task_id != message_id or state.actor != task.user or not state.response.strip()
                or budget.usage()['in_flight'] or unresolved_delivery_usage(budget)
                or not isinstance(selected, dict) or type(selected.get('schema_version')) is not int
                or selected['schema_version'] != 1 or not isinstance(marker, dict)
                or type(marker.get('schema_version')) is not int
                or marker != {'schema_version': 1, 'claim_digest': digest, 'selected_sha256': _decision_digest(selected)}
                or selected.get('claim_digest') != digest
                or selected.get('answer_sha256') != sha256(state.response.encode()).hexdigest()
                or selected.get('kind') != ('answer' if state.status == 'completed' else 'question')
                or not isinstance(observations, dict) or set(observations) != set(state.evidence_sources)
                or selected.get('evidence_refs') != state.evidence_sources
                or selected.get('evidence_bindings_sha256') != _decision_digest(observations)):
            return
        _recover_unpicked_schedule_receipt(conn, task, metadata, state, selected, observations)
        resumed = metadata.get(RESUMED_KEY)
        if isinstance(resumed, dict) and 'delivery_as_of' not in resumed:
            resumed['delivery_as_of'] = conn.execute('SELECT updated_at FROM v2_task_checkpoints WHERE task_id=?',
                                                     (message_id,)).fetchone()['updated_at']
        claim = _rebind(conn, prior, task, lease_owner, now)
        selected['claim_digest'] = _claim_digest(claim)
        marker.update(claim_digest=selected['claim_digest'], selected_sha256=_decision_digest(selected))
        store._write(conn, row, raw, state, budget)
