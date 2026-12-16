"""Park a quiescent owner claim and wake the same task within its work budget."""

from datetime import datetime, timedelta, timezone
from math import ceil

from alphonse.agent_v2.core.core import ToolDescriptor, ToolKind
from alphonse.agent_v2.core.intelligence.task_state import TaskState
from alphonse.agent_v2.core.messages.claim_fence import ClaimReceipt, new_claim_generation
from alphonse.agent_v2.core.messages.sqlite_queue import _row_to_message
from .owner_atomic_checkpoint import (
    _claim_digest, _decision_digest, _matches_decision, observation_digest, valid_tool_outcome_binding,
)
from .owner_budget import host_token_limits, owner_action_ceiling, respects_owner_budget_limits, retire_legacy_owner_budget
from .owner_calendar import OWNER_CALENDAR_TOOL_ID, _failure_message as calendar_failure_message
from .owner_check_targets import owner_endpoint_check
from .owner_continuation_detached import _identity
from .owner_gmail import OWNER_GMAIL_TOOL_ID, owner_gmail_failure_message
from .owner_gmail_search import OWNER_GMAIL_SEARCH_TOOL_ID, gmail_search_can_refine
from .owner_integration_inventory import INVENTORY_TOOL_ID
from .owner_mcp import WRITE_TOOL
from .owner_outlook import OWNER_OUTLOOK_TOOL_ID
from .owner_tool_outcome import is_tool_outcome, withdrawable_read_field
from .prerequisite import ActionRejected
from .single_loop_candidate import CandidateState
from .single_loop_checkpoint import CheckpointConflict, STATE_KEY
from .task_budget import DIMENSIONS, TaskBudget

DEFER_TOOL_ID = 'native.owner_defer_work'
DEFER_DESCRIPTOR = ToolDescriptor(
    DEFER_TOOL_ID, 'owner_defer_work', ToolKind.NATIVE,
    description='Pause this same task until a specific future time when a temporary blocker may have cleared '
                'or the owner requested a later check. Give an offset-bearing ISO datetime and the condition '
                'to check on waking. Resume with the same request, evidence, permissions and remaining work '
                'budget. On resumption verify the condition before retrying any blocked action.',
    argument_schema={'type': 'object', 'additionalProperties': False, 'required': ['resume_at', 'condition'],
                     'properties': {'resume_at': {'type': 'string'},
                                    'condition': {'type': 'string', 'minLength': 1, 'maxLength': 240}}},
    read_only=True,  # Task-local checkpoint control, with no provider dispatch.
)
DEFERRED_KEY = 'owner_deferred_work'
RESUMED_KEY = 'owner_deferred_resume'
DEFERRED_RESTORABLE_TOOLS = frozenset({
    'native.owner_clock', 'native.web_search', 'native.web_fetch',
    'native.search_memory', 'native.read_memory_source',
    INVENTORY_TOOL_ID,
})
_FORBIDDEN_MARKERS = (
    'owner_read_pending_action', 'owner_read_selected_draft', 'owner_read_desktop_pickup_started',
    'owner_read_ready_handoff', 'owner_bash_dispatch_started', 'owner_bash_return_unreconciled',
    'owner_continuation_pause', 'owner_continuation_history', 'owner_steering_model_projection',
)

_MCP_UNCONFIRMED = {'status': 'unconfirmed', 'reason': 'effect_unconfirmed'}
_MCP_RECONCILIATION_DENIED = {'status': 'denied', 'reason': 'effect_reconciliation_required'}
_WEB_CONDITION_TARGET_KEY = 'web_condition_target_id'


def _paired_mcp_history(observations):
    unconfirmed = {_decision_digest(args) for tool, args, payload in observations
                   if tool == WRITE_TOOL and payload == _MCP_UNCONFIRMED}
    return all(_decision_digest(args) in unconfirmed for tool, args, payload in observations
               if tool == WRITE_TOOL and payload == _MCP_RECONCILIATION_DENIED)


def _web_condition_target(goal, condition):
    request = owner_endpoint_check(goal)
    check = owner_endpoint_check(condition)
    return request if request is not None and request == check else None


def deferred_web_url(goal, resumed):
    if not isinstance(resumed, dict) or _WEB_CONDITION_TARGET_KEY not in resumed:
        return None
    target = _web_condition_target(goal, resumed.get('condition'))
    return target.url if target is not None and resumed[_WEB_CONDITION_TARGET_KEY] == target.id else None


def matches_deferred_web_url(url, arguments):
    requested = arguments.get('url')
    return url is not None and isinstance(requested, str) and requested.strip() == url


def restorable_deferred_observation(tool, payload):
    if is_tool_outcome(payload):
        return (payload['status'] in {'failed', 'withheld'}
                or tool == WRITE_TOOL and payload in (_MCP_UNCONFIRMED, _MCP_RECONCILIATION_DENIED))
    return (tool in DEFERRED_RESTORABLE_TOOLS
            or tool == OWNER_CALENDAR_TOOL_ID and calendar_failure_message(payload) is not None
            or tool == OWNER_GMAIL_TOOL_ID and owner_gmail_failure_message(payload) is not None
            or tool == OWNER_GMAIL_SEARCH_TOOL_ID and isinstance(payload, dict)
            and gmail_search_can_refine([payload]) and not payload.get('messages'))


def _status_snapshot_field(tool):
    if tool in {OWNER_CALENDAR_TOOL_ID, OWNER_OUTLOOK_TOOL_ID}:
        return withdrawable_read_field(tool)
    return None


def _status_snapshot(tool, payload):
    return (_status_snapshot_field(tool) is not None and isinstance(payload, dict)
            and payload.get('status') in {'complete', 'partial'})


def can_park_observations(observations):
    """Park mixed reads only when another receipt is eligible for restoration."""
    observations = list(observations)
    if not _paired_mcp_history(observations):
        return False
    sources = [(tool, payload) for tool, _, payload in observations]
    if all(restorable_deferred_observation(tool, payload) for tool, payload in sources):
        return True
    return (any(restorable_deferred_observation(tool, payload) for tool, payload in sources)
            and all(restorable_deferred_observation(tool, payload) or _status_snapshot(tool, payload)
                    for tool, payload in sources))


def _restorable_binding(binding):
    if not isinstance(binding, dict):
        return False
    payload = next((binding[field] for field in ('tool_outcome', 'calendar_observation',
                    'gmail_observation', 'gmail_search_observation') if field in binding), None)
    return restorable_deferred_observation(binding.get('tool_id'), payload)


def _quiescent(metadata, state, budget):
    usage = budget.usage()
    observations = metadata.get('owner_read_observations')
    return (state.status == 'running' and not state.inflight and not usage['in_flight']
            and not usage['unknown_usage'] and budget.within_work_limits()
            and not any(key in metadata for key in _FORBIDDEN_MARKERS)
            and isinstance(observations, dict) and set(observations) == set(state.evidence_sources)
            and all(_restorable_binding(item) for item in observations.values()))


def _fingerprints(metadata, state, budget):
    return {'state_sha256': _decision_digest(state.snapshot()),
            'budget_sha256': _decision_digest(budget.to_dict()),
            'observations_sha256': _decision_digest(metadata['owner_read_observations']),
            'prior_resume_sha256': _decision_digest(metadata.get(RESUMED_KEY))}


def _partition_saved_reads(conn, observations, state, budget, context):
    """Keep restorable receipts and withhold a private snapshot that may age."""
    if not isinstance(observations, dict):
        raise CheckpointConflict('owner_defer_unavailable')
    from .owner_mcp_effect_fence import recorded_unconfirmed_write

    actor = state.actor
    mcp_history = []
    for item in observations.values():
        if not isinstance(item, dict) or item.get('tool_id') != WRITE_TOOL:
            continue
        outcome = item.get('tool_outcome')
        if outcome not in (_MCP_UNCONFIRMED, _MCP_RECONCILIATION_DENIED):
            continue
        if not valid_tool_outcome_binding(item, actor, context):
            raise CheckpointConflict('owner_defer_unavailable')
        if outcome == _MCP_UNCONFIRMED and not recorded_unconfirmed_write(
                conn, actor, state.task_id, item['arguments'], budget):
            raise CheckpointConflict('owner_defer_unavailable')
        mcp_history.append((WRITE_TOOL, item['arguments'], outcome))
    if not _paired_mcp_history(mcp_history):
        raise CheckpointConflict('owner_defer_unavailable')
    if all(_restorable_binding(item) for item in observations.values()):
        return observations
    if not any(_restorable_binding(item) for item in observations.values()):
        raise CheckpointConflict('owner_defer_unavailable')
    partitioned = {}
    for ref, item in observations.items():
        if _restorable_binding(item):
            partitioned[ref] = item
            continue
        if not isinstance(item, dict):
            raise CheckpointConflict('owner_defer_unavailable')
        tool = item.get('tool_id')
        field = _status_snapshot_field(tool)
        payload = item.get(field)
        digest = item.get('observation_sha256')
        if (not _status_snapshot(tool, payload)
                or set(item) != {'actor', 'tool_id', 'arguments', 'observation_sha256', field}
                or item['actor'] != actor or digest != observation_digest(payload)):
            raise CheckpointConflict('owner_defer_unavailable')
        outcome = {'status': 'withheld', 'reason': 'evidence_unavailable'}
        withheld = {key: value for key, value in item.items() if key != field}
        withheld.update(tool_outcome=outcome, withheld_observation_sha256=digest,
                        observation_sha256=observation_digest(outcome))
        if not valid_tool_outcome_binding(withheld, actor, context):
            raise CheckpointConflict('owner_defer_unavailable')
        partitioned[ref] = withheld
    return partitioned


def pause_owner_work(atomic, *, decision, fingerprint, context, cancellation_checker):
    if (atomic.scheduled_origin or atomic.telegram_origin
            or context.messages is not atomic.queue or context.claim_receipt is not atomic.receipt):
        raise CheckpointConflict('owner_defer_unavailable')
    args = decision.get('arguments')
    if (decision.get('kind') != 'tool' or decision.get('tool_id') != DEFER_TOOL_ID or not isinstance(args, dict)
            or set(args) != {'resume_at', 'condition'} or not isinstance(args['condition'], str)
            or not 1 <= len(args['condition'].strip()) <= 240 or not isinstance(args['resume_at'], str)):
        raise ActionRejected('owner_defer_invalid')
    try:
        requested = datetime.fromisoformat(args['resume_at'])
        if requested.utcoffset() is None:
            raise ValueError
        requested = requested.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        raise ActionRejected('owner_defer_invalid') from None

    def release_lease(conn):
        if cancellation_checker() is not False:
            raise CheckpointConflict('owner_defer_unavailable')
        conn.execute('UPDATE v2_inbound_messages SET lease_expires_at=? WHERE message_id=?',
                     (paused_at.isoformat(), atomic.task.message_id))

    with atomic._transaction(_finalize=release_lease) as conn:
        row, raw, state, budget = atomic._load(conn, atomic.version)
        metadata = raw['metadata']
        if cancellation_checker() is not False:
            raise CheckpointConflict('owner_defer_unavailable')
        metadata['owner_read_observations'] = _partition_saved_reads(
            conn, metadata.get('owner_read_observations'), state, budget, context)
        paused_at = atomic.clock().astimezone(timezone.utc)
        now_ms = int(paused_at.timestamp() * 1000)
        resume_ms = ceil(requested.timestamp() * 1000)
        if (cancellation_checker() is not False or not _quiescent(metadata, state, budget)
                or metadata.get('owner_steering_pending_projection')
                or not _matches_decision(metadata.get('owner_read_pending_decision'), atomic.receipt, decision, fingerprint)):
            raise CheckpointConflict('owner_defer_unavailable')
        if not now_ms < resume_ms or requested > paused_at + timedelta(days=366):
            raise ActionRejected('owner_defer_invalid')
        # Ensure the existing budget can fund a new decision after waking.
        # This probe is discarded. The resumption also checks the same budget.
        probe = type(budget).from_dict(budget.to_dict())
        # The most recent decision is a forecast for resumption. The new
        # request is measured independently before dispatch after waking.
        prior = metadata['owner_read_pending_decision']['reservation_id']
        forecast = budget.to_dict()['reservations'][prior]['reserved']
        probe.reserve('deferred-resume-preflight', kind='model', now_ms=now_ms, amounts=forecast)
        metadata[DEFERRED_KEY] = {
            'claim_digest': _claim_digest(atomic.receipt), 'paused_ms': now_ms,
            'resume_at_ms': resume_ms, 'resume_at': requested.isoformat(),
            'condition': args['condition'].strip(), **_fingerprints(metadata, state, budget),
        }
        del metadata['owner_read_pending_decision']
        saved = atomic.store._write(conn, row, raw, state, budget)
    atomic.version = saved.version


def _read_pause(conn, store, message_id):
    queue_row = conn.execute('SELECT * FROM v2_inbound_messages WHERE message_id=?', (message_id,)).fetchone()
    if queue_row is None or queue_row['status'] != 'processing':
        raise CheckpointConflict('owner_defer_unavailable')
    acquired = _row_to_message(queue_row, include_claim=True)
    task = TaskState.from_message(acquired.message, message_id=message_id)
    task.task_id = message_id
    _identity(conn, acquired.claim_receipt, task)
    row = store._row(conn, message_id)
    raw = store._validate_identity(row, message_id, task.user, row['version'])
    state, budget = store._decode(raw, message_id, task.user)
    metadata = raw['metadata']
    pause = metadata.get(DEFERRED_KEY)
    action_ceiling = owner_action_ceiling(task.metadata, metadata)
    if (not isinstance(pause, dict) or not _quiescent(metadata, state, budget)
            or not respects_owner_budget_limits(budget, task.metadata, metadata)
            or 'owner_read_pending_decision' in metadata or metadata.get('owner_read_abandoned')
            or pause.get('claim_digest') != _claim_digest(acquired.claim_receipt)
            or type(pause.get('paused_ms')) is not int or type(pause.get('resume_at_ms')) is not int
            or not isinstance(pause.get('resume_at'), str) or not isinstance(pause.get('condition'), str)
            or not 1 <= len(pause['condition']) <= 240
            or not budget.last_observed_at_ms <= pause['paused_ms'] < pause['resume_at_ms']
            or ceil(datetime.fromisoformat(pause['resume_at']).timestamp() * 1000) != pause['resume_at_ms']
            or any(pause.get(key) != value for key, value in _fingerprints(metadata, state, budget).items())):
        raise CheckpointConflict('owner_defer_unavailable')
    return queue_row, row, raw, state, budget, pause, action_ceiling


def deferred_status(queue, store, message_id):
    with queue._connect() as conn:
        conn.execute('BEGIN')
        row = conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?', (message_id,)).fetchone()
        # This is a read path for every status poll. Avoid full checkpoint
        # verification unless the task actually carries an active pause.
        if row is None or DEFERRED_KEY not in row['task_state_json']:
            return None
        try:
            *_, pause, _ = _read_pause(conn, store, message_id)
        except (ValueError, TypeError, CheckpointConflict):
            return None
        return {'resume_at': pause['resume_at'], 'condition': pause['condition']}


def verify_deferred_pause(conn, store, message_id):
    _read_pause(conn, store, message_id)


def due_deferred_work(queue, now_ms):
    with queue._connect() as conn:
        return [row['message_id'] for row in conn.execute(f'''SELECT q.message_id FROM v2_inbound_messages q
            JOIN v2_task_checkpoints c ON c.task_id=q.message_id AND c.owner_id=q.user_id
            WHERE q.status='processing' AND json_valid(c.task_state_json)
              AND json_extract(c.task_state_json, '$.metadata.{DEFERRED_KEY}.resume_at_ms') <= ?
            ORDER BY q.sequence LIMIT 100''', (now_ms,))]


def wake_deferred_work(queue, store, message_id, *, lease_owner, now, cancellation_checker):
    now_ms = int(now.timestamp() * 1000)
    with queue._connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        previous, row, raw, state, budget, pause, action_limit = _read_pause(conn, store, message_id)
        if (cancellation_checker() is not False or now_ms < pause['resume_at_ms']
                or datetime.fromisoformat(previous['lease_expires_at']) > now):
            raise CheckpointConflict('owner_defer_unavailable')
        zero = dict.fromkeys(DIMENSIONS, 0)
        budget.apply_continuation_window(grant_id=_decision_digest(pause),
            pause_started_ms=pause['paused_ms'], resumed_ms=now_ms, increment=zero, increment_caps=zero,
            elapsed_increment_ms=0, elapsed_increment_cap_ms=0)
        metadata = raw['metadata']
        retire_legacy_owner_budget(budget, explicit_action_limit=action_limit,
                                   explicit_token_limits=host_token_limits(metadata))
        metadata[RESUMED_KEY] = {'resume_at': pause['resume_at'], 'condition': pause['condition'],
                                 'evidence_refs': list(state.evidence_sources)}
        target = _web_condition_target(previous['prompt'], pause['condition'])
        if target is not None:
            metadata[RESUMED_KEY][_WEB_CONDITION_TARGET_KEY] = target.id
            reused = metadata['owner_read_observations'].get(state.reused_web_fetch_ref)
            if (isinstance(reused, dict) and reused.get('tool_id') == 'native.web_fetch'
                    and matches_deferred_web_url(target.url, reused.get('arguments', {}))):
                # The earlier snapshot stays as evidence. Its same-wake reuse
                # feedback must not carry over to this authorized fresh check.
                state.reused_web_fetch_ref = ''
        del metadata[DEFERRED_KEY]
        saved = store._write(conn, row, raw, state, budget)
        changed = conn.execute('''UPDATE v2_inbound_messages SET lease_owner=?,claim_generation=?,
            processing_at=?,lease_expires_at=?,attempt_count=attempt_count+1
            WHERE message_id=? AND status='processing' AND claim_generation=? AND lease_owner=?''',
            (lease_owner, new_claim_generation(), now.isoformat(), (now + timedelta(seconds=180)).isoformat(),
             message_id, previous['claim_generation'], previous['lease_owner']))
        if changed.rowcount != 1 or cancellation_checker() is not False:
            raise CheckpointConflict('owner_defer_unavailable')
        current = conn.execute('SELECT * FROM v2_inbound_messages WHERE message_id=?', (message_id,)).fetchone()
        resumed = dict(metadata[RESUMED_KEY])
        time_left = budget.remaining_elapsed_ms(now_ms)
        if time_left is not None:
            resumed['work_deadline_ms'] = now_ms + time_left
        return _row_to_message(current, include_claim=True), saved.version, resumed
