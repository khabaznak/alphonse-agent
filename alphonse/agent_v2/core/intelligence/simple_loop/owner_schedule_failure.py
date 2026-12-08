"""Project a fenced schedule refusal with independently checked no-effect evidence."""
from datetime import datetime, timedelta
import re

from .owner_schedule_create import SCHEDULED_TASK_TOOL_ID
from .single_loop_candidate import CandidateState
from .single_loop_checkpoint import STATE_KEY
from .task_budget import TaskBudget

SCHEDULE_FAILURE_KEY = 'owner_schedule_failure'
# Recognize complete ISO instants as data. Natural-language dates and references
# belong to Planner and cannot be classified as missing by this check.
_ISO_INSTANT = re.compile(
    r'(?<![\w:+-])[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}'
    r'(?::[0-9]{2}(?:\.[0-9]{1,6})?)?(?:Z|[+-][0-9]{2}:[0-9]{2})(?![\w:+-])'
)


def _failure_reason(conn, raw, state, budget):
    metadata = raw['metadata']
    if (state.status != 'blocked' or state.blocker != 'candidate_schedule_time_unavailable'
            or state.task_id != raw['task_id'] or state.actor != raw['user']
            or state.response or state.inflight or state.evidence_sources
            or state.prerequisite_feedback != 'owner_schedule_time'
            or not any(row['tool'] == SCHEDULED_TASK_TOOL_ID and row['reason'] == 'owner_schedule_time'
                       for row in state.action_rejections.values())
            or metadata.get('owner_read_observations') != {}
            or any(key in metadata for key in (
                'owner_read_pending_action', 'owner_read_pending_decision', 'owner_read_selected_draft',
                'owner_clarification', 'owner_followup', 'owner_failed_request', 'separate_conversation'))
            or any(row['kind'] == 'tool' for row in budget.to_dict()['reservations'].values())):
        return None
    origin = conn.execute('''SELECT created_at FROM v2_trusted_owner_ingress
        WHERE message_id=? AND owner_id=? AND history_version=1''',
        (state.task_id, state.actor)).fetchone()
    if origin is None or conn.execute('''SELECT 1 FROM v2_scheduled_tasks
            WHERE owner_user_id=? AND idempotency_key=?''',
            (state.actor, 'owner-schedule:' + state.task_id)).fetchone() is not None:
        return None
    submitted = datetime.fromisoformat(origin['created_at'])
    instants = list(_ISO_INSTANT.finditer(raw['goal']))
    if len(instants) == 1 and submitted.utcoffset() is not None:
        try:
            due = datetime.fromisoformat(instants[0].group())
            if submitted < due <= submitted + timedelta(days=366):
                return 'supplied_time_unusable'
        except (ValueError, OverflowError):
            pass
    return 'time_unresolved'


def prepare_owner_schedule_failure(atomic, *, authorized, cancelled):
    """Return a publisher for the cancellation-locked owner handoff."""
    if atomic.scheduled_origin or atomic.telegram_origin or cancelled() or not authorized() or atomic.steering_context():
        return None
    version = atomic.version
    with atomic._transaction() as conn:
        _, raw, state, budget = atomic._load(conn, version)
        reason = _failure_reason(conn, raw, state, budget)
        if reason is None or SCHEDULE_FAILURE_KEY in raw['metadata']:
            return None

    def publish():
        if cancelled() or not authorized() or atomic.steering_context():
            return
        with atomic._transaction() as conn:
            row, raw, state, budget = atomic._load(conn, version)
            if _failure_reason(conn, raw, state, budget) != reason or SCHEDULE_FAILURE_KEY in raw['metadata']:
                return
            raw['metadata'][SCHEDULE_FAILURE_KEY] = reason
            saved = atomic.store._write(conn, row, raw, state, budget)
        atomic.version = saved.version

    return publish


def checkpoint_schedule_failure(conn, raw):
    """Recheck the bound original-turn proof before returning a fixed public reason."""
    envelope = raw['metadata'][STATE_KEY]
    expected = raw['metadata'][SCHEDULE_FAILURE_KEY]
    reason = _failure_reason(conn, raw, CandidateState.restore(envelope['state']),
                             TaskBudget.from_dict(envelope['budget']))
    if reason is not None and expected == reason:
        return reason
