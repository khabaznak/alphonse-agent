"""Project a fenced schedule refusal with independently checked no-effect evidence."""
from datetime import datetime, timedelta
import re

from .owner_clarification import bind_owner_question
from .owner_schedule_create import SCHEDULED_TASK_TOOL_ID, explicit_schedule_instant
from .owner_schedule_origin import consumed_schedule_question_locked
from .single_loop_candidate import CandidateState
from .single_loop_checkpoint import STATE_KEY
from .task_budget import TaskBudget

SCHEDULE_FAILURE_KEY = 'owner_schedule_failure'


def _linked_failure_reason(conn, state, binding):
    if (not isinstance(binding, dict) or set(binding) != {'message_id', 'sha256'}
            or not isinstance(binding['message_id'], str) or re.fullmatch(r'[0-9a-f]{32}', binding['message_id']) is None):
        return None
    try:
        current = bind_owner_question(conn, state.actor, binding['message_id'])
    except ValueError:
        current = None
    if current != binding:
        # A replacement can invalidate the binding before projection can compare its digest.
        if state.blocker in {'candidate_evidence_changed_or_revoked', 'candidate_evidence_access_unverified'}:
            return 'reply_question_stale'
        return None
    if state.blocker != 'candidate_action_proposal_unchanged':
        return None
    reasons = {row['reason'] for row in state.action_rejections.values() if row['tool'] == SCHEDULED_TASK_TOOL_ID}
    if ('owner_schedule_clarification_already_used' in reasons
            and consumed_schedule_question_locked(conn, state.actor, binding['message_id'])):
        return 'reply_question_consumed'
    if 'owner_schedule_reply_time_unresolved' in reasons and 'owner_schedule_clarification_unverified' not in reasons:
        return 'reply_time_unresolved'
    return None


def _failure_reason(conn, raw, state, budget):
    metadata = raw['metadata']
    if (state.status != 'blocked'
            or state.task_id != raw['task_id'] or state.actor != raw['user']
            or state.response or state.inflight or state.evidence_sources
            or metadata.get('owner_read_observations') != {}
            or any(key in metadata for key in (
                'owner_read_pending_action', 'owner_read_pending_decision', 'owner_read_selected_draft',
                'owner_followup', 'owner_failed_request', 'separate_conversation'))
            or any(row['kind'] == 'tool' for row in budget.to_dict()['reservations'].values())):
        return None
    origin = conn.execute('''SELECT created_at FROM v2_trusted_owner_ingress
        WHERE message_id=? AND owner_id=? AND history_version=1''',
        (state.task_id, state.actor)).fetchone()
    if origin is None or conn.execute('''SELECT 1 FROM v2_scheduled_tasks
            WHERE owner_user_id=? AND idempotency_key=?''',
            (state.actor, 'owner-schedule:' + state.task_id)).fetchone() is not None:
        return None
    if 'owner_clarification' in metadata:
        return _linked_failure_reason(conn, state, metadata['owner_clarification'])
    if (state.blocker != 'candidate_schedule_time_unavailable'
            or state.prerequisite_feedback != 'owner_schedule_time'
            or not any(row['tool'] == SCHEDULED_TASK_TOOL_ID and row['reason'] == 'owner_schedule_time'
                       for row in state.action_rejections.values())):
        return None
    submitted = datetime.fromisoformat(origin['created_at'])
    due = explicit_schedule_instant(raw['goal'])
    if due is not None and submitted.utcoffset() is not None:
        try:
            if submitted < due <= submitted + timedelta(days=366):
                return 'supplied_time_unusable'
        except OverflowError:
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
    if reason is None or expected != reason:
        return None
    result = {'schedule_failure': reason}
    if reason == 'reply_time_unresolved':
        question_id = raw['metadata']['owner_clarification']['message_id']
        if not consumed_schedule_question_locked(conn, raw['user'], question_id):
            result['schedule_reply_to'] = question_id
    return result
