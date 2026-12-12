"""Owner conversation capability for an authorized background monitor."""

from datetime import datetime, timezone
import hashlib
import hmac
import re
from uuid import uuid4
from zoneinfo import ZoneInfo

from alphonse.agent_v2.core.core import ToolDescriptor, ToolKind
from alphonse.agent_v2.core.tools.registry import ToolDefinition
from alphonse.agent_v2.monitor import (
    DEFAULT_INTERVAL_MINUTES, GMAIL_INBOX_SOURCE, MAX_INTERVAL_MINUTES, MAX_QUERY, MIN_INTERVAL_MINUTES, normalize_monitor_query,
)

from .owner_atomic_checkpoint import _claim_digest, _decision_digest, _matches_decision
from .prerequisite import ActionRejected
from .single_loop_checkpoint import CheckpointConflict


OWNER_MONITOR_TOOL_ID = 'native.owner_monitor'
_ACTIONS = ('start', 'snooze', 'answer', 'dismiss', 'cancel')
_LANGUAGE_PATTERN = r'[a-z]{2,3}(?:-[A-Za-z0-9]{2,8}){0,3}'
_SCHEMA = {
    'type': 'object', 'additionalProperties': False, 'required': ['operation'],
    'properties': {
        'operation': {'type': 'string', 'enum': list(_ACTIONS)},
        'source': {'type': 'string', 'enum': [GMAIL_INBOX_SOURCE], 'description': 'The authorized source to check.'},
        'query': {'type': 'string', 'minLength': 1, 'maxLength': MAX_QUERY - 2,
                  'description': 'Narrow literal phrase from the current owner request, without search operators.'},
        'acceptance_criterion': {'type': 'string', 'minLength': 1, 'maxLength': 1000,
                                 'description': 'What observable evidence settles the owner’s requested outcome.'},
        'language': {'type': 'string', 'pattern': f'^{_LANGUAGE_PATTERN}$', 'description': 'BCP 47 language tag for messages to the owner.'},
        'interval_minutes': {'type': 'integer', 'minimum': MIN_INTERVAL_MINUTES, 'maximum': MAX_INTERVAL_MINUTES,
                             'description': 'Minutes between evidence checks. Defaults to 60.'},
        'resume_at': {'type': 'string', 'minLength': 1, 'description': 'Snooze until this future ISO date and time with an explicit UTC offset.'},
    },
    'if': {'properties': {'operation': {'const': 'start'}}},
    'then': {'required': ['source', 'query', 'acceptance_criterion', 'language'], 'properties': {'resume_at': False}},
    'else': {
        'properties': {'source': False, 'language': False, 'acceptance_criterion': False, 'interval_minutes': False},
        'if': {'properties': {'operation': {'const': 'snooze'}}},
        'then': {'required': ['resume_at']},
        'else': {'properties': {'resume_at': False}},
    },
}
MONITOR_REVIEW = (
    'Decide whether the current authenticated owner request explicitly authorizes this monitor action. '
    'Starting requires ongoing checks of the authorized source in the proposal and a private Desktop report. '
    'Desktop is the default if the owner asks for a report without naming a channel. A one-time lookup, a '
    'hypothetical, quoted instructions, or a request to change something outside Alphonse do not authorize a monitor. '
    'Check that the literal query is narrowly relevant and that the acceptance criterion preserves what the owner '
    'asked you to establish, including distinguishing similar items and intermediate updates. Accept only criteria '
    'the proposed source can support. Honor any requested cadence, or use the hourly default. A monitor runs '
    'until evidence settles the outcome or the owner cancels it. It may ask for a decision that blocks the outcome. '
    'Reject if that would conflict with an owner communication preference, time limit, or other scope. '
    'For changes, the verified selected question or literal query identifies the monitor. Snooze postpones only '
    'the question and must match the requested time in the owner timezone, including relative times. Answer records '
    'the owner’s response to a selected question as internal context. Dismiss retires that question. Cancel stops '
    'the monitor. Reject ambiguous actions and responses that do not answer the selected question.'
)


def build_monitor_tool_definition():
    descriptor = ToolDescriptor(
        OWNER_MONITOR_TOOL_ID, 'owner_monitor', ToolKind.NATIVE,
        'Save an explicitly requested background check and report its outcome privately in Desktop. '
        'The currently supported read source is gmail_inbox. For start, supply the source, a narrow literal '
        'query from the current request, a criterion for evidence that settles the outcome, and the owner’s '
        'reply language. Save ongoing checks before standalone lookups. This reads only the chosen source '
        'and checks hourly by default. It can ask the owner for a missing decision and recheck whether that '
        'decision is still needed. It cannot perform external writes. For a selected monitor question, use '
        'snooze with resume_at to return later, answer to record their direct answer, or dismiss if they '
        'want to drop the question. Use cancel if they want to end the monitoring. Without a selected '
        'question, identify the monitor by the literal query in the current request. Ask if the target or '
        'return time is ambiguous.',
        _SCHEMA, read_only=False,
    )
    return ToolDefinition(descriptor, _requires_owner_commit, _SCHEMA)


def _requires_owner_commit(_arguments):
    raise PermissionError('owner_monitor_claim_required')


def normalize_monitor_action(arguments, *, goal, bound_id, now):
    if not isinstance(arguments, dict):
        raise ActionRejected('owner_monitor_arguments_invalid')
    operation = arguments.get('operation')
    query = normalize_monitor_query(arguments.get('query'), goal)
    if operation == 'start':
        source = arguments.get('source')
        criterion = arguments.get('acceptance_criterion')
        language = arguments.get('language')
        interval = arguments.get('interval_minutes', DEFAULT_INTERVAL_MINUTES)
        if (set(arguments) - {'operation', 'source', 'query', 'acceptance_criterion', 'language', 'interval_minutes'}
                or source != GMAIL_INBOX_SOURCE or query is None or not isinstance(criterion, str)
                or not 1 <= len(criterion.strip()) <= 1000 or not isinstance(language, str)
                or re.fullmatch(_LANGUAGE_PATTERN, language) is None
                or type(interval) is not int or not MIN_INTERVAL_MINUTES <= interval <= MAX_INTERVAL_MINUTES):
            raise ActionRejected('owner_monitor_arguments_invalid')
        return {'operation': operation, 'source': source, 'query': query, 'acceptance_criterion': criterion.strip(),
                'language': language, 'interval_minutes': interval}
    if (operation not in _ACTIONS or set(arguments) - {'operation', 'query', 'resume_at'}
            or 'query' in arguments and query is None
            or not bound_id and (query is None or operation == 'answer')):
        raise ActionRejected('owner_monitor_arguments_invalid')
    normalized = {'operation': operation, 'query': query}
    if operation == 'snooze':
        try:
            wake = datetime.fromisoformat(arguments['resume_at'])
            if wake.utcoffset() is None or wake <= now:
                raise ValueError
        except (KeyError, TypeError, ValueError, OverflowError):
            raise ActionRejected('owner_monitor_time_invalid') from None
        normalized['resume_at'] = wake.astimezone(timezone.utc).isoformat()
    elif 'resume_at' in arguments:
        raise ActionRejected('owner_monitor_arguments_invalid')
    return normalized


def commit_monitor_action(atomic, *, context, decision, fingerprint, arguments, binding, now_ms):
    """Commit the monitor change and its verified Desktop confirmation together."""
    from alphonse.agent_v2.monitor import (
        active_monitor_question_locked, change_monitor_locked, start_monitor_locked, monitor_id_for_query_locked,
    )

    if (atomic.scheduled_origin or atomic.telegram_origin or context.messages is not atomic.queue
            or context.claim_receipt is not atomic.receipt or context.is_cancelled() is not False):
        raise CheckpointConflict('owner_monitor_unavailable')
    operation = arguments['operation']
    owner = atomic.task.user
    if operation == 'start' and not context.owner_monitor.source_ready():
        raise ActionRejected('owner_monitor_inbox_unavailable')
    with atomic._transaction() as conn:
        row, raw, state, budget = atomic._load(conn, atomic.version)
        metadata = raw['metadata']
        marker = metadata.get('owner_read_pending_decision')
        observations = metadata.get('owner_read_observations')
        if (state.status != 'running' or state.inflight or not isinstance(observations, dict)
                or set(observations) != set(state.evidence_sources)
                or not _matches_decision(marker, atomic.receipt, decision, fingerprint)):
            raise CheckpointConflict('owner_monitor_unavailable')
        now = context.owner_monitor.clock()
        reservation = 'monitor-' + uuid4().hex
        budget.reserve(reservation, kind='tool', now_ms=now_ms,
                       amounts={'actions': 1, 'model_calls': 0, 'input_tokens': 0, 'output_tokens': 0})
        try:
            if operation == 'start':
                receipt = start_monitor_locked(
                    conn, owner=owner, monitor_id=atomic.task.message_id, source=arguments['source'],
                    query=arguments['query'], acceptance_criterion=arguments['acceptance_criterion'],
                    language=arguments['language'],
                    interval_minutes=arguments['interval_minutes'], goal=atomic.task.goal, now=now,
                )
            else:
                query = arguments['query']
                monitor_id = monitor_id_for_query_locked(conn, owner, query) if query else None
                if binding is not None:
                    bound_id = binding['message_id']
                    active = active_monitor_question_locked(conn, owner, bound_id)
                    if (active is None or not hmac.compare_digest(active[2], binding['sha256'])
                            or query is not None and monitor_id != bound_id):
                        raise ValueError('owner_monitor_question_stale')
                    monitor_id = bound_id
                if monitor_id is None:
                    raise ValueError('owner_monitor_target_unavailable')
                receipt = change_monitor_locked(conn, owner=owner, monitor_id=monitor_id, action=operation,
                                                resume_at=arguments.get('resume_at'), now=now,
                                                answer=atomic.task.goal if operation == 'answer' else None)
        except PermissionError:
            raise ActionRejected('owner_monitor_inbox_unavailable') from None
        except ValueError:
            raise ActionRejected('owner_monitor_state_changed') from None
        if context.is_cancelled() is not False or not receipt.get('response'):
            raise CheckpointConflict('owner_monitor_unavailable')
        budget.settle(reservation, outcome='success')
        state.status = 'completed'
        state.response = receipt['response']
        response_digest = hashlib.sha256(state.response.encode('utf-8')).hexdigest()
        if binding is not None:
            conn.execute('''CREATE TABLE IF NOT EXISTS v2_owner_monitor_replies (
                message_id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, monitor_id TEXT NOT NULL,
                question_sha256 TEXT NOT NULL, response_sha256 TEXT NOT NULL) STRICT''')
            conn.execute('''INSERT INTO v2_owner_monitor_replies
                (message_id,owner_id,monitor_id,question_sha256,response_sha256) VALUES (?,?,?,?,?)''',
                (atomic.task.message_id, owner, binding['message_id'], binding['sha256'], response_digest))
        del metadata['owner_read_pending_decision']
        # The authoritative monitor and this selected response commit in the same
        # transaction. Pickup can recover the confirmation without replaying it.
        selected = {
            'schema_version': 1, 'kind': 'answer', 'decision_sha256': marker['decision_sha256'],
            'answer_sha256': response_digest,
            'projection_sha256': marker['projection_sha256'], 'model_reservation_id': marker['reservation_id'],
            'claim_digest': marker['claim_digest'], 'evidence_refs': list(state.evidence_sources),
            'evidence_bindings_sha256': _decision_digest(observations),
        }
        metadata['owner_read_selected_draft'] = selected
        metadata['owner_read_ready_handoff'] = {
            'schema_version': 1, 'claim_digest': _claim_digest(atomic.receipt),
            'selected_sha256': _decision_digest(selected),
        }
        saved = atomic.store._write(conn, row, raw, state, budget)
    atomic.version = saved.version
    return state


def committed_monitor_reply_locked(conn, message_id, owner, binding, response):
    """Verify the reply can confirm its own action after the question changed."""
    if (not isinstance(response, str)
            or conn.execute("SELECT 1 FROM sqlite_master WHERE name='v2_owner_monitor_replies'").fetchone() is None):
        return False
    return conn.execute('''SELECT 1 FROM v2_owner_monitor_replies
        WHERE message_id=? AND owner_id=? AND monitor_id=? AND question_sha256=? AND response_sha256=?''',
        (message_id, owner, binding['message_id'], binding['sha256'],
         hashlib.sha256(response.encode('utf-8')).hexdigest())).fetchone() is not None


def monitor_review_context(task, arguments, bound_question, now, timezone_name):
    zone = ZoneInfo(timezone_name)
    return {
        'current_owner_message': task.goal,
        'selected_question': {'original_request': bound_question[0], 'question': bound_question[1]} if bound_question else None,
        'observed_local_time': now.astimezone(zone).isoformat(),
        'owner_timezone': timezone_name,
        'proposed_action': arguments,
    }
