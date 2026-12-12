"""One local reminder effect within the direct owner's current request."""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from alphonse.agent_v2.core.core import ToolDescriptor, ToolKind
from alphonse.agent_v2.core.tools.registry import ToolDefinition

OWNER_REMINDER_CREATE_TOOL_ID = 'native.owner_reminder_create'
REMINDER_REJECTION = {'status': 'blocked', 'reason': 'reminder_scope_unconfirmed', 'effect_status': 'none'}
_SCHEMA = {'type': 'object', 'additionalProperties': False,
    'properties': {'message': {'type': 'string', 'minLength': 1, 'maxLength': 500},
                   'due_at': {'type': 'string', 'minLength': 1, 'description': 'ISO 8601 within the next 366 days, '
                              'with the owner timezone’s offset at that instant. Avoid repeated or nonexistent local times.'},
                   'request_quote': {'type': 'string', 'minLength': 1, 'description': 'The entire direct-owner request, verbatim.'}},
    'required': ['message', 'due_at', 'request_quote']}
_EXPLICIT = re.compile(r'(?i)(?<!\w)(?:remind\s+me|set\s+(?:me\s+)?(?:a\s+)?reminder)(?!\w)')


def is_direct_reminder_request(goal):
    # Legacy free-form publication guard. Creation does not use this pattern.
    return isinstance(goal, str) and bool(_EXPLICIT.search(goal))


def validate_reminder_request(task, arguments, timezone_name, *, observed_at):
    """Bind the proposal to this request and validate its machine-readable time."""
    if not isinstance(arguments, dict) or set(arguments) != {'message', 'due_at', 'request_quote'}:
        raise ValueError('owner_reminder_request_invalid')
    text, due_text, quote = (arguments[k] for k in ('message', 'due_at', 'request_quote'))
    goal = getattr(task, 'goal', None)
    if (not isinstance(goal, str) or not isinstance(quote, str) or not quote.strip() or quote != goal
            or not isinstance(text, str) or not text.strip() or len(text) > 500
            or not isinstance(due_text, str) or not isinstance(timezone_name, str)):
        raise ValueError('owner_reminder_request_invalid')
    try:
        due = datetime.fromisoformat(due_text)
        clock = datetime.fromisoformat(observed_at)
        if due.tzinfo is None or clock.tzinfo is None:
            raise ValueError
        zone = ZoneInfo(timezone_name)
        local = due.astimezone(zone)
        wall = local.replace(tzinfo=None)
        if due.utcoffset() != local.utcoffset() or due.replace(tzinfo=None) != wall:
            raise ValueError
        # Refuse repeated wall times instead of choosing an offset for the owner.
        if wall.replace(tzinfo=zone, fold=0).utcoffset() != wall.replace(tzinfo=zone, fold=1).utcoffset():
            raise ValueError
        instant = due.astimezone(timezone.utc)
        if not clock < instant <= clock + timedelta(days=366):
            raise ValueError
    except (ValueError, TypeError, OverflowError, KeyError):
        raise ValueError('owner_reminder_time_invalid') from None
    return {'message': text.strip(), 'due_at': instant.isoformat()}


def local_reminder_receipts(receipts, timezone_name):
    """Project local wall times from durable UTC receipts."""
    zone = ZoneInfo(timezone_name)
    return [{**receipt, 'local_due_at': datetime.fromisoformat(receipt['due_at']).astimezone(zone).isoformat()}
            for receipt in receipts]


def build_owner_reminder_create_tool_definition():
    def unavailable(*_args, **_kwargs):
        raise PermissionError('owner_reminder_atomic_host_required')
    descriptor = ToolDescriptor(OWNER_REMINDER_CREATE_TOOL_ID, 'owner_reminder_create', ToolKind.NATIVE,
        'Create one one-time reminder per call for the direct owner on this Desktop only. '
        'First call owner_clock for the owner timezone and current time. '
        "Interpret the owner’s words in their language and resolve the requested time to an ISO timestamp. "
        "The current request may authorize several distinct reminders. Propose the next outstanding reminder "
        "and quote the whole current request verbatim, even when it refers to earlier turns. "
        'Ask a question if time, timezone, or reminder content is unclear. '
        'The reminder appears only while Desktop is open. No external delivery or recurrence.',
        _SCHEMA, ('reminders',), ('native',), read_only=False)
    return ToolDefinition(descriptor, unavailable, _SCHEMA, accepts_context=True)


def valid_reminder_locked(conn, actor, arguments, observation, *, task):
    """Recheck the exact created owner reminder inside a caller's transaction."""
    try:
        if (not isinstance(observation, dict) or set(observation) != {'id', 'message', 'due_at', 'state'}
                or observation['state'] != 'pending' or not isinstance(arguments, dict)
                or not isinstance(observation['id'], str) or not isinstance(actor, str)):
            return False
        row = conn.execute('''SELECT id,owner_id,request_id,message,due_at,state FROM owner_desktop_reminders
            WHERE id=? AND owner_id=? AND request_id=?''',
            (observation['id'], actor, task.message_id)).fetchone()
        return bool(row is not None and row['state'] in {'pending', 'offered', 'acknowledged'}
                    and row['message'] == observation['message'] and row['due_at'] == observation['due_at']
                    and isinstance(arguments.get('message'), str)
                    and arguments['message'].strip() == row['message']
                    and datetime.fromisoformat(arguments['due_at']).astimezone(timezone.utc).isoformat() == row['due_at'])
    except Exception:
        return False


def valid_reminder_observation(actor, arguments, observation, *, context):
    """Point-in-time read; the pickup transaction must check it again."""
    try:
        queue = context.messages
        if context.task.user != actor or context.cancellation_checker() is not False:
            return False
        with queue._connect() as conn:
            conn.execute('BEGIN')
            return valid_reminder_locked(conn, actor, arguments, observation, task=context.task)
    except Exception:
        return False
