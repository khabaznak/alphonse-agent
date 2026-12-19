"""One local reminder effect within the direct owner's current request."""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from alphonse.agent_v2.core.core import ToolDescriptor, ToolKind
from alphonse.agent_v2.core.tools.registry import ToolDefinition
from alphonse.agent_v2 import desktop_reminder_series as series

OWNER_REMINDER_CREATE_TOOL_ID = 'native.owner_reminder_create'
REMINDER_REJECTION = {'status': 'blocked', 'reason': 'reminder_scope_unconfirmed', 'effect_status': 'none'}
_SCHEMA = {'type': 'object', 'additionalProperties': False,
    'properties': {'message': {'type': 'string', 'minLength': 1, 'maxLength': 500},
                   'due_at': {'type': 'string', 'minLength': 1, 'description': 'ISO 8601 within the next 366 days, '
                              'with the owner timezone’s offset at that instant. Avoid repeated or nonexistent local times.'},
                   'local_time': {'type': 'string', 'description': 'Recurring only. HH:MM in the owner timezone.'},
                   'month_day': {'type': 'integer', 'description': 'Monthly only. 1–31 skips shorter months. -1 means last day.'},
                   'weekdays': {'type': 'array', 'items': {'type': 'integer', 'minimum': 0, 'maximum': 6},
                                'description': 'Recurring only. Monday=0 through Sunday=6. All seven for daily.'},
                   'request_quote': {'type': 'string', 'minLength': 1, 'description': 'The entire direct-owner request, verbatim.'}},
    'required': ['message', 'request_quote']}
_EXPLICIT = re.compile(r'(?i)(?<!\w)(?:remind\s+me|set\s+(?:me\s+)?(?:a\s+)?reminder)(?!\w)')


def is_direct_reminder_request(goal):
    # Legacy free-form publication guard. Creation does not use this pattern.
    return isinstance(goal, str) and bool(_EXPLICIT.search(goal))


def validate_reminder_request(task, arguments, timezone_name, *, observed_at):
    """Bind the proposal to this request and validate its machine-readable time."""
    if not isinstance(arguments, dict) or set(arguments) not in (
            {'message', 'due_at', 'request_quote'}, {'message', 'local_time', 'weekdays', 'request_quote'},
            {'message', 'local_time', 'month_day', 'request_quote'}):
        raise ValueError('owner_reminder_request_invalid')
    text, due_text, quote = arguments['message'], arguments.get('due_at', ''), arguments['request_quote']
    goal = getattr(task, 'goal', None)
    from alphonse.agent_v2.owner_media import request_matches
    if (not isinstance(goal, str) or not isinstance(quote, str) or not quote.strip() or not request_matches(task, quote)
            or not isinstance(text, str) or not text.strip() or len(text) > 500
            or not isinstance(due_text, str) or not isinstance(timezone_name, str)):
        raise ValueError('owner_reminder_request_invalid')
    try:
        clock = datetime.fromisoformat(observed_at)
        if 'month_day' in arguments:
            day = arguments['month_day']
            if type(day) is not int or day != -1 and not 1 <= day <= 31:
                raise ValueError
            due_at = series.next_slot(arguments['local_time'], [], timezone_name, clock, month_day=day)
            return dict(message=text.strip(), due_at=due_at, timezone=timezone_name,
                        local_time=arguments['local_time'], month_day=day)
        if 'weekdays' in arguments:
            due_at = series.next_slot(arguments['local_time'], arguments['weekdays'], timezone_name, clock)
            return dict(message=text.strip(), due_at=due_at, timezone=timezone_name,
                        local_time=arguments['local_time'], weekdays=sorted(arguments['weekdays']))
        due = datetime.fromisoformat(due_text)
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


def reminder_confirmation(receipts, zone, language):
    """Render only committed fields in the recorded owner reply language."""
    spanish = (language or '').split('-')[0].lower() == 'es'
    labels = (('lunes', 'martes', 'miércoles', 'jueves', 'viernes', 'sábado', 'domingo')
              if spanish else ('Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'))
    lines = []
    for item in local_reminder_receipts(receipts, zone):
        cadence = ''
        if 'month_day' in item:
            day = item['month_day']
            if spanish:
                date = 'último día' if day == -1 else f'día {day}'
                cadence = f"el {date} de cada mes a las {item['local_time']}. Próximo aviso el "
            else:
                date = 'the last day' if day == -1 else f'day {day}'
                cadence = f"on {date} of each month at {item['local_time']}, next "
        elif 'weekdays' in item:
            days = ', '.join(labels[i] for i in item['weekdays'])
            cadence = (f"{days} a las {item['local_time']}. Próximo aviso el " if spanish
                       else f"every {days} at {item['local_time']}, next ")
        lines.append(f"{item['message']} — {cadence}{item['local_due_at']} ({zone})")
    if len(lines) == 1:
        summary = ('Recordatorio guardado: ' if spanish else 'Reminder saved: ') + lines[0] + '.'
    else:
        summary = ('Recordatorios guardados:\n' if spanish else 'Reminders saved:\n') + '\n'.join(
            '- ' + line for line in lines)
    return summary + ('\n\nLos avisos aparecen mientras Desktop está abierto.' if spanish
                      else '\n\nReminders appear when Desktop is open.')


def build_owner_reminder_create_tool_definition():
    def unavailable(*_args, **_kwargs):
        raise PermissionError('owner_reminder_atomic_host_required')
    descriptor = ToolDescriptor(OWNER_REMINDER_CREATE_TOOL_ID, 'owner_reminder_create', ToolKind.NATIVE,
        'Save a direct owner notification on Desktop. Use due_at alone for one-time reminders. '
        'For ongoing weekly, selected-day or daily reminders use weekdays and local_time instead of due_at. '
        'For monthly reminders supply local_time and month_day instead. Clarify ambiguous month ends. '
        'A series starts at the next matching time, runs indefinitely and skips missed days. '
        'First call owner_clock for the owner timezone and current time. '
        "Interpret the owner’s words in their language. "
        "The current request may authorize several distinct reminders. Propose the next outstanding reminder "
        "and quote the whole current request verbatim, even when it refers to earlier turns. "
        'Ask a question if time, timezone, or reminder content is unclear. '
        'The reminder appears only while Desktop is open. No external delivery.',
        _SCHEMA, ('reminders',), ('native',), read_only=False)
    return ToolDefinition(descriptor, unavailable, _SCHEMA, accepts_context=True)


def valid_reminder_locked(conn, actor, arguments, observation, *, task):
    """Recheck the exact created owner reminder inside a caller's transaction."""
    try:
        fields = {'id', 'message', 'due_at', 'state'}
        monthly = 'month_day' in arguments
        recurring = monthly or 'weekdays' in arguments
        if recurring:
            fields.update({'series_id', 'local_time', 'month_day' if monthly else 'weekdays', 'timezone'})
        if (not isinstance(observation, dict) or set(observation) != fields
                or observation['state'] != 'pending' or not isinstance(arguments, dict)
                or not isinstance(observation['id'], str) or not isinstance(actor, str)):
            return False
        row = conn.execute('''SELECT id,owner_id,request_id,message,due_at,state FROM owner_desktop_reminders
            WHERE id=? AND owner_id=? AND request_id=?''',
            (observation['id'], actor, task.message_id)).fetchone()
        if recurring:
            rule = conn.execute("""SELECT s.* FROM owner_reminder_series s JOIN owner_reminder_occurrences o
                ON s.id=o.series_id WHERE o.id=? AND s.owner_id=? AND s.id=? AND s.current_id IS NOT NULL""",
                (observation['id'], actor, observation['series_id'])).fetchone()
            if (not rule or rule['paused'] or rule['message'] != observation['message']
                    or rule['timezone'] != observation['timezone']
                    or rule['local_time'] != observation['local_time'] or arguments['local_time'] != rule['local_time']
                    or dict(rule).get('month_day') != arguments.get('month_day')
                    or arguments.get('month_day') != observation.get('month_day')
                    or json.loads(rule['weekdays']) != observation.get('weekdays', [])
                    or sorted(arguments.get('weekdays', [])) != observation.get('weekdays', [])):
                return False
        return bool(row is not None and row['state'] in {'pending', 'offered', 'acknowledged'}
                    and row['message'] == observation['message'] and row['due_at'] == observation['due_at']
                    and isinstance(arguments.get('message'), str)
                    and arguments['message'].strip() == row['message']
                    and (recurring or datetime.fromisoformat(arguments['due_at']).astimezone(timezone.utc).isoformat() == row['due_at']))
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
