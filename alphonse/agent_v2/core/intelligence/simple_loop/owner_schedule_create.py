"""Bounded owner scheduling arguments and independent stored-effect checks.

Interpretation is delegated to the model; authority comes from the fenced
owner request. The scheduled work remains the original request verbatim.
"""
from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import re
from zoneinfo import ZoneInfo

from alphonse.agent_v2.core.scheduled_tasks import OWNER_TELEGRAM_REMINDER
from alphonse.agent_v2.core.tools.registry.native.scheduled_task import SCHEDULED_TASK_TOOL_ID

SCHEMA = {'type': 'object', 'additionalProperties': False, 'properties': {
    'operation': {'type': 'string', 'enum': ['create', 'cancel'], 'description': 'Create one future task or cancel one existing owner task. Defaults to create.'},
    'run_at': {'type': 'string', 'minLength': 1, 'description': 'Requested one-time run time as ISO 8601 with an explicit UTC offset.'},
    'scheduled_task_id': {'type': 'string', 'minLength': 1, 'description': 'For cancellation, the exact ID returned by owner_schedules.'},
    'request_quote': {'type': 'string', 'minLength': 1, 'description': 'The complete current owner request, verbatim.'},
}, 'required': ['request_quote'],
    'if': {'required': ['operation'], 'properties': {'operation': {'const': 'cancel'}}},
    'then': {'required': ['scheduled_task_id'], 'properties': {'run_at': False}},
    'else': {'required': ['run_at'], 'properties': {'scheduled_task_id': False}},
}


TELEGRAM_REMINDER_SCHEMA = {
    'type': 'object', 'additionalProperties': False, 'required': ['message'],
    'properties': {
        'message': {'type': 'string', 'minLength': 1, 'maxLength': 1000,
                    'description': 'Sent unchanged. Preserve expressly requested literal wording exactly. '
                                   'Otherwise write briefly in the owner’s language. For two or more items, '
                                   'use one short sentence. Start with a condition applying to each item '
                                   'independently. Before any instruction or item name, explicitly exclude '
                                   'completed and paused work and limit each item to what is still due now '
                                   'under the current plan. Then give the action and items in that same '
                                   'sentence. Name each check as the unit of the opening condition, '
                                   'never the group. A listener may miss any qualification at the end. '
                                   'Make no claims about research or other completed work.'},
        'confirmation': {'type': 'string', 'minLength': 1, 'maxLength': 300,
                         'description': 'Include for a direct text request solely to create one reminder. '
                                        'Draft a brief reply in the owner’s language naming the subject and '
                                        'confirming the save only. Use literal {date} and {time} exactly once '
                                        'each for the local date and 24-hour time supplied by the receipt. '
                                        'No countdown, delivery claim or other work. Omit for delegated checks, '
                                        'updates, mixed requests or uncertainty.'},
    },
}


def owner_schedule_schema(*, telegram):
    schema = deepcopy(SCHEMA)
    if telegram:
        schema['properties']['reminder'] = deepcopy(TELEGRAM_REMINDER_SCHEMA)
        schema['properties']['reminder_grant'] = {
            'type': 'string', 'pattern': '^[0-9a-f]{32}$',
            'description': 'Only for a proactive reminder. Supply the current reminder_delegation version.'}
        properties = schema['properties']
        properties['operation'].update(enum=['create', 'cancel', 'revise', 'retire'],
            description='Cancel on explicit instruction. Revise or retire only an eligible managed check.')
        properties['scheduled_task_id']['description'] = 'Exact check ID from same_chat_checks or owner_schedules.'
        # Missing operation is the existing one-off create operation.
        for key in ('if', 'then', 'else'):
            del schema[key]
        schema['allOf'] = [
            {'if': {'required': ['operation'], 'properties': {'operation': {'enum': ['cancel', 'retire']}}},
             'then': {'properties': {'run_at': False, 'reminder': False}},
             'else': {'required': ['run_at']}},
            {'if': {'required': ['operation'], 'properties': {'operation': {'enum': ['revise', 'retire']}}},
             'then': {'required': ['scheduled_task_id', 'reminder_grant']},
             'else': {'if': {'required': ['operation'], 'properties': {'operation': {'const': 'cancel'}}},
                      'then': {'required': ['scheduled_task_id'], 'properties': {'reminder_grant': False}},
                      'else': {'properties': {'scheduled_task_id': False}}}},
            {'if': {'required': ['operation'], 'properties': {'operation': {'const': 'revise'}}},
             'then': {'required': ['reminder']}},
        ]
    else:
        properties = schema['properties']
        properties['operation']['enum'].extend(['record_completion', 'recover'])
        properties['action'] = {'type': 'string', 'enum': ['archive', 'cancel', 'replace', 'dismiss', 'restore'],
                                'description': 'For recover only. Dismiss and restore affect only the warning.'}
        properties['version'] = {'type': 'string', 'description': 'For recover, exact version from the current review.'}
        properties['operation']['description'] = 'Create a task, cancel it, recover a commitment or log an explicitly reported completion.'
        properties['scheduled_task_id']['description'] = 'Exact owner_schedules item id for cancel, recover or record_completion.'
        properties['run_at']['description'] = 'First run, ISO datetime with explicit offset.'
        properties['recurrence'] = {'type': 'string', 'enum': ['daily'],
                                    'description': 'Daily at the same local time. Omit for one attempt.'}
        properties['completed_on'] = {'type': 'string', 'description': 'Reported local day YYYY-MM-DD.'}
        schema['if']['properties']['operation'] = {'enum': ['cancel', 'record_completion', 'recover']}
        schema['then']['properties']['recurrence'] = False
        schema['else']['properties']['completed_on'] = False
    return schema


def telegram_reminder_arguments(arguments, *, optional_draft=False):
    if 'reminder' not in arguments:
        return None
    reminder = arguments['reminder']
    if isinstance(reminder, dict) and set(reminder) == {'message'}:
        message = reminder['message']
        if isinstance(message, str) and 1 <= len(message.strip()) <= 1000:
            return {'message': message.strip()}
    # The template belongs to this conversation, never to the scheduled payload.
    if not isinstance(reminder, dict) or set(reminder) != {'message', 'confirmation'}:
        raise ValueError('telegram_reminder_arguments_invalid')
    message, confirmation = reminder['message'], reminder['confirmation']
    if (not isinstance(message, str) or not 1 <= len(message.strip()) <= 1000
            or not isinstance(confirmation, str) or not 1 <= len(confirmation) <= 300):
        raise ValueError('telegram_reminder_arguments_invalid')
    remainder = confirmation.replace('{date}', '').replace('{time}', '')
    if (not remainder.strip() or '{' in remainder or '}' in remainder
            or any(confirmation.count(field) != 1 for field in ('{date}', '{time}'))):
        if optional_draft:
            return {'message': message.strip()}
        raise ValueError('telegram_reminder_arguments_invalid')
    return {'message': message.strip(), 'confirmation': confirmation.strip()}


def reminder_confirmation(arguments, due, timezone_name):
    """Render the same local text for independent review and verified readback."""
    reminder = telegram_reminder_arguments(arguments, optional_draft=True)
    if not reminder or 'confirmation' not in reminder or 'reminder_grant' in arguments:
        return None
    local = datetime.fromisoformat(due).astimezone(ZoneInfo(timezone_name))
    stamp = local.time().isoformat()
    return reminder['confirmation'].replace('{date}', local.date().isoformat()).replace('{time}', stamp)


_ISO_INSTANT = re.compile(
    r'(?<![\w:+-])[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}'
    r'(?::[0-9]{2}(?:\.[0-9]{1,6})?)?(?:Z|[+-][0-9]{2}:[0-9]{2})(?![\w:+-])'
)


def explicit_schedule_instant(message):
    """Read one complete ISO instant from owner text without interpreting its purpose."""
    matches = list(_ISO_INSTANT.finditer(message))
    if len(matches) == 1:
        try:
            return datetime.fromisoformat(matches[0].group()).astimezone(timezone.utc)
        except (ValueError, OverflowError):
            pass
    return None


def format_linked_schedule_confirmation(work, due, timezone_name, language):
    local = datetime.fromisoformat(due).astimezone(ZoneInfo(timezone_name))
    time = local.strftime('%H:%M:%S' if local.second or local.microsecond else '%H:%M')
    if local.microsecond:
        time += f'.{local.microsecond:06d}'.rstrip('0')
    quoted = re.sub(r'([\\`*_\[\]<>!])', r'\\\1', work)
    primary = language.split('-', 1)[0].lower()
    if primary == 'es':
        return (f'Programé esta tarea para el {local:%d/%m/%Y} a las {time} ({timezone_name}).'
                f'\n\n**Solicitud original**\n\n{quoted}')
    if primary == 'en':
        return (f'I scheduled this task for {local:%B} {local.day}, {local.year} at {time} ({timezone_name}).'
                f'\n\n**Original request**\n\n{quoted}')
    if primary == 'fr':
        return (f'J’ai programmé cette tâche pour le {local:%d/%m/%Y} à {time} ({timezone_name}).'
                f'\n\n**Demande initiale**\n\n{quoted}')
    # A verified calendar receipt keeps model-authored prose out of the effect confirmation.
    return f'📅 ✓ {local:%Y-%m-%d} {time} ({timezone_name})\n\n{quoted}'


def owner_schedule_timezone_locked(conn, owner):
    zone = conn.execute('SELECT timezone FROM v2_user_timezones WHERE user_id=?', (owner,)).fetchone()
    if zone and zone[0]:
        return zone[0]
    setting = conn.execute("SELECT value FROM v2_user_settings WHERE key='timezone'").fetchone()
    return setting[0] if setting and setting[0] else 'UTC'


SCHEDULE_CLOCK_MAX_AGE = timedelta(seconds=120)


def schedule_clock_is_fresh(observed_at, *, now):
    """A schedule uses an aware clock sample no more than two minutes old."""
    try:
        clock = datetime.fromisoformat(observed_at)
        if clock.utcoffset() is None or now.utcoffset() is None:
            return False
        return timedelta(0) <= now - clock <= SCHEDULE_CLOCK_MAX_AGE
    except (AttributeError, TypeError, ValueError, OverflowError):
        return False


def validate_schedule_request(task, arguments, timezone_name, *, observed_at, now):
    from alphonse.agent_v2.owner_media import request_matches
    if (not isinstance(arguments, dict) or (set(arguments) - {'operation', 'reminder', 'recurrence', 'reminder_grant'}) != {'run_at', 'request_quote'}
            or ('reminder_grant' in arguments and ('reminder' not in arguments
                or not isinstance(arguments['reminder_grant'], str)
                or not re.fullmatch(r'[0-9a-f]{32}', arguments['reminder_grant'])))
            or ('recurrence' in arguments and (arguments['recurrence'] != 'daily' or 'reminder' in arguments))
            or arguments.get('operation', 'create') != 'create'
            or not isinstance(task.goal, str) or not task.goal.strip()
            or not request_matches(task, arguments['request_quote']) or not isinstance(arguments['run_at'], str)
            or ('owner_media' in getattr(task, 'metadata', {}) and 'reminder' not in arguments)):
        raise ValueError('owner_schedule_request_invalid')
    try:
        zone = ZoneInfo(timezone_name)
        due = datetime.fromisoformat(arguments['run_at'])
        if due.utcoffset() is None or not schedule_clock_is_fresh(observed_at, now=now):
            raise ValueError
        if 'recurrence' in arguments and (due.microsecond or due.astimezone(zone).fold):
            raise ValueError  # rrule has second resolution and selects the first fold.
        if not now < due <= now + timedelta(days=366):
            raise ValueError
        return due.astimezone(timezone.utc).isoformat()
    except (ValueError, TypeError, OverflowError):
        raise ValueError('owner_schedule_time_invalid') from None


def valid_schedule_locked(conn, actor, arguments, observation, *, task, historical=False):
    from alphonse.agent_v2.owner_media import request_matches
    try:
        from .candidate_decision_policy import reply_language_tag
        from .owner_schedule_origin import verified_schedule_origin_locked
        if arguments.get('operation') in ('revise', 'retire'):
            from .owner_reminder_management import valid_change_locked
            return valid_change_locked(conn, actor, arguments, observation, task=task, historical=historical)
        if arguments.get('operation') == 'recover':
            from .owner_commitments import verified
            return verified(conn, actor, task, arguments, observation)
        if arguments.get('operation') == 'record_completion':
            return valid_completion_locked(conn, actor, arguments, observation, task=task)
        reminder = telegram_reminder_arguments(arguments, optional_draft=True)
        fields = {'id', 'run_at', 'prompt'} | ({'reminder'} if reminder else set())
        daily = arguments.get('recurrence') == 'daily'
        if daily:
            fields.update(('recurrence', 'timezone'))
        if isinstance(observation, dict) and 'clarification_language' in observation:
            if reminder is not None or reply_language_tag(observation['clarification_language']) is None:
                return False
            fields.add('clarification_language')
        if (not isinstance(observation, dict) or set(observation) != fields
                or not request_matches(task, arguments.get('request_quote'))):
            return False
        row = verified_schedule_origin_locked(conn, observation['id'])
        if (row is None or row['request_message_id'] != task.message_id or row['owner_user_id'] != actor
                or row['prompt'] != observation['prompt'] or (not historical and row['status'] not in {'active', 'completed'})
                or row['idempotency_key'] != 'owner-schedule:' + task.message_id):
            return False
        if isinstance(row, dict) and 'clarification_reply_sha256' in row:
            if row['clarification_reply_sha256'] != hashlib.sha256(task.goal.encode('utf-8')).hexdigest():
                return False
        elif row['prompt'] != task.goal or 'clarification_language' in fields:
            return False
        schedule = json.loads(row['schedule_json'])
        if daily:
            return (reminder is None and row['job_kind'] == 'prompt' and row['delivery_mode'] == 'pdca'
                    and observation['timezone'] == row['timezone'] and observation['recurrence'] == 'daily'
                    and schedule == {'kind': 'rrule', 'rrule': 'FREQ=DAILY', 'dtstart': observation['run_at']}
                    and datetime.fromisoformat(arguments['run_at']).astimezone(timezone.utc).isoformat()
                    == observation['run_at'])
        if (schedule.get('kind') != 'once'
                or datetime.fromisoformat(schedule['run_at']).astimezone(timezone.utc).isoformat() != observation['run_at']):
            return False
        if reminder is None:
            return row['job_kind'] == 'prompt' and row['delivery_mode'] == 'pdca'
        return (row['job_kind'] == OWNER_TELEGRAM_REMINDER and row['delivery_mode'] == 'direct'
                and json.loads(row['origin_channel_json']) == (
                    {'reminder_grant': arguments['reminder_grant']} if 'reminder_grant' in arguments else {})
                and reminder['message'] == observation['reminder']
                and json.loads(row['payload_json']) == {'message': observation['reminder']})
    except Exception:
        return False


def valid_schedule_observation(actor, arguments, observation, *, context):
    try:
        if context.task.user != actor or context.cancellation_checker() is not False:
            return False
        with context.messages._connect() as conn:
            conn.execute('BEGIN')
            return valid_schedule_locked(conn, actor, arguments, observation, task=context.task)
    except Exception:
        return False


SCHEDULE_SCOPE = (
    'Check whether the current owner explicitly authorizes this proposed change. For creation, verify the '
    'time, cadence and work. Require an explicit ongoing daily request for daily recurrence. A single '
    'attempt cannot stand in for recurring work. Reject a duplicate of existing scheduled work even if '
    'rephrased or shifted to a subsequent date as a retry. Allow genuinely independent work. For '
    'record_completion require the owner to actually report performing this specific activity on this '
    'date. Plans, conditional instructions, scheduled runs, quotations and other people are insufficient. '
    'Use context only to resolve references. last_result_due_at identifies the latest scheduled result, '
    'never proof of performance. Reject ambiguous targets or conflicting corrections.'
)


def active_commitments_locked(conn, owner):
    """Bind the review to this owner's current work, including unacknowledged creations."""
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='v2_owner_schedule_origins'").fetchone():
        return []
    return [dict(row) for row in conn.execute("""
        SELECT t.scheduled_task_id,t.prompt,t.schedule_json,t.timezone,t.next_run_at,t.status,
            (SELECT max(x.due_at) FROM v2_owner_schedule_occurrences x
             WHERE x.schedule_id=t.scheduled_task_id AND x.owner_id=o.owner_id
               AND x.state='completed') AS last_result_due_at
        FROM v2_scheduled_tasks t JOIN v2_owner_schedule_origins o USING(scheduled_task_id)
        WHERE o.owner_id=? AND t.owner_user_id=? AND t.status IN ('active','paused')
        ORDER BY t.scheduled_task_id""", (owner, owner))]


def record_completion_locked(conn, task, args, snapshot, now):
    """One entry per owner, commitment and day, independent of delivery attempts."""
    from .owner_schedule_origin import verified_schedule_origin_locked
    from .prerequisite import ActionRejected

    if (set(args) != {'operation', 'scheduled_task_id', 'completed_on', 'request_quote'}
            or args['operation'] != 'record_completion' or args['request_quote'] != task.goal
            or snapshot.get('status') != 'complete' or not isinstance(args['scheduled_task_id'], str)):
        raise ActionRejected('owner_schedule_request_invalid')
    target = args['scheduled_task_id']
    row = verified_schedule_origin_locked(conn, target)
    if (row is None or row['owner_user_id'] != task.user or row['status'] != 'active'
            or json.loads(row['schedule_json']).get('rrule') != 'FREQ=DAILY'
            or not any(item['id'] == target and item.get('execution') == 'owner_worker'
                       and item['status'] == row['status'] and item['prompt'] == row['prompt']
                       for item in snapshot['schedules'])):
        raise ActionRejected('owner_schedule_request_invalid')
    zone = ZoneInfo(row['timezone'])
    start = datetime.fromisoformat(json.loads(row['schedule_json'])['dtstart']).astimezone(zone).date()
    try:
        day = date.fromisoformat(args['completed_on'])
    except (ValueError, TypeError):
        raise ActionRejected('owner_schedule_request_invalid') from None
    if day.isoformat() != args['completed_on'] or not start <= day <= now.astimezone(zone).date():
        raise ActionRejected('owner_schedule_request_invalid')
    conn.execute("""CREATE TABLE IF NOT EXISTS v2_owner_schedule_completions (
        schedule_id TEXT NOT NULL, owner_id TEXT NOT NULL, completed_on TEXT NOT NULL,
        message_id TEXT NOT NULL UNIQUE, reported_at TEXT NOT NULL,
        PRIMARY KEY(schedule_id,owner_id,completed_on)) STRICT""")
    inserted = conn.execute("""INSERT INTO v2_owner_schedule_completions
        (schedule_id,owner_id,completed_on,message_id,reported_at) VALUES (?,?,?,?,?)
        ON CONFLICT(schedule_id,owner_id,completed_on) DO NOTHING""",
        (target, task.user, day.isoformat(), task.message_id, now.isoformat()))
    return {'id': target, 'completed_on': day.isoformat(), 'created': inserted.rowcount == 1}


def valid_completion_locked(conn, actor, args, observation, *, task):
    from .owner_schedule_origin import verified_schedule_origin_locked
    if (set(args) != {'operation', 'scheduled_task_id', 'completed_on', 'request_quote'}
            or args['request_quote'] != task.goal or task.user != actor
            or set(observation) != {'id', 'completed_on', 'created'}
            or type(observation['created']) is not bool or observation['id'] != args['scheduled_task_id']
            or observation['completed_on'] != args['completed_on']):
        return False
    schedule = verified_schedule_origin_locked(conn, observation['id'])
    entry = conn.execute("""SELECT message_id FROM v2_owner_schedule_completions
        WHERE schedule_id=? AND owner_id=? AND completed_on=?""",
        (observation['id'], actor, observation['completed_on'])).fetchone()
    return (schedule is not None and schedule['owner_user_id'] == actor and entry is not None
            and (entry['message_id'] == task.message_id) == observation['created'])
