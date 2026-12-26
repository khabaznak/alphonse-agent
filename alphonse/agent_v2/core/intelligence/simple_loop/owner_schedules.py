"""Owner-scoped view of scheduled work and explicitly reported completions."""
from __future__ import annotations

from datetime import datetime, timezone
import re
from zoneinfo import ZoneInfo

from alphonse.agent_v2.core.core import ToolDescriptor, ToolKind
from alphonse.agent_v2.core.scheduled_tasks import ScheduledTaskStore, schedule_summary
from alphonse.agent_v2.core.tools.registry import ToolDefinition
from alphonse.agent_v2.desktop_reminder_series import open_rows

OWNER_SCHEDULES_TOOL_ID = 'native.owner_schedules'
MAX_SCHEDULES = 100


def schedule_arguments(*, desktop=False, telegram=False):
    properties = {}
    if desktop:
        properties['review_commitments'] = {'const': True}
    if telegram:
        properties['receipt_due_at'] = {'type': 'string'}
        properties['receipt_ids'] = {'type': 'array', 'items': {'type': 'string'}}
        properties['subjects'] = {'type': 'array', 'items': {'type': 'string'}}
    return {'type': 'object', 'properties': properties, 'additionalProperties': False}


def receipt_target(arguments):
    """An exact due instant with an explicit offset. Never guess from local time."""
    if not isinstance(arguments, dict) or set(arguments) != {'receipt_due_at'}:
        return None
    value = arguments['receipt_due_at']
    if not isinstance(value, str) or not re.fullmatch(
            r'[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?'
            r'(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])', value):
        return None
    try:
        return datetime.fromisoformat(value).astimezone(timezone.utc)
    except (ValueError, OverflowError):
        return None


def receipt_references(arguments, goal):
    """Only compare references and distinguishing labels the owner supplied this turn."""
    if not isinstance(arguments, dict) or set(arguments) != {'receipt_ids', 'subjects'}:
        return False
    ids, subjects = arguments['receipt_ids'], arguments['subjects']
    if (not isinstance(goal, str) or not isinstance(ids, list) or not isinstance(subjects, list)
            or not 0 < len(ids) == len(subjects) <= MAX_SCHEDULES):
        return False
    # Only bare references, never a component of a clock, date or amount.
    # A compact comma-separated pair is indistinguishable from a decimal
    # in some locales. The owner can disambiguate with spaces or # prefixes.
    quoted_ids = set(re.findall(
        r'(?<![\w+−\-./])(?<!\d[:,٫٬])[1-9][0-9]*(?!\w|[.:/,٫٬\-]\d)', goal))
    return (all(isinstance(key, str) and key in quoted_ids for key in ids)
            and len(set(ids)) == len(ids)
            and all(isinstance(label, str) and label.strip() == label and re.search(r'\w', label)
                    and mentions_subject(goal, label) for label in subjects)
            and len({label.casefold() for label in subjects}) == len(subjects))


def mentions_subject(text, subject):
    return re.search(r'(?<!\w)' + re.escape(subject.casefold()) + r'(?!\w)', text.casefold()) is not None


def telegram_receipts_locked(conn, task, arguments, now):
    """Recompute the observation under the caller's private Telegram claim."""
    from .owner_schedule_create import owner_schedule_timezone_locked
    from .owner_telegram_reminders import planning_checks_locked, receipt_subjects_locked
    if receipt_references(arguments, task.goal):
        return {'status': 'complete', 'receipts': receipt_subjects_locked(
            conn, task, now, arguments['receipt_ids'], arguments['subjects'])}
    target = receipt_target(arguments)
    if target is None:
        raise ValueError('owner_schedules_unavailable')
    zone = ZoneInfo(owner_schedule_timezone_locked(conn, task.user))
    evidence = planning_checks_locked(conn, task, now, zone, schedule_read=True, target=target)
    verified = evidence.get('accepted_due_local') or evidence.get('earlier_accepted_due_local')
    return {'status': 'complete', 'receipt_verification': 'accepted' if verified else 'inconclusive',
            **evidence}


def execute_owner_schedules(arguments, *, context):
    """Read existing records; never create, run, or deliver scheduled work."""
    if arguments:
        from .owner_commitments import review_requested, review
        if not review_requested(arguments):
            from .owner_telegram_ingress import telegram_owner_claim_transaction
            if (context.cancellation_checker() is not False
                    or context.task.metadata.get('telegram_direct') is not True):
                raise ValueError('owner_schedules_unavailable')
            with telegram_owner_claim_transaction(context.messages, context.claim_receipt, context.task) as conn:
                return telegram_receipts_locked(conn, context.task, arguments, context.messages._owner_schedule_clock())
        if context.cancellation_checker() is not False:
            raise ValueError('owner_schedules_unavailable')
        with context.messages.trusted_local_owner_claim_transaction(context.claim_receipt, context.task) as conn:
            return review(conn, context.task.user, context.messages._owner_schedule_clock())
    if (arguments != {} or not isinstance(context.schedule_store, ScheduledTaskStore)
            or not context.task.user or context.cancellation_checker() is not False):
        raise ValueError('owner_schedules_unavailable')
    owner = context.task.user
    rows = (context.schedule_store.list_tasks(owner_user_id=owner, status='active', limit=MAX_SCHEDULES + 1)
            + context.schedule_store.list_tasks(owner_user_id=owner, status='paused', limit=MAX_SCHEDULES + 1))
    owner_store = getattr(context, 'owner_schedule_store', None)
    owner_ids = set()
    owner_execution_states = {}
    completions = {}
    if isinstance(owner_store, ScheduledTaskStore):
        from .owner_schedule_recovery import list_schedule_attention
        with owner_store._connect() as conn:
            table = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_owner_schedule_origins'").fetchone()
            if table:
                owner_ids = {row[0] for row in conn.execute('SELECT scheduled_task_id FROM v2_owner_schedule_origins WHERE owner_id=?', (owner,))}
            if conn.execute("SELECT 1 FROM sqlite_master WHERE name='v2_owner_schedule_completions'").fetchone():
                for schedule_id, day in conn.execute('''SELECT schedule_id,completed_on
                        FROM v2_owner_schedule_completions WHERE owner_id=? ORDER BY completed_on''', (owner,)):
                    completions.setdefault(schedule_id, []).append(day)
        owner_rows = (owner_store.list_tasks(owner_user_id=owner, status='active', limit=MAX_SCHEDULES + 1)
                      + owner_store.list_tasks(owner_user_id=owner, status='paused', limit=MAX_SCHEDULES + 1)
                      + owner_store.list_tasks(owner_user_id=owner, status='failed', limit=MAX_SCHEDULES + 1))
        # Keep the log discoverable independently of the life of the schedule.
        shown = {item.scheduled_task_id for item in owner_rows}
        for schedule_id in completions.keys() - shown:
            item = owner_store.get_task_for_owner(schedule_id, owner_user_id=owner)
            if item and item.status == 'cancelled':
                owner_rows.append(item)
        owner_execution_states = list_schedule_attention(owner_store, owner)
        rows = [row for row in rows if row.scheduled_task_id not in owner_ids]
        rows += [row for row in owner_rows if row.scheduled_task_id in owner_ids]
    if context.task.user != owner or context.cancellation_checker() is not False:
        raise ValueError('owner_schedules_unavailable')
    reminder_store = owner_store if isinstance(owner_store, ScheduledTaskStore) else context.schedule_store
    with reminder_store._connect() as conn:
        table = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='owner_desktop_reminders'").fetchone()
        reminders = open_rows(conn, owner) if table else []
    if context.task.user != owner or context.cancellation_checker() is not False:
        raise ValueError('owner_schedules_unavailable')
    if len(rows) + len(reminders) > MAX_SCHEDULES:
        return {'status': 'too_many', 'legacy_scheduler_running': False, 'desktop_requires_open': True,
                'schedules': [], 'desktop_reminders': []}
    if any(row.owner_user_id != owner for row in rows):
        raise ValueError('owner_schedules_unavailable')
    rows.sort(key=lambda row: (row.next_run_at is None, row.next_run_at or '', row.scheduled_task_id))
    return {'status': 'complete', 'legacy_scheduler_running': False, 'desktop_requires_open': True,
        'desktop_reminders': reminders, 'schedules': [
        # A personal schedule read proves ownership, not current project access.
        {'status': 'protected', 'reason': 'project_access_required'} if row.project_id else
        {'id': row.scheduled_task_id, 'name': row.name, 'description': row.description,
         'prompt': row.prompt, 'project_id': row.project_id, 'schedule': schedule_summary(row.schedule),
         'timezone': row.timezone, 'next_run_at': row.next_run_at, 'status': row.status,
         **({'recurrence': 'daily', 'first_run_at': row.schedule['dtstart'],
             'reported_completions': completions.get(row.scheduled_task_id, [])}
            if row.scheduled_task_id in owner_ids and row.schedule.get('rrule') == 'FREQ=DAILY' else {}),
         **({'execution': 'owner_worker', 'execution_state': owner_execution_states.get(row.scheduled_task_id, 'uncertain')}
            if row.scheduled_task_id in owner_ids else {})}
        for row in rows]}


def valid_schedules_observation(actor, arguments, observation, *, context):
    """Re-read actor-scoped records before projection, recovery and delivery."""
    try:
        return (isinstance(actor, str) and bool(actor) and context.task.user == actor
                and isinstance(observation, dict)
                and observation == execute_owner_schedules(arguments, context=context))
    except Exception:
        return False


def build_owner_schedules_tool_definition():
    schema = schedule_arguments(desktop=True, telegram=True)
    return ToolDefinition(descriptor=ToolDescriptor(tool_id=OWNER_SCHEDULES_TOOL_ID, name='owner_schedules',
        kind=ToolKind.NATIVE, description='List the owner’s new scheduled tasks, active or paused older schedules, retained completion logs and Desktop reminders. '
        'An uncertain execution proves neither an effect nor a need to alert the owner. '
        'The legacy scheduler no longer runs; new Desktop reminders appear only while Desktop is open. More than 100 records are unavailable; '
        'this tool cannot create or change schedules.', argument_schema=schema,
        capabilities=('scheduling',), read_only=True), callable=execute_owner_schedules,
        argument_schema=schema, accepts_context=True)
