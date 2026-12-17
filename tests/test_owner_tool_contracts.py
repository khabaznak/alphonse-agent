"""Check Planner arguments against the owner contracts before any dispatch."""
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from jsonschema import Draft202012Validator

from alphonse.agent_v2.core.intelligence.simple_loop import (
    owner_gmail, owner_monitor, owner_outlook, owner_reminder_create, owner_schedule_create,
)
from alphonse.agent_v2.core.tools.registry.native.web import WEB_SEARCH_ARGUMENT_SCHEMA


def validator(schema):
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


@pytest.mark.parametrize('telegram', [False, True])
def test_schedule_defaults_to_creation_and_separates_cancellation(telegram):
    schema = validator(owner_schedule_create.owner_schedule_schema(telegram=telegram))
    create = {'request_quote': 'Check the card tomorrow.', 'run_at': '2030-01-01T10:00:00Z'}
    cancel = {'operation': 'cancel', 'scheduled_task_id': 'abc', 'request_quote': 'Cancel the check.'}
    reminder = {'message': 'Check the card.'}
    for args in (create, dict(create, operation='create'), cancel):
        schema.validate(args)
    assert schema.is_valid(dict(create, reminder=reminder)) == telegram
    for args in ({'request_quote': 'Check the card tomorrow.'}, dict(create, scheduled_task_id='abc'),
                 dict(create, operation='cancel'), dict(cancel, run_at=create['run_at']),
                 dict(cancel, scheduled_task_id=''), dict(cancel, reminder=reminder)):
        assert not schema.is_valid(args)


def test_persisted_telegram_reminders_still_accept_legacy_confirmation():
    reminder = {'message': 'Check the card.', 'confirmation': 'Reminder set for {date} at {time}.'}
    assert owner_schedule_create.telegram_reminder_arguments({'reminder': reminder}) == reminder
    with pytest.raises(ValueError, match='telegram_reminder_arguments_invalid'):
        owner_schedule_create.telegram_reminder_arguments({'reminder': dict(reminder, confirmation='{date}')})


def test_monitor_requires_start_arguments_and_limits_resume_to_snooze():
    schema = validator(owner_monitor.build_monitor_tool_definition().argument_schema)
    start = dict(operation='start', query='B-271', source='gmail_inbox',
                 acceptance_criterion='Check whether B-271 has arrived.', language='fr-CA')
    snooze = dict(operation='snooze', resume_at='2030-01-01T10:00:00Z')
    for args in (start, snooze, dict(operation='answer'), dict(operation='dismiss'), dict(operation='cancel')):
        schema.validate(args)
        owner_monitor.normalize_monitor_action(args, goal='Check B-271', bound_id='selected',
                                               now=datetime(2029, 1, 1, tzinfo=timezone.utc))
    for field in start:
        assert not schema.is_valid({k: v for k, v in start.items() if k != field})
    for args in (dict(start, resume_at=snooze['resume_at']), dict(start, language='invalid tag'),
                 dict(snooze, source='gmail_inbox'), dict(operation='snooze'), dict(snooze, operation='dismiss')):
        assert not schema.is_valid(args)


@pytest.mark.parametrize('factory,source,other', [
    (owner_gmail.build_owner_gmail_tool_definition, 'gmail_inbox', 'outlook_inbox'),
    (owner_outlook.build_owner_outlook_tool_definition, 'outlook_inbox', 'gmail_inbox'),
])
def test_inbox_continuation_excludes_current_source(factory, source, other):
    schema = validator(factory().argument_schema)
    schema.validate({})
    schema.validate({'independent_checks': [other, 'enabled_integrations']})
    for checks in ([source], [other, source], [other, other]):
        assert not schema.is_valid({'independent_checks': checks})


def test_desktop_reminder_horizon_matches_runtime():
    schema = validator(owner_reminder_create.build_owner_reminder_create_tool_definition().argument_schema)
    assert '366 days' in schema.schema['properties']['due_at']['description']
    task = SimpleNamespace(goal='Remind me to check the card.')
    args = dict(request_quote=task.goal, message='Check the card.', due_at='2029-01-01T00:00:00Z')
    schema.validate(args)
    kwargs = dict(timezone_name='UTC', observed_at='2028-01-01T00:00:00Z')
    owner_reminder_create.validate_reminder_request(task, args, **kwargs)
    with pytest.raises(ValueError, match='owner_reminder_time_invalid'):
        owner_reminder_create.validate_reminder_request(task, dict(args, due_at='2029-01-01T00:00:01Z'), **kwargs)


def test_untranslated_receipt_uses_only_verified_local_time_and_escaped_work():
    receipt = owner_schedule_create.format_linked_schedule_confirmation(
        '確認 [B-271]', '2030-01-01T21:00:12.345+00:00', 'Asia/Tokyo', 'ja-JP')
    assert receipt == '📅 ✓ 2030-01-02 06:00:12.345 (Asia/Tokyo)\n\n確認 \\[B-271\\]'


def test_web_search_limits_match_execution_range():
    schema = validator(WEB_SEARCH_ARGUMENT_SCHEMA)
    for n in (0, 1, 20, 21):
        assert schema.is_valid({'query': 'pantry', 'limit': n}) == (1 <= n <= 20)
