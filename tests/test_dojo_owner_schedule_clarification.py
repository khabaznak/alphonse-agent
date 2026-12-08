"""Exercise clarified owner scheduling and the actual due-stage transaction."""
from datetime import datetime, timedelta, timezone
import json
from zoneinfo import ZoneInfo

import pytest

from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_origin import stage_due_occurrence_locked
from alphonse.agent_v2.core.intelligence.simple_loop.task_budget import TaskBudget
from alphonse.agent_v2.evaluation.dojo_failure_diagnosis import _wait
from test_dojo_evidence_scoped_recovery import run_fixture, tool


PHRASES = {
    'en': {
        'goal': 'Schedule a one-time check of the fictional pantry stock.',
        'question': 'Which date and time should I use for the pantry stock check?',
        'short': 'At {due}.',
        'natural': 'Tomorrow at nine in the morning.',
        'full': 'At {due}, schedule a one-time check of the fictional pantry stock.',
    },
    'es': {
        'goal': 'Programa una comprobación única del inventario ficticio.',
        'question': '¿Qué fecha y hora uso para la comprobación del inventario?',
        'short': 'A las {due}.',
        'natural': 'Mañana a las nueve de la mañana.',
        'full': 'A las {due}, programa una comprobación única del inventario ficticio.',
    },
}
SCHEDULE_TOOL = 'native.scheduled_task'


def supplied_time():
    return (datetime.now(timezone.utc) + timedelta(hours=7)).astimezone(
        timezone(timedelta(hours=-6))).replace(microsecond=0)


@pytest.mark.parametrize('locale', ['en', 'es'])
@pytest.mark.parametrize('reply_mode', ['full', 'short', 'natural'])
def test_reviewed_question_plus_targeted_time_preserves_executable_task(tmp_path, monkeypatch, locale, reply_mode):
    words = PHRASES[locale]
    due = supplied_time()
    owner_zone = ZoneInfo('America/Mexico_City' if locale == 'es' else 'UTC')
    if reply_mode == 'natural':
        due = (datetime.now(owner_zone) + timedelta(days=1)).replace(hour=9, minute=0, second=0, microsecond=0)
    utc_due = due.astimezone(timezone.utc)
    original = words['goal']
    reply = words[reply_mode].format(due=due.isoformat())
    question = words['question']
    plan = [
        {'kind': 'question', 'tool_id': None, 'arguments': None, 'text': question},
        {'supported': True},
        tool(SCHEDULE_TOOL, request_quote=reply, run_at=due.isoformat()),
        {'supported': True},
    ]
    if reply_mode != 'natural':
        plan.insert(0, tool(SCHEDULE_TOOL, request_quote=original, run_at='fixture-time-not-supplied'))

    def inspect(client, daemon, owner, message, raw):
        questions = client.request('experimental_owner_questions')['questions']
        matched, = [item for item in questions if item['message_id'] == message]
        assert matched['question'] == question
        assert daemon.runtime.owner_schedule_store.list_tasks(owner_user_id=owner) == []
        assert TaskBudget.from_dict(raw['metadata']['single_loop_checkpoint']['budget']).usage()['charged']['actions'] == 0
        with pytest.raises(RuntimeError, match='owner_question_context_unavailable'):
            client.request('experimental_owner_ingress', prompt=reply, reply_to_message_id='a' * 32)
        target = client.request('experimental_owner_ingress', prompt=reply, reply_to_message_id=message)['message_id']
        assert target != message
        ready = _wait(client, target, 10)
        assert ready['status'] == 'ready', ready
        draft = client.request('experimental_owner_take_draft', message_id=target)
        assert draft['kind'] == 'answer'
        assert client.request('experimental_owner_ack_draft', message_id=target,
                              acknowledgement_token=draft['acknowledgement_token'])['status'] == 'client_acknowledged'
        rows = daemon.runtime.owner_schedule_store.list_tasks(owner_user_id=owner)
        record, = rows
        current_budget = TaskBudget.from_dict(checkpoint_for(daemon, target)['budget'])
        assert current_budget.usage()['charged'] == {
            'actions': 2, 'model_calls': 2, 'input_tokens': 200, 'output_tokens': 40,
        }
        assert record.next_run_at == utc_due.isoformat()
        assert record.prompt == original
        checked = client.request('desktop_conversation_history', user=owner, include_private_cards=True)
        assert checked['private_cards_checked'] is True
        assert sum(row['role'] == 'assistant' and row['content'] == question for row in checked['messages']) == 1
        assert sum(row['id'] == 'owner:' + target for row in checked['messages']) == 1
        queue = daemon.runtime.queue
        # Use the actual due-occurrence staging function. Roll back before the
        # running disposable daemon can claim the occurrence. No provider or task runs here.
        with queue._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            try:
                occurrence = stage_due_occurrence_locked(conn, record.scheduled_task_id, now=utc_due)
                prompt, = conn.execute('SELECT prompt FROM v2_inbound_messages WHERE message_id=?', (occurrence,)).fetchone()
                staged_body = prompt.split('Original request:\n', 1)[1]
                assert staged_body == original
                assert f'The owner confirmed the run time as {utc_due.isoformat()}.' in prompt
                assert stage_due_occurrence_locked(conn, record.scheduled_task_id, now=utc_due) == occurrence
                assert conn.execute('SELECT COUNT(*) FROM v2_owner_schedule_occurrences WHERE schedule_id=?',
                                    (record.scheduled_task_id,)).fetchone()[0] == 1
            finally:
                conn.rollback()

        if reply_mode == 'short':
            # Revocation and stale acknowledgment are rechecked at due time.
            with queue._connect() as conn:
                conn.execute('BEGIN IMMEDIATE')
                conn.execute('UPDATE v2_conversation_events SET content=? WHERE source_message_id=?',
                             ('Changed question', 'outbound:owner:' + message))
                with pytest.raises(ValueError, match='owner_schedule_origin_unavailable'):
                    stage_due_occurrence_locked(conn, record.scheduled_task_id, now=utc_due)
                conn.rollback()
            with queue._connect() as conn:
                conn.execute('BEGIN IMMEDIATE')
                conn.execute('DELETE FROM v2_owner_schedule_clarifications WHERE scheduled_task_id=?',
                             (record.scheduled_task_id,))
                with pytest.raises(ValueError, match='owner_schedule_origin_unavailable'):
                    stage_due_occurrence_locked(conn, record.scheduled_task_id, now=utc_due)
                conn.rollback()

        if locale == 'en' and reply_mode == 'full':
            assert client.request('experimental_owner_cancel_schedule', scheduled_task_id=record.scheduled_task_id) == {
                'scheduled_task_id': record.scheduled_task_id, 'status': 'cancelled', 'execution_may_have_started': False,
            }
            with queue._connect() as conn:
                conn.execute('BEGIN IMMEDIATE')
                with pytest.raises(ValueError, match='owner_schedule_origin_unavailable'):
                    stage_due_occurrence_locked(conn, record.scheduled_task_id, now=utc_due)
                conn.rollback()
    status, log, draft, ack, calls, dispatches, checkpoint, schedules = run_fixture(
        tmp_path, monkeypatch, goal=original, plan=plan, inspect=inspect, owner_timezone=owner_zone.key)
    assert draft['kind'] == 'question' and ack == 'client_acknowledged'
    if reply_mode != 'natural':
        assert 'owner has not already supplied' in calls[2]
    assert all(value in calls[-1] for value in (original, question, reply, utc_due.isoformat()))
    if reply_mode == 'natural':
        context = json.loads(calls[-1].split('\n\n')[-1])
        received = datetime.fromisoformat(context['reply_received_local_time'])
        assert context['owner_timezone'] == owner_zone.key
        assert received.utcoffset() == received.astimezone(owner_zone).utcoffset()
        due_date = utc_due.astimezone(owner_zone).date()
        assert received.date() + timedelta(days=1) == due_date
        assert utc_due.astimezone(owner_zone).hour == 9
        planner_prompt = calls[-2]
        assert '"timing_reference_for_linked_schedule"' in planner_prompt
        assert f'"next_local_calendar_date": "{due_date.isoformat()}"' in planner_prompt
        assert f'"owner_timezone": "{owner_zone.key}"' in planner_prompt
    assert not dispatches and len(schedules) == 1


def checkpoint_for(daemon, message_id):
    with daemon.runtime.queue._connect() as conn:
        payload, = conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?',
                                (message_id,)).fetchone()
    return json.loads(payload)['metadata']['single_loop_checkpoint']


@pytest.mark.parametrize('case', [
    'generic', 'changed_task', 'different_instant', 'ambiguous_time', 'ambiguous_fold',
    'timezone_changed', 'stale', 'cancelled', 'duplicate',
])
def test_a_linked_reply_cannot_broaden_replay_or_commit_after_losing_authority(tmp_path, monkeypatch, case):
    words = PHRASES['en']
    due = supplied_time()
    original = words['goal'] if case != 'generic' else 'Tell me something about the fictional pantry.'
    question = words['question'] if case != 'generic' else 'Which fictional pantry do you mean?'
    reply = words['short'].format(due=due.isoformat())
    if case == 'changed_task':
        reply = f'At {due.isoformat()}, check the fictional thermostat instead.'
    if case == 'ambiguous_time':
        reply = 'Sometime tomorrow.'
    owner_zone = 'America/New_York' if case == 'ambiguous_fold' else 'UTC'
    if case == 'ambiguous_fold':
        zone = ZoneInfo(owner_zone)
        now = datetime.now(zone)
        for year in (now.year, now.year + 1):
            november = datetime(year, 11, 1, 1, 30, tzinfo=zone)
            due = november + timedelta(days=(6 - november.weekday()) % 7)
            if due > now:
                break
        reply = f'On November {due.day}, {due.year}, at 1:30 in the morning.'
    if case == 'timezone_changed':
        due = (datetime.now(timezone.utc) + timedelta(days=1)).replace(hour=9, minute=0, second=0, microsecond=0)
        reply = words['natural']
    proposal = tool(SCHEDULE_TOOL, request_quote=reply, run_at=(
        due + timedelta(minutes=15) if case == 'different_instant' else due).isoformat())
    initial = [{'kind': 'question', 'tool_id': None, 'arguments': None, 'text': question}, {'supported': True}]
    if case != 'generic':
        initial.insert(0, tool(SCHEDULE_TOOL, request_quote=original, run_at='fixture-time-not-supplied'))
    if case in {'stale', 'timezone_changed', 'cancelled', 'duplicate'}:
        decisions = initial + [proposal, {'supported': True}]
    elif case in {'generic', 'changed_task', 'ambiguous_time'}:
        decisions = initial + [proposal, {'supported': False}, proposal, proposal]
    else:
        decisions = initial + [proposal, proposal, proposal]
    if case in {'duplicate', 'timezone_changed'}:
        decisions += [proposal, proposal, proposal]
    handles = {}
    stop_results = []

    class Plan(list):
        def __getitem__(self, index):
            if index == len(initial) + 1 and case == 'stale':
                with handles['daemon'].runtime.queue._connect() as conn:
                    conn.execute('UPDATE v2_conversation_events SET content=? WHERE source_message_id=?',
                                 ('Replaced question', 'outbound:owner:' + handles['prior']))
            if index == len(initial) + 1 and case == 'timezone_changed':
                handles['daemon'].runtime.user_store.set_timezone('America/Mexico_City', handles['owner'])
            if index == len(initial) + 1 and case == 'cancelled':
                stop_results.append(handles['client'].trigger_killswitch(actor_user_id=handles['owner']))
            return super().__getitem__(index)

    def inspect(client, daemon, owner, prior, raw):
        handles.update(client=client, daemon=daemon, owner=owner, prior=prior)
        target = client.request('experimental_owner_ingress', prompt=reply, reply_to_message_id=prior)['message_id']
        status = _wait(client, target, 10)
        if case == 'duplicate':
            assert status['status'] == 'ready'
            confirmation = client.request('experimental_owner_take_draft', message_id=target)
            assert client.request('experimental_owner_ack_draft', message_id=target,
                                  acknowledgement_token=confirmation['acknowledgement_token'])['status'] == 'client_acknowledged'
            target = client.request('experimental_owner_ingress', prompt=reply, reply_to_message_id=prior)['message_id']
            status = _wait(client, target, 10)
        assert status['status'] == 'failed'
        if case == 'cancelled':
            assert status['failure_code'] == 'cancel_requested' and len(stop_results) == 1
        checkpoint = checkpoint_for(daemon, target)
        assert TaskBudget.from_dict(checkpoint['budget']).usage()['charged']['actions'] == 0
        reasons = {item['reason'] for item in checkpoint['state'].get('action_rejections', {}).values()}
        if case in {'generic', 'changed_task', 'ambiguous_time'}:
            assert 'owner_schedule_clarification_unverified' in reasons
        if case == 'timezone_changed':
            assert status['failure_code'] == 'source_changed'
        if case in {'different_instant', 'ambiguous_fold'}:
            assert 'owner_schedule_time' in reasons
        if case == 'duplicate':
            assert 'owner_schedule_clarification_already_used' in reasons
        assert len(daemon.runtime.owner_schedule_store.list_tasks(owner_user_id=owner)) == (case == 'duplicate')

    status, log, draft, ack, calls, dispatches, checkpoint, schedules = run_fixture(
        tmp_path, monkeypatch, goal=original, plan=Plan(decisions), inspect=inspect, owner_timezone=owner_zone)
    assert draft['kind'] == 'question' and ack == 'client_acknowledged'
    assert not dispatches
    scope_reviews = [call for call in calls if 'Verify that the original owner message' in call]
    assert len(scope_reviews) == (0 if case in {'different_instant', 'ambiguous_fold'} else 1)
    assert len(schedules) == (case == 'duplicate')
