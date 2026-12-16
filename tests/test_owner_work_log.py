"""The public activity projection shows verified receipts without exposing raw tool content."""
import json
import sqlite3
from datetime import datetime, timedelta, timezone
import pytest

from alphonse.agent_v2.core.intelligence.simple_loop.owner_work_log import (
    _active_claim, _activity, _claim_matches_marker, _events,
)
from alphonse.agent_v2.core.intelligence.simple_loop.owner_atomic_checkpoint import observation_digest, _decision_digest
from alphonse.agent_v2.core.intelligence.simple_loop.candidate_decision_policy import normalize_action
from alphonse.agent_v2.core.messages.claim_fence import ClaimReceipt
from alphonse.agent_v2.core.messages.experimental_claim_checkpoint import _claim_digest


@pytest.fixture
def work_log_connection():
    connection = sqlite3.connect(':memory:')
    try:
        yield connection
    finally:
        connection.close()


def test_sanitized_observations_preserve_order_and_unknown_effects(work_log_connection):
    observations = {
        'one': {'actor': 'owner', 'tool_id': 'native.web_search', 'arguments': {'query': 'PRIVATE QUERY'},
                'web_observation': {'result_count': 0, 'secret': 'PRIVATE RESULT'}},
        'two': {'actor': 'owner', 'tool_id': 'native.bash', 'arguments': {'command': 'PRIVATE COMMAND'},
                'host_bash_observation': {'stdout': 'PRIVATE OUTPUT', 'effect_status': 'unverified'}},
    }
    projected = _events(work_log_connection, 'owner', ['one', 'two'], observations,
                        {'kind': 'tool', 'tool_id': 'native.web_fetch', 'arguments': {'url': 'PRIVATE URL'}})
    assert projected == [
        {'label': 'Searched the web', 'outcome': 'No results returned'},
        {'label': 'Local command', 'outcome': 'Command returned; effects are unconfirmed'},
        {'label': 'Tool action', 'outcome': 'Reserved; execution or effects are unconfirmed'},
    ]
    assert 'PRIVATE' not in json.dumps(projected)


def test_configuration_receipt_reports_a_local_read_even_for_audit_inventory(work_log_connection):
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_integration_inventory import INVENTORY_TOOL_ID

    inventory = {'status': 'complete', 'connections': [{'name': 'PRIVATE CONNECTION', 'ref': 'PRIVATE REFERENCE'}]}
    binding = {'actor': 'owner', 'tool_id': INVENTORY_TOOL_ID, 'arguments': {'include_health_checks': True},
               'inventory_observation': inventory, 'observation_sha256': observation_digest(inventory)}
    event, = _events(work_log_connection, 'owner', ['config'], {'config': binding}, None)
    assert event == {'label': 'Read enabled integration settings',
                     'outcome': 'Configuration read. Provider health requires a separate check'}

    binding['observation_sha256'] = 'changed'
    event, = _events(work_log_connection, 'owner', ['config'], {'config': binding}, None)
    assert event['outcome'] == 'Settings read could not be verified'


def test_failure_explanations_keep_provider_scope_out(work_log_connection):
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail_search import OWNER_GMAIL_SEARCH_TOOL_ID
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_work_log import failure_activity_locked

    evidence = {'status': 'complete', 'authority': {'grant_id': 'PRIVATE GRANT', 'resource': 'Label_12',
                                                    'label_name': 'PRIVATE LABEL'}}
    bindings = {'mail': {'actor': 'owner', 'tool_id': OWNER_GMAIL_SEARCH_TOOL_ID,
                         'gmail_search_observation': evidence, 'observation_sha256': observation_digest(evidence)}}
    metadata = {'owner_read_observations': bindings,
                'owner_read_pending_action': {'kind': 'tool', 'arguments': {'url': 'PRIVATE URL'}}}
    state = {'actor': 'owner', 'task_id': 'task', 'evidence_sources': ['mail']}
    assert 'gmail_label' in _events(work_log_connection, 'owner', ['mail'], bindings, None)[0]
    summary = failure_activity_locked(work_log_connection, 'owner', 'task', state, metadata)
    assert summary['recorded_activity'] == [
        {'label': 'Searched Gmail', 'outcome': 'Observation recorded'},
        {'label': 'Tool action', 'outcome': 'Reserved; execution or effects are unconfirmed'},
    ]
    assert 'PRIVATE' not in json.dumps(summary)
    assert failure_activity_locked(work_log_connection, 'another', 'task', state, metadata) == {
        'recorded_activity': 'unavailable',
    }


def test_foreign_observation_is_rejected(work_log_connection):
    with pytest.raises(ValueError, match='owner_work_log_unavailable'):
        _events(work_log_connection, 'owner', ['foreign'], {'foreign': {'actor': 'other', 'tool_id': 'native.search_memory'}}, None)


def test_gmail_work_log_projects_bound_labels_for_each_search(work_log_connection):
    def recorded(mail):
        return {'actor': 'owner', 'tool_id': 'native.owner_gmail_search',
                'arguments': {'query': 'PRIVATE QUERY', 'label': 'UNVERIFIED LABEL'},
                'gmail_search_observation': mail, 'observation_sha256': observation_digest(mail)}

    school = recorded({'status': 'partial', 'authority': {'grant_id': 'PRIVATE GRANT',
                       'resource': 'Label_42', 'label_name': 'Family/School'}, 'messages': ['PRIVATE MAIL']})
    observations = {
        'inbox': recorded({'status': 'complete', 'authority': {'grant_id': 'PRIVATE GRANT'}, 'messages': []}),
        'school': school,
    }
    refs = list(observations)
    events = _events(work_log_connection, 'owner', refs, observations, None)
    latest = _activity(work_log_connection, 'owner', refs, observations, None)['latest']
    assert [event['gmail_label'] for event in events] == ['Inbox', 'Family/School']
    assert latest['gmail_label'] == 'Family/School'
    assert all(secret not in json.dumps([events, latest]) for secret in ('PRIVATE', 'UNVERIFIED LABEL', 'Label_42'))

    observations['unavailable'] = recorded({'status': 'unavailable', 'reason': 'label_content_access_required'})
    assert 'gmail_label' not in _activity(work_log_connection, 'owner', ['unavailable'], observations, None)['latest']
    assert 'gmail_label' not in _events(work_log_connection, 'owner', ['unavailable'], observations, None)[0]
    school['observation_sha256'] = 'incorrect'
    assert 'gmail_label' not in _activity(work_log_connection, 'owner', ['school'], observations, None)['latest']
    assert 'gmail_label' not in _events(work_log_connection, 'owner', ['school'], observations, None)[0]


def test_shell_outcomes_do_not_imply_verified_effects(work_log_connection):
    observations = {
        'timeout': {'actor': 'owner', 'tool_id': 'native.bash', 'host_bash_observation': {'timed_out': True}},
        'failure': {'actor': 'owner', 'tool_id': 'native.bash', 'host_bash_observation': {'exit_code': 1}},
    }
    events = _events(work_log_connection, 'owner', ['timeout', 'failure'], observations, None)
    assert events[0]['outcome'] == 'Command timed out; effects are unconfirmed'
    assert events[1]['outcome'] == 'Command returned exit code 1; effects are unconfirmed'


def test_activity_counts_recorded_actions_without_exposing_or_interpreting_content(work_log_connection):
    observations = {
        'first': {'actor': 'owner', 'tool_id': 'native.bash',
                  'arguments': {'command': 'PRIVATE COMMAND'},
                  'host_bash_observation': {'exit_code': 1, 'stdout': 'PRIVATE OUTPUT'}},
        'second': {'actor': 'owner', 'tool_id': 'native.bash',
                   'host_bash_observation': {'exit_code': 0, 'effect_status': 'verified'}},
    }
    activity = _activity(work_log_connection, 'owner', ['first', 'second'], observations,
                         {'kind': 'tool', 'arguments': {'url': 'PRIVATE URL'}})
    assert activity == {
        'recorded_action_count': 2,
        'unconfirmed_effect_count': 2,
        'pending_tool': True,
        'pending_intent': None,
        'outcome_counts': [
            {'tool_kind': 'local_command', 'outcome': 'exit_nonzero', 'count': 1},
            {'tool_kind': 'local_command', 'outcome': 'exit_zero', 'count': 1},
        ],
        'latest': {'tool_kind': 'local_command', 'outcome': 'exit_zero', 'effects': 'unconfirmed'},
    }
    assert 'PRIVATE' not in json.dumps(activity)


def test_activity_pending_is_not_a_recorded_observation(work_log_connection):
    activity = _activity(work_log_connection, 'owner', [], {}, {'kind': 'tool', 'tool_id': 'native.web_search'})
    assert activity == {'recorded_action_count': 0, 'unconfirmed_effect_count': 0,
                        'pending_tool': True, 'pending_intent': None, 'outcome_counts': [], 'latest': None}


def test_activity_rejects_foreign_observation_and_does_not_treat_boolean_as_result_count(work_log_connection):
    with pytest.raises(ValueError, match='owner_work_log_unavailable'):
        _activity(work_log_connection, 'owner', ['x'], {'x': {'actor': 'other', 'tool_id': 'native.bash'}}, None)
    observation = {'actor': 'owner', 'tool_id': 'native.web_search',
                   'web_observation': {'result_count': False}}
    assert _activity(work_log_connection, 'owner', ['x'], {'x': observation}, None)['latest']['outcome'] == 'recorded'


@pytest.mark.parametrize(('shell', 'expected'), [
    ({'timed_out': True, 'exit_code': 0}, 'timed_out'),
    ({'cancelled': True, 'exit_code': 0}, 'interrupted'),
    ({'exit_code': 1}, 'exit_nonzero'),
    ({'exit_code': False}, 'unknown'),
    ({'exit_code': 9999}, 'unknown'),
])
def test_activity_shell_status_is_observation_not_effect(shell, expected, work_log_connection):
    observation = {'actor': 'owner', 'tool_id': 'native.bash', 'host_bash_observation': shell}
    latest = _activity(work_log_connection, 'owner', ['x'], {'x': observation}, None)['latest']
    assert latest == {'tool_kind': 'local_command', 'outcome': expected, 'effects': 'unconfirmed'}


def test_activity_groups_prior_mixed_results_without_disclosing_details(work_log_connection):
    def command(**result):
        return {'actor': 'owner', 'tool_id': 'native.bash',
                'arguments': {'command': 'PRIVATE COMMAND'}, 'host_bash_observation': result}
    observations = {
        'a': command(exit_code=1, stdout='PRIVATE OUTPUT'),
        'b': command(exit_code=1),
        'c': command(exit_code=0),
        'd': command(timed_out=True),
        'e': command(cancelled=True),
        'f': command(exit_code=False),
        'g': {'actor': 'owner', 'tool_id': 'native.search_memory'},
        'h': command(exit_code=0),
    }
    refs = list(observations)
    activity = _activity(work_log_connection, 'owner', refs, observations, {'kind': 'tool'})
    assert activity['outcome_counts'] == [
        {'tool_kind': 'local_command', 'outcome': 'exit_nonzero', 'count': 2},
        {'tool_kind': 'local_command', 'outcome': 'exit_zero', 'count': 2},
        {'tool_kind': 'local_command', 'outcome': 'timed_out', 'count': 1},
        {'tool_kind': 'local_command', 'outcome': 'interrupted', 'count': 1},
        {'tool_kind': 'local_command', 'outcome': 'unknown', 'count': 1},
        {'tool_kind': 'conversation_search', 'outcome': 'recorded', 'count': 1},
    ]
    assert activity['latest'] == {'tool_kind': 'local_command', 'outcome': 'exit_zero',
                                  'effects': 'unconfirmed'}
    assert activity['recorded_action_count'] == 8 and activity['unconfirmed_effect_count'] == 7
    assert 'PRIVATE' not in json.dumps(activity)
    assert [event['outcome'] for event in _events(work_log_connection, 'owner', refs, observations, None)][:3] == [
        'Command returned exit code 1; effects are unconfirmed',
        'Command returned exit code 1; effects are unconfirmed',
        'Command returned exit code 0; effects are unconfirmed',
    ]


@pytest.mark.parametrize(('tool', 'code', 'kind', 'detail'), [
    ('native.web_search', 'searxng_timeout', 'web_search', 'timeout'),
    ('native.web_search', 'searxng_http_error', 'web_search', 'http_error'),
    ('native.web_search', 'searxng_invalid_json', 'web_search', 'invalid_response'),
    ('native.web_fetch', 'web_fetch_timeout', 'web_source', 'timeout'),
    ('native.web_fetch', 'web_fetch_http_error', 'web_source', 'http_error'),
    ('native.web_fetch', 'web_fetch_unresolvable_host', 'web_source', 'unresolvable_host'),
    ('native.web_fetch', 'web_fetch_output_too_large', 'web_source', 'output_too_large'),
    ('native.web_fetch', 'web_fetch_output_invalid', 'web_source', 'invalid_response'),
])
def test_activity_exposes_only_bound_native_web_failure_details(tool, code, kind, detail, work_log_connection):
    web = {'status': 'failed', 'tool_id': tool, 'error_code': code}
    item = {'actor': 'owner', 'tool_id': tool, 'web_observation': web,
            'observation_sha256': observation_digest(web), 'arguments': {'query': 'PRIVATE QUERY'}}
    latest = _activity(work_log_connection, 'owner', ['x'], {'x': item}, None)['latest']
    assert latest == {'tool_kind': kind, 'outcome': 'source_failed',
                      'effects': 'not_reported', 'detail': detail}
    assert 'PRIVATE' not in json.dumps(latest)
    item['observation_sha256'] = 'incorrect'
    assert 'detail' not in _activity(work_log_connection, 'owner', ['x'], {'x': item}, None)['latest']


def test_activity_does_not_publish_unrecognized_web_error(work_log_connection):
    web = {'status': 'failed', 'tool_id': 'native.web_fetch', 'error_code': 'PRIVATE ERROR'}
    item = {'actor': 'owner', 'tool_id': 'native.web_fetch', 'web_observation': web,
            'observation_sha256': observation_digest(web)}
    assert 'detail' not in _activity(work_log_connection, 'owner', ['x'], {'x': item}, None)['latest']


def test_pending_intent_requires_live_matching_actor_and_reservation(work_log_connection):
    digest = 'a' * 64
    pending = {'kind': 'tool', 'reservation_id': 'r', 'tool_id': 'native.bash', 'claim_digest': digest,
               'arguments': {'command': 'sensitive'}}
    state = {'status': 'running', 'inflight': 'r'}
    decision = {'kind': 'tool', 'tool_id': 'native.bash', 'arguments': pending['arguments'],
                'text': None, 'activity_intent': 'check_state'}
    selected_digest = _decision_digest(decision)
    marker = {'schema_version': 1, 'actor': 'owner', 'task_id': 'task', 'reservation_id': 'r',
              'tool_id': 'native.bash', 'claim_digest': digest, 'decision_sha256': selected_digest,
              'projection_sha256': digest, 'intent': 'check_state', 'usage': None,
              'selection': {'reservation_id': 'm', 'claim_digest': digest, 'decision_sha256': selected_digest,
                            'projection_sha256': digest}}
    def project(m, s=state, p=pending):
        return _activity(work_log_connection, 'owner', [], {}, p, task_id='task', state=s, intent_marker=m)['pending_intent']
    assert project(marker) == 'check_state'
    for change in ({'actor': 'other'}, {'reservation_id': 'old'}, {'claim_digest': 'b' * 64},
                   {'intent': 'PRIVATE SOURCE TEXT'}, {'intent': 'make_change'},
                   {'decision_sha256': 'b' * 64}, {'projection_sha256': 'b' * 64},
                   {'schema_version': True}, {'extra': 'PRIVATE'}):
        assert project({**marker, **change}) is None
    usage = {'input_tokens': 10, 'output_tokens': None}
    usage_digest = _decision_digest({**decision, 'usage': usage})
    with_usage = {**marker, 'usage': usage, 'decision_sha256': usage_digest,
                  'selection': {**marker['selection'], 'decision_sha256': usage_digest}}
    assert project(with_usage) == 'check_state'
    assert project({**with_usage, 'usage': {'input_tokens': 11, 'output_tokens': None}}) is None
    assert project(marker, {'status': 'blocked', 'inflight': 'r'}) is None
    assert project(marker, {'status': 'running', 'inflight': 'new'}) is None
    assert project(marker, state, None) is None


def test_action_intent_rejects_untrusted_text_and_preserves_legacy_actions():
    legacy = {'kind': 'tool', 'tool_id': 'native.bash', 'arguments': {'command': 'x'}, 'text': None}
    assert normalize_action(legacy, frozenset({'native.bash'})) == legacy
    chosen = {**legacy, 'activity_intent': 'check_state'}
    assert normalize_action(chosen, frozenset({'native.bash'})) == chosen
    assert normalize_action({**legacy, 'activity_intent': 'PRIVATE INJECTED SOURCE'},
                            frozenset({'native.bash'})) == {'kind': 'invalid'}
    assert normalize_action({'kind': 'answer', 'tool_id': None, 'arguments': None,
                             'text': 'Answer', 'activity_intent': 'make_change'}, frozenset()) == {'kind': 'invalid'}


def test_intent_requires_current_unexpired_claim_and_owner():
    conn = sqlite3.connect(':memory:')
    conn.row_factory = sqlite3.Row
    conn.execute('''CREATE TABLE v2_inbound_messages (message_id TEXT, user_id TEXT, status TEXT,
                    lease_owner TEXT, claim_generation TEXT, lease_expires_at TEXT)''')
    claim = ClaimReceipt('task', 'owner', 'worker', 'a' * 32)
    marker = {'claim_digest': _claim_digest(claim)}
    future = (datetime.now(timezone.utc) + timedelta(minutes=1)).isoformat()
    conn.execute('INSERT INTO v2_inbound_messages VALUES (?,?,?,?,?,?)',
                 ('task', 'owner', 'processing', 'worker', 'a' * 32, future))
    assert _claim_matches_marker(_active_claim(conn, 'task', 'owner'), marker)
    assert not _claim_matches_marker(_active_claim(conn, 'task', 'other'), marker)
    conn.execute('UPDATE v2_inbound_messages SET claim_generation=?', ('b' * 32,))
    assert not _claim_matches_marker(_active_claim(conn, 'task', 'owner'), marker)
    conn.execute('UPDATE v2_inbound_messages SET claim_generation=?,lease_expires_at=?',
                 ('a' * 32, (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()))
    assert not _claim_matches_marker(_active_claim(conn, 'task', 'owner'), marker)


def test_shell_outcomes_do_not_imply_verified_effects(work_log_connection):
    observations = {
        'timeout': {'actor': 'owner', 'tool_id': 'native.bash', 'host_bash_observation': {'timed_out': True}},
        'failure': {'actor': 'owner', 'tool_id': 'native.bash', 'host_bash_observation': {'exit_code': 1}},
    }
    events = _events(work_log_connection, 'owner', ['timeout', 'failure'], observations, None)
    assert events[0]['outcome'] == 'Command timed out; effects are unconfirmed'
    assert events[1]['outcome'] == 'Command returned exit code 1; effects are unconfirmed'


def test_reported_web_pending_is_a_bound_observation_separate_from_tool_reservation(work_log_connection):
    outcome = {'status': 'pending', 'reason': 'pending'}
    item = {'actor': 'owner', 'tool_id': 'native.web_fetch', 'arguments': {'url': 'PRIVATE URL'},
            'observation_sha256': observation_digest(outcome), 'tool_outcome': outcome}
    current = {'status': 'running'}
    observations = {'pending': item}
    activity = _activity(work_log_connection, 'owner', ['pending'], observations, None, state=current, live=True)
    assert activity['progress'] == 'source_pending'
    assert activity['latest']['outcome'] == 'source_pending'
    assert activity['pending_tool'] is False
    assert _events(work_log_connection, 'owner', ['pending'], observations, None) == [
        {'label': 'Web source check', 'outcome': 'Source reported a pending result'}]
    assert 'PRIVATE' not in json.dumps(activity)
    assert 'progress' not in _activity(work_log_connection, 'owner', ['pending'], observations, None, state=current)
    assert 'progress' not in _activity(work_log_connection, 'owner', ['pending'], observations, None,
                                       state={'status': 'completed'}, live=True)
    item['observation_sha256'] = 'wrong'
    assert 'progress' not in _activity(work_log_connection, 'owner', ['pending'], observations, None, state=current, live=True)


def test_unchanged_progress_requires_a_current_assessment_of_the_latest_bound_public_read(work_log_connection):
    web = {'result_count': 1}
    item = {'actor': 'owner', 'tool_id': 'native.web_search',
            'web_observation': web, 'observation_sha256': observation_digest(web)}
    observations = {'original': item, 'later': item}
    assessment = {'status': 'stagnant', 'basis': 'unchanged', 'reason': 'PRIVATE Study reasoning',
                  'evidence_refs': ['original'], 'criteria': []}
    study = {'input_key': 'a' * 64, 'condition_key': 'b' * 64,
             'assessment': assessment, 'invalid_output': False, 'source_digests': {'original': 'c' * 64}}
    state = {'status': 'running', 'study_assessment': study}
    activity = _activity(work_log_connection, 'owner', ['original'], observations, None, state=state, live=True)
    assert activity['progress'] == 'unchanged'
    assert 'PRIVATE' not in json.dumps(activity)
    assert 'progress' not in _activity(work_log_connection, 'owner', ['original', 'later'], observations, None, state=state, live=True)
    study['invalid_output'] = True
    assert 'progress' not in _activity(work_log_connection, 'owner', ['original'], observations, None, state=state, live=True)


@pytest.fixture
def saved_schedule(tmp_path, request):
    import os
    from types import SimpleNamespace

    from alphonse.agent_v2.conversations import SQLiteConversationStore
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_origin import create_schedule_origin_locked
    from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
    from alphonse.agent_v2.core.scheduled_tasks import ScheduledTaskStore
    from alphonse.agent_v2.users import V2UserStore

    daily = getattr(request, 'param', True)
    path = tmp_path / 'owner.sqlite'
    owner = V2UserStore(path).onboard(display_name='Synthetic owner', users_root=tmp_path / 'users').user_id
    SQLiteConversationStore(path)
    queue = SQLiteMessageQueue(path, experimental_claim_fencing=True)
    schedules = ScheduledTaskStore(str(path))
    goal = 'PRIVATE task text'
    message_id = queue.enqueue_trusted_local_owner(prompt=goal, peer_uid=os.getuid())
    task = SimpleNamespace(user=owner, message_id=message_id, goal=goal)
    now = datetime(2026, 12, 15, 20, tzinfo=timezone.utc)
    run_at = "2026-12-16T12:00:00+00:00"
    zone = 'America/Mexico_City'
    timing = (dict(schedule_kind='rrule', dtstart=run_at, rrule='FREQ=DAILY') if daily
              else dict(schedule_kind='once', run_at=run_at))
    with queue._connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        record = schedules.create_task(owner_user_id=owner, name=goal, prompt=goal, timezone_name=zone,
            **timing, delivery_mode='pdca', idempotency_key='owner-schedule:' + message_id, now=now, connection=conn)
        create_schedule_origin_locked(conn, task, record)
        args = {'operation': 'create', 'request_quote': goal, 'run_at': run_at}
        receipt = {'id': record.scheduled_task_id, 'prompt': goal, 'run_at': run_at}
        if daily:
            args['recurrence'] = 'daily'
            receipt.update(recurrence='daily', timezone=zone)
        item = {'tool_id': 'native.scheduled_task', 'actor': owner, 'arguments': args,
                'schedule_observation': receipt, 'observation_sha256': observation_digest(receipt)}
        yield conn, task, item, record, daily


@pytest.mark.parametrize("saved_schedule", [False, True], indirect=True)
def test_work_log_distinguishes_saved_timing_from_delivery_and_rechecks_origin(saved_schedule):
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_work_log import _schedule_change
    conn, task, item, record, daily = saved_schedule
    owner = task.user
    change = _schedule_change(conn, task, item)
    assert change == {'action': 'daily' if daily else 'once', 'run_at': record.next_run_at,
                      'timezone': record.timezone, 'status': 'active'}
    events = _events(conn, owner, ['save'], {'save': item}, None, schedule_changes={'save': change})
    assert events[0]['schedule_change'] == change
    assert task.goal not in json.dumps(events) and record.scheduled_task_id not in json.dumps(events)
    activity = _activity(conn, owner, ['save'], {'save': item}, None, schedule_changes={'save': change})
    assert activity['latest'] == {'tool_kind': 'schedule_change', 'outcome': change['action'], 'effects': 'verified'}
    assert _schedule_change(conn, task, dict(item, actor='another')) is None
    assert _schedule_change(conn, task, dict(item, observation_sha256='invalid')) is None
    conn.execute("UPDATE v2_scheduled_tasks SET status='cancelled', next_run_at=NULL")
    assert _schedule_change(conn, task, item) == {**change, 'status': 'cancelled'}
    conn.execute("UPDATE v2_scheduled_tasks SET prompt='replaced'")
    assert _schedule_change(conn, task, item) is None
    assert _activity(conn, owner, ['save'], {'save': item}, None)['unconfirmed_effect_count'] == 1
    invalid, = _events(conn, owner, ['save'], {'save': item}, None)
    assert 'schedule_change' not in invalid and 'unconfirmed' in invalid['outcome']


def test_work_log_checks_completion_and_cancellation_receipts(saved_schedule):
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_cancel import cancel_schedule_locked
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_create import record_completion_locked
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_work_log import _schedule_change
    conn, task, _, record, _ = saved_schedule
    snapshot = {'status': 'complete', 'schedules': [{
        'id': record.scheduled_task_id, 'execution': 'owner_worker', 'status': 'active',
        'prompt': record.prompt, 'name': record.name, 'next_run_at': record.next_run_at}]}
    task.goal = 'I did the activity.'
    args = dict(operation='record_completion', request_quote=task.goal,
                scheduled_task_id=record.scheduled_task_id, completed_on='2026-12-16')
    for action in ['logged', 'already_logged']:
        task.message_id = action
        receipt = record_completion_locked(conn, task, args, snapshot, datetime.fromisoformat(record.next_run_at))
        item = dict(actor=task.user, arguments=args, schedule_observation=receipt,
                    observation_sha256=observation_digest(receipt))
        assert _schedule_change(conn, task, item) == {'action': action, 'completed_on': '2026-12-16'}
    conn.execute("DELETE FROM v2_owner_schedule_completions")
    assert _schedule_change(conn, task, item) is None
    task.message_id, task.goal = 'cancel', 'Cancel the scheduled task.'
    args = dict(operation='cancel', scheduled_task_id=record.scheduled_task_id, request_quote=task.goal)
    receipt = cancel_schedule_locked(conn, task, args, snapshot)
    item = dict(actor=task.user, arguments=args, schedule_observation=receipt,
                observation_sha256=observation_digest(receipt))
    assert _schedule_change(conn, task, item) == {'action': 'cancelled', 'execution_may_have_started': False}
    conn.execute("DELETE FROM v2_owner_schedule_cancellations")
    assert _schedule_change(conn, task, item) is None


def test_prior_schedule_checks_remain_visible_in_order_without_becoming_live_evidence(work_log_connection):
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_work_log import _observation_trace
    state = {'actor': 'owner', 'task_id': 'request', 'evidence_sources': ['clock', 'write']}
    prior = {'actor': 'owner', 'tool_id': 'native.owner_schedules', 'index': 1}
    metadata = {'owner_schedule_prior_reads': {'list': prior}, 'owner_read_observations': {
        'clock': {'actor': 'owner', 'tool_id': 'native.owner_clock'},
        'write': {'actor': 'owner', 'tool_id': 'native.scheduled_task'}}}
    refs, observations = _observation_trace('owner', 'request', state, metadata)
    assert refs == ['clock', 'list', 'write']
    assert _events(work_log_connection, 'owner', refs, observations, None)[1]['label'] == 'Checked schedules'
    assert 'list' not in state['evidence_sources'] and 'list' not in metadata['owner_read_observations']
    prior['actor'] = 'foreign'
    with pytest.raises(ValueError, match='owner_work_log_unavailable'):
        _observation_trace('owner', 'request', state, metadata)
