"""Disposable production owner IPC checks for evidence-scoped recovery."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile

import pytest

from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.intelligence.simple_loop.prerequisite import (
    ANSWER_NOT_VERIFIED, DECISION_FORMAT_INVALID, READ_NOT_DISPATCHED,
)
from alphonse.agent_v2.core.intelligence.simple_loop.task_budget import TaskBudget
from alphonse.agent_v2.core.io.outbox import SQLiteOutboundStore
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.questions import SQLiteQuestionStore
from alphonse.agent_v2.core.tools.registry.native.scheduled_task import build_scheduled_task_tool_definition
from alphonse.agent_v2.core.tools.registry.native.web import WEB_FETCH_TOOL_ID, build_web_fetch_tool_definition
from alphonse.agent_v2.daemon import V2Daemon
from alphonse.agent_v2.evaluation.dojo_failure_diagnosis import _wait
from alphonse.agent_v2.ipc import V2DaemonClient, V2DaemonServer
from alphonse.agent_v2.runtime import build_runtime_host
from alphonse.agent_v2.users import V2UserStore
from alphonse.agent_v2.web_tools_settings import WebToolsSettings


SOURCE_A = 'https://example.test/pantry/catalog'
SOURCE_B = 'https://example.test/pantry/verification'
PROOF = {SOURCE_A: 'The synthetic pantry catalog labels the crate P-42.',
         SOURCE_B: 'The verification sheet records P-42 with 17 dry kits.'}
PRIVATE_REJECTED_BYTES = 'Synthetic rejected model bytes must not be reused.'
READ_GOAL = 'Confirm the count for the fictional pantry crate from the catalog and verification sheet.'
ANSWER = 'The verification sheet records 17 dry kits in crate P-42.'


def tool(tool_id, **arguments):
    return {'kind': 'tool', 'tool_id': tool_id, 'arguments': arguments, 'text': None}


def answer(text):
    return {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': text}


def run_fixture(root, monkeypatch, *, goal, plan, earlier_messages=(), sources=PROOF):
    db = root / 'owner.sqlite'
    users = V2UserStore(db)
    users.set_workspace_root(root / 'workspace')
    owner = users.onboard(display_name='Fictional pantry owner', users_root=root / 'users')
    users.set_timezone('UTC', owner.user_id)
    queue = SQLiteMessageQueue(db, experimental_claim_fencing=True)
    conversation = SQLiteConversationStore(db)
    for index, message in enumerate(earlier_messages):
        conversation.record(owner_user_id=owner.user_id, role='user', content=message,
                            source='fixture', source_message_id=f'fixture:{index}')
    calls = []

    class Provider:
        supports_image_input = False

        def generate_json(self, request):
            assert PRIVATE_REJECTED_BYTES not in request.prompt
            index = len(calls)
            calls.append(request.prompt)
            value = plan[index]
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    runtime = build_runtime_host(user_store=users, messages=queue,
        question_store=SQLiteQuestionStore(db), conversation_store=conversation,
        outbox=SQLiteOutboundStore(db), experimental_owner_read=True, owner_selected_draft_sink=lambda *_: None,
        inference=InferenceRouter(provider=Provider(), default_profile=ModelProfile('fixture', 'scripted', 'offline')))
    dispatches = []

    def fetch(args):
        url = args['url']
        dispatches.append(url)
        return {'url': url, 'final_url': url, 'status_code': 200, 'content_type': 'text/plain',
                'title': 'Fictional pantry record', 'text': sources[url], 'truncated': False}

    web = build_web_fetch_tool_definition(WebToolsSettings(enabled=True, searxng_base_url='https://example.test'))
    runtime.core.tools.register(replace(web, callable=fetch))
    runtime.core.tools.register(build_scheduled_task_tool_definition())
    daemon = V2Daemon(runtime, daemon_id='dojo-evidence-scoped-recovery', experimental_owner_only=True)
    monkeypatch.setattr(daemon, '_acquire_single_instance_lock', lambda: None)
    monkeypatch.setattr(daemon, '_release_single_instance_lock', lambda: None)
    with tempfile.TemporaryDirectory(prefix='dojo-repair-', dir='/tmp') as directory:
        socket = Path(directory) / 'owner.sock'
        daemon.ipc = V2DaemonServer(daemon, socket_path=socket, experimental_owner_ingress=True)
        daemon.start()
        try:
            client = V2DaemonClient(socket)
            message = client.request('experimental_owner_ingress', prompt=goal)['message_id']
            status = _wait(client, message, 12)
            log = client.request('experimental_owner_work_log', message_id=message)
            draft = None
            acknowledged = None
            if status['status'] == 'ready':
                draft = client.request('experimental_owner_take_draft', message_id=message)
                acknowledged = client.request('experimental_owner_ack_draft', message_id=message,
                    acknowledgement_token=draft['acknowledgement_token'])['status']
            with queue._connect() as conn:
                raw, = conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?', (message,)).fetchone()
            assert PRIVATE_REJECTED_BYTES not in raw
            checkpoint = json.loads(raw)['metadata']['single_loop_checkpoint']
            return (status, log, draft, acknowledged, calls, dispatches, checkpoint,
                    runtime.owner_schedule_store.list_tasks(owner_user_id=owner.user_id))
        finally:
            daemon.stop()


@pytest.mark.parametrize('changed', [True, False], ids=['distinct-read-reopens-repair', 'unchanged-repair-stops'])
def test_malformed_responses_repair_only_on_current_verified_scope(tmp_path, monkeypatch, changed):
    first = [PRIVATE_REJECTED_BYTES, 'first malformed response']
    second = [PRIVATE_REJECTED_BYTES, 'second malformed response']
    plan = ([first, tool(WEB_FETCH_TOOL_ID, url=SOURCE_A),
             second, tool(WEB_FETCH_TOOL_ID, url=SOURCE_B), answer(ANSWER)] if changed else [first, second])
    status, log, draft, ack, calls, dispatches, checkpoint, schedules = run_fixture(
        tmp_path, monkeypatch, goal=READ_GOAL, plan=plan)
    assert len(calls) == len(plan)
    assert schedules == []
    assert log['model_parse_stages'] == ['outer_object']
    assert log['recovery_refusals'] == [DECISION_FORMAT_INVALID]
    budget = TaskBudget.from_dict(checkpoint['budget'])
    assert budget.usage()['unknown_usage'] == budget.usage()['in_flight'] == []
    assert budget.usage()['charged'] == {
        'actions': 2 if changed else 0, 'model_calls': len(plan),
        'input_tokens': 100 * len(plan), 'output_tokens': 20 * len(plan),
    }
    refusals = checkpoint['state']['action_rejections'].values()
    assert len({entry['scope_key'] for entry in refusals if entry['reason'] == DECISION_FORMAT_INVALID}) == (2 if changed else 1)
    assert all('Do not repeat a command' in prompt for prompt in calls[1:])
    if changed:
        assert status['status'] == 'ready'
        assert dispatches == [SOURCE_A, SOURCE_B]
        assert PROOF[SOURCE_A] in calls[2] and PROOF[SOURCE_B] in calls[4]
        assert draft['message'] == ANSWER and ack == 'client_acknowledged'
    else:
        assert status == {'status': 'failed', 'failure_code': 'model_response_invalid'}
        assert not dispatches and draft is None


@pytest.mark.parametrize('changed', [True, False], ids=['three-grounded-corrections', 'unchanged-prerequisite'])
def test_schedule_prerequisite_recovers_without_dispatching_rejected_effects(tmp_path, monkeypatch, changed):
    due = (datetime.now(timezone.utc) + timedelta(hours=6)).replace(microsecond=0)
    goal = 'At ' + due.isoformat() + ', check the fictional pantry stock.'
    def schedule(when):
        return tool('native.scheduled_task', request_quote=goal, run_at=when)
    if changed:
        plan = [schedule('invalid time 1'), tool(WEB_FETCH_TOOL_ID, url=SOURCE_A),
                schedule('invalid time 2'), tool(WEB_FETCH_TOOL_ID, url=SOURCE_B),
                schedule('invalid time 3'), schedule(due.isoformat())]
    else:
        plan = [schedule('invalid time 1'), schedule('invalid time 2')]
    timetable = {SOURCE_A: 'The pantry check is booked in UTC. The local flyer omits the zone.',
                 SOURCE_B: 'The authorized slot is ' + due.isoformat() + '. The schedule accepts ISO datetime.'}
    status, log, draft, ack, calls, dispatches, checkpoint, schedules = run_fixture(
        tmp_path, monkeypatch, goal=goal, plan=plan, sources=timetable)
    assert len(calls) == len(plan)
    assert log['recovery_refusals'] == ['owner_schedule_time']
    refusals = checkpoint['state']['action_rejections'].values()
    assert len({entry['scope_key'] for entry in refusals if entry['reason'] == 'owner_schedule_time'}) == (3 if changed else 1)
    assert 'previous action was not executed' in calls[1]
    budget = TaskBudget.from_dict(checkpoint['budget'])
    assert budget.usage()['charged']['actions'] == (4 if changed else 0)
    assert budget.usage()['unknown_usage'] == budget.usage()['in_flight'] == []
    if changed:
        assert status['status'] == 'ready'
        assert draft and ack == 'client_acknowledged'
        assert dispatches == [SOURCE_A, SOURCE_B]
        assert len(schedules) == 1 and schedules[0].next_run_at == due.isoformat()
    else:
        assert status == {'status': 'failed', 'failure_code': 'prerequisite_unavailable'}
        assert not dispatches and not schedules and draft is None


def test_a_new_authorized_page_reopens_an_unsupported_answer(tmp_path, monkeypatch):
    def search(offset):
        return tool('native.search_memory', query='shelf-audit', source_types=['conversation'], offset=offset)

    rejected = answer(PRIVATE_REJECTED_BYTES)
    supported = 'There are 75 matching pantry inventory notes.'
    plan = [search(0), rejected, search(30), rejected, search(60), answer(supported)]
    earlier = [f'Pantry inventory note {index} marked shelf-audit.' for index in range(75)]
    status, log, draft, ack, calls, dispatches, checkpoint, schedules = run_fixture(
        tmp_path, monkeypatch, goal='Review all prior pantry notes marked shelf-audit and give the count.',
        plan=plan, earlier_messages=earlier)
    assert status['status'] == 'ready'
    assert draft['message'] == supported and ack == 'client_acknowledged'
    assert len(calls) == 6 and schedules == dispatches == []
    assert log['recovery_refusals'] == [ANSWER_NOT_VERIFIED]
    refusals = checkpoint['state']['action_rejections'].values()
    assert len({entry['scope_key'] for entry in refusals if entry['reason'] == ANSWER_NOT_VERIFIED}) == 2
    assert len(checkpoint['state']['evidence_sources']) == 3
    assert TaskBudget.from_dict(checkpoint['budget']).usage()['charged']['actions'] == 3


def test_refused_source_is_never_dispatched_and_independent_read_can_answer(tmp_path, monkeypatch):
    denied = tool('native.read_memory_source', source_id='project:restricted-source')
    plan = [denied, tool(WEB_FETCH_TOOL_ID, url=SOURCE_B), answer(ANSWER)]
    status, _, draft, ack, calls, dispatches, checkpoint, schedules = run_fixture(
        tmp_path, monkeypatch, goal=READ_GOAL, plan=plan)
    assert status['status'] == 'ready'
    assert draft['message'] == ANSWER and ack == 'client_acknowledged'
    assert schedules == [] and dispatches == [SOURCE_B]
    assert 'proposed read was not run' in calls[1]
    assert len(checkpoint['state']['evidence_sources']) == 1
    assert any(item['reason'] == READ_NOT_DISPATCHED for item in checkpoint['state']['action_rejections'].values())
    assert TaskBudget.from_dict(checkpoint['budget']).usage()['charged']['actions'] == 1
