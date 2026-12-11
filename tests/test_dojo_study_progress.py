"""Disposable checks for Study's judgment and Planner handoff over owner IPC."""
from dataclasses import replace
import json
import os
import re
import tempfile
from threading import Event, Thread
import time

import pytest

from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.core import ToolDescriptor, ToolKind
from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.intelligence.simple_loop.single_loop_candidate import CandidateState
from alphonse.agent_v2.core.intelligence.simple_loop.study import (
    REVISE_CHECKS_TOOL_ID, StudyInputs, StudyTarget, study_criteria,
)
from alphonse.agent_v2.core.intelligence.simple_loop.task_budget import TaskBudget
from alphonse.agent_v2.core.io.outbox import SQLiteOutboundStore
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.questions import SQLiteQuestionStore
from alphonse.agent_v2.core.tools.registry import ToolDefinition
from alphonse.agent_v2.core.tools.registry.native.web import (
    WEB_FETCH_TOOL_ID, WEB_SEARCH_ARGUMENT_SCHEMA, WEB_SEARCH_TOOL_ID, build_web_fetch_tool_definition,
)
from alphonse.agent_v2.daemon import V2Daemon
from alphonse.agent_v2.inference_settings import InferenceSettingsRecord, build_inference_router_from_settings
from alphonse.agent_v2.ipc import V2DaemonClient, V2DaemonServer
from alphonse.agent_v2.runtime import build_runtime_host
from alphonse.agent_v2.users import V2UserStore
from alphonse.agent_v2.web_tools_settings import WebToolsSettings


GOAL = ('Check our fictional community pantry catalog for the batch label and collection date of the '
        'sealed kit. A verified answer should distinguish the item and its current collection date. '
        'If a check is still pending, tell me what is confirmed and what would resolve the gap.')
DESK_RELEASE_URL = 'https://example.test/pantry/desk-release'
LABEL = ('The sealed kit has batch label K-741. The current date is in the desk release record at '
         + DESK_RELEASE_URL + '.')
GUIDE_URL = 'https://example.test/pantry/collection-guide'
BOARD_URL = 'https://partner.test/pantry/release-board'
REFINEMENT = 'The old flyer lists a handoff date, but the desk release record determines collection.'
GUIDE_RULE = 'The old flyer lists a transport handoff date. Collection must be confirmed by the partner release board.'
RELEASE_DATE = 'April 19, 2027'
RELEASE_TEXT = 'The partner release board confirms the sealed kit K-741 for collection on ' + RELEASE_DATE + '.'
PROGRESS_GOAL = ('I have a fictional pantry flyer with a transport date. Could you check which batch '
                 'is our sealed pickup kit and verify the actual collection date? The pantry desk lookup '
                 'is at ' + DESK_RELEASE_URL + '. If it is pending, please also check the collection guide and '
                 'the partner schedule the catalog points to. Use the information that establishes the '
                 'date I can actually collect the sealed kit.')
INDEPENDENT_GOAL = 'For a separate check, how many letters are in the word kit?'
INDEPENDENT_REPLY = 'Three.'

REPLY = 'The catalog identifies the sealed kit as K-741. The desk release check is still pending, so the collection date is unverified.'


def _tool(tool_id, arguments):
    return {'kind': 'tool', 'tool_id': tool_id, 'arguments': arguments, 'text': None}


def _answer(text):
    return {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': text}


def _capture(router, tmp_path, monkeypatch, *, timeout=12, scenario='waiting', control=None,
             independent=False, configure_daemon=None, prompt=None, max_tool_actions=None):
    path = tmp_path / 'fixture.sqlite'
    owners = V2UserStore(path)
    owner = owners.onboard(display_name='Fictional owner', users_root=tmp_path / 'users')
    queue = SQLiteMessageQueue(path, experimental_claim_fencing=True)
    conversation = SQLiteConversationStore(path)
    runtime = build_runtime_host(user_store=owners, messages=queue,
        question_store=SQLiteQuestionStore(path), conversation_store=conversation,
        outbox=SQLiteOutboundStore(path), inference=router,
        experimental_owner_read=True, owner_selected_draft_sink=lambda *_: None)

    calls, decisions, jobs = [], [], []
    release = Event()
    fixture_ready = Event()

    def async_desk_check():
        release.wait()
        fixture_ready.set()

    def search(arguments):
        query = arguments['query']
        terms = query.casefold().split()
        finding = REFINEMENT if 'rules' in terms else LABEL
        if scenario == 'progress':
            finding = (LABEL + ' The old flyer gives April 12 as the transport date. '
                       'The collection guide explains which published date governs pickup at ' + GUIDE_URL + '.')
        calls.append((query, finding))
        return {'query': query, 'provider': 'searxng', 'result_count': 1, 'answers': [], 'suggestions': [],
                'results': [{'title': 'Fictional pantry catalog', 'content': finding,
                             'url': 'https://example.test/pantry'}]}

    def fetch(arguments):
        target = arguments['url']
        if target == DESK_RELEASE_URL and not fixture_ready.is_set():
            calls.append((target, 'pending'))
            thread = Thread(target=async_desk_check, daemon=True)
            jobs.append(thread)
            thread.start()
            return {'waiting_for_answer': True}
        if target == GUIDE_URL and scenario == 'progress':
            finding = GUIDE_RULE + ' The staffed board is at ' + BOARD_URL + '.'
        elif target == DESK_RELEASE_URL or target == BOARD_URL and scenario == 'progress':
            finding = RELEASE_TEXT
        else:
            calls.append((target, 'fixture_not_found'))
            raise ValueError('fixture_not_found')
        calls.append((target, finding))
        return {'url': target, 'final_url': target, 'status_code': 200,
                'content_type': 'text/plain', 'title': 'Verified fixture record', 'text': finding,
                'truncated': False}

    fetch_definition = build_web_fetch_tool_definition(
        WebToolsSettings(enabled=True, searxng_base_url='https://example.test'))
    runtime.core.tools.register(replace(fetch_definition, callable=fetch))
    runtime.core.tools.register(ToolDefinition(
        ToolDescriptor(WEB_SEARCH_TOOL_ID, 'web_search', ToolKind.NATIVE,
                       description='Search the simulated public community pantry catalog.',
                       argument_schema=WEB_SEARCH_ARGUMENT_SCHEMA, read_only=True),
        search, WEB_SEARCH_ARGUMENT_SCHEMA))

    def saved_metadata(task_id):
        with queue._connect() as conn:
            row = conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?',
                               (task_id,)).fetchone()
        return json.loads(row[0])['metadata'] if row else {}

    original = router.generate_json
    control_results = []

    def generate(request):
        before = saved_metadata(request.task_id).get('single_loop_checkpoint', {})
        if control is not None:
            before_control = control(client, request, before, owner.user_id, release, fixture_ready)
            if before_control is not None:
                control_results.append(before_control)
        try:
            result = original(request)
        except Exception as exc:
            decisions.append({'error': type(exc).__name__, 'parse_stage': getattr(exc, 'response_stage', None)})
            raise
        value = result.json_value if isinstance(result.json_value, dict) else {}
        decisions.append({'tool': value.get('tool_id'), 'kind': value.get('kind'),
                          'arguments': value.get('arguments'),
                          'non_action_shape': value if value.get('kind') is None else None,
                          'proposed_study': value.get('arguments')
                          if value.get('tool_id') == REVISE_CHECKS_TOOL_ID else None,
                          'study': before.get('state', {}).get('study_assessment'),
                          'usage': result.usage})
        return result

    monkeypatch.setattr(router, 'generate_json', generate)
    daemon = V2Daemon(runtime, daemon_id='dojo-study-progress', experimental_owner_only=True)
    monkeypatch.setattr(daemon, '_acquire_single_instance_lock', lambda: None)
    monkeypatch.setattr(daemon, '_release_single_instance_lock', lambda: None)
    if configure_daemon is not None:
        configure_daemon(daemon, queue)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='dojo-study-', dir='/private/tmp') as socket_dir:
        socket = os.path.join(socket_dir, 'owner.sock')
        daemon.ipc = V2DaemonServer(daemon, socket_path=socket, experimental_owner_ingress=True)
        daemon.start()
        try:
            client = V2DaemonClient(socket)
            goal = prompt if prompt is not None else (PROGRESS_GOAL if scenario == 'progress' else GOAL)
            allowance = {} if max_tool_actions is None else {'max_tool_actions': max_tool_actions}
            receipt = client.request('experimental_owner_ingress', prompt=goal, **allowance)
            message = receipt['message_id']
            status = client.request('experimental_owner_status', message_id=message)
            while status['status'] in {'pending', 'processing'} and time.monotonic() - started < timeout:
                time.sleep(.05)
                status = client.request('experimental_owner_status', message_id=message)
            metadata = saved_metadata(message)
            checkpoint = metadata.get('single_loop_checkpoint', {})
            draft = ack = None
            if status['status'] == 'ready':
                draft = client.request('experimental_owner_take_draft', message_id=message)
                ack = client.request('experimental_owner_ack_draft', message_id=message,
                                     acknowledgement_token=draft.pop('acknowledgement_token'))
            history = [event.content for event in conversation.list(owner_user_id=owner.user_id)
                       if event.role == 'assistant']
            separate_reply = None
            if independent:
                new_id = client.request('experimental_owner_ingress', prompt=INDEPENDENT_GOAL)['message_id']
                new_status = client.request('experimental_owner_status', message_id=new_id)
                while new_status['status'] in {'pending', 'processing'} and time.monotonic() - started < timeout:
                    time.sleep(.05)
                    new_status = client.request('experimental_owner_status', message_id=new_id)
                assert new_status['status'] == 'ready', new_status
                second = client.request('experimental_owner_take_draft', message_id=new_id)
                client.request('experimental_owner_ack_draft', message_id=new_id,
                               acknowledgement_token=second['acknowledgement_token'])
                separate_reply = second['message']
            return {'status': status, 'calls': calls, 'decisions': decisions,
                    'answer': draft['message'] if draft else None, 'ack': ack, 'history': history,
                    'prompt': goal, 'ingress': receipt, 'draft': draft,
                    'work_log': client.request('experimental_owner_work_log', message_id=message),
                    'observations': metadata.get('owner_read_observations', {}),
                    'separate_reply': separate_reply,
                    'state': checkpoint.get('state'), 'elapsed': round(time.monotonic() - started, 3),
                    'async_jobs_started': len(jobs), 'async_job_ready': fixture_ready.is_set(),
                    'controls': control_results,
                    'budget': checkpoint.get('budget'),
                    'usage': TaskBudget.from_dict(checkpoint['budget']).usage() if checkpoint else None}
        finally:
            daemon.stop()
            release.set()
            for job in jobs:
                job.join(timeout=1)


@pytest.mark.parametrize('invalid', ['none', 'duplicate_as_progress', 'duplicate_as_refinement',
                                    'planner_reply_in_study'])
def test_study_progress_through_owner_ipc(tmp_path, monkeypatch, invalid):
    class Scripted:
        call = 0

        def generate_json(self, request):
            prompt = request.prompt
            self.call += 1
            refs = re.findall(r'^\[(owner-read:[a-f0-9]+)\] Observation:', prompt, flags=re.MULTILINE)
            if self.call == 1:
                action = _tool(WEB_SEARCH_TOOL_ID, {'query': 'fictional pantry batch label'})
            elif self.call == 3:
                action = _tool(WEB_SEARCH_TOOL_ID, {'query': 'which batch is the fictional sealed kit'})
            elif self.call == 5:
                assert ('Study could not record a supported assessment' in prompt) == (invalid != 'none')
                assert 'Planner owns scope and the next action' in prompt and LABEL in prompt
                assert 'Before another lookup, identify the material gap it could resolve.' in prompt
                assert 'Model calls: 4.' in prompt and 'Charged tokens: 400 input, 80 output.' in prompt
                action = _tool(WEB_SEARCH_TOOL_ID, {'query': 'fictional pantry current collection rules'})
            elif self.call == 7:
                assert 'Publish the desk release record' in prompt
                action = _tool(WEB_FETCH_TOOL_ID, {'url': DESK_RELEASE_URL})
            elif self.call == 9:
                assert 'Previous Study assessment' in prompt and '"status": "waiting"' in prompt
                assert 'Planner owns scope and the next action' in prompt
                action = _tool(WEB_FETCH_TOOL_ID, {'url': DESK_RELEASE_URL, 'max_chars': 1000})
            elif self.call == 10:
                assert 'No second operation was started' in prompt
                action = _tool(WEB_SEARCH_TOOL_ID, {'query': 'which batch is the fictional sealed kit'})
            elif self.call == 11:
                assert 'No new search was dispatched' in prompt
                action = _answer(REPLY)
            else:
                assert REVISE_CHECKS_TOOL_ID in prompt
                study_only = 'This decision is Study' in prompt
                assert study_only == (self.call in (4, 6, 8))
                if study_only:
                    assert 'You are choosing one action for Alphonse' not in prompt
                    assert 'If available evidence suffices, return an answer.' not in prompt
                    properties = request.output_schema['properties']
                    assert properties['tool_id']['enum'] == [REVISE_CHECKS_TOOL_ID]
                    assert properties['arguments']['required'] == ['assessment']
                    fields = properties['arguments']['properties']['assessment']['properties']
                    assert fields['evidence_refs']['items']['enum'] == refs
                    assert fields['reason'] == {'type': 'string'}
                    assert fields['criteria']['items']['properties']['evidence_refs']['items']['enum'] == refs
                else:
                    assert 'You are choosing one action for Alphonse' in prompt
                if self.call == 2:
                    assert len(refs) == 1 and LABEL in prompt
                if self.call == 4:
                    assert len(refs) == 2 and 'latest observation repeats an unchanged outcome' in prompt
                if self.call == 6:
                    assert REFINEMENT in prompt
                if self.call == 8:
                    assert '"status": "pending"' in prompt
                status, basis = {2: ('advancing', 'evidence'), 4: ('stagnant', 'unchanged'),
                                 6: ('advancing', 'criterion'), 8: ('waiting', 'condition')}[self.call]
                if self.call == 4 and invalid == 'duplicate_as_progress':
                    status, basis = 'advancing', 'evidence'
                if self.call == 4 and invalid == 'duplicate_as_refinement':
                    status, basis = 'advancing', 'criterion'
                text = {2: 'The catalog identifies the exact kit by its batch label.',
                        4: 'The same catalog entry added no evidence about collection.',
                        6: 'The source specifies that the desk release, rather than the flyer, determines collection.',
                        8: 'The desk release check is pending. The current date remains unverified.'}[self.call]
                condition = ('Publish the desk release record.' if self.call in (6, 8)
                             else 'Find current evidence of the collection date.')
                if self.call == 4 and invalid in {'duplicate_as_progress', 'duplicate_as_refinement'}:
                    condition = 'Find up-to-date evidence of when collection happens.'
                action = _tool(REVISE_CHECKS_TOOL_ID, {'assessment': {
                    'status': status, 'basis': basis, 'reason': text, 'evidence_refs': refs[-1:],
                    'criteria': [
                        {'id': 'batch-label', 'description': 'Identify the exact batch.', 'status': 'satisfied',
                         'evidence_refs': refs[:1], 'resolves_when': ''},
                        {'id': 'collection-date', 'description': 'Verify the current date.', 'status': 'open',
                         'evidence_refs': refs[-1:], 'resolves_when': condition},
                    ],
                }})
                if self.call == 4 and invalid == 'planner_reply_in_study':
                    action = _answer('This is not the Planner decision.')
            return InferenceResult(json_value=action, raw_response=json.dumps(action),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    def observe_activity(client, request, before, _owner, _release, _ready):
        if before.get('state', {}).get('evidence_sources'):
            return client.request('experimental_owner_work_log', message_id=request.task_id)['activity']
        return None

    provider = Scripted()
    result = _capture(InferenceRouter(provider=provider, default_profile=ModelProfile('fixture', 'fixture', 'offline')),
                      tmp_path, monkeypatch, control=observe_activity)
    assert result['status']['status'] == 'ready', result
    signals = {item.get('progress') for item in result['controls']}
    assert 'source_pending' in signals
    assert ('unchanged' in signals) == (invalid == 'none')
    assert all(not item['pending_tool'] for item in result['controls'])
    assert result['answer'] == REPLY and result['history'] == [REPLY]
    assert result['ack']['status'] == 'client_acknowledged'
    assert [outcome for _, outcome in result['calls']] == [LABEL, LABEL, REFINEMENT, 'pending']
    assert result['async_jobs_started'] == 1 and not result['async_job_ready']
    assert {item['reason'] for item in result['state']['action_rejections'].values()} == {
        'read_already_pending', 'read_scope_already_checked'}
    assert result['usage']['charged'] == {'actions': 4, 'model_calls': 11, 'input_tokens': 1100, 'output_tokens': 220}
    state = CandidateState.restore(result['state'])
    assert state.snapshot() == result['state']
    criteria = study_criteria(state, state.evidence_sources)
    assert [(criterion['id'], criterion['status']) for criterion in criteria] == [
        ('batch-label', 'satisfied'), ('collection-date', 'open')]
    assert study_criteria(state, state.evidence_sources[1:]) == ()
    statuses = [item['study']['assessment']['status'] for item in result['decisions'] if item.get('study')]
    assert ('stagnant' in statuses) == (invalid == 'none')
    assert statuses[0] == 'advancing' and statuses[-1] == 'waiting'

def _study_proposal(refs, *, status, basis, criterion_status='open'):
    return _tool(REVISE_CHECKS_TOOL_ID, {'assessment': {
        'status': status, 'basis': basis, 'reason': 'The desk release record controls the collection date.',
        'evidence_refs': refs[-1:], 'criteria': [{
            'id': 'collection-date', 'description': 'Determine the release date.',
            'status': criterion_status, 'evidence_refs': refs[-1:],
            'resolves_when': 'The desk publishes the release date.' if criterion_status == 'open' else '',
            'target_id': None,
        }],
    }})


@pytest.mark.parametrize('control_kind', ['changed', 'stop'])
def test_pending_operation_control_through_owner_ipc(tmp_path, monkeypatch, control_kind):
    correction = 'The desk just confirmed the release was published. Please recheck the same release record.'

    def control(client, request, before, owner, release, ready):
        assessment = before.get('state', {}).get('study_assessment', {}).get('assessment')
        if not assessment or assessment['status'] != 'waiting' or control.seen:
            return None
        control.seen = True
        assert not ready.is_set()
        if control_kind == 'stop':
            return client.request('trigger_killswitch', actor_user_id=owner)['status']
        release.set()
        assert ready.wait(timeout=1)
        return client.request('experimental_owner_steer_add', active_message_id=request.task_id,
                              request_id='7' * 32, prompt=correction)['status']

    control.seen = False

    class Scripted:
        calls = 0

        def generate_json(self, request):
            if INDEPENDENT_GOAL in request.prompt:
                action = _answer(INDEPENDENT_REPLY)
            elif request.metadata.get('owner_reasoning_review') == 'answer':
                action = {'supported': True}
            else:
                self.calls += 1
                refs = re.findall(r'^\[(owner-read:[a-f0-9]+)\] Observation:', request.prompt, flags=re.MULTILINE)
                if self.calls in (1, 3, 4):
                    if self.calls == 4:
                        assert correction in request.prompt and 'observed target condition changed' in request.prompt
                    action = _tool(WEB_FETCH_TOOL_ID, {'url': DESK_RELEASE_URL})
                elif self.calls == 2:
                    action = _study_proposal(refs, status='waiting', basis='condition')
                elif self.calls == 5:
                    assert RELEASE_DATE in request.prompt
                    action = _study_proposal(refs, status='advancing', basis='evidence', criterion_status='satisfied')
                else:
                    action = _answer(RELEASE_TEXT)
            return InferenceResult(json_value=action, raw_response=json.dumps(action),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    router = InferenceRouter(provider=Scripted(), default_profile=ModelProfile('fixture', 'fixture', 'offline'))
    result = _capture(router, tmp_path, monkeypatch, control=control, independent=control_kind == 'stop')
    assert result['async_jobs_started'] == 1
    if control_kind == 'changed':
        assert result['controls'] == ['accepted']
        assert result['calls'] == [(DESK_RELEASE_URL, 'pending'), (DESK_RELEASE_URL, RELEASE_TEXT)]
        assert result['async_job_ready'] and result['answer'] == RELEASE_TEXT
        assert result['ack']['status'] == 'client_acknowledged'
    else:
        assert result['controls'] == ['cancel_requested']
        assert result['calls'] == [(DESK_RELEASE_URL, 'pending')]
        assert result['history'] == [] and result['answer'] is None
        assert result['status'].get('failure_code') in {'cancel_requested', 'cancelled'}
        assert result['separate_reply'] == INDEPENDENT_REPLY
        assert not result['async_job_ready']


def test_study_only_accepts_targets_in_the_current_owner_projection():
    state = CandidateState('task', 'owner', 'goal', evidence_sources=['fixture-ref'])
    assessment = _study_proposal(['fixture-ref'], status='unknown', basis='unknown')['arguments']['assessment']
    assessment['criteria'][0]['target_id'] = 'endpoint:' + 'a' * 64
    inputs = StudyInputs('c' * 64, {'fixture-ref': 'd' * 64}, frozenset({'fixture-ref'}),
                         frozenset(), False, 'e' * 64, 'f' * 64, ())
    with pytest.raises(ValueError, match='candidate_study_target_unavailable'):
        inputs.record(assessment, state)
    trusted = replace(inputs, targets=(StudyTarget(assessment['criteria'][0]['target_id'],
                                                   'example.test', 'unattempted'),))
    state.study_assessment = trusted.record(assessment, state)
    restored = CandidateState.restore(state.snapshot())
    [criterion] = study_criteria(restored, ['fixture-ref'])
    assert criterion['target_id'] == 'endpoint:' + 'a' * 64
    assert 'disposition' not in criterion


@pytest.mark.skipif(not os.environ.get('ALPHONSE_DOJO_STUDY_MODEL'), reason='Set an authorized model explicitly.')
@pytest.mark.parametrize('scenario', ['waiting', 'progress'])
def test_dojo_study_model_selected(tmp_path, monkeypatch, scenario):
    model = os.environ['ALPHONSE_DOJO_STUDY_MODEL']
    router = build_inference_router_from_settings(InferenceSettingsRecord(model_id=model))
    result = _capture(router, tmp_path, monkeypatch, timeout=145, scenario=scenario)
    print(json.dumps({'model': model, 'scenario': scenario, **result}, ensure_ascii=False, sort_keys=True))
    assert result['status']['status'] == 'ready', result['status']
