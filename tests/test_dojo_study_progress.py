"""Disposable checks for Study's judgment and Planner handoff over owner IPC."""
from dataclasses import replace
import json
import os
import re
import tempfile
import time

import pytest

from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.core import ToolDescriptor, ToolKind
from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.intelligence.simple_loop.single_loop_candidate import CandidateState
from alphonse.agent_v2.core.intelligence.simple_loop.study import REVISE_CHECKS_TOOL_ID, study_criteria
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
REFINEMENT = 'The old flyer lists a handoff date, but the desk release record determines collection.'
REPLY = 'The catalog identifies the sealed kit as K-741. The desk release check is still pending, so the collection date is unverified.'


def _tool(tool_id, arguments):
    return {'kind': 'tool', 'tool_id': tool_id, 'arguments': arguments, 'text': None}


def _answer(text):
    return {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': text}


def _capture(router, tmp_path, monkeypatch, *, timeout=12):
    path = tmp_path / 'fixture.sqlite'
    owners = V2UserStore(path)
    owner = owners.onboard(display_name='Fictional owner', users_root=tmp_path / 'users')
    queue = SQLiteMessageQueue(path, experimental_claim_fencing=True)
    conversation = SQLiteConversationStore(path)
    runtime = build_runtime_host(user_store=owners, messages=queue,
        question_store=SQLiteQuestionStore(path), conversation_store=conversation,
        outbox=SQLiteOutboundStore(path), inference=router,
        experimental_owner_read=True, owner_selected_draft_sink=lambda *_: None)

    calls, decisions = [], []
    def search(arguments):
        query = arguments['query']
        terms = query.casefold().split()
        finding = REFINEMENT if 'rules' in terms else LABEL
        calls.append((query, finding))
        return {'query': query, 'provider': 'searxng', 'result_count': 1, 'answers': [], 'suggestions': [],
                'results': [{'title': 'Fictional pantry catalog', 'content': finding,
                             'url': 'https://example.test/pantry'}]}

    def fetch(arguments):
        target = arguments['url']
        calls.append((target, 'pending' if target == DESK_RELEASE_URL else 'fixture_not_found'))
        if target == DESK_RELEASE_URL:
            return {'waiting_for_answer': True}
        raise ValueError('fixture_not_found')

    fetch_definition = build_web_fetch_tool_definition(
        WebToolsSettings(enabled=True, searxng_base_url='https://example.test'))
    runtime.core.tools.register(replace(fetch_definition, callable=fetch))
    runtime.core.tools.register(ToolDefinition(
        ToolDescriptor(WEB_SEARCH_TOOL_ID, 'web_search', ToolKind.NATIVE,
                       description='Search the simulated public community pantry catalog.',
                       argument_schema=WEB_SEARCH_ARGUMENT_SCHEMA, read_only=True),
        search, WEB_SEARCH_ARGUMENT_SCHEMA))

    def saved_state(task_id):
        with queue._connect() as conn:
            row = conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?',
                               (task_id,)).fetchone()
        return json.loads(row[0])['metadata']['single_loop_checkpoint'] if row else {}

    original = router.generate_json
    def generate(request):
        before = saved_state(request.task_id)
        try:
            result = original(request)
        except Exception as exc:
            decisions.append({'error': type(exc).__name__})
            raise
        value = result.json_value if isinstance(result.json_value, dict) else {}
        decisions.append({'tool': value.get('tool_id'), 'kind': value.get('kind'),
                          'proposed_study': value.get('arguments')
                          if value.get('tool_id') == REVISE_CHECKS_TOOL_ID else None,
                          'study': before.get('state', {}).get('study_assessment'),
                          'usage': result.usage})
        return result

    monkeypatch.setattr(router, 'generate_json', generate)
    daemon = V2Daemon(runtime, daemon_id='dojo-study-progress', experimental_owner_only=True)
    monkeypatch.setattr(daemon, '_acquire_single_instance_lock', lambda: None)
    monkeypatch.setattr(daemon, '_release_single_instance_lock', lambda: None)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='dojo-study-', dir='/private/tmp') as socket_dir:
        socket = os.path.join(socket_dir, 'owner.sock')
        daemon.ipc = V2DaemonServer(daemon, socket_path=socket, experimental_owner_ingress=True)
        daemon.start()
        try:
            client = V2DaemonClient(socket)
            receipt = client.request('experimental_owner_ingress', prompt=GOAL)
            message = receipt['message_id']
            status = client.request('experimental_owner_status', message_id=message)
            while status['status'] in {'pending', 'processing'} and time.monotonic() - started < timeout:
                time.sleep(.05)
                status = client.request('experimental_owner_status', message_id=message)
            checkpoint = saved_state(message)
            draft = ack = None
            if status['status'] == 'ready':
                draft = client.request('experimental_owner_take_draft', message_id=message)
                ack = client.request('experimental_owner_ack_draft', message_id=message,
                                     acknowledgement_token=draft['acknowledgement_token'])
            history = [event.content for event in conversation.list(owner_user_id=owner.user_id)
                       if event.role == 'assistant']
            return {'status': status, 'calls': calls, 'decisions': decisions,
                    'answer': draft['message'] if draft else None, 'ack': ack, 'history': history,
                    'state': checkpoint.get('state'), 'elapsed': round(time.monotonic() - started, 3),
                    'usage': TaskBudget.from_dict(checkpoint['budget']).usage() if checkpoint else None}
        finally:
            daemon.stop()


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
                action = _tool(WEB_SEARCH_TOOL_ID, {'query': 'fictional pantry current collection rules'})
            elif self.call == 7:
                assert 'Publish the desk release record' in prompt
                action = _tool(WEB_FETCH_TOOL_ID, {'url': DESK_RELEASE_URL})
            elif self.call == 9:
                assert 'Previous Study assessment' in prompt and '"status": "waiting"' in prompt
                assert 'Planner owns scope and the next action' in prompt
                action = _answer(REPLY)
            else:
                assert REVISE_CHECKS_TOOL_ID in prompt
                study_only = 'This decision is Study' in prompt
                assert study_only == (self.call in (4, 8))
                if study_only:
                    properties = request.output_schema['properties']
                    assert properties['tool_id']['enum'] == [REVISE_CHECKS_TOOL_ID]
                    assert properties['arguments']['required'] == ['assessment']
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

    provider = Scripted()
    result = _capture(InferenceRouter(provider=provider, default_profile=ModelProfile('fixture', 'fixture', 'offline')),
                      tmp_path, monkeypatch)
    assert result['status']['status'] == 'ready', result
    assert result['answer'] == REPLY and result['history'] == [REPLY]
    assert result['ack']['status'] == 'client_acknowledged'
    assert [outcome for _, outcome in result['calls']] == [LABEL, LABEL, REFINEMENT, 'pending']
    assert result['usage']['charged'] == {'actions': 4, 'model_calls': 9, 'input_tokens': 900, 'output_tokens': 180}
    state = CandidateState.restore(result['state'])
    assert state.snapshot() == result['state']
    criteria = study_criteria(state, state.evidence_sources)
    assert [(criterion['id'], criterion['status']) for criterion in criteria] == [
        ('batch-label', 'satisfied'), ('collection-date', 'open')]
    assert study_criteria(state, state.evidence_sources[1:]) == ()
    statuses = [item['study']['assessment']['status'] for item in result['decisions'] if item.get('study')]
    assert ('stagnant' in statuses) == (invalid == 'none')
    assert statuses[0] == 'advancing' and statuses[-1] == 'waiting'


@pytest.mark.skipif(not os.environ.get('ALPHONSE_DOJO_STUDY_MODEL'), reason='Set an authorized model explicitly.')
def test_dojo_study_model_selected(tmp_path, monkeypatch):
    model = os.environ['ALPHONSE_DOJO_STUDY_MODEL']
    router = build_inference_router_from_settings(InferenceSettingsRecord(model_id=model))
    result = _capture(router, tmp_path, monkeypatch, timeout=145)
    print(json.dumps({'model': model, **result}, ensure_ascii=False, sort_keys=True))
    assert result['status']['status'] == 'ready', result['status']
