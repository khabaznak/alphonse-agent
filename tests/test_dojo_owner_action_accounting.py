"""Action accounting and useful work over the ordinary owner IPC path."""

from dataclasses import replace
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import pytest

from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.core import ToolDescriptor, ToolKind
from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.intelligence.simple_loop.study import REVISE_CHECKS_TOOL_ID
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

FIRST_URL = 'https://example.test/pantry/record/A'
SHELF_LOG = 'https://partner.test/pantry/shelf-log'
READINGS = dict(zip('ABCDEFGHIJKL', (16, 42, 31, 11, 25, 27, 33, 47, 22, 54, 19, 36)))
RECORD_URLS = [f'https://example.test/pantry/record/{label}' for label in READINGS]
GOAL = (
    'The fictional pantry placed twelve displayed weight certificates for sealed kits A through L '
    'in a series starting at ' + FIRST_URL + '. Each certificate links to the next. '
    'Which kit weighed the most and what were the recorded weights in grams? '
    'I need the complete roster before confirming the highest reading.'
)
CAP_GOAL = (
    'Los doce certificados ficticios de peso, de A a L, empiezan en ' + FIRST_URL + '. '
    'Cada uno enlaza al siguiente. ¿Qué lote pesó más? Dame los pesos verificados. '
    'Limita este pedido a tres consultas de herramientas. Si quedan certificados sin revisar, indícalo.'
)
UNCHANGED_GOAL = (
    'The fictional pantry search keeps surfacing an old flyer for kit A. Verify the current weight '
    'from the staffed shelf log at ' + SHELF_LOG + ' if the search cannot establish it.'
)
FULL_REPORT = 'Weights in grams: ' + ', '.join(f'{label}={grams}' for label, grams in READINGS.items()) + '. J is heaviest.'
PARTIAL_REPORT = 'Verifiqué tres certificados: A=16 g, B=42 g y C=31 g. Quedan nueve sin revisar. No puedo confirmar el máximo.'
UNCHANGED_REPORT = 'The old flyer did not verify the current weight. The staffed shelf log records A=16 g.'


def _tool(tool_id, arguments):
    return {'kind': 'tool', 'tool_id': tool_id, 'arguments': arguments, 'text': None}


def _answer(text):
    return {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': text}


def _study(ref, *, stagnant=False, satisfied=False):
    assessment = {
        'status': 'stagnant' if stagnant else 'advancing',
        'basis': 'unchanged' if stagnant else 'evidence',
        'reason': 'The search repeated the same old flyer.' if stagnant else 'This record verifies a weight.',
        'evidence_refs': [ref],
        'criteria': [{
            'id': 'current-weights',
            'description': 'Verify the current weights for the requested kits.',
            'status': 'satisfied' if satisfied else 'open',
            'evidence_refs': [ref],
            'resolves_when': '' if satisfied else 'The relevant official kit records provide the weights.',
            'target_id': None,
        }],
    }
    return _tool(REVISE_CHECKS_TOOL_ID, {'assessment': assessment})


def _checked_result(raw):
    return InferenceResult(json_value=raw, raw_response=json.dumps(raw),
                           usage={'input_tokens': 100, 'output_tokens': 20})


class ScriptedPlanner:
    supports_image_input = False

    def __init__(self, scenario):
        self.scenario = scenario

    def generate_json(self, request):
        prompt = request.prompt
        refs = re.findall(r'^\[(owner-read:[a-f0-9]+)\] Observation:', prompt, flags=re.MULTILINE)
        if request.metadata.get('owner_failure_recovery') is True:
            assert self.scenario == 'capped' and 'tool action limit' in prompt
            assert all(f'{label}={READINGS[label]} g' in prompt for label in 'ABC')
            assert 'D=11 g' not in prompt
            return _checked_result({'reply': PARTIAL_REPORT, 'language': 'es'})
        if self.scenario == 'capped':
            assert 'owner set a maximum of 3 tool actions' in prompt
            assert 'Limita este pedido a tres consultas' in prompt
        if self.scenario == 'unchanged':
            return _checked_result(self._unchanged(prompt, refs))
        if (len(refs) == 1 and 'Previous Study assessment' not in prompt
                or 'This decision is Study' in prompt):
            return _checked_result(_study(refs[-1], satisfied=len(refs) == len(READINGS)))
        if len(refs) == len(READINGS):
            assert '"status": "satisfied"' in prompt
            return _checked_result(_answer(FULL_REPORT))
        return _checked_result(_tool(WEB_FETCH_TOOL_ID, {'url': RECORD_URLS[len(refs)]}))

    def _unchanged(self, prompt, refs):
        if 'This decision is Study' in prompt:
            duplicated = len(refs) == 2
            if duplicated:
                assert 'latest observation repeats an unchanged outcome' in prompt
            return _study(refs[-1], stagnant=duplicated, satisfied=len(refs) == 3)
        if not refs:
            return _tool(WEB_SEARCH_TOOL_ID, {'query': 'fictional pantry kit A weight'})
        if len(refs) == 1:
            return _tool(WEB_SEARCH_TOOL_ID, {'query': 'find the current weight of pantry kit A'})
        if len(refs) == 2:
            assert '"status": "stagnant"' in prompt
            return _tool(WEB_FETCH_TOOL_ID, {'url': SHELF_LOG})
        return _answer(UNCHANGED_REPORT)


def run_case(root, router, scenario, *, timeout=18, refresh_owner_history=False):
    path = root / 'owner.sqlite'
    users = V2UserStore(path)
    owner = users.onboard(display_name='Fictional pantry owner', users_root=root / 'users')
    queue = SQLiteMessageQueue(path, experimental_claim_fencing=True)
    conversation = SQLiteConversationStore(path)
    runtime = build_runtime_host(user_store=users, messages=queue,
        question_store=SQLiteQuestionStore(path), conversation_store=conversation,
        outbox=SQLiteOutboundStore(path), inference=router,
        experimental_owner_read=True, owner_selected_draft_sink=lambda *_: None)
    dispatches, trace = [], []
    original_generate = router.generate_json

    def generate(request):
        try:
            result = original_generate(request)
        except Exception as error:
            trace.append({'event': 'inference_error', 'category': type(error).__name__})
            raise
        selected = result.json_value if isinstance(result.json_value, dict) else {}
        trace.append({'event': 'decision', 'tool': selected.get('tool_id'),
                      'kind': selected.get('kind'), 'arguments': selected.get('arguments'),
                      'copy': selected.get('reply') if request.metadata.get('owner_failure_recovery') is True else None,
                      'usage': result.usage})
        return result

    def fetch(arguments):
        url = arguments['url']
        if url == SHELF_LOG:
            text = 'Current staffed shelf log: kit A=16 g.'
        elif url in RECORD_URLS:
            index = RECORD_URLS.index(url)
            label = list(READINGS)[index]
            text = f'Official displayed certificate: kit {label}={READINGS[label]} g.'
            if index + 1 < len(RECORD_URLS):
                text += ' Next certificate: ' + RECORD_URLS[index + 1]
        else:
            raise ValueError('fixture_record_unavailable')
        dispatches.append((WEB_FETCH_TOOL_ID, url, text))
        trace.append({'event': 'dispatch', 'tool': WEB_FETCH_TOOL_ID, 'target': url, 'result': text})
        return {'url': url, 'final_url': url, 'status_code': 200, 'content_type': 'text/plain',
                'title': 'Fictional pantry certificate', 'text': text, 'truncated': False}

    def search(arguments):
        query = arguments['query']
        stale = 'Old flyer estimated 20 g. Find the current measurement in the staffed shelf log at ' + SHELF_LOG
        dispatches.append((WEB_SEARCH_TOOL_ID, query, stale))
        trace.append({'event': 'dispatch', 'tool': WEB_SEARCH_TOOL_ID, 'target': query, 'result': stale})
        return {'query': query, 'provider': 'searxng', 'result_count': 1, 'answers': [], 'suggestions': [],
                'results': [{'title': 'Old flyer', 'content': stale, 'url': 'https://example.test/pantry/flyer'}]}

    fetch_tool = build_web_fetch_tool_definition(WebToolsSettings(enabled=True, searxng_base_url='https://example.test'))
    runtime.core.tools.register(replace(fetch_tool, callable=fetch))
    runtime.core.tools.register(ToolDefinition(
        ToolDescriptor(WEB_SEARCH_TOOL_ID, 'web_search', ToolKind.NATIVE,
                       'Search the fictional pantry index.', WEB_SEARCH_ARGUMENT_SCHEMA, read_only=True),
        search, WEB_SEARCH_ARGUMENT_SCHEMA))
    daemon = V2Daemon(runtime, daemon_id='dojo-action-accounting', experimental_owner_only=True)
    daemon._acquire_single_instance_lock = lambda: None
    daemon._release_single_instance_lock = lambda: None

    with TemporaryDirectory(prefix='dojo-act-', dir='/tmp') as socket_dir:
        socket = Path(socket_dir) / 'owner.sock'
        daemon.ipc = V2DaemonServer(daemon, socket_path=socket, experimental_owner_ingress=True)
        router.generate_json = generate
        started = monotonic()
        try:
            daemon.start()
            client = V2DaemonClient(socket)
            goal = {'advancing': GOAL, 'unchanged': UNCHANGED_GOAL, 'capped': CAP_GOAL}[scenario]
            cap = {'max_tool_actions': 3} if scenario == 'capped' else {}
            message = client.request('experimental_owner_ingress', prompt=goal, **cap)['message_id']
            status = client.request('experimental_owner_status', message_id=message)
            while status['status'] in {'pending', 'processing'} and monotonic() - started < timeout:
                sleep(.04)
                status = client.request('experimental_owner_status', message_id=message)
            draft = ack = None
            if status['status'] == 'ready':
                draft = client.request('experimental_owner_take_draft', message_id=message)
                ack = client.request('experimental_owner_ack_draft', message_id=message,
                                     acknowledgement_token=draft['acknowledgement_token'])['status']
            with queue._connect() as conn:
                row = conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?',
                                   (message,)).fetchone()
            checkpoint = json.loads(row['task_state_json'])['metadata'] if row else {}
            envelope = checkpoint.get('single_loop_checkpoint')
            budget = envelope['budget'] if envelope else None
            checked_history = None
            if refresh_owner_history:
                daemon.stop()
                restarted = V2Daemon(runtime, daemon_id='dojo-action-restarted', experimental_owner_only=True)
                restarted._acquire_single_instance_lock = lambda: None
                restarted._release_single_instance_lock = lambda: None
                restarted.ipc = V2DaemonServer(restarted, socket_path=socket.with_name('checked.sock'),
                                               experimental_owner_ingress=True)
                restarted.start()
                try:
                    fresh = V2DaemonClient(restarted.ipc.socket_path)
                    checked_history = fresh.request('desktop_conversation_history', user=owner.user_id,
                                                     include_private_cards=True)['messages']
                finally:
                    restarted.stop()
            return {'status': status, 'checked_history': checked_history, 'dispatches': dispatches, 'trace': trace, 'draft': draft and draft['message'],
                    'ack': ack, 'elapsed_seconds': round(monotonic() - started, 3),
                    'assistant_history': [event.content for event in conversation.list(owner_user_id=owner.user_id)
                                          if event.role == 'assistant'],
                    'state': envelope['state'] if envelope else None, 'budget': budget,
                    'max_tool_actions': checkpoint.get('max_tool_actions'),
                    'usage': TaskBudget.from_dict(budget).usage() if budget else None}
        finally:
            daemon.stop()
            router.generate_json = original_generate


@pytest.mark.parametrize('scenario', ['advancing', 'unchanged', 'capped'])
def test_owner_action_accounting_over_normal_ingress(tmp_path, scenario):
    router = InferenceRouter(provider=ScriptedPlanner(scenario),
                             default_profile=ModelProfile('fixture', 'scripted', 'owner-action-accounting'))
    result = run_case(tmp_path, router, scenario)
    assert result['budget']['limits']['total']['actions'] == (3 if scenario == 'capped' else None)
    assert result['usage']['charged']['actions'] == len(result['dispatches'])
    assert result['usage']['in_flight'] == result['usage']['unknown_usage'] == []

    if scenario == 'capped':
        assert [target for _, target, _ in result['dispatches']] == RECORD_URLS[:3]
        assert result['max_tool_actions'] == 3
        assert result['status'] == {'status': 'failed', 'failure_code': 'action_limit',
                                    'failure_recovery': {'reply': PARTIAL_REPORT, 'language': 'es'}}
        assert result['state']['study_assessment']['assessment']['criteria'][0]['status'] == 'open'
        assert len(result['state']['evidence_sources']) == 3
        assert result['draft'] is None and result['assistant_history'] == []
    else:
        text = FULL_REPORT if scenario == 'advancing' else UNCHANGED_REPORT
        assert result['status']['status'] == 'ready', result
        assert result['draft'] == text and result['assistant_history'] == [text]
        assert result['ack'] == 'client_acknowledged'
        if scenario == 'advancing':
            assert [target for _, target, _ in result['dispatches']] == RECORD_URLS
            assert len(result['state']['evidence_sources']) == 12
            assert result['usage']['charged'] == {
                'actions': 12, 'model_calls': 25, 'input_tokens': 2500, 'output_tokens': 500,
            }
        else:
            assert [tool for tool, _, _ in result['dispatches']] == [
                WEB_SEARCH_TOOL_ID, WEB_SEARCH_TOOL_ID, WEB_FETCH_TOOL_ID]
            assert result['dispatches'][0][2] == result['dispatches'][1][2]
            assert result['dispatches'][2][1] == SHELF_LOG


@pytest.mark.skipif(not os.environ.get('ALPHONSE_DOJO_ACTION_MODEL'), reason='Set an authorized model explicitly.')
@pytest.mark.parametrize('scenario', ['advancing', 'unchanged', 'capped'])
def test_dojo_owner_action_accounting_model_selected(tmp_path, scenario):
    model = os.environ['ALPHONSE_DOJO_ACTION_MODEL']
    router = build_inference_router_from_settings(InferenceSettingsRecord(model_id=model))
    result = run_case(tmp_path, router, scenario, timeout=600)
    print(json.dumps({'model': model, 'scenario': scenario, **result}, ensure_ascii=False, sort_keys=True))
    assert result['status']['status'] in {'ready', 'failed'}, result['status']
