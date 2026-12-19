"""Disposable owner-worker coverage for MCP settings, discovery and private results."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.intelligence.simple_loop import owner_mcp
from alphonse.agent_v2.core.intelligence.simple_loop.owner_read_recovery import OwnerRecoveryUnavailable
from alphonse.agent_v2.core.intelligence.simple_loop.owner_work_log import owner_work_log
from alphonse.agent_v2.core.io.outbox import SQLiteOutboundStore
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.questions import SQLiteQuestionStore
from alphonse.agent_v2.core.tools.registry import InMemoryToolRegistry
from alphonse.agent_v2.daemon import V2Daemon
from alphonse.agent_v2.integrations.mcp_client import HttpResult
from alphonse.agent_v2.integrations.mcp_management import McpManagement
from alphonse.agent_v2.integrations.store import SQLiteIntegrationStore
from alphonse.agent_v2.ipc import PROTOCOL_VERSION, V2DaemonClient, V2DaemonServer
from alphonse.agent_v2.runtime import build_runtime_host
from alphonse.agent_v2.users import V2UserStore
from test_mcp_connections import CallbackFixture, HomeFixture, READ as HOME_CONTEXT_TOOL, WRITE, WRITE_ARGUMENTS

ENDPOINT = 'http://homeassistant.local:8123/api/mcp'
READ_ARGS = {'server_id': 'ha-fixture', 'revision': 1, 'tool_name': 'GetLiveContext', 'arguments': {}}
DEVICE_OBSERVATION = 'Synthetic living-room temperature is 21.6 °C.'


class FixtureService:
    def __init__(self, available):
        self.available = available
        self.calls = []

    def valid_read_grant(self, actor, *, server_id, revision, tool_name):
        return (self.available and actor == self.actor and server_id == 'ha-fixture'
                and type(revision) is int and revision == 1 and tool_name == 'GetLiveContext')

    def valid_read_grant_locked(self, connection, actor, **values):
        assert connection.in_transaction
        return self.valid_read_grant(actor, **values)

    def available_reads(self, actor):
        if not self.valid_read_grant(actor, **{key: READ_ARGS[key] for key in ('server_id', 'revision', 'tool_name')}):
            return []
        return [{'server_id': 'ha-fixture', 'server_name': 'Home Assistant', 'revision': 1,
                 'name': 'GetLiveContext', 'title': 'Get live context',
                 'description': 'Read the fixture sensor state.', 'input_schema': {
                     'type': 'object', 'properties': {}, 'additionalProperties': False,
                 }}]

    def available_writes(self, actor):
        return []

    def call_read(self, actor, *, server_id, revision, tool_name, arguments, guard):
        guard()
        assert actor == self.actor
        assert (server_id, revision, tool_name, arguments) == ('ha-fixture', 1, 'GetLiveContext', {})
        self.calls.append(tool_name)
        return {'content': [DEVICE_OBSERVATION]}


class ScriptedProvider:
    supports_image_input = False

    def __init__(self, tool_id, arguments):
        self.tool_id = tool_id
        self.arguments = arguments
        self.requests = []

    def generate_json(self, request):
        self.requests.append(request)
        if len(self.requests) == 1:
            action = {'kind': 'tool', 'tool_id': self.tool_id, 'arguments': self.arguments, 'text': None}
        else:
            assert self.tool_id == owner_mcp.SETUP_TOOL or '21.6' in request.prompt
            action = {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': 'La sala está a 21.6 °C.'}
        return InferenceResult(json_value=action, raw_response=json.dumps(action),
                               usage={'input_tokens': 100, 'output_tokens': 20})


class FixtureMcpScopeReviewer:
    def __init__(self, provider, review):
        self.provider = provider
        self.review = review

    @property
    def supports_image_input(self):
        return self.provider.supports_image_input

    def generate_json(self, request):
        if request.metadata.get('owner_reasoning_review') != 'mcp_operation_scope':
            return self.provider.generate_json(request)
        result = {'supported': self.review(request)}
        return InferenceResult(json_value=result, raw_response=json.dumps(result),
                               usage={'input_tokens': 100, 'output_tokens': 20})


@pytest.fixture
def owner_worker(tmp_path, monkeypatch, secure_vault):
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: tmp_path))
    path = tmp_path / 'fixture.sqlite'
    monkeypatch.setenv('ALPHONSE_V2_DB_PATH', str(path))
    users = V2UserStore(path)
    users.onboard(display_name='Synthetic owner', users_root=tmp_path / 'users')
    queue = SQLiteMessageQueue(path, experimental_claim_fencing=True)
    daemons = []

    def start(provider, service, *, telegram_client=None, socket_path=None, daemon_id='mcp-fixture', scope_review=True):
        if scope_review is not None:
            review = scope_review if callable(scope_review) else lambda _: scope_review
            provider = FixtureMcpScopeReviewer(provider, review)
        integration_store = SQLiteIntegrationStore(path, credential_vault=secure_vault)
        if telegram_client is not None:
            from alphonse.agent_v2.core.intelligence.simple_loop import owner_telegram_listener as module
            users.bind_address(user_id=users.admin_user().user_id, integration_id='fixture-telegram',
                               provider_key='telegram', provider_user_id='123')
            integration_store.upsert(integration_id='fixture-telegram', provider_key='telegram',
                display_name='Fixture Telegram', enabled=True, config={'allowed_chat_ids': ['123']})
            monkeypatch.setattr(integration_store, 'resolve_credentials', lambda _: {'bot_token': 'fixture'})
            listener = module.TelegramOwnerListener
            monkeypatch.setattr(module, 'TelegramOwnerListener', lambda q, s, i: listener(
                q, s, i, client_factory=lambda **_: telegram_client,
                clock=lambda: datetime.fromtimestamp(1000, timezone.utc), poll_interval=.1))
        runtime = build_runtime_host(user_store=users, messages=queue,
            integration_store=integration_store,
            question_store=SQLiteQuestionStore(path), conversation_store=SQLiteConversationStore(path),
            outbox=SQLiteOutboundStore(path), tools=InMemoryToolRegistry(), coding_skill_service=object(),
            inference=InferenceRouter(provider=provider, default_profile=ModelProfile('test', 'fixture', 'offline')),
            experimental_owner_read=True, owner_selected_draft_sink=lambda *_: None)
        if callable(service):
            runtime.mcp_management = service(runtime)
        else:
            service.actor = users.admin_user().user_id
            runtime.mcp_management = service
        daemon = V2Daemon(runtime, daemon_id=daemon_id, experimental_owner_only=True,
                          owner_telegram_enabled=telegram_client is not None)
        if socket_path is None:
            monkeypatch.setattr(daemon, '_acquire_single_instance_lock', lambda: None)
            monkeypatch.setattr(daemon, '_release_single_instance_lock', lambda: None)
            monkeypatch.setattr(daemon.ipc, 'start', lambda: None)
            monkeypatch.setattr(daemon.ipc, 'stop', lambda: None)
        else:
            from alphonse.agent_v2 import daemon as daemon_module

            monkeypatch.setattr(daemon_module, 'default_socket_path', lambda: socket_path.with_name('daemon.sock'))
            daemon.ipc = V2DaemonServer(daemon, str(socket_path))
        daemon.start()
        daemons.append(daemon)
        return daemon, queue

    yield start
    for daemon in daemons:
        daemon.stop()


def _submit(daemon, queue, prompt):
    message_id = queue.enqueue_trusted_local_owner(prompt=prompt, peer_uid=os.getuid())
    deadline = time.monotonic() + 6
    while time.monotonic() < deadline:
        status = daemon.owner_message_status(message_id)
        if status not in {'pending', 'processing'}:
            return message_id, status
        time.sleep(.01)
    pytest.fail('Owner worker did not complete the fixture turn')


@pytest.mark.parametrize('prompt', [f'Connect Home Assistant at {ENDPOINT}.',
    f'Conecta Home Assistant en {ENDPOINT}.'])
def test_conversation_drafts_exact_endpoint_without_network(owner_worker, prompt):
    provider = ScriptedProvider(owner_mcp.SETUP_TOOL, {'endpoint': ENDPOINT, 'display_name': 'Home Assistant'})
    service = FixtureService(False)
    daemon, queue = owner_worker(provider, service)
    message_id, status = _submit(daemon, queue, prompt)
    assert status == 'ready', daemon.owner_message_status_payload(message_id)
    assert len(provider.requests) == 1  # The host renders the verified draft receipt.
    from alphonse.agent_v2.core.intelligence.simple_loop.task_budget import TaskBudget
    with queue._connect() as conn:
        raw = json.loads(conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?',
                                      (message_id,)).fetchone()[0])
    budget = TaskBudget.from_dict(raw['metadata']['single_loop_checkpoint']['budget'])
    assert budget.usage() == {'charged': {'actions': 1, 'model_calls': 1, 'input_tokens': 100, 'output_tokens': 20},
                              'in_flight': [], 'unknown_usage': []}
    assert owner_mcp.SETUP_TOOL in provider.requests[0].prompt
    assert owner_mcp.READ_TOOL not in provider.requests[0].prompt
    pickup = daemon.take_owner_desktop_draft(message_id)
    assert pickup['mcp_setup_draft'] == {'endpoint': ENDPOINT, 'display_name': 'Home Assistant'}
    assert pickup['message'] == owner_mcp.SETUP_MESSAGE
    daemon.acknowledge_owner_desktop_draft(message_id, pickup['acknowledgement_token'])
    history = daemon.desktop_conversation_history(user=service.actor, include_verified_private_cards=True)
    assert history[-1]['private_card'] == {'provider': 'mcp_setup', 'draft': pickup['mcp_setup_draft']}
    assert service.calls == []


def test_conversation_cannot_draft_a_model_supplied_url(owner_worker):
    provider = ScriptedProvider(owner_mcp.SETUP_TOOL, {'endpoint': ENDPOINT})
    service = FixtureService(False)
    daemon, queue = owner_worker(provider, service)
    _, status = _submit(daemon, queue, 'Please integrate with Home Assistant.')
    assert status != 'ready'
    assert service.calls == []


@pytest.mark.parametrize('revocation', ['none', 'before_pickup', 'before_ack'])
def test_home_assistant_read_is_bound_to_current_access(owner_worker, revocation):
    provider = ScriptedProvider(owner_mcp.READ_TOOL, READ_ARGS)
    service = FixtureService(True)
    daemon, queue = owner_worker(provider, service)
    message_id, status = _submit(daemon, queue, '¿Cuál es la temperatura de la sala?')
    assert status == 'ready', daemon.owner_message_status_payload(message_id)
    assert service.calls == ['GetLiveContext']

    assert owner_mcp.READ_TOOL in provider.requests[0].prompt
    if revocation == 'before_pickup':
        service.available = False
        with pytest.raises(ValueError, match='owner_desktop_sources_withheld'):
            daemon.take_owner_desktop_draft(message_id)
    else:
        pickup = daemon.take_owner_desktop_draft(message_id)
        assert pickup['private_mcp_read'] is True
        assert pickup['message'] == 'La sala está a 21.6 °C.'
        if revocation == 'before_ack':
            service.available = False
            with pytest.raises(ValueError, match='owner_desktop_sources_withheld'):
                daemon.acknowledge_owner_desktop_draft(message_id, pickup['acknowledgement_token'])
        else:
            daemon.acknowledge_owner_desktop_draft(message_id, pickup['acknowledgement_token'])
            history = daemon.desktop_conversation_history(user=service.actor)
            assert history[-1]['content'] == owner_mcp.READ_RECEIPT
            assert '21.6' not in history[-1]['content']
    if revocation != 'none':
        payload = daemon.owner_message_status_payload(message_id)
        assert payload['failure_recovery']['rows'] == [{'source': 'mcp', 'status': 'withheld'}]
        assert '21.6' not in repr(payload)
    assert service.calls == ['GetLiveContext']


def test_held_private_mcp_read_yields_to_separate_conversation(owner_worker):
    from tempfile import TemporaryDirectory
    from threading import Event

    from test_owner_calendar import worker_status

    entered, release = Event(), Event()

    class HeldRead(FixtureService):
        def stop(self):
            pass

        def call_read(self, actor, **arguments):
            response = super().call_read(actor, **arguments)
            entered.set()
            assert release.wait(10), 'the synthetic MCP read was never released'
            return response

    class Planner(ScriptedProvider):
        def generate_json(self, request):
            if self.requests and request.task_id != self.requests[0].task_id:
                assert DEVICE_OBSERVATION not in request.prompt
                assert owner_mcp.READ_TOOL not in {item.tool_id for item in request.tools}
                action = {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': 'Seven.'}
                return InferenceResult(json_value=action, raw_response=json.dumps(action),
                                       usage={'input_tokens': 100, 'output_tokens': 20})
            return super().generate_json(request)

    service = HeldRead(True)
    with TemporaryDirectory(prefix='mcp-yield-', dir='/tmp') as directory:
        path = Path(directory) / 'owner.sock'
        daemon, _ = owner_worker(Planner(owner_mcp.READ_TOOL, READ_ARGS), service, socket_path=path)
        try:
            client = V2DaemonClient(path)

            def state(message_id):
                return client.request('experimental_owner_status', message_id=message_id)

            def delivered(message_id):
                assert worker_status(lambda: state(message_id)['status']) == 'ready'
                draft = client.request('experimental_owner_take_draft', message_id=message_id)
                assert client.request('experimental_owner_ack_draft', message_id=message_id,
                    acknowledgement_token=draft['acknowledgement_token'])['status'] == 'client_acknowledged'
                return draft

            original = client.request('experimental_owner_ingress', prompt='¿Cuál es la temperatura de la sala?')['message_id']
            assert entered.wait(5)
            assert state(original) == {'status': 'pending', 'foreground_waiting': True, 'foreground_yielded': True}
            separate = client.request('experimental_owner_ingress', prompt='What is three plus four?',
                                      separate_conversation=True)['message_id']
            assert delivered(separate)['message'] == 'Seven.'
            assert state(original)['foreground_waiting'] is True
            assert service.calls == ['GetLiveContext']
            assert not release.is_set()
            release.set()
            original_draft = delivered(original)
            assert original_draft['private_mcp_read'] is True and '21.6 °C' in original_draft['message']
            history = daemon.desktop_conversation_history(user=service.actor)
            assert [item['content'] for item in history if item['role'] == 'assistant'] == ['Seven.', owner_mcp.READ_RECEIPT]
            assert service.calls == ['GetLiveContext']
        finally:
            release.set()
            daemon.stop()


def test_owner_uses_home_assistant_connection_committed_via_admin_ipc(owner_worker):
    home = HomeFixture()
    provider = ScriptedProvider(owner_mcp.READ_TOOL, {})

    def connect_runtime(runtime):
        return McpManagement(runtime.integration_store, runtime.user_store, http=home, browser=home.open_browser,
                             callback_factory=CallbackFixture)

    daemon, queue = owner_worker(provider, connect_runtime)
    daemon.ipc._accepting_handlers = True
    peer = SimpleNamespace(getpeereid=lambda: (os.getuid(), 0))

    def request(action, **values):
        return daemon.ipc._mcp_management(peer, {
            'version': PROTOCOL_VERSION, 'params': {'action': action, 'values': values},
        })

    home.sensor = DEVICE_OBSERVATION
    draft = request('prepare', endpoint=ENDPOINT)
    assert draft['stage'] == 'signin' and request('list')['servers'] == []
    request('open_signin', draft_id=draft['id'])
    state, = home.authorization['state']
    completion = daemon.runtime.mcp_management._callback.complete
    assert completion(state, 'disposable-auth-code')
    assert request('status', draft_id=draft['id'])['stage'] == 'review'
    server = request('commit', draft_id=draft['id'], tool_names=[HOME_CONTEXT_TOOL])
    provider.arguments = {
        'server_id': server['id'], 'revision': server['revision'], 'tool_name': HOME_CONTEXT_TOOL, 'arguments': {},
    }
    message_id, status = _submit(daemon, queue, '¿Cuál es la temperatura actual en la sala?')
    assert status == 'ready', daemon.owner_message_status_payload(message_id)
    assert home.calls == [(HOME_CONTEXT_TOOL, {})]
    pickup = daemon.take_owner_desktop_draft(message_id)
    assert pickup['private_mcp_read'] is True and '21.6 °C' in pickup['message']
    daemon.acknowledge_owner_desktop_draft(message_id, pickup['acknowledgement_token'])


@pytest.mark.parametrize(('case', 'state', 'error_code', 'visible'), [
    ('confirmed', True, None, 'Home Assistant reports the device is on.'),
    ('copy_unavailable', True, None, 'Home Assistant reports the device is on.'),
    ('forged_copy', False, None, 'Home Assistant reports the device is off.'),
    ('lost_response', True, 'mcp_endpoint_unreachable', 'Home Assistant reports the device is on.'),
    ('rejected', False, 'mcp_tool_failed', 'Home Assistant could not match the command to an exposed device.'),
    ('rpc_error', False, 'mcp_rpc_error', 'The MCP server returned a JSON-RPC error.'),
    ('denied', False, 'mcp_server_unavailable', 'Review the connection in Settings'),
    ('mismatch', False, None, 'Home Assistant informa que el dispositivo está apagado.'),
    ('ambiguous', True, None, 'More than one device matched in Home Assistant'),
    ('readback_error', True, 'mcp_tool_failed', 'The follow-up state check failed.'),
    ('readback_not_approved', True, None, 'Enable GetLiveContext for this connection in Integrations.'),
])
def test_admin_approved_legacy_tool_controls_fixture_once(owner_worker, case, state, error_code, visible):
    secret_canary = 'credential-from-untrusted-tool-error'

    class ControlHome(HomeFixture):
        def request(self, method, url, **options):
            request = json.loads(options['body'])
            if request['method'] == 'tools/call':
                name = request['params']['name']
                if name == WRITE and case in ('rejected', 'rpc_error', 'denied'):
                    options['guard']()
                    self.calls.append((name, request['params']['arguments']))
                    if case == 'denied':
                        return HttpResult(403, {}, None)
                    if case == 'rpc_error':
                        return HttpResult(200, {}, {'jsonrpc': '2.0', 'id': request['id'],
                            'error': {'code': -32602, 'message': secret_canary}})
                    payload = {'error': {'code': 'no_valid_targets', 'message': secret_canary}}
                    return HttpResult(200, {}, {'jsonrpc': '2.0', 'id': request['id'],
                        'result': {'content': [{'type': 'text', 'text': json.dumps(payload)}], 'isError': True}})
                if name == self.context_tool_name:
                    rows = [
                        {'names': 'Decoy fixture light', 'domain': 'light', 'state': 'on'},
                        {'names': 'Synthetic porch light', 'domain': 'light', 'state': 'on' if self.lamp_on else 'off'},
                    ]
                    if case == 'ambiguous':
                        rows.append({'names': 'Synthetic porch light', 'domain': 'light', 'state': 'off'})
                    self.sensor = json.dumps({'success': True, 'result': rows})
            response = super().request(method, url, **options)
            if request['method'] == 'tools/call':
                name = request['params']['name']
                if name == WRITE and case in ('mismatch', 'forged_copy'):
                    self.lamp_on = False
                if name == self.context_tool_name and case == 'readback_error':
                    response.data['result']['isError'] = True
                    response.data['result']['content'][0]['text'] = secret_canary
            return response

    class ControlProvider(ScriptedProvider):
        def generate_json(self, request):
            if not request.metadata.get('owner_mcp_reply_copy'):
                return super().generate_json(request)
            self.requests.append(request)
            if case == 'copy_unavailable':
                raise RuntimeError('Disposable copy transport unavailable')
            source = json.loads(request.prompt.rsplit('\n\n', 1)[-1])
            reply = source['receipt']
            if case == 'mismatch':
                assert 'apaga' not in reply and 'device is off' in reply
                reply = ('Home Assistant informa que el dispositivo está apagado. '
                         'Se pidió que se encendiera. Revisa el dispositivo en Home Assistant.')
            if case == 'forged_copy':
                reply = 'Confirmé que la luz quedó encendida.'
            return InferenceResult(json_value={'reply': reply}, usage={'input_tokens': 13_450, 'output_tokens': 32})

    home = ControlHome()
    home.legacy = True
    home.changed = True  # Exercise the legacy snapshot without a read-only annotation.
    home.lose_write_response = case == 'lost_response'
    provider = ControlProvider(owner_mcp.WRITE_TOOL, {})

    def connect_runtime(runtime):
        return McpManagement(runtime.integration_store, runtime.user_store, http=home,
                             callback_factory=CallbackFixture)

    daemon, queue = owner_worker(provider, connect_runtime)
    judgments = []

    def review_copy(*, receipt, translated):
        judgments.append((receipt, translated))
        return case != 'forged_copy'

    daemon.runtime.core.system_one = SimpleNamespace(review_mcp_receipt_copy=review_copy)
    daemon.ipc._accepting_handlers = True
    peer = SimpleNamespace(getpeereid=lambda: (os.getuid(), 0))

    def admin(action, **values):
        return daemon.ipc._mcp_management(peer, {
            'version': PROTOCOL_VERSION, 'params': {'action': action, 'values': values},
        })

    draft = admin('prepare', endpoint=ENDPOINT, bearer_token=home.access_token)
    expected_calls = [(WRITE, WRITE_ARGUMENTS)]
    approved = [WRITE]
    if case != 'readback_not_approved':
        approved.append(HOME_CONTEXT_TOOL)
        if case != 'denied':
            expected_calls.append((HOME_CONTEXT_TOOL, {}))
    server = admin('commit', draft_id=draft['id'], tool_names=approved)
    assert not home.lamp_on and not home.calls
    provider.arguments = {'server_id': server['id'], 'revision': server['revision'],
                          'tool_name': WRITE, 'arguments': WRITE_ARGUMENTS}
    prompt = 'Enciende la luz del porche de prueba.' if case == 'mismatch' else 'Turn on the synthetic porch light.'
    message_id, status = _submit(daemon, queue, prompt)
    assert status == 'ready', daemon.owner_message_status_payload(message_id)
    assert home.lamp_on is state and home.calls == expected_calls
    if case == 'denied':
        assert admin('list')['servers'][0]['status'] == 'reconnect_required'
    assert len(provider.requests) == 2
    assert provider.requests[1].metadata.get('owner_mcp_reply_copy') is True
    assert provider.requests[1].tools == ()
    assert owner_mcp.WRITE_TOOL in provider.requests[0].prompt
    pickup = daemon.take_owner_desktop_draft(message_id)
    assert visible in pickup['message']
    assert len(judgments) == (1 if case in ('mismatch', 'forged_copy') else 0)
    assert 'Confirmé' not in pickup['message']
    daemon.acknowledge_owner_desktop_draft(message_id, pickup['acknowledgement_token'])
    log = owner_work_log(queue, message_id)
    if error_code:
        assert any(error_code in event['outcome'] for event in log['events'])
    if case == 'rpc_error':
        assert any('JSON-RPC -32602' in event['outcome'] for event in log['events'])
    if case == 'rejected':
        assert any('no_valid_targets' in event['outcome'] for event in log['events'])
    with queue._connect() as connection:
        saved, = connection.execute(
            'SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?', (message_id,),
        ).fetchone()
    assert secret_canary not in saved and secret_canary not in json.dumps(log)
    assert secret_canary not in pickup['message'] and 'Decoy fixture light' not in saved
    assert home.calls == expected_calls


@pytest.mark.parametrize('case', ['large_match', 'no_match', 'ambiguous', 'unavailable'])
def test_legacy_home_assistant_lookup_answers_from_snapshot(owner_worker, case):
    home = HomeFixture()
    home.legacy = True
    home.context_tool_name = 'GetLiveContext'
    home.changed = True
    located = '- names: Lámpara del escritorio\n  domain: light\n  areas: Oficina\n  state: off\n'
    if case == 'large_match':
        entities = ''.join(f'- names: Fixture sensor {index:03}\n  domain: sensor\n  state: 20\n'
                           '  attributes: {unit_of_measurement: C}\n' for index in range(520)) + located
    elif case == 'ambiguous':
        entities = located + '- names: Interruptor del escritorio\n  domain: switch\n  areas: Estudio\n  state: on\n'
    else:
        entities = '- names: Luz de la cochera\n  domain: light\n  state: on\n'
    home.sensor = json.dumps({'success': case != 'unavailable', 'result': 'Live Context:\n' + entities}, ensure_ascii=False)

    class LookupProvider(ScriptedProvider):
        def generate_json(self, request):
            if not self.requests:
                return super().generate_json(request)
            self.requests.append(request)
            self.summary_prompt = request.prompt
            assert ('native.owner_mcp_write' not in request.prompt) is (case != 'unavailable')
            answer = {
                'large_match': 'Encontré Lámpara del escritorio en Oficina. Está apagada.',
                'ambiguous': 'Encontré Lámpara del escritorio en Oficina e Interruptor del escritorio en Estudio. ¿Cuál buscas?',
                'no_match': 'No encontré una coincidencia en las entidades expuestas por Home Assistant.',
                'unavailable': 'No pude recuperar el contexto. Revisa qué entidades están expuestas en Home Assistant.',
            }[case]
            self.answer = answer
            action = {'kind': 'question' if case == 'ambiguous' else 'answer',
                      'tool_id': None, 'arguments': None, 'text': answer}
            return InferenceResult(json_value=action, raw_response=json.dumps(action),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    provider = LookupProvider(owner_mcp.WRITE_TOOL, {})

    def connect_runtime(runtime):
        return McpManagement(runtime.integration_store, runtime.user_store, http=home,
                             callback_factory=CallbackFixture)

    daemon, queue = owner_worker(provider, connect_runtime)
    daemon.ipc._accepting_handlers = True
    peer = SimpleNamespace(getpeereid=lambda: (os.getuid(), 0))

    def admin(action, **values):
        return daemon.ipc._mcp_management(peer, {
            'version': PROTOCOL_VERSION, 'params': {'action': action, 'values': values},
        })

    draft = admin('prepare', endpoint=ENDPOINT, bearer_token=home.access_token)
    server = admin('commit', draft_id=draft['id'], tool_names=['GetLiveContext', WRITE])
    provider.arguments = {'server_id': server['id'], 'revision': server['revision'],
                          'tool_name': 'GetLiveContext', 'arguments': {}, 'query': 'escritorio'}
    message_id, status = _submit(daemon, queue, '¿Ves alguna entidad que tenga un nombre parecido a escritorio?')
    assert status == 'ready', daemon.owner_message_status_payload(message_id)
    assert ('Lámpara del escritorio' in provider.summary_prompt) is (case in ('large_match', 'ambiguous'))
    assert ('Interruptor del escritorio' in provider.summary_prompt) is (case == 'ambiguous')
    assert len(provider.requests) == 2 and home.calls == [('GetLiveContext', {})] and not home.lamp_on
    pickup = daemon.take_owner_desktop_draft(message_id)
    assert pickup['message'] == provider.answer and pickup['kind'] == 'answer'
    assert bool(pickup.get('private_mcp_read')) is (case != 'unavailable')
    daemon.acknowledge_owner_desktop_draft(message_id, pickup['acknowledgement_token'])
    history = daemon.desktop_conversation_history(user=daemon.runtime.user_store.admin_user().user_id)
    assert history[-1]['content'] == (provider.answer if case == 'unavailable' else owner_mcp.READ_RECEIPT)


@pytest.mark.parametrize('overflow', [False, True])
def test_settings_approval_reaches_conversation_and_delivers_legacy_context(owner_worker, overflow):
    class CatalogHome(HomeFixture):
        def request(self, method, url, **kwargs):
            response = super().request(method, url, **kwargs)
            if method == 'POST' and json.loads(kwargs['body'])['method'] == 'tools/list':
                tools = response.data['result']['tools']
                live_context = tools[0]
                del live_context['annotations']
                live_context['description'] = 'Returns live entity names, states and device details. ' * 15
                controls = [{'name': f'Control{i:02}', 'title': 'Fixture control',
                             'description': 'Set the operating mode for a named synthetic device. ' * (10 if overflow else 4),
                             'inputSchema': {'type': 'object', 'properties': {'name': {'type': 'string'},
                                 'mode': {'type': 'string', 'enum': ['home', 'away', 'auto', 'standby']}},
                                 'required': ['name', 'mode'], 'additionalProperties': False}}
                            for i in range(23)]
                tools[:] = controls + [live_context]
            return response

    class CatalogProvider(ScriptedProvider):
        try_revoked = False

        def generate_json(self, request):
            if not self.requests and not self.try_revoked:
                action = {'kind': 'tool', 'tool_id': owner_mcp.CATALOG_TOOL,
                          'arguments': {'query': 'Get Live Context'}, 'text': None}
            else:
                if not self.try_revoked:
                    assert 'Returns live entity names' in request.prompt
                action = {'kind': 'tool', 'tool_id': self.tool_id, 'arguments': self.arguments, 'text': None}
            self.requests.append(request)
            return InferenceResult(json_value=action, raw_response=json.dumps(action),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    home = CatalogHome()
    home.context_tool_name = 'GetLiveContext'
    home.sensor = 'Synthetic entity: light.desk_lamp'
    provider = CatalogProvider(owner_mcp.WRITE_TOOL, {})

    def connect_runtime(runtime):
        return McpManagement(runtime.integration_store, runtime.user_store, http=home,
                             callback_factory=CallbackFixture)

    daemon, queue = owner_worker(provider, connect_runtime)
    daemon.ipc._accepting_handlers = True
    peer = SimpleNamespace(getpeereid=lambda: (os.getuid(), 0))

    def admin(action, **values):
        return daemon.ipc._mcp_management(peer, {
            'version': PROTOCOL_VERSION, 'params': {'action': action, 'values': values},
        })

    draft = admin('prepare', endpoint=ENDPOINT, bearer_token=home.access_token)
    approved = [tool['name'] for tool in draft['tools']]
    server = admin('commit', draft_id=draft['id'], tool_names=approved)
    assert len(approved) == 24 and server['enabled_tools'] == approved
    provider.arguments = {'server_id': server['id'], 'revision': server['revision'],
                          'tool_name': 'GetLiveContext', 'arguments': {}}

    message_id, status = _submit(daemon, queue, 'Usa Get Live Context para encontrar la lámpara del escritorio.')
    assert status == 'ready', daemon.owner_message_status_payload(message_id)
    assert len(provider.requests) == 2
    first_prompt = provider.requests[0].prompt
    assert owner_mcp.CATALOG_TOOL in first_prompt
    assert 'Returns live entity names' not in first_prompt
    assert 'Set the operating mode' not in first_prompt
    assert 'Set the operating mode' not in provider.requests[1].prompt
    assert 'Control00' not in first_prompt
    tools = daemon.runtime.mcp_management.available_writes(daemon.runtime.user_store.admin_user().user_id)
    seen = []
    offset = 0
    while offset is not None:
        page = owner_mcp._catalog_page(tools, {'offset': offset})
        seen.extend(item['tool_name'] for item in page['tools'])
        offset = page['next_offset']
    assert seen == sorted(approved)
    assert home.calls == [('GetLiveContext', {})]
    pickup = daemon.take_owner_desktop_draft(message_id)
    assert pickup['private_mcp_read'] is True and 'light.desk_lamp' in pickup['message']
    daemon.acknowledge_owner_desktop_draft(message_id, pickup['acknowledgement_token'])
    history = daemon.desktop_conversation_history(user=daemon.runtime.user_store.admin_user().user_id)
    assert history[-1]['content'] == owner_mcp.READ_RECEIPT

    revised = admin('update_tools', server_id=server['id'], revision=server['revision'], tool_names=approved[:-1])
    provider.requests.clear()
    provider.try_revoked = True
    provider.arguments['revision'] = revised['revision']
    _submit(daemon, queue, 'Usa Get Live Context otra vez.')
    assert '"tool_name":"GetLiveContext"' not in provider.requests[0].prompt.replace('\\"', '"')
    assert home.calls == [('GetLiveContext', {})]


@pytest.mark.parametrize('revoke_during_handoff', [False, True])
def test_telegram_uses_shared_tool_access_for_lookup_and_control(owner_worker, monkeypatch, revoke_during_handoff):
    from alphonse.agent_v2.core.tools.registry.native.memory import SEARCH_MEMORY_TOOL_ID

    class Telegram:
        def __init__(self):
            self.updates = []
            self.replies = []

        def get_updates(self, *, offset, timeout):
            return [update for update in self.updates if offset is None or update['update_id'] >= offset]

        def submit(self, text):
            identifier = 41 + len(self.updates)
            self.updates.append({'update_id': identifier, 'message': {'date': 1001,
                'message_id': identifier, 'text': text, 'from': {'id': 123},
                'chat': {'id': 123, 'type': 'private'}}})
            return identifier

        def send_message(self, *, chat_id, text):
            self.replies.append((chat_id, text))
            return str(100 + len(self.replies))

    class Home(HomeFixture):
        def request(self, method, url, **options):
            self.sensor = json.dumps({'success': True, 'result': [{'names': 'Synthetic porch light',
                'domain': 'light', 'state': 'on' if self.lamp_on else 'off'},
                {'names': 'Aire Taller Ficticio', 'domain': 'climate', 'state': 'off'}]})
            return super().request(method, url, **options)

    class Provider:
        supports_image_input = False

        def __init__(self):
            self.prompts = []

        def generate_json(self, request):
            if request.metadata.get('owner_reasoning_review'):
                return InferenceResult(json_value={'supported': True}, raw_response='{"supported":true}',
                                       usage={'input_tokens': 100, 'output_tokens': 20})
            self.prompts.append(request.prompt)
            kind, tool, args, text = steps[len(self.prompts) - 1]
            value = {'kind': kind, 'tool_id': tool, 'arguments': args, 'text': text}
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                usage={'input_tokens': 100, 'output_tokens': 20})

    telegram, home, provider = Telegram(), Home(), Provider()
    steps = []
    daemon, queue = owner_worker(provider, lambda runtime: McpManagement(
        runtime.integration_store, runtime.user_store, http=home, callback_factory=CallbackFixture),
        telegram_client=telegram)
    manager = daemon.runtime.mcp_management
    actor = daemon.runtime.user_store.admin_user().user_id
    draft = manager.prepare(actor, endpoint=ENDPOINT, bearer_token=home.access_token)
    server = manager.commit(actor, draft_id=draft['id'], tool_names=[WRITE, HOME_CONTEXT_TOOL])

    def turn(prompt):
        update = telegram.submit(prompt)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            with queue._connect() as conn:
                reply = conn.execute("""SELECT r.text,r.chat_id FROM v2_owner_telegram_replies r
                    JOIN v2_owner_telegram_ingress o ON o.message_id=r.message_id
                    WHERE o.update_id=? AND r.status='finalized'""", (update,)).fetchone()
                if reply:
                    assert reply['chat_id'] == '123'
                    return reply['text']
            time.sleep(.02)
        pytest.fail('The accepted Telegram turn did not deliver a reply')

    lookup = 'El Aire Taller Ficticio está apagado.'
    steps.extend([
        ('tool', owner_mcp.CATALOG_TOOL, {'query': 'GetLiveContext'}, None),
        ('tool', owner_mcp.READ_TOOL,
         {'server_id': server['id'], 'revision': server['revision'], 'tool_name': HOME_CONTEXT_TOOL,
          'arguments': {}, 'query': 'aire del taller'}, None),
        ('answer', None, None, lookup),
    ])
    assert turn('Hola Alphonse, ¿sabes si está encendido el aire del taller?') == lookup
    assert owner_mcp.CATALOG_TOOL in provider.prompts[0]
    assert HOME_CONTEXT_TOOL not in provider.prompts[0]
    assert HOME_CONTEXT_TOOL in provider.prompts[1]
    assert '"independent_checks"' not in provider.prompts[0]
    assert 'Aire Taller Ficticio' in provider.prompts[2]
    assert not home.lamp_on and home.calls == [(HOME_CONTEXT_TOOL, {})]

    request = 'Alphonse, please prende la luz del estudio.'
    question = '¿Te refieres a la luz del porche o a otra luz?'
    steps.extend([
        ('tool', SEARCH_MEMORY_TOOL_ID, {'query': 'luz estudio', 'limit': 30, 'source_types': ['conversation']}, None),
        ('question', None, None, question),
        ('tool', owner_mcp.WRITE_TOOL,
            {'server_id': server['id'], 'revision': server['revision'], 'tool_name': WRITE,
             'arguments': WRITE_ARGUMENTS}, None),
    ])
    assert turn(request) == question
    assert home.calls == [(HOME_CONTEXT_TOOL, {})]

    def revoke_access():
        updated = manager.change(actor, 'update_tools', server_id=server['id'],
            revision=server['revision'], tool_names=[])
        assert updated['enabled_tools'] == []

    if revoke_during_handoff:
        from alphonse.agent_v2.core.intelligence.simple_loop import owner_telegram_handoff
        dispatch = owner_telegram_handoff.dispatch_telegram_reply

        def revoke_then_dispatch(checkpoint, context, *, send, prepare_send=None):
            revoke_access()
            return dispatch(checkpoint, context, send=send, prepare_send=prepare_send)

        monkeypatch.setattr(owner_telegram_handoff, 'dispatch_telegram_reply', revoke_then_dispatch)
    reply = turn('La del porche.')
    if revoke_during_handoff:
        assert reply == 'I couldn’t finish this request or confirm the outcome.'
        monkeypatch.setattr(owner_telegram_handoff, 'dispatch_telegram_reply', dispatch)
    else:
        assert 'Home Assistant reports the device is on.' in reply
        revoke_access()
    assert 'previous_assistant_question' in provider.prompts[5]
    assert question in provider.prompts[5]
    expected_calls = [(HOME_CONTEXT_TOOL, {}), (WRITE, WRITE_ARGUMENTS), (HOME_CONTEXT_TOOL, {})]
    assert home.lamp_on and home.calls == expected_calls

    steps.append(('answer', None, None, 'Ese control ya no está habilitado.'))
    assert turn('Apaga la del porche.') == steps[-1][-1]
    assert owner_mcp.WRITE_TOOL not in provider.prompts[-1]
    assert owner_mcp.READ_TOOL not in provider.prompts[-1]
    assert home.lamp_on and home.calls == expected_calls
    assert len(telegram.replies) == 4

    steps.append(('answer', None, None, 'Ese control ya no está habilitado.'))
    prior = len(provider.prompts)
    _submit(daemon, queue, 'Apaga la del porche.')
    assert len(provider.prompts) == prior + 1
    assert owner_mcp.WRITE_TOOL not in provider.prompts[-1] and owner_mcp.READ_TOOL not in provider.prompts[-1]
    assert home.calls == expected_calls


@pytest.mark.parametrize('condition', ['authorized', 'discovered', 'household', 'eligible_later', 'missing_dispatch', 'unapproved_readback',
                                       'revoked_before_readback', 'revoked_during_readback',
                                       'stopped', 'stop_foreground', 'superseded',
                                       'revoked_before_pickup', 'revoked_before_ack'])
def test_successor_reconciles_mcp_mutation_without_repeating_it(owner_worker, tmp_path, monkeypatch, condition):
    from datetime import timedelta
    from threading import Event, Thread
    from zoneinfo import ZoneInfo

    from alphonse.agent_v2.core.intelligence.simple_loop import owner_mcp_reconciliation, owner_read_processor
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_clock import OWNER_CLOCK_TOOL_ID
    from alphonse.agent_v2.core.messages import sqlite_queue
    from alphonse.agent_v2.integrations.mcp_client import McpError

    claim_time = datetime.now(timezone.utc)
    mutation, release, readback, release_readback = Event(), Event(), Event(), Event()
    foreground, release_foreground = Event(), Event()
    checked_before_expiry, checked_without_grant = Event(), Event()
    restore_grant = Event()
    restore_grant.set()
    canary = 'fixture-private-provider-diagnostic'

    class LeaseClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return claim_time.replace(tzinfo=None) if tz is None else claim_time.astimezone(tz)

    monkeypatch.setattr(owner_read_processor, 'datetime', LeaseClock)
    monkeypatch.setattr(sqlite_queue, '_now', lambda: claim_time)

    class InterruptedHome(HomeFixture):
        def request(self, method, url, **options):
            try:
                result = super().request(method, url, **options)
            except McpError:
                assert self.lamp_on and self.calls == [(WRITE, WRITE_ARGUMENTS)]
                mutation.set()
                assert release.wait(timeout=10)
                raise McpError(canary) from None
            body = json.loads(options['body']) if options.get('body') else {}
            if body.get('method') == 'tools/call' and body['params']['name'] == HOME_CONTEXT_TOOL:
                readback.set()
                assert release_readback.wait(timeout=10)
            return result

    from alphonse.agent_v2.core.intelligence.simple_loop.owner_household_context import HOUSEHOLD_TOOL_ID

    prior_reads = [(OWNER_CLOCK_TOOL_ID, {})]
    if condition == 'household':
        prior_reads.append((HOUSEHOLD_TOOL_ID, {'section': 'relationships'}))
    if condition in {'discovered', 'household'}:
        prior_reads.append((owner_mcp.CATALOG_TOOL, {'query': WRITE}))

    class OriginalProvider(ScriptedProvider):
        def generate_json(self, request):
            index = len(self.requests)
            tool, args = (prior_reads + [(self.tool_id, self.arguments)])[index]
            self.requests.append(request)
            value = {'kind': 'tool', 'tool_id': tool, 'arguments': args, 'text': None}
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    class SuccessorProvider:
        supports_image_input = False

        def __init__(self):
            self.requests = []

        def generate_json(self, request):
            self.requests.append(request)
            assert 'Acknowledge a separate fixture request.' in request.prompt
            foreground.set()
            assert release_foreground.wait(timeout=10)
            value = {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': 'Separate request acknowledged.'}
            return InferenceResult(json_value=value, raw_response=json.dumps(value), usage={'input_tokens': 100, 'output_tokens': 20})

    home = InterruptedHome()
    home.legacy = True
    home.lose_write_response = True
    home.sensor = json.dumps({'success': True, 'result': [
        {'names': 'Synthetic porch light', 'domain': 'light', 'state': 'on'},
        {'names': 'Current provider credential canary', 'domain': 'light', 'state': 'off'},
    ]})

    def service(runtime):
        management = McpManagement(runtime.integration_store, runtime.user_store, http=home, callback_factory=CallbackFixture)
        if condition == 'eligible_later':
            approved_tools = management.approved_tools_locked

            def check_grant(connection, actor):
                if not restore_grant.is_set():
                    checked_without_grant.set()
                    return []
                return approved_tools(connection, actor)

            monkeypatch.setattr(management, 'approved_tools_locked', check_grant)
        return management

    provider = OriginalProvider(owner_mcp.WRITE_TOOL, {})
    original, queue = owner_worker(provider, service, socket_path=tmp_path / 'one.sock', daemon_id='original')
    original._owner_claim_clock = lambda: claim_time
    original._owner_mcp_readback_thread.join(timeout=2)
    assert not original._owner_mcp_readback_thread.is_alive()
    old_client = V2DaemonClient(original.ipc.socket_path)
    users = original.runtime.user_store
    owner_id = users.admin_user().user_id
    day = claim_time.astimezone(ZoneInfo(users.timezone(owner_id))).date().isoformat()

    def poll_readback(client, *, user=owner_id, verified=True):
        return client.request('desktop_poll', client_id='owner-readback-fixture', user=user, local_date=day,
                              include_owner_readback=verified)

    def history_entry(client, *, verified=True):
        history = client.request('desktop_conversation_history', user=owner_id, local_date=day,
                                 include_private_cards=verified)
        assert history.get('private_cards_checked', False) is verified
        return next(item for item in history['messages'] if item['id'] == message_id)

    def checkpoint():
        with queue._connect() as conn:
            return conn.execute("""SELECT q.lease_expires_at,q.claim_generation,c.version,c.task_state_json
                FROM v2_inbound_messages q JOIN v2_task_checkpoints c ON c.task_id=q.message_id
                WHERE q.message_id=?""", (message_id,)).fetchone()

    def wait_for_status(client, request_id, expected):
        until = time.monotonic() + 5
        while time.monotonic() < until:
            status = client.request('experimental_owner_status', message_id=request_id)
            if status.get('status') == expected:
                return status
            time.sleep(.01)
        pytest.fail(f'Owner status did not become {expected}: {status}')

    def acknowledge_separate(client, request_id, excluded_generations):
        wait_for_status(client, request_id, 'ready')
        with queue._connect() as conn:
            claim = conn.execute('SELECT lease_owner,claim_generation,lease_expires_at FROM v2_inbound_messages WHERE message_id=?',
                                 (request_id,)).fetchone()
        assert claim['lease_owner'] == 'successor' and claim['claim_generation'] not in excluded_generations
        assert datetime.fromisoformat(claim['lease_expires_at']) > claim_time
        separate = client.request('experimental_owner_take_draft', message_id=request_id)
        assert separate['message'] == 'Separate request acknowledged.'
        assert client.request('experimental_owner_ack_draft', message_id=request_id,
                              acknowledgement_token=separate['acknowledgement_token'])['status'] == 'client_acknowledged'
        return separate['message']

    try:
        draft = old_client.request('mcp_management', action='prepare',
                                   values={'endpoint': ENDPOINT, 'bearer_token': home.access_token})
        enabled_tools = [WRITE] if condition == 'unapproved_readback' else [WRITE, HOME_CONTEXT_TOOL]
        server = old_client.request('mcp_management', action='commit',
                                    values={'draft_id': draft['id'], 'tool_names': enabled_tools})
        provider.arguments = {'server_id': server['id'], 'revision': server['revision'],
                              'tool_name': WRITE, 'arguments': WRITE_ARGUMENTS}
        prompt = 'Check the current time and turn on the synthetic porch light.'
        if condition == 'household':
            profile = {'interaction_defaults': '', 'notes': [], 'people': [
                {'person_id': 'a', 'name': 'Jo', 'user_id': owner_id, 'kind': 'person'},
                {'person_id': 'b', 'name': 'Sam', 'user_id': None, 'kind': 'person'}],
                'relationships': [{'relationship_id': 'ab', 'subject_person_id': 'a', 'label': 'sibling',
                                   'object_person_id': 'b'}]}
            saved_profile = old_client.request('desktop_household_context', action='save_profile',
                                               user=owner_id, expected_revision=0, profile=profile)
            assert saved_profile['status'] == 'saved'
            prompt = 'Check the household relationships. ' + prompt
        message_id = old_client.request('experimental_owner_ingress', prompt=prompt)['message_id']
        assert mutation.wait(timeout=5)
        assert poll_readback(old_client)['active_owner_readback_message_id'] is None
        assert 'failure_code' not in history_entry(old_client)
        before = checkpoint()
        saved = json.loads(before['task_state_json'])['metadata']
        expected_tools = [tool for tool, _ in prior_reads]
        assert sorted(item['tool_id'] for item in saved['owner_read_observations'].values()) == sorted(expected_tools)
        assert 'owner_household_view' in saved
        assert saved['owner_read_pending_action']['tool_id'] == owner_mcp.WRITE_TOOL

        with queue._connect() as conn:
            dispatch = conn.execute('SELECT * FROM v2_owner_mcp_dispatch_attempts WHERE message_id=?',
                                    (message_id,)).fetchone()
        assert dispatch['reservation_id'] == saved['owner_read_pending_action']['reservation_id']
        assert dispatch['dispatch_claim'] == saved['owner_read_pending_action']['claim_digest']
        assert dispatch['successor_claim'] is None and dispatch['read_tool'] is None

        def pause(client):
            changed = client.request('mcp_management', action='pause',
                                     values={'server_id': server['id'], 'revision': server['revision']})
            assert changed['status'] == 'paused'

        claim_time = datetime.fromisoformat(before['lease_expires_at']) + timedelta(seconds=1)
        if condition == 'revoked_before_readback':
            pause(old_client)
            release.set()
            assert wait_for_status(old_client, message_id, 'failed')['failure_code'] == 'action_unconfirmed'
            original.stop()
        else:
            shutdown = Thread(target=original.stop)
            shutdown.start()
            assert original._stop.wait(timeout=3)
            release.set()
            shutdown.join(timeout=10)
            assert not shutdown.is_alive()
        assert tuple(checkpoint()) == tuple(before)
        if condition == 'missing_dispatch':
            with queue._connect() as conn:
                conn.execute('DELETE FROM v2_owner_mcp_dispatch_attempts WHERE message_id=?', (message_id,))

        if condition == 'eligible_later':
            expired_time = claim_time
            claim_time = datetime.fromisoformat(before['lease_expires_at']) - timedelta(seconds=1)
            restore_grant.clear()
            original_probe = owner_mcp_reconciliation._probe_interrupted_mcp_claims

            def observe_probe(queue, store, service, lease_owner, now):
                pending, ready = original_probe(queue, store, service, lease_owner, now)
                if now < expired_time and pending and not ready:
                    checked_before_expiry.set()
                return pending, ready

            monkeypatch.setattr(owner_mcp_reconciliation, '_probe_interrupted_mcp_claims', observe_probe)

        provider_after_restart = SuccessorProvider()
        successor, _ = owner_worker(provider_after_restart, service, socket_path=tmp_path / 'two.sock', daemon_id='successor')
        successor._owner_claim_clock = lambda: claim_time
        client = V2DaemonClient(successor.ipc.socket_path)
        owner = successor.runtime.user_store.admin_user()
        expected_calls = [(WRITE, WRITE_ARGUMENTS)]
        expected_assistant = []
        separate_id = None
        if condition == 'eligible_later':
            assert checked_before_expiry.wait(timeout=3)
            assert not readback.is_set() and tuple(checkpoint()) == tuple(before)
            claim_time = expired_time
            assert checked_without_grant.wait(timeout=3)
            assert not readback.is_set() and tuple(checkpoint()) == tuple(before)
            restore_grant.set()
        if condition not in {'missing_dispatch', 'unapproved_readback', 'revoked_before_readback'}:
            assert readback.wait(timeout=5)
            expected_calls.append((HOME_CONTEXT_TOOL, {}))
            during = checkpoint()
            assert during['claim_generation'] != before['claim_generation']
            assert during['version'] == before['version'] and during['task_state_json'] == before['task_state_json']
            assert 'failure_code' not in history_entry(client)
            assert client.request('experimental_owner_status', message_id=message_id) == {
                'status': 'pending', 'background_readback': True}
            active = next(item for item in client.request('experimental_owner_recovery_list')['items']
                          if item['message_id'] == message_id)
            assert active['can_cancel_active'] is True and active['can_abandon'] is False
            review = next(item for item in client.request('experimental_owner_recovery_list', include_triage=True)['items']
                          if item['message_id'] == message_id)
            assert review['can_cancel_active'] is True and review['can_abandon'] is False
            assert review['can_dismiss'] is False and review['dismissed'] is False
            assert poll_readback(client)['active_owner_readback_message_id'] == message_id
            assert 'active_owner_readback_message_id' not in poll_readback(client, verified=False)
            with pytest.raises(RuntimeError, match='owner_readback_status_unavailable'):
                poll_readback(client, user='other-household-user')
            if condition in {'authorized', 'stopped', 'stop_foreground'}:
                separate_id = client.request('experimental_owner_ingress',
                    prompt='Acknowledge a separate fixture request.')['message_id']
                assert foreground.wait(timeout=5)
                assert client.request('experimental_owner_status', message_id=separate_id) == {'status': 'pending'}
                with queue._connect() as conn:
                    live = {row['message_id']: row for row in conn.execute(
                        'SELECT * FROM v2_inbound_messages WHERE message_id IN (?,?)', (message_id, separate_id))}
                assert set(live) == {message_id, separate_id}
                assert all(row['lease_owner'] == 'successor' and datetime.fromisoformat(row['lease_expires_at']) > claim_time
                           for row in live.values())
                assert live[message_id]['claim_generation'] != live[separate_id]['claim_generation']
                wrong_target = client.request('experimental_owner_stop_readback', message_id=separate_id)
                assert wrong_target == {'status': 'no_active_task'}
                with pytest.raises(RuntimeError, match='owner_readback_stop_unavailable'):
                    client.request('experimental_owner_stop_readback', message_id=message_id, actor_user_id=owner.user_id)
                if condition == 'stopped':
                    stopped = client.request('experimental_owner_stop_readback', message_id=message_id)
                    assert stopped['status'] == 'cancel_requested' and stopped['active_task']['message_id'] == message_id
                    with queue._connect() as conn:
                        marked = conn.execute('SELECT message_id FROM v2_owner_continuation_cancellations').fetchall()
                    assert [row['message_id'] for row in marked] == [message_id]
                elif condition == 'stop_foreground':
                    stopped = client.trigger_killswitch(actor_user_id=owner.user_id)
                    assert stopped['status'] == 'cancel_requested' and stopped['active_task']['message_id'] == separate_id
                release_foreground.set()
                if condition == 'stop_foreground':
                    assert wait_for_status(client, separate_id, 'failed')['failure_code'] == 'cancel_requested'
                else:
                    expected_assistant.append(acknowledge_separate(
                        client, separate_id, {before['claim_generation'], during['claim_generation']}))
                assert not release_readback.is_set()
                assert tuple(checkpoint()) == tuple(during)
                assert client.request('experimental_owner_status', message_id=message_id)['status'] == 'pending'
                assert home.calls == expected_calls
                assert poll_readback(client)['active_owner_readback_message_id'] == (
                    None if condition == 'stopped' else message_id)
            if condition == 'revoked_during_readback':
                pause(client)
            if condition == 'superseded':
                with queue._connect() as conn:
                    conn.execute('UPDATE v2_inbound_messages SET claim_generation=? WHERE message_id=?',
                                 ('b' * 32, message_id))
                assert client.request('experimental_owner_stop_readback', message_id=message_id) == {'status': 'no_active_task'}
            if condition in {'stopped', 'revoked_during_readback', 'superseded'}:
                assert poll_readback(client)['active_owner_readback_message_id'] is None
                pending = next(item for item in client.request('experimental_owner_recovery_list')['items']
                               if item['message_id'] == message_id)
                assert not pending.get('can_cancel_active')
            release_readback.set()

        if condition == 'revoked_before_pickup':
            wait_for_status(client, message_id, 'ready')
            pause(client)
            with pytest.raises(RuntimeError, match='owner_recovery_unavailable'):
                client.request('experimental_owner_take_draft', message_id=message_id)
        elif condition in {'authorized', 'discovered', 'household', 'eligible_later', 'stop_foreground', 'revoked_before_ack'}:
            wait_for_status(client, message_id, 'ready')
            answer = client.request('experimental_owner_take_draft', message_id=message_id)
            assert answer['message_id'] == message_id and 'Home Assistant reported the device was on.' in answer['message']
            assert 'I couldn’t verify whether the earlier command caused that state.' in answer['message']
            assert 'Host clock observed as of:' in answer['message']
            assert canary not in answer['message'] and 'credential canary' not in answer['message']
            settled = json.loads(checkpoint()['task_state_json'])['metadata']
            assert saved['owner_read_observations'].items() <= settled['owner_read_observations'].items()
            assert 'owner_read_pending_action' not in settled
            if condition == 'revoked_before_ack':
                pause(client)
                with pytest.raises(RuntimeError, match='owner_mcp_evidence_unavailable'):
                    client.request('experimental_owner_ack_draft', message_id=message_id,
                                   acknowledgement_token=answer['acknowledgement_token'])
            else:
                assert client.request('experimental_owner_ack_draft', message_id=message_id,
                    acknowledgement_token=answer['acknowledgement_token'])['status'] == 'client_acknowledged'
                expected_assistant.append(answer['message'])
                origin = next(event for event in successor.runtime.conversation_store.list(owner_user_id=owner.user_id)
                              if event.source_message_id == 'outbound:owner:' + message_id)
                assert origin.content == answer['message']
                assert 'failure_code' not in history_entry(client)
        else:
            assert wait_for_status(client, message_id, 'failed')['failure_code'] == 'action_unconfirmed'
            item = next(item for item in client.request('experimental_owner_recovery_list')['items']
                        if item['message_id'] == message_id)
            assert item == {'message_id': message_id, 'prompt': prompt,
                            'status': 'action_unconfirmed', 'can_abandon': False}
            with pytest.raises(RuntimeError, match='owner_abandon_unavailable|owner_abandon_live_claim'):
                client.request('experimental_owner_abandon', message_id=message_id)
            remaining = checkpoint()
            assert remaining['version'] == before['version'] and remaining['task_state_json'] == before['task_state_json']
            entry = history_entry(client)
            assert entry['failure_code'] == 'action_unconfirmed' and entry['content'] == prompt
            assert set(entry) == {'id', 'role', 'content', 'source', 'created_at', 'project_id', 'sequence', 'failure_code'}
            assert 'failure_code' not in history_entry(client, verified=False)
            with pytest.raises(RuntimeError, match='desktop_private_history_unavailable'):
                client.request('desktop_conversation_history', user='other-household-user', local_date=day,
                               include_private_cards=True)
            if condition == 'revoked_before_readback':
                with queue._connect() as conn:
                    conn.execute('UPDATE v2_conversation_events SET speaker_id=? WHERE source_message_id=?',
                                 ('unbound-speaker', 'inbound:' + message_id))
                assert 'failure_code' not in history_entry(client)
                with queue._connect() as conn:
                    conn.execute('UPDATE v2_conversation_events SET speaker_id=? WHERE source_message_id=?',
                                 (owner_id, 'inbound:' + message_id))
        if condition != 'revoked_before_pickup':
            with pytest.raises(RuntimeError, match='owner_desktop_pickup_unavailable'):
                client.request('experimental_owner_take_draft', message_id=message_id)
        assert poll_readback(client)['active_owner_readback_message_id'] is None
        assert len(provider.requests) == 1 + len(expected_tools)
        assert home.lamp_on and home.calls == expected_calls

        if separate_id is None:
            assert not provider_after_restart.requests
            release_foreground.set()
            separate_id = client.request('experimental_owner_ingress',
                prompt='Acknowledge a separate fixture request.')['message_id']
            expected_assistant.append(acknowledge_separate(client, separate_id, {before['claim_generation']}))
        assert len(provider_after_restart.requests) == 1
        assert [event.content for event in successor.runtime.conversation_store.list(owner_user_id=owner.user_id)
                if event.role == 'assistant'] == expected_assistant
        assert home.calls == expected_calls
    finally:
        release.set()
        release_readback.set()
        release_foreground.set()


def test_unconfirmed_mcp_effect_keeps_independent_work_and_refuses_repeat(owner_worker):
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_integration_inventory import INVENTORY_TOOL_ID

    secret = 'private-unknown-mutation-acknowledgement'
    reported = 'I could not confirm what the light command changed. Home Assistant is enabled in settings.'

    class LostAcknowledgementHome(HomeFixture):
        def request(self, method, url, **options):
            result = super().request(method, url, **options)
            request = json.loads(options['body'])
            if request['method'] == 'tools/call' and request['params']['name'] == WRITE:
                assert self.lamp_on
                raise RuntimeError(secret)
            return result

    class Planner(ScriptedProvider):
        def generate_json(self, request):
            self.requests.append(request)
            assert secret not in request.prompt
            call = len(self.requests)
            if call == 1:
                tool_id, arguments = self.tool_id, self.arguments
            elif call == 2:
                assert '"status": "unconfirmed"' in request.prompt
                tool_id = self.tool_id
                arguments = {**self.arguments, 'arguments': {'name': 'Alternate wording for the same fixture device'}}
            elif call == 3:
                assert 'The proposed action was not run' in request.prompt
                tool_id, arguments = INVENTORY_TOOL_ID, {}
            elif call == 4:
                assert '"provider": "mcp"' in request.prompt and 'effect_unconfirmed' in request.prompt
                tool_id, arguments = None, None
            else:
                pytest.fail('Unnecessary action or automatic replay')
            value = {'kind': 'tool' if tool_id else 'answer', 'tool_id': tool_id, 'arguments': arguments,
                     'text': None if tool_id else reported}
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    home = LostAcknowledgementHome()
    home.legacy = True
    provider = Planner(owner_mcp.WRITE_TOOL, {})

    def service(runtime):
        return McpManagement(runtime.integration_store, runtime.user_store, http=home,
                             callback_factory=CallbackFixture)

    daemon, queue = owner_worker(provider, service)
    management = daemon.runtime.mcp_management
    actor = daemon.runtime.user_store.admin_user().user_id
    draft = management.prepare(actor, endpoint=ENDPOINT, bearer_token=home.access_token)
    server = management.commit(actor, draft_id=draft['id'], tool_names=[WRITE])
    provider.arguments = {'server_id': server['id'], 'revision': server['revision'],
                          'tool_name': WRITE, 'arguments': WRITE_ARGUMENTS}

    message_id, status = _submit(daemon, queue, 'Turn on the synthetic porch light and check the integration settings.')
    assert status == 'ready', daemon.owner_message_status_payload(message_id)
    assert len(provider.requests) == 4
    assert home.calls == [(WRITE, WRITE_ARGUMENTS)]
    log = owner_work_log(queue, message_id, mcp_service=management)
    assert log['action_recovery'] == 'check_device_state'
    assert log['activity']['unconfirmed_effect_count'] == 1
    assert any(event['outcome'] == 'The action may have run. Its effect is unconfirmed' for event in log['events'])
    assert secret not in json.dumps(log)
    pickup = daemon.take_owner_desktop_draft(message_id)
    assert pickup['message'] == reported
    assert pickup['action_recovery'] == 'check_device_state'
    daemon.acknowledge_owner_desktop_draft(message_id, pickup['acknowledgement_token'])
    def original_turn(daemon, *, verified=True):
        rows = daemon.desktop_conversation_history(user=actor, include_verified_private_cards=verified)
        assert [row['content'] for row in rows if row['id'] == f'owner:{message_id}'] == [reported]
        return next(row for row in rows if row['id'] == message_id)

    assert original_turn(daemon)['action_recovery'] == 'check_device_state'
    assert 'action_recovery' not in original_turn(daemon, verified=False)

    daemon.stop()
    restarted, _ = owner_worker(provider, service, daemon_id='mcp-fixture-restarted')
    assert original_turn(restarted)['action_recovery'] == 'check_device_state'
    management = restarted.runtime.mcp_management
    management.change(actor, 'pause', server_id=server['id'], revision=server['revision'])
    assert 'action_recovery' not in original_turn(restarted)
    assert 'action_recovery' not in owner_work_log(queue, message_id, mcp_service=management)
    assert home.calls == [(WRITE, WRITE_ARGUMENTS)]


@pytest.mark.parametrize('case', ['compound', 'solo', 'inventory_first', 'restart', 'stop', 'write_denied',
                                  'revoked_before_ack', 'settings_changed_before_ack'])
def test_confirmed_mcp_effect_keeps_authorized_inventory_open_over_ipc(owner_worker, case):
    from tempfile import TemporaryDirectory
    from threading import Event

    from alphonse.agent_v2.core.intelligence.simple_loop.owner_integration_inventory import INVENTORY_TOOL_ID
    from test_owner_calendar import worker_status

    class CompoundHome(HomeFixture):
        def request(self, method, url, **options):
            payload = json.loads(options['body'])
            if payload['method'] == 'tools/call' and payload['params']['name'] == self.context_tool_name:
                self.sensor = json.dumps({'success': True, 'result': [
                    {'names': 'Synthetic porch light', 'domain': 'light', 'state': 'on' if self.lamp_on else 'off'},
                ]})
            return super().request(method, url, **options)

    home = CompoundHome()
    home.legacy = True
    planning_after_write, release = Event(), Event()
    draft_text = 'Unsupported model text claiming every integration is healthy.'

    class Planner:
        supports_image_input = False

        def __init__(self):
            self.requests = []
            self.arguments = {}

        def generate_json(self, request):
            self.requests.append(request)
            call = len(self.requests)
            if call == 1 and case == 'inventory_first':
                action = {'kind': 'tool', 'tool_id': INVENTORY_TOOL_ID, 'arguments': {}, 'text': None}
            elif call == (2 if case == 'inventory_first' else 1):
                action = {'kind': 'tool', 'tool_id': owner_mcp.WRITE_TOOL,
                          'arguments': self.arguments, 'text': None}
                # On the prior revision this same first action reproduces the
                # observed early closure, with no continuation field offered.
                if case != 'solo' and 'post_write_check' in request.output_schema['properties']:
                    action['post_write_check'] = 'enabled_integrations'
            elif case == 'write_denied':
                action = {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': 'The light command did not run.'}
            elif call == 2:
                assert 'Home Assistant reports the device is on.' in request.prompt
                assert home.lamp_on and home.calls == [(WRITE, WRITE_ARGUMENTS), (HOME_CONTEXT_TOOL, {})]
                catalog = request.prompt.partition('following host tools available: ')[2].split('. To use a tool', 1)[0] or '[]'
                assert [entry['tool_id'] for entry in json.loads(catalog)] == [INVENTORY_TOOL_ID]
                planning_after_write.set()
                if case == 'stop':
                    assert release.wait(10)
                action = {'kind': 'tool', 'tool_id': INVENTORY_TOOL_ID, 'arguments': {}, 'text': None}
            else:
                assert call == 3 and '"provider": "fixture-status"' in request.prompt
                action = {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': draft_text}
            return InferenceResult(json_value=action, raw_response=json.dumps(action),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    planner = Planner()

    def service(runtime):
        return McpManagement(runtime.integration_store, runtime.user_store, http=home, callback_factory=CallbackFixture)

    with TemporaryDirectory(prefix='a323-', dir='/private/tmp') as socket_dir:
        daemon, queue = owner_worker(planner, service, socket_path=Path(socket_dir) / 'one.sock')
        try:
            actor = daemon.runtime.user_store.admin_user().user_id
            management = daemon.runtime.mcp_management
            daemon.runtime.integration_store.upsert(integration_id='fixture-status', provider_key='fixture-status',
                display_name='Status fixture', config={}, secrets={}, enabled=True)
            setup = management.prepare(actor, endpoint=ENDPOINT, bearer_token=home.access_token)
            server = management.commit(actor, draft_id=setup['id'], tool_names=[WRITE, HOME_CONTEXT_TOOL])
            planner.arguments = {'server_id': server['id'] if case != 'write_denied' else 'unapproved-server',
                                 'revision': server['revision'], 'tool_name': WRITE, 'arguments': WRITE_ARGUMENTS}
            client = V2DaemonClient(daemon.ipc.socket_path)
            prompt = 'Turn on the synthetic porch light.'
            if case != 'solo':
                prompt += ' Also, list the enabled integrations in Settings.'
            task = client.request('experimental_owner_ingress', prompt=prompt)['message_id']
            if case == 'stop':
                assert planning_after_write.wait(7)
                stopped = client.request('experimental_owner_stop_conversation', message_id=task)
                assert stopped['status'] == 'cancel_requested'
                release.set()
            status = worker_status(lambda: client.request('experimental_owner_status', message_id=task)['status'])
            expected_calls = [(WRITE, WRITE_ARGUMENTS), (HOME_CONTEXT_TOOL, {})]
            with queue._connect() as conn:
                saved, = conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?',
                                      (task,)).fetchone()
            observations = json.loads(saved)['metadata']['owner_read_observations']
            tools = [item['tool_id'] for item in observations.values()]
            if case in {'write_denied', 'stop'}:
                assert status == ('failed' if case == 'stop' else 'ready')
                assert tools == ([owner_mcp.WRITE_TOOL] if case == 'stop' else [])
                assert home.calls == (expected_calls if case == 'stop' else [])
                assert home.lamp_on is (case == 'stop')
                if case == 'stop':
                    with pytest.raises(RuntimeError, match='unavailable'):
                        client.request('experimental_owner_take_draft', message_id=task)
                return
            assert status == 'ready', (client.request('experimental_owner_status', message_id=task),
                                       len(planner.requests))
            assert home.lamp_on and home.calls == expected_calls
            assert tools.count(owner_mcp.WRITE_TOOL) == 1
            assert tools.count(INVENTORY_TOOL_ID) == int(case != 'solo')
            if case == 'restart':
                daemon.stop()
                daemon, _ = owner_worker(planner, service, socket_path=Path(socket_dir) / 'two.sock',
                                         daemon_id='compound-restarted')
                client = V2DaemonClient(daemon.ipc.socket_path)
                assert client.request('experimental_owner_status', message_id=task)['status'] == 'ready'
            draft = client.request('experimental_owner_take_draft', message_id=task)
            assert 'Home Assistant reports the device is on.' in draft['message']
            assert draft_text not in draft['message'] and 'private_mcp_read' not in draft
            if case == 'solo':
                assert len(planner.requests) == 1
                assert draft['message'] == 'Home Assistant reports the device is on.'
            else:
                assert len(planner.requests) == 3
                assert 'Enabled integrations in Settings: fixture-status (1), mcp (1).' in draft['message']
            if case in {'revoked_before_ack', 'settings_changed_before_ack'}:
                if case == 'revoked_before_ack':
                    management.change(actor, 'pause', server_id=server['id'], revision=server['revision'])
                else:
                    daemon.runtime.integration_store.set_enabled('fixture-status', False)
                with pytest.raises(RuntimeError, match='owner_mcp_inventory_unavailable'):
                    client.request('experimental_owner_ack_draft', message_id=task,
                                   acknowledgement_token=draft['acknowledgement_token'])
                history = client.request('desktop_conversation_history', user=actor, include_private_cards=True)
                assert not any(row['id'] == f'owner:{task}' for row in history['messages'])
                return
            for _ in range(2):
                ack = client.request('experimental_owner_ack_draft', message_id=task,
                                     acknowledgement_token=draft['acknowledgement_token'])
                assert ack['status'] == 'client_acknowledged'
            history = client.request('desktop_conversation_history', user=actor, include_private_cards=True)
            assert [row['content'] for row in history['messages'] if row['id'] == f'owner:{task}'] == [draft['message']]
            with pytest.raises(RuntimeError, match='desktop_private_history_unavailable'):
                client.request('desktop_conversation_history', user='another-owner', include_private_cards=True)
            assert home.calls == expected_calls
        finally:
            release.set()
            daemon.stop()


@pytest.mark.parametrize('case', [
    'legacy', 'read_only', 'unscoped', 'wrong_tool', 'malformed', 'ambiguous', 'partial', 'no_match', 'unavailable',
    'retarget', 'stop', 'revoked',
])
def test_scoped_home_assistant_lookup_keeps_one_power_action_over_ipc(owner_worker, case):
    from tempfile import TemporaryDirectory
    from threading import Event

    from alphonse.agent_v2.core.intelligence.simple_loop.owner_integration_inventory import INVENTORY_TOOL_ID
    from test_owner_calendar import worker_status

    class Home(HomeFixture):
        def request(self, method, url, **options):
            rpc = json.loads(options['body'])
            if rpc['method'] == 'tools/call' and rpc['params']['name'] == self.context_tool_name:
                rows = [{'names': WRITE_ARGUMENTS['name'], 'domain': 'light', 'state': 'on' if self.lamp_on else 'off'}]
                if not self.lamp_on:
                    rows.append({'names': 'Unrelated synthetic sensor', 'domain': 'sensor', 'state': '40'})
                    if case == 'ambiguous':
                        rows.append({'names': WRITE_ARGUMENTS['name'], 'domain': 'switch', 'state': 'off'})
                    if case == 'partial':
                        rows.append({})
                    if case == 'no_match':
                        rows.pop(0)
                self.sensor = json.dumps({'success': case != 'unavailable', 'result': rows})
            return super().request(method, url, **options)

    home = Home()
    home.legacy = True
    home.changed = case != 'read_only'
    lookup_tool = owner_mcp.WRITE_TOOL if home.changed else owner_mcp.READ_TOOL
    after_lookup, release = Event(), Event()

    class Planner:
        supports_image_input = False

        def __init__(self):
            self.requests = []
            self.args = {}

        def generate_json(self, request):
            self.requests.append(request)
            catalog = request.prompt.partition('following host tools available: ')[2].split('. To use a tool', 1)[0] or '[]'
            call = len(self.requests)
            if call == 1:
                tool, args = INVENTORY_TOOL_ID, {}
            elif call == 2:
                tool = lookup_tool
                args = {**self.args, 'tool_name': home.context_tool_name, 'arguments': {},
                        'query': WRITE_ARGUMENTS['name'].lower()}
                if case != 'unscoped':
                    args['power_followup_tool'] = 'unapproved__HassTurnOn' if case == 'wrong_tool' else WRITE
                if case == 'malformed':
                    args['query'] = []
            elif call == 3 and case in {'legacy', 'read_only', 'retarget', 'stop', 'revoked'}:
                after_lookup.set()
                if case in {'stop', 'revoked'}:
                    assert release.wait(10)
                assert [row['tool_id'] for row in json.loads(catalog)] == [owner_mcp.WRITE_TOOL]
                assert 'post_write_check' in request.output_schema['properties']
                assert 'Unrelated synthetic sensor' not in request.prompt
                tool, args = owner_mcp.WRITE_TOOL, self.args
                if case == 'retarget':
                    args = {**args, 'arguments': {'name': 'Unrelated synthetic sensor'}}
            else:
                if case == 'retarget':
                    assert [row['tool_id'] for row in json.loads(catalog)] == [owner_mcp.WRITE_TOOL]
                elif case not in {'wrong_tool', 'malformed'}:
                    assert json.loads(catalog) == []
                decision = {
                    'kind': 'answer', 'tool_id': None, 'arguments': None,
                    'text': ('The porch light is off.' if case == 'unscoped'
                             else 'Unsupported model claim that every device was turned on.'),
                }
                return InferenceResult(json_value=decision, raw_response=json.dumps(decision),
                                       usage={'input_tokens': 100, 'output_tokens': 20})
            decision = {'kind': 'tool', 'tool_id': tool, 'arguments': args, 'text': None}
            if call == 3:
                decision['post_write_check'] = 'enabled_integrations'
            return InferenceResult(json_value=decision, raw_response=json.dumps(decision),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    planner = Planner()

    def service(runtime):
        return McpManagement(runtime.integration_store, runtime.user_store, http=home, callback_factory=CallbackFixture)

    with TemporaryDirectory(prefix='sc323-', dir='/private/tmp') as socket_dir:
        socket = Path(socket_dir) / 'o.sock'
        daemon, queue = owner_worker(planner, service, socket_path=socket)
        try:
            actor = daemon.runtime.user_store.admin_user().user_id
            management = daemon.runtime.mcp_management
            setup = management.prepare(actor, endpoint=ENDPOINT, bearer_token=home.access_token)
            server = management.commit(actor, draft_id=setup['id'], tool_names=[WRITE, home.context_tool_name])
            planner.args = {'server_id': server['id'], 'revision': server['revision'], 'tool_name': WRITE,
                            'arguments': WRITE_ARGUMENTS}
            client = V2DaemonClient(socket)
            prompt = ('Check the state of the synthetic porch light.' if case == 'unscoped'
                      else 'Identify and turn on the synthetic porch light once.')
            task = client.request('experimental_owner_ingress',
                                  prompt=prompt + ' Also, list enabled integrations in Settings.')['message_id']
            if case in {'stop', 'revoked'}:
                assert after_lookup.wait(7)
                if case == 'stop':
                    assert client.request('experimental_owner_stop_conversation', message_id=task)['status'] == 'cancel_requested'
                else:
                    management.change(actor, 'pause', server_id=server['id'], revision=server['revision'])
                release.set()
            status = worker_status(lambda: client.request('experimental_owner_status', message_id=task)['status'])
            lookup = (home.context_tool_name, {})
            if case in {'legacy', 'read_only'}:
                assert home.lamp_on and home.calls == [lookup, (WRITE, WRITE_ARGUMENTS), lookup]
                assert status == 'ready'
                pickup = client.request('experimental_owner_take_draft', message_id=task)
                assert pickup['message'] == ('Home Assistant reports the device is on.\n\n'
                                             'Enabled integrations in Settings: mcp (1).')
                assert 'private_mcp_read' not in pickup
                assert client.request('experimental_owner_ack_draft', message_id=task, acknowledgement_token=
                                      pickup['acknowledgement_token'])['status'] == 'client_acknowledged'
                daemon.stop()
                daemon, _ = owner_worker(planner, service, socket_path=socket, daemon_id='scoped-restart')
                history = V2DaemonClient(socket).request('desktop_conversation_history', user=actor)['messages']
                assert [row['content'] for row in history if row['id'] == 'owner:' + task] == [pickup['message']]
                assert home.calls == [lookup, (WRITE, WRITE_ARGUMENTS), lookup]
                return
            assert not home.lamp_on
            assert home.calls == ([] if case in {'wrong_tool', 'malformed'} else [lookup])
            if case in {'stop', 'revoked'}:
                assert status == 'failed'
                with pytest.raises(RuntimeError, match='unavailable'):
                    client.request('experimental_owner_take_draft', message_id=task)
                history = client.request('desktop_conversation_history', user=actor)['messages']
                assert all(row['id'] != 'owner:' + task for row in history)
            elif case in {'ambiguous', 'partial', 'no_match', 'unavailable', 'retarget'}:
                assert status == 'ready', client.request('experimental_owner_status', message_id=task)
                pickup = client.request('experimental_owner_take_draft', message_id=task)
                assert pickup['message'] == ('I couldn’t verify a Home Assistant power change for the requested device.\n\n'
                                             'Enabled integrations in Settings: mcp (1).')
                assert 'private_mcp_read' not in pickup
                assert client.request('experimental_owner_ack_draft', message_id=task, acknowledgement_token=
                                      pickup['acknowledgement_token'])['status'] == 'client_acknowledged'
                history = client.request('desktop_conversation_history', user=actor)['messages']
                assert [row['content'] for row in history if row['id'] == 'owner:' + task] == [pickup['message']]
            elif case == 'unscoped':
                assert status == 'ready'
                pickup = client.request('experimental_owner_take_draft', message_id=task)
                assert pickup['private_mcp_read'] is True
        finally:
            release.set()
            daemon.stop()


def test_fixed_setup_after_unavailable_lookup_preserves_receipt(owner_worker):
    class UnavailableHome(FixtureService):
        def call_read(self, actor, *, guard, **kwargs):
            guard()
            self.calls.append(kwargs['tool_name'])
            return {'content': [json.dumps({'success': False, 'result': 'Live Context:'})]}

    class Planner(ScriptedProvider):
        def generate_json(self, request):
            if not self.requests:
                return super().generate_json(request)
            self.requests.append(request)
            return InferenceResult(json_value={'kind': 'tool', 'tool_id': owner_mcp.SETUP_TOOL,
                'arguments': {'endpoint': ENDPOINT}, 'text': None}, usage={'input_tokens': 100, 'output_tokens': 20})

    provider = Planner(owner_mcp.READ_TOOL, {**READ_ARGS, 'query': 'lab'})
    service = UnavailableHome(True)
    daemon, queue = owner_worker(provider, service)
    mid, status = _submit(daemon, queue, f'Look for lab. If unavailable, draft a connection for {ENDPOINT}.')
    assert status == 'ready' and len(provider.requests) == 2
    assert service.calls == ['GetLiveContext']
    pickup = daemon.take_owner_desktop_draft(mid)
    assert pickup['message'] == owner_mcp.SETUP_MESSAGE
    assert not pickup.get('private_mcp_read')
    daemon.acknowledge_owner_desktop_draft(mid, pickup['acknowledgement_token'])
    history = daemon.desktop_conversation_history(user=service.actor, include_verified_private_cards=True)
    assert history[-1]['content'] == owner_mcp.SETUP_MESSAGE
    assert history[-1]['private_card']['provider'] == 'mcp_setup'


@pytest.mark.parametrize('fault', ['changed_text', 'cancelled', 'late_cancel'])
def test_fixed_receipt_rejects_unbound_or_cancelled_selection(owner_worker, monkeypatch, fault):
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_atomic_checkpoint import OwnerAtomicCheckpoint
    original = OwnerAtomicCheckpoint.complete_fixed_reply
    attempts = []
    def intercept(self, text, *, cancellation_checker):
        attempts.append(text)
        if fault == 'changed_text':
            text = 'Connected and verified.'
        elif fault == 'late_cancel':
            cancellation_checker = iter([False, False, True]).__next__
        else:
            cancellation_checker = lambda: True
        return original(self, text, cancellation_checker=cancellation_checker)
    monkeypatch.setattr(OwnerAtomicCheckpoint, 'complete_fixed_reply', intercept)
    provider = ScriptedProvider(owner_mcp.SETUP_TOOL, {'endpoint': ENDPOINT})
    daemon, queue = owner_worker(provider, FixtureService(False))
    mid, status = _submit(daemon, queue, f'Connect Home Assistant at {ENDPOINT}.')
    assert attempts == [owner_mcp.SETUP_MESSAGE] and status == 'failed'
    assert len(provider.requests) == 1
    with queue._connect() as conn:
        raw = json.loads(conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?', (mid,)).fetchone()[0])
    assert 'owner_read_selected_draft' not in raw['metadata']
