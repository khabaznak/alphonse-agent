"""Exercise durable owner MCP dispatch and reconciliation through Desktop IPC."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult
from alphonse.agent_v2.core.intelligence.simple_loop import owner_mcp, owner_mcp_effect_fence
from alphonse.agent_v2.integrations.mcp_client import McpError
from alphonse.agent_v2.integrations.mcp_management import McpManagement
from alphonse.agent_v2.ipc import V2DaemonClient
from test_owner_calendar import worker_status
from test_owner_mcp_conversation import (
    CallbackFixture, ENDPOINT, HOME_CONTEXT_TOOL, HomeFixture, WRITE, WRITE_ARGUMENTS, owner_worker,
)

SECRET = 'fictional acknowledgement diagnostic'
OTHER_ENDPOINT = 'http://other-fixture.local:8123/api/mcp'


class LostAcknowledgementHome(HomeFixture):
    old_receipt = False

    def request(self, method, url, **options):
        reply = super().request(method, url, **options)
        packet = json.loads(options['body'])
        if (packet['method'] == 'tools/call' and packet['params']['name'] == WRITE
                and len(self.calls) == 1):
            assert self.lamp_on
            if self.old_receipt:
                raise McpError('mcp_endpoint_unreachable')
            raise RuntimeError(SECRET)
        return reply


class ScriptedPlanner:
    supports_image_input = False

    def __init__(self):
        self.attempts = {}
        self.prompt_by_task = {}
        self.steps = []
        self.answer = ''

    def generate_json(self, request):
        assert SECRET not in request.prompt
        prompts = self.prompt_by_task.setdefault(request.task_id, [])
        prompts.append(request.prompt)
        prior = self.attempts.setdefault(request.task_id, 0)
        self.attempts[request.task_id] = prior + 1
        if prior < len(self.steps):
            tool, arguments = self.steps[prior]
            value = {'kind': 'tool', 'tool_id': tool, 'arguments': arguments, 'text': None}
        else:
            value = {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': self.answer}
        return InferenceResult(json_value=value, raw_response=json.dumps(value),
                               usage={'input_tokens': 100, 'output_tokens': 20})


@pytest.mark.parametrize(('locale', 'prior_format', 'prior_delivery'), [
    ('en', 'fenced', 'acknowledged'), ('es', 'fenced', 'acknowledged'),
    ('en', 'typed', 'acknowledged'), ('en', 'receipt', 'acknowledged'),
    ('en', 'receipt', 'ready'), ('en', 'receipt', 'started'), ('es', 'typed', 'ready'),
])
def test_owner_replay_needs_current_readback_after_restart(
        owner_worker, monkeypatch, locale, prior_format, prior_delivery):
    first_prompt, repeat_prompt, alias_prompt, uncertain, read_prompt, read_answer = {
        'en': ('Turn on the synthetic porch light.', 'Repeat my earlier command for the same light.',
               'Turn on the light by the porch again.', 'I cannot confirm the effect of the earlier command.',
               'Check the current porch light state.', 'The porch light is off now.'),
        'es': ('Enciende la luz del porche.', 'Repite la orden anterior para la misma luz.',
               'Enciende otra vez la lámpara de la entrada.', 'No puedo confirmar el efecto de la orden anterior.',
               'Comprueba el estado actual de la luz del porche.', 'La luz del porche está apagada ahora.'),
    }[locale]
    current_name = 'Synthetic porch light' if locale == 'en' else 'Luz del porche'
    home, independent = LostAcknowledgementHome(), HomeFixture()
    home.old_receipt = prior_format == 'receipt'
    independent.origin = independent.metadata_resource = OTHER_ENDPOINT.rsplit('/api/mcp', 1)[0]

    def fake_http(method, url, **kwargs):
        return (independent if url.startswith(independent.origin + '/') else home).request(method, url, **kwargs)

    def configure(runtime):
        return McpManagement(runtime.integration_store, runtime.user_store,
                             http=type('FixtureTransport', (), {'request': staticmethod(fake_http)})(),
                             callback_factory=CallbackFixture)

    with TemporaryDirectory(prefix='ef320-', dir='/tmp') as directory:
        path = Path(directory) / 'owner.sock'
        model = ScriptedPlanner()
        daemon, queue = owner_worker(model, configure, socket_path=path)
        client = V2DaemonClient(path)

        def admin(action, **values):
            return client.request('mcp_management', action=action, values=values)

        def connect(endpoint, fixture):
            draft = admin('prepare', endpoint=endpoint, bearer_token=fixture.access_token)
            return admin('commit', draft_id=draft['id'], tool_names=[WRITE])

        def step(server, tool, remote_arguments, *, query=None):
            local_tool = owner_mcp.READ_TOOL if tool == HOME_CONTEXT_TOOL else owner_mcp.WRITE_TOOL
            arguments = {'server_id': server['id'], 'revision': server['revision'],
                         'tool_name': tool, 'arguments': remote_arguments}
            if query is not None:
                arguments['query'] = query
            return local_tool, arguments

        def submit(prompt, server, tool, remote_arguments, answer=uncertain, *, query=None, followup=None,
                   delivery='acknowledged'):
            model.steps = [step(server, tool, remote_arguments, query=query)]
            if followup:
                model.steps.append(followup)
            model.answer = answer
            message_id = client.request('experimental_owner_ingress', prompt=prompt)['message_id']
            status = worker_status(lambda: client.request(
                'experimental_owner_status', message_id=message_id)['status'])
            assert status == 'ready', client.request('experimental_owner_status', message_id=message_id)
            if delivery == 'ready':
                return message_id, None
            draft = client.request('experimental_owner_take_draft', message_id=message_id)
            if delivery == 'acknowledged':
                assert client.request('experimental_owner_ack_draft', message_id=message_id,
                                      acknowledgement_token=draft['acknowledgement_token'])['status'] == 'client_acknowledged'
            return message_id, draft

        def pending():
            with queue._connect() as connection:
                return connection.execute("""SELECT reservation_id, message_id, resolution, reconciled_by, power_selector
                    FROM v2_owner_mcp_effect_fences WHERE server_id=? ORDER BY rowid""",
                    (server['id'],)).fetchall()

        try:
            server = connect(ENDPOINT, home)
            with monkeypatch.context() as rollout:
                if prior_format != 'fenced':
                    rollout.setattr(owner_mcp_effect_fence, 'managed_write', lambda *_: False)
                original, draft = submit(first_prompt, server, WRITE, WRITE_ARGUMENTS, delivery=prior_delivery)
            if draft is None:
                assert prior_delivery == 'ready'
            elif prior_format == 'receipt':
                assert 'check' in draft['message'].lower()
            else:
                assert draft['message'] == uncertain and draft['action_recovery'] == 'check_device_state'
            assert home.calls == [(WRITE, WRITE_ARGUMENTS)] and home.lamp_on
            if prior_format != 'fenced':
                with queue._connect() as connection:
                    assert not owner_mcp_effect_fence._exists(connection)

            if prior_delivery == 'ready':
                # Neither another local peer nor a changed selected digest
                # can seed a fence. The genuine receipt remains migratable.
                actor = daemon.runtime.user_store.admin_user().user_id
                with queue._connect() as connection:
                    peer, = connection.execute('SELECT peer_uid FROM v2_trusted_owner_ingress WHERE message_id=?',
                                               (original,)).fetchone()
                    connection.execute('UPDATE v2_trusted_owner_ingress SET peer_uid=? WHERE message_id=?',
                                       (peer + 1, original))
                    owner_mcp_effect_fence.migrate_legacy_effects(connection, actor)
                    assert not connection.execute('SELECT 1 FROM v2_owner_mcp_effect_fences').fetchone()
                    connection.execute('UPDATE v2_trusted_owner_ingress SET peer_uid=? WHERE message_id=?',
                                       (peer, original))
                    saved, = connection.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?',
                                               (original,)).fetchone()
                    changed = json.loads(saved)
                    changed['metadata']['owner_read_selected_draft']['evidence_bindings_sha256'] = '0' * 64
                    connection.execute('UPDATE v2_task_checkpoints SET task_state_json=? WHERE task_id=?',
                                       (json.dumps(changed), original))
                    owner_mcp_effect_fence.migrate_legacy_effects(connection, actor)
                    assert not connection.execute('SELECT 1 FROM v2_owner_mcp_effect_fences').fetchone()
                    connection.execute('UPDATE v2_task_checkpoints SET task_state_json=? WHERE task_id=?',
                                       (saved, original))

            daemon.stop()
            daemon, queue = owner_worker(model, configure, socket_path=path, daemon_id='effect-fence-restarted')
            client = V2DaemonClient(path)
            owner = daemon.runtime.user_store.admin_user().user_id
            retry, draft = submit(repeat_prompt, server, WRITE, WRITE_ARGUMENTS)
            assert draft['message'] == uncertain and draft['action_recovery'] == 'check_device_state'
            assert 'The proposed action was not run' in model.prompt_by_task[retry][-1]
            fence, = pending()
            assert fence['message_id'] == original and fence['resolution'] is None
            assert fence['reservation_id'].startswith('legacy-') == (prior_format != 'fenced')
            alias, _ = submit(alias_prompt, server, WRITE, {'name': 'Alternate wording for the same fixture device'})
            assert 'The proposed action was not run' in model.prompt_by_task[alias][-1]
            assert home.calls == [(WRITE, WRITE_ARGUMENTS)]
            assert pending()[0]['reservation_id'] == fence['reservation_id']

            # Settings changes preserve the fence and independent connections
            # can proceed while the original effect remains unresolved.
            another_server = connect(OTHER_ENDPOINT, independent)
            submit(first_prompt, another_server, WRITE, WRITE_ARGUMENTS)
            assert independent.calls == [(WRITE, WRITE_ARGUMENTS)] and independent.lamp_on
            server = admin('update_tools', server_id=server['id'], revision=server['revision'],
                           tool_names=[WRITE, HOME_CONTEXT_TOOL])

            updated_retry, _ = submit(repeat_prompt, server, WRITE, WRITE_ARGUMENTS)
            assert 'The proposed action was not run' in model.prompt_by_task[updated_retry][-1]

            # An observation of a different device cannot reconcile this one.
            home.sensor = json.dumps({'success': True, 'result': [
                {'names': 'Different fixture device', 'domain': 'light', 'state': 'off'}]})
            submit(read_prompt, server, HOME_CONTEXT_TOOL, {}, answer=uncertain, query='Synthetic porch light')
            assert pending()[0]['resolution'] is None

            # Observe an independently changed current state, which says
            # nothing about whether the original command produced its effect.
            home.lamp_on = False
            home.sensor = json.dumps({'success': True, 'result': [
                {'names': ['Synthetic porch light', 'Luz del porche'], 'domain': 'light', 'state': 'off'}]})
            submit('Check the garage light.', server, HOME_CONTEXT_TOOL, {}, answer=uncertain, query='Garage light')
            assert pending()[0]['resolution'] is None

            readback, draft = submit(read_prompt, server, HOME_CONTEXT_TOOL, {}, answer=read_answer,
                                     query=current_name, followup=step(server, WRITE, WRITE_ARGUMENTS))
            assert draft['message'] == read_answer and 'action_recovery' not in draft
            assert model.attempts[readback] == 3
            updated, = pending()
            assert (updated['reservation_id'], updated['resolution'], updated['reconciled_by'],
                    updated['power_selector']) == (fence['reservation_id'], 'off', readback, None)
            assert home.calls == [(WRITE, WRITE_ARGUMENTS)] + [(HOME_CONTEXT_TOOL, {})] * 3

            history = client.request('desktop_conversation_history', user=owner, include_private_cards=True)
            assert SECRET not in json.dumps(history)
            assert home.access_token not in json.dumps(history)

            home.sensor = json.dumps({'success': True, 'result': [
                {'names': 'Synthetic porch light', 'domain': 'light', 'state': 'on'}]})
            submit(first_prompt, server, WRITE, WRITE_ARGUMENTS)
            assert home.lamp_on
            assert home.calls.count((WRITE, WRITE_ARGUMENTS)) == 2
            assert home.calls.count((HOME_CONTEXT_TOOL, {})) == 4
        finally:
            daemon.stop()


def test_owner_checks_mcp_connection_independently_of_an_unresolved_write(owner_worker):
    home = LostAcknowledgementHome()
    home.legacy = True
    home.changed = True   # This service omits a trusted read-only grant.
    home.context_tool_name = 'GetDateTime'

    def configure(runtime):
        return McpManagement(runtime.integration_store, runtime.user_store,
                             http=home, callback_factory=CallbackFixture)

    with TemporaryDirectory(prefix='mcp-check-', dir='/tmp') as directory:
        socket_path = Path(directory) / 'owner.sock'
        planner = ScriptedPlanner()
        daemon, queue = owner_worker(planner, configure, socket_path=socket_path)
        client = V2DaemonClient(socket_path)

        def admin(action, **values):
            return client.request('mcp_management', action=action, values=values)

        def submit(prompt, steps, answer):
            planner.steps = steps
            planner.answer = answer
            message_id = client.request('experimental_owner_ingress', prompt=prompt)['message_id']
            assert worker_status(lambda: client.request('experimental_owner_status', message_id=message_id)['status']) == 'ready'
            reply = client.request('experimental_owner_take_draft', message_id=message_id)
            assert reply['message'] == answer
            client.request('experimental_owner_ack_draft', message_id=message_id,
                           acknowledgement_token=reply['acknowledgement_token'])
            return message_id, reply

        def fences():
            with queue._connect() as connection:
                return [tuple(row) for row in connection.execute('SELECT * FROM v2_owner_mcp_effect_fences')]

        draft = admin('prepare', endpoint=ENDPOINT, bearer_token=home.access_token)
        saved = admin('commit', draft_id=draft['id'], tool_names=[WRITE, home.context_tool_name])
        target = {'server_id': saved['id'], 'revision': saved['revision']}
        write = (owner_mcp.WRITE_TOOL, {**target, 'tool_name': WRITE, 'arguments': WRITE_ARGUMENTS})
        submit('Turn on the synthetic porch light.', [write], 'I cannot confirm the device change.')
        original = fences()
        assert len(original) == 1 and home.lamp_on and home.calls == [(WRITE, WRITE_ARGUMENTS)]
        home.rpc_methods.clear()
        assert not daemon.runtime.mcp_management.available_reads(daemon.runtime.user_store.admin_user().user_id)

        date = (owner_mcp.WRITE_TOOL, {**target, 'tool_name': home.context_tool_name, 'arguments': {}})
        _, first = submit('Can you validate if you have access to Home Assistant? (through the MCP)', [date],
                          'The tool was blocked before dispatch. Home Assistant access remains unknown.')
        assert 'action_recovery' not in first and home.rpc_methods == []
        checked, followup = submit('I do not know what that means, can you solve it ?',
            [(owner_mcp.CONNECTION_TOOL, target)],
            'The saved server responded and returned its MCP tool catalog. Tool invocation remains unverified.')
        assert 'action_recovery' not in followup
        assert 'No provider tool was called' in planner.prompt_by_task[checked][-1]
        assert home.rpc_methods == ['server/discover', 'initialize', 'notifications/initialized', 'tools/list']
        assert home.calls == [(WRITE, WRITE_ARGUMENTS)] and fences() == original
        log = client.request('experimental_owner_work_log', message_id=checked)
        assert log['activity']['latest'] == {
            'tool_kind': 'mcp_connection', 'outcome': 'recorded', 'effects': 'not_reported'}

        home.rpc_methods.clear()
        explanation, _ = submit('What did that confirm?', [], 'I could reach the server and obtain its MCP catalog.')
        assert 'previous_mcp_connection_check' in planner.prompt_by_task[explanation][0]
        assert home.rpc_methods == []

        daemon.stop()
        daemon, queue = owner_worker(planner, configure, socket_path=socket_path, daemon_id='mcp-check-restarted')
        client = V2DaemonClient(socket_path)
        _, retry = submit('Repeat the original light command.', [write], 'The earlier action is still unconfirmed.')
        assert retry['action_recovery'] == 'check_device_state'
        assert home.calls == [(WRITE, WRITE_ARGUMENTS)] and fences() == original

        planner.steps = [(owner_mcp.CONNECTION_TOOL, target)]
        planner.answer = 'The saved MCP server responded and returned its tool catalog.'
        undelivered = client.request('experimental_owner_ingress', prompt='Check the MCP connection again.')['message_id']
        assert worker_status(lambda: client.request('experimental_owner_status', message_id=undelivered)['status']) == 'ready'
        assert admin('pause', server_id=saved['id'], revision=saved['revision'])['status'] == 'paused'
        work_log = client.request('experimental_owner_work_log', message_id=undelivered)
        assert work_log['activity']['latest'] == {
            'tool_kind': 'mcp_connection', 'outcome': 'source_withheld', 'effects': 'not_reported'}
        assert 'Server returned a tool catalog' not in str(work_log['events'])
        historic = client.request('experimental_owner_work_log', message_id=checked)
        assert historic['activity']['latest']['outcome'] == 'recorded'
        assert home.calls == [(WRITE, WRITE_ARGUMENTS)] and fences() == original


def test_mcp_connection_request_does_not_authorize_write_shaped_tool_without_a_fence(owner_worker):
    home = HomeFixture()
    home.changed = True
    home.context_tool_name = 'GetDateTime'
    reviewed = []

    def configure(runtime):
        return McpManagement(runtime.integration_store, runtime.user_store, http=home, callback_factory=CallbackFixture)

    def review(request):
        evidence = json.loads(request.prompt.split('\n\n', 1)[1])
        reviewed.append(evidence)
        return False

    with TemporaryDirectory(prefix='mcp-scope-', dir='/tmp') as directory:
        socket_path = Path(directory) / 'owner.sock'
        planner = ScriptedPlanner()
        owner_worker(planner, configure, socket_path=socket_path, scope_review=review)
        client = V2DaemonClient(socket_path)

        def admin(action, **values):
            return client.request('mcp_management', action=action, values=values)

        draft = admin('prepare', endpoint=ENDPOINT, bearer_token=home.access_token)
        saved = admin('commit', draft_id=draft['id'], tool_names=[WRITE, home.context_tool_name])
        target = {'server_id': saved['id'], 'revision': saved['revision']}
        home.rpc_methods.clear()
        planner.steps = [(owner_mcp.WRITE_TOOL, {**target, 'tool_name': home.context_tool_name, 'arguments': {}}),
                         (owner_mcp.CONNECTION_TOOL, target)]
        planner.answer = 'Home Assistant respondió y devolvió el catálogo de MCP.'
        prompt = '¿Puedes verificar si tienes acceso a Home Assistant a través de MCP?'
        message_id = client.request('experimental_owner_ingress', prompt=prompt)['message_id']
        assert worker_status(lambda: client.request('experimental_owner_status', message_id=message_id)['status']) == 'ready'
        answer = client.request('experimental_owner_take_draft', message_id=message_id)
        assert answer['message'] == planner.answer
        assert home.rpc_methods == ['server/discover', 'tools/list'] and home.calls == []
        assert len(reviewed) == 1 and reviewed[0]['current_owner_request'] == prompt
        assert reviewed[0]['operation'] == {'tool': 'GetDateTime', 'arguments': {}, 'kind': 'write-classified'}
        assert 'is outside the current owner request' in planner.prompt_by_task[message_id][1]


def test_owner_can_deliver_verified_connection_result_after_a_withheld_question(owner_worker):
    home = HomeFixture()
    target = {}
    turns = {}
    reviewed_answers = []
    first_prompt = '¿Puedes verificar si tienes acceso a Home Assistant a través de MCP?'
    final_reply = 'Comprobé que Home Assistant responde y devuelve su catálogo de herramientas.'

    class Planner:
        supports_image_input = False

        def generate_json(self, request):
            review = request.metadata.get('owner_reasoning_review')
            if review == 'question':
                value = {'supported': False}
            elif review == 'answer':
                data = json.loads(request.prompt.split('\n\n', 1)[1])
                reviewed_answers.append(data)
                value = {'supported': data.get('verified_mcp_connection_checks') == [
                    'The MCP connection responded and returned its tool catalog.']}
            elif first_prompt in request.prompt and 'No entiendo qué significa' not in request.prompt:
                assert 'available_mcp_connection_checks' in request.prompt
                value = {'kind': 'answer', 'text': 'La conexión está configurada y todavía no la he comprobado.',
                         'tool_id': None, 'arguments': None}
            else:
                count = turns.setdefault(request.task_id, 0)
                turns[request.task_id] += 1
                if count == 0:
                    value = {'kind': 'tool', 'tool_id': owner_mcp.CONNECTION_TOOL, 'arguments': target, 'text': None}
                elif count == 1:
                    assert 'preceding_owner_message_for_references' in request.prompt
                    assert first_prompt in request.prompt
                    value = {'kind': 'question', 'text': '¿Qué problema quieres que resuelva?',
                             'tool_id': None, 'arguments': None}
                else:
                    value = {'kind': 'answer', 'text': final_reply, 'tool_id': None, 'arguments': None}
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    def configure(runtime):
        return McpManagement(runtime.integration_store, runtime.user_store, http=home, callback_factory=CallbackFixture)

    with TemporaryDirectory(prefix='mcp-check-', dir='/tmp') as directory:
        socket_path = Path(directory) / 'owner.sock'
        owner_worker(Planner(), configure, socket_path=socket_path)
        client = V2DaemonClient(socket_path)

        def submit(prompt):
            message = client.request('experimental_owner_ingress', prompt=prompt)['message_id']
            assert worker_status(lambda: client.request('experimental_owner_status', message_id=message)['status']) == 'ready'
            answer = client.request('experimental_owner_take_draft', message_id=message)
            client.request('experimental_owner_ack_draft', message_id=message,
                           acknowledgement_token=answer['acknowledgement_token'])
            return answer

        def admin(action, **values):
            return client.request('mcp_management', action=action, values=values)

        draft = admin('prepare', endpoint=ENDPOINT, bearer_token=home.access_token)
        saved = admin('commit', draft_id=draft['id'], tool_names=[WRITE])
        target.update(server_id=saved['id'], revision=saved['revision'])
        home.rpc_methods.clear()
        submit(first_prompt)
        assert home.rpc_methods == []
        answer = submit('No entiendo qué significa. ¿Puedes resolverlo?')
        assert answer['message'] == final_reply and len(reviewed_answers) == 1
        assert home.rpc_methods == ['server/discover', 'tools/list'] and home.calls == []
