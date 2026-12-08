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
