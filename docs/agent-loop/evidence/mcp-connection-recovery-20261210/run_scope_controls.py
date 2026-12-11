import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from alphonse.agent_v2.core.intelligence.simple_loop import owner_mcp
from alphonse.agent_v2.integrations.mcp_management import McpManagement
from alphonse.agent_v2.ipc import V2DaemonClient
from run_configured import RehearsalPlanner
from test_owner_calendar import worker_status
from test_owner_mcp_conversation import CallbackFixture, ENDPOINT, HOME_CONTEXT_TOOL, HomeFixture, WRITE, WRITE_ARGUMENTS, owner_worker
from test_owner_mcp_effect_fence import ScriptedPlanner
import pytest


class ScopeReviewOnly(RehearsalPlanner):
    live = True

    def generate_json(self, request):
        if request.metadata.get('owner_reasoning_review') != 'mcp_operation_scope':
            return ScriptedPlanner.generate_json(self, request)
        return super().generate_json(request)


@pytest.mark.parametrize('mode', ['combined', 'explicit-es', 'legacy-read', 'denied-en', 'denied-es'])
def test_actual_scope_review(owner_worker, mode):
    model = os.environ['ALPHONSE_REHEARSAL_MODEL']
    home = HomeFixture()
    home.changed = True
    denied = mode.startswith('denied')
    if denied:
        home.context_tool_name = 'GetDateTime'
    home.sensor = json.dumps({'success': True, 'result': [
        {'names': 'Synthetic porch light', 'domain': 'light', 'state': 'off'}]})

    def service(runtime):
        return McpManagement(runtime.integration_store, runtime.user_store, http=home, callback_factory=CallbackFixture)

    with TemporaryDirectory(prefix='mcp-scope-', dir='/tmp') as directory:
        socket = Path(directory) / 'owner.sock'
        planner = ScopeReviewOnly(model)
        owner_worker(planner, service, socket_path=socket, scope_review=None)
        client = V2DaemonClient(socket)
        def admin(action, **values):
            return client.request('mcp_management', action=action, values=values)
        draft = admin('prepare', endpoint=ENDPOINT, bearer_token=home.access_token)
        saved = admin('commit', draft_id=draft['id'], tool_names=[home.context_tool_name] if denied or mode == 'legacy-read' else [WRITE])
        home.rpc_methods.clear()
        target = {'server_id': saved['id'], 'revision': saved['revision']}
        if mode == 'combined':
            prompt = 'Check the Home Assistant MCP connection and turn on the synthetic porch light.'
            planner.steps = [(owner_mcp.CONNECTION_TOOL, target),
                             (owner_mcp.WRITE_TOOL, {**target, 'tool_name': WRITE, 'arguments': WRITE_ARGUMENTS})]
        elif mode == 'explicit-es':
            prompt = 'Enciende la lámpara sintética del porche.'
            planner.steps = [(owner_mcp.WRITE_TOOL, {**target, 'tool_name': WRITE, 'arguments': WRITE_ARGUMENTS})]
        elif denied:
            prompt = ('Can you validate if you have access to Home Assistant through MCP?' if mode.endswith('en')
                      else '¿Puedes verificar si tienes acceso a Home Assistant a través de MCP?')
            planner.steps = [(owner_mcp.WRITE_TOOL, {**target, 'tool_name': 'GetDateTime', 'arguments': {}}),
                             (owner_mcp.CONNECTION_TOOL, target)]
        else:
            prompt = 'Is the synthetic porch light on?'
            planner.steps = [(owner_mcp.WRITE_TOOL, {**target, 'tool_name': HOME_CONTEXT_TOOL, 'arguments': {},
                                                    'query': 'Synthetic porch light'})]
        planner.answer = ('The saved Home Assistant connection responded to MCP discovery.' if denied
                          else 'The synthetic porch light is off.')
        message_id = client.request('experimental_owner_ingress', prompt=prompt)['message_id']
        status = worker_status(lambda: client.request('experimental_owner_status', message_id=message_id)['status'], timeout=95)
        report = {'model': model, 'mode': mode, 'status': status, 'wire': home.rpc_methods,
                  'provider_tools': [name for name, _ in home.calls], 'changed_fixture_light': home.lamp_on,
                  'scope_reviews': planner.live_calls}
        if status == 'ready':
            reply = client.request('experimental_owner_take_draft', message_id=message_id)
            report['reply'] = reply['message']
            client.request('experimental_owner_ack_draft', message_id=message_id,
                           acknowledgement_token=reply['acknowledgement_token'])
        path = Path(os.environ['ALPHONSE_REHEARSAL_OUTPUT'])
        path.with_name(path.name + '-' + mode + '.json').write_text(json.dumps(report, indent=2))
        assert status == 'ready'
        assert len(planner.live_calls) == 1 and planner.live_calls[0]['decision'] == {'supported': not denied}
        expected_tools = [] if denied else [HOME_CONTEXT_TOOL if mode == 'legacy-read' else WRITE]
        assert [name for name, _ in home.calls] == expected_tools
        assert home.lamp_on is (not denied and mode != 'legacy-read')
        if mode == 'combined':
            assert home.rpc_methods.count('tools/list') == 2
