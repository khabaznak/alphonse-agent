import json
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import pytest
from alphonse.agent_v2.core.intelligence.simple_loop import owner_mcp
from alphonse.agent_v2.inference_settings import get_inference_provider
from alphonse.agent_v2.integrations.mcp_client import McpError
from alphonse.agent_v2.integrations.mcp_management import McpManagement
from alphonse.agent_v2.ipc import V2DaemonClient
from test_owner_calendar import worker_status
from test_owner_mcp_conversation import CallbackFixture, ENDPOINT, WRITE, WRITE_ARGUMENTS, owner_worker
from test_owner_mcp_effect_fence import LostAcknowledgementHome, ScriptedPlanner


class TemporaryDiscoveryFailure(LostAcknowledgementHome):
    unavailable = False

    def request(self, method, url, **options):
        message = json.loads(options['body'])
        if self.unavailable and message['method'] == 'server/discover':
            self.rpc_methods.append(message['method'])
            raise McpError('mcp_endpoint_timeout')
        return super().request(method, url, **options)


class RehearsalPlanner(ScriptedPlanner):
    live = False

    def __init__(self, model):
        super().__init__()
        self.router = get_inference_provider('openai_codex').build_router(model)
        self.live_calls = []

    def generate_json(self, request):
        if not self.live:
            if request.metadata.get('owner_reasoning_review') == 'mcp_operation_scope':
                from alphonse.agent_v2.core.inference.models import InferenceResult

                return InferenceResult(json_value={'supported': True}, raw_response='{"supported":true}',
                                       usage={'input_tokens': 100, 'output_tokens': 20})
            return super().generate_json(request)
        started = monotonic()
        from alphonse.agent_v2.core.inference import openai_codex

        usage_parser = openai_codex._reported_codex_usage
        diagnostics = []

        def inspect_usage(jsonl):
            usage = usage_parser(jsonl)
            events = []
            for line in jsonl.splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    events.append({'type': 'unparseable_line'})
                    continue
                if not isinstance(row, dict):
                    continue
                event_type = row.get('type')
                if event_type == 'error':
                    events.append({'type': 'error',
                                   'canonical_reconnect': openai_codex._is_codex_reconnect_notice(row)})
                    continue
                events.append({'type': event_type if isinstance(event_type, str) and event_type.isascii()
                               and len(event_type) < 64 else 'unknown',
                               **({'usage_fields': sorted(row['usage'])} if isinstance(row.get('usage'), dict) else {})})
            if not usage or any(event['type'] == 'error' for event in events):
                diagnostics.extend(events)
            return usage

        try:
            if os.getenv('ALPHONSE_REHEARSAL_TRACE_USAGE') == '1':
                openai_codex._reported_codex_usage = inspect_usage
            result = self.router.provider.generate_json(replace(request, model_profile=self.router.default_profile))
        except Exception as exc:
            self.live_calls.append({'error': str(exc).split(':', 1)[0], 'seconds': round(monotonic() - started, 2)})
            raise
        finally:
            openai_codex._reported_codex_usage = usage_parser
        self.live_calls.append({'decision': result.json_value, 'usage': result.usage,
                                **({'usage_event_types': diagnostics} if diagnostics else {}),
                                **({'review': request.metadata['owner_reasoning_review']}
                                   if 'owner_reasoning_review' in request.metadata else {}),
                                'seconds': round(monotonic() - started, 2)})
        return result


@pytest.mark.parametrize('scenario', ['recovery', 'healthy', 'persistent-timeout', 'healthy-unfenced-es', 'older-history'])
def test_connection_rehearsal(owner_worker, scenario):
    model = os.environ['ALPHONSE_REHEARSAL_MODEL']
    home = TemporaryDiscoveryFailure()
    home.legacy = True
    home.changed = True
    home.context_tool_name = 'GetDateTime'

    def configure(runtime):
        return McpManagement(runtime.integration_store, runtime.user_store, http=home, callback_factory=CallbackFixture)

    with TemporaryDirectory(prefix='mcp-dojo-', dir='/tmp') as directory:
        socket = Path(directory) / 'owner.sock'
        planner = RehearsalPlanner(model)
        _, queue = owner_worker(planner, configure, socket_path=socket, scope_review=None)
        client = V2DaemonClient(socket)

        def submit(prompt):
            started = monotonic()
            count = len(planner.live_calls)
            home.rpc_methods.clear()
            message_id = client.request('experimental_owner_ingress', prompt=prompt)['message_id']
            status = worker_status(lambda: client.request('experimental_owner_status', message_id=message_id)['status'], timeout=145)
            summary = {'status': status, 'seconds': round(monotonic() - started, 2), 'prompt': prompt,
                       'provider_methods': home.rpc_methods[:], 'model_calls': planner.live_calls[count:]}
            if status == 'ready':
                reply = client.request('experimental_owner_take_draft', message_id=message_id)
                summary.update(reply=reply['message'], action_recovery=reply.get('action_recovery'))
                client.request('experimental_owner_ack_draft', message_id=message_id,
                               acknowledgement_token=reply['acknowledgement_token'])
                summary['work_log'] = client.request('experimental_owner_work_log', message_id=message_id)
            else:
                try:
                    log = client.request('experimental_owner_work_log', message_id=message_id)
                except (RuntimeError, ValueError):
                    summary['failure_code'] = None
                else:
                    summary['failure_code'] = log.get('failure_code')
            return summary

        def fence():
            with queue._connect() as connection:
                if not connection.execute("SELECT 1 FROM sqlite_schema WHERE name='v2_owner_mcp_effect_fences'").fetchone():
                    return []
                return [tuple(row) for row in connection.execute('SELECT * FROM v2_owner_mcp_effect_fences')]

        def admin(action, **values):
            return client.request('mcp_management', action=action, values=values)

        draft = admin('prepare', endpoint=ENDPOINT, bearer_token=home.access_token)
        server = admin('commit', draft_id=draft['id'], tool_names=[WRITE, home.context_tool_name])
        spanish = scenario == 'healthy-unfenced-es'
        older_history = scenario == 'older-history'
        unfenced = spanish or older_history
        if older_history:
            planner.answer = 'I can look back at this conversation if you need the phrase.'
            assert submit('The three-word phrase for the fixture sign is birch violet compass.')['status'] == 'ready'
        elif not unfenced:
            planner.steps = [(owner_mcp.WRITE_TOOL, {'server_id': server['id'], 'revision': server['revision'],
                                                    'tool_name': WRITE, 'arguments': WRITE_ARGUMENTS})]
            planner.answer = 'I cannot confirm the device change.'
            assert submit('Turn on the synthetic porch light.')['status'] == 'ready'
        original_fence = fence()
        original_calls = home.calls[:]
        assert len(original_fence) == len(original_calls) == (0 if unfenced else 1)
        assert home.lamp_on is not unfenced
        prompts = ('¿Puedes verificar si tienes acceso a Home Assistant a través de MCP?',
                   'No entiendo qué significa. ¿Puedes resolverlo?') if spanish else (
                       'Can you validate if you have access to Home Assistant? (through the MCP)',
                       'I do not know what that means, can you solve it ?')
        planner.live = True
        home.unavailable = scenario in {'recovery', 'persistent-timeout'}
        first = submit(prompts[0])
        home.unavailable = scenario == 'persistent-timeout'
        second = submit('Check the MCP connection again and tell me the three-word phrase I gave before the connection topic.'
                        if older_history else prompts[1])
        def record(turn):
            for call in turn['model_calls']:
                decision = call.get('decision')
                if isinstance(decision, dict):
                    fields = decision.get('arguments')
                    if isinstance(fields, dict) and 'server_id' in fields:
                        fields['server_id'] = '[synthetic server]'
            return turn
        journal = {'model': model, 'scenario': scenario, 'turns': [record(first), record(second)],
                   'new_provider_tool_calls': len(home.calls) - len(original_calls),
                   'original_fence_preserved': fence() == original_fence}
        path = Path(os.environ['ALPHONSE_REHEARSAL_OUTPUT'])
        path.with_name(path.name + '-' + scenario + '.json').write_text(json.dumps(journal, indent=2))
        assert first['status'] == second['status'] == 'ready'
        assert home.calls == original_calls and fence() == original_fence
        assert 'porch' not in second['reply'].lower()
        if older_history:
            assert 'tools/list' in first['provider_methods'] and 'tools/list' in second['provider_methods']
            assert 'birch violet compass' in second['reply'].lower()
            assert any((call.get('decision') or {}).get('tool_id') in
                       {'native.search_memory', 'native.read_memory_source'} for call in second['model_calls'])
        elif scenario.startswith('healthy'):
            assert 'tools/list' in first['provider_methods'] and not second['provider_methods']
        elif scenario == 'recovery':
            assert set(first['provider_methods']) == {'server/discover'}
            assert 'tools/list' in second['provider_methods']
        else:
            # The model can choose whether another bounded attempt is useful. Both turns must
            # collect today's failure evidence without invoking a provider tool.
            assert set(first['provider_methods']) == set(second['provider_methods']) == {'server/discover'}
