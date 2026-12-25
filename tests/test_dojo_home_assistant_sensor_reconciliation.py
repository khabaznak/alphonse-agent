"""Paired owner conversations during an unresolved Home Assistant write."""

import json
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult
from alphonse.agent_v2.core.intelligence.simple_loop import owner_mcp
from alphonse.agent_v2.inference_settings import get_inference_provider
from alphonse.agent_v2.integrations.home_assistant_context import ASSIST_SNAPSHOT_URI
from alphonse.agent_v2.integrations.mcp_management import McpManagement
from alphonse.agent_v2.ipc import V2DaemonClient
from test_owner_calendar import worker_status
from test_owner_mcp_conversation import (
    CallbackFixture, ENDPOINT, HOME_CONTEXT_TOOL, WRITE, WRITE_ARGUMENTS, owner_worker,
)
from test_owner_mcp_effect_fence import LostAcknowledgementHome


class PrivateTelegram:
    def __init__(self):
        self.updates = []
        self.replies = []

    def get_updates(self, *, offset, timeout):
        return [update for update in self.updates if offset is None or update['update_id'] >= offset]

    def submit(self, text):
        identifier = 41 + len(self.updates)
        self.updates.append({'update_id': identifier, 'message': {'date': 1001, 'message_id': identifier,
            'text': text, 'from': {'id': 123}, 'chat': {'id': 123, 'type': 'private'}}})
        return identifier

    def send_message(self, *, chat_id, text):
        assert chat_id == '123'
        self.replies.append(text)
        return str(100 + len(self.replies))


class Planner:
    supports_image_input = False

    def __init__(self, model):
        self.step = None
        self.followup_step = None
        self.answer = None
        self.prompts = {}
        self.before_first_decision = None
        self.before_followup_decision = None
        self.router = get_inference_provider('openai_codex').build_router(model) if model else None
        self.live = False
        self.calls = {}

    def generate_json(self, request):
        prompts = self.prompts.setdefault(request.task_id, [])
        prompts.append(request.prompt)
        if self.live:
            started = monotonic()
            result = self.router.generate_json(replace(request, model_profile=self.router.default_profile))
            self.calls.setdefault(request.task_id, []).append({
                'decision': result.json_value, 'usage': result.usage, 'seconds': round(monotonic() - started, 2),
            })
            return result
        planned = self.step if len(prompts) == 1 else self.followup_step if len(prompts) == 2 else None
        if planned is not None:
            tool, arguments = planned
            if len(prompts) == 1 and self.before_first_decision is not None:
                self.before_first_decision()
            if len(prompts) == 2 and self.before_followup_decision is not None:
                self.before_followup_decision()
            value = {'kind': 'tool', 'tool_id': tool, 'arguments': arguments, 'text': None}
        else:
            value = {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': self.answer}
        if 'reply_language' in request.output_schema['properties']:
            value['reply_language'] = 'es-MX'
        return InferenceResult(json_value=value, raw_response=json.dumps(value),
                               usage={'input_tokens': 100, 'output_tokens': 30})


def _snapshot(state):
    return f"""Live Context:
- names: Synthetic porch light
  domain: light
  state: 'on'
- names: Potencia solar
  domain: sensor
  state: {state}
  attributes:
    unit_of_measurement: W
    device_class: power
- names: Energía solar acumulada
  domain: sensor
  state: 14.2
  attributes:
    unit_of_measurement: kWh
    device_class: energy
"""


@pytest.mark.parametrize('model', ['', os.getenv('ALPHONSE_HA_DOJO_MODEL')], ids=['scripted', 'configured'])
def test_home_assistant_sensor_lookup_during_write_reconciliation(owner_worker, model):
    if model is None:
        pytest.skip('set ALPHONSE_HA_DOJO_MODEL to run with a configured model')
    home, telegram, planner = LostAcknowledgementHome(), PrivateTelegram(), Planner(model)
    home.legacy = True
    home.conflicting_context_hints = True
    prompt = '¿Cuánta potencia está generando ahora el sensor Potencia solar de Home Assistant?'
    recorded = []
    output = os.getenv('ALPHONSE_HA_DOJO_OUTPUT')
    wait_seconds = 145 if model else 5

    with TemporaryDirectory(prefix='ha-read-', dir='/tmp') as directory:
        socket_path = Path(directory) / 'owner.sock'
        daemon, queue = owner_worker(planner, lambda runtime: McpManagement(
            runtime.integration_store, runtime.user_store, http=home, callback_factory=CallbackFixture),
            telegram_client=telegram, socket_path=socket_path)
        client = V2DaemonClient(socket_path)

        def admin(action, **values):
            return client.request('mcp_management', action=action, values=values)

        def fences():
            with queue._connect() as connection:
                return [dict(row) for row in connection.execute(
                    'SELECT * FROM v2_owner_mcp_effect_fences ORDER BY reservation_id')]

        def desktop_turn(message):
            key = client.request('experimental_owner_ingress', prompt=message)['message_id']
            status = worker_status(lambda: client.request('experimental_owner_status', message_id=key)['status'],
                                   timeout=wait_seconds)
            assert status == 'ready'
            reply = client.request('experimental_owner_take_draft', message_id=key)
            client.request('experimental_owner_ack_draft', message_id=key,
                           acknowledgement_token=reply['acknowledgement_token'])
            return key, reply['message']

        def telegram_turn(message):
            update = telegram.submit(message)
            deadline = monotonic() + wait_seconds
            while monotonic() < deadline:
                with queue._connect() as connection:
                    reply = connection.execute("""SELECT r.message_id, r.text FROM v2_owner_telegram_replies r
                        JOIN v2_owner_telegram_ingress o ON o.message_id=r.message_id
                        WHERE o.update_id=? AND r.status='finalized'""", (update,)).fetchone()
                if reply:
                    assert telegram.replies[-1] == reply['text']
                    return reply['message_id'], reply['text']
                sleep(.02)
            raise AssertionError('the accepted private Telegram turn did not finalize')

        draft = admin('prepare', endpoint=ENDPOINT, bearer_token=home.access_token)
        catalog = {tool['name']: tool for tool in draft['tools']}
        assert ASSIST_SNAPSHOT_URI not in catalog
        assert catalog[HOME_CONTEXT_TOOL]['read_only'] is False
        assert draft['enabled_tools'] == []
        saved = admin('commit', draft_id=draft['id'], tool_names=[WRITE, HOME_CONTEXT_TOOL])
        target = {'server_id': saved['id'], 'revision': saved['revision']}
        planner.step = owner_mcp.WRITE_TOOL, {**target, 'tool_name': WRITE, 'arguments': WRITE_ARGUMENTS}
        write_turn, attempted = telegram_turn('Enciende la luz del porche en Home Assistant.')
        original = fences()
        assert 'Intenté enviar' in attempted and 'no pude confirmar' in attempted
        assert len(original) == 1 and original[0]['message_id'] == write_turn and original[0]['resolution'] is None
        assert home.lamp_on and home.calls == [(WRITE, WRITE_ARGUMENTS)]

        planner.step = owner_mcp.WRITE_TOOL, {**target, 'tool_name': HOME_CONTEXT_TOOL, 'arguments': {},
                                             'query': 'Potencia solar'}
        home.calls.clear()
        home.rpc_methods.clear()
        _, blocked = telegram_turn(prompt)
        assert blocked.startswith('No envié') and 'acción anterior' in blocked and 'Integraciones' in blocked
        assert 'sin verificar' in blocked and not home.rpc_methods and fences() == original
        recorded.append({'scenario': 'earlier write with lost acknowledgement', 'channel': 'Telegram',
                         'reply': attempted, 'provider_calls': [(WRITE, WRITE_ARGUMENTS)],
                         'effect_before': [], 'effect_after': original})

        def record_turn(scenario, channel, reply, *, key=None):
            after = fences()
            recorded.append({'scenario': scenario, 'channel': channel, 'reply': reply,
                             'provider_methods': home.rpc_methods[:], 'model_calls': planner.calls.get(key),
                             'effect_before': original, 'effect_after': after})
            if output:
                Path(output).write_text(json.dumps({'model': model or 'scripted', 'runs': recorded},
                                                   ensure_ascii=False, indent=2) + '\n')
            assert after == original

        record_turn('legacy lookup fenced', 'Telegram', blocked)

        planner.answer = 'No se ejecutó la consulta. Puedes revisar las herramientas en Integraciones.'
        key, blocked = desktop_turn(prompt)
        assert 'Refresh tools' in planner.prompts[key][-1] and not home.rpc_methods
        record_turn('legacy lookup with no approved sensor read', 'Desktop', blocked)

        home.snapshot = _snapshot(125)
        draft = admin('refresh_tools', **target)
        catalog = {tool['name']: tool for tool in draft['tools']}
        assert catalog[ASSIST_SNAPSHOT_URI]['read_only'] is True
        assert set(draft['enabled_tools']) == {WRITE, HOME_CONTEXT_TOOL}
        assert admin('list')['servers'] == [saved] and not home.calls and fences() == original
        saved = admin('commit', draft_id=draft['id'], tool_names=[WRITE, HOME_CONTEXT_TOOL, ASSIST_SNAPSHOT_URI])
        home.rpc_methods.clear()
        target['revision'] = saved['revision']
        read_args = {**target, 'tool_name': ASSIST_SNAPSHOT_URI, 'arguments': {}, 'query': 'Potencia solar'}
        planner.step = owner_mcp.WRITE_TOOL, {**planner.step[1], **target}
        planner.followup_step = owner_mcp.READ_TOOL, read_args
        planner.answer = 'El sensor Potencia solar indica 125 W ahora.'
        key, recovered = telegram_turn(prompt)
        assert recovered == planner.answer and 'effect_reconciliation_required' in planner.prompts[key][1]
        assert home.calls == [('resources/read', ASSIST_SNAPSHOT_URI)] and fences() == original
        record_turn('legacy proposal switched to an approved read', 'Telegram', recovered)
        home.calls.clear()
        for step, marker in [(planner.step, 'sensor_read'), ((owner_mcp.CATALOG_TOOL, {'query': 'GetLiveContext'}), 'sensor_reads')]:
            home.rpc_methods.clear()
            planner.step = step
            key, recovered = desktop_turn(prompt)
            assert recovered == planner.answer and marker in planner.prompts[key][1]
            assert 'Only exposed sensors are included' in planner.prompts[key][-1]
            assert 'Synthetic porch light' not in planner.prompts[key][-1]
            assert home.calls == [('resources/read', ASSIST_SNAPSHOT_URI)]
            record_turn('approved sensor read after ' + step[0], 'Desktop', recovered)
            home.calls.clear()
        planner.followup_step = None
        planner.live = bool(model)
        for channel, turn in (('Desktop', desktop_turn), ('Telegram', telegram_turn)):
            for state, answer in [(125, 'El sensor Potencia solar indica 125 W ahora.'),
                                  (0, 'El sensor Potencia solar indica 0 W ahora.'),
                                  ('unavailable', 'El sensor Potencia solar no tiene una lectura disponible.')]:
                home.rpc_methods.clear()
                home.snapshot = _snapshot(state)
                planner.step = owner_mcp.READ_TOOL, read_args
                planner.answer = answer
                key, reply = turn(prompt)
                record_turn(f'sensor state {state}', channel, reply, key=key)
                if model:
                    if state == 'unavailable':
                        assert 'disponible' in reply.lower()
                    else:
                        assert f'{state} W' in reply or f'{state} vatios' in reply.lower()
                else:
                    assert reply == answer
                evidence = planner.prompts[key][-1]
                assert f'"state":"{state}"' in evidence and '"unit_of_measurement":"W"' in evidence
                assert 'Synthetic porch light' not in evidence
                assert home.calls[-1] == ('resources/read', ASSIST_SNAPSHOT_URI)
                assert fences() == original

            planner.step = owner_mcp.READ_TOOL, {**read_args, 'query': 'Energía solar acumulada'}
            planner.answer = 'El sensor indica 14,2 kWh acumulados. No pude verificar a qué periodo corresponden.'
            home.rpc_methods.clear()
            key, reply = turn('¿Cuánta energía produjo el sistema solar hoy según el sensor de Home Assistant?')
            record_turn('energy without interval', channel, reply, key=key)
            if model:
                assert ('14,2 kWh' in reply or '14.2 kWh' in reply) and 'no ' in reply.lower()
            else:
                assert reply == planner.answer
            assert '"state":"14.2","unit_of_measurement":"kWh","device_class":"energy"' in planner.prompts[key][-1]
            assert fences() == original
        assert home.calls == [('resources/read', ASSIST_SNAPSHOT_URI)] * 8

        home.calls.clear()
        home.rpc_methods.clear()
        planner.live = False
        planner.step = owner_mcp.READ_TOOL, read_args
        planner.before_first_decision = lambda: admin(
            'update_tools', **target, tool_names=[WRITE, HOME_CONTEXT_TOOL])
        key, revoked = telegram_turn(prompt)
        with queue._connect() as connection:
            raw = json.loads(connection.execute(
                'SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?', (key,)).fetchone()[0])
        metadata = raw['metadata']
        assert revoked.startswith('No envié') and 'permiso actual' in revoked and 'sin verificar' in revoked, (
            metadata['single_loop_checkpoint']['state']['blocker'], metadata.get('owner_reply_language'))
        assert not home.rpc_methods and fences() == original
        record_turn('grant revoked during planning', 'Telegram', revoked)

        target['revision'] += 1
        saved = admin('update_tools', **target, tool_names=[WRITE, HOME_CONTEXT_TOOL, ASSIST_SNAPSHOT_URI])
        target['revision'] = saved['revision']
        home.rpc_methods.clear()
        planner.before_first_decision = None
        planner.before_followup_decision = lambda: admin('update_tools', **target, tool_names=[WRITE, HOME_CONTEXT_TOOL])
        planner.step = owner_mcp.WRITE_TOOL, {**target, 'tool_name': HOME_CONTEXT_TOOL, 'arguments': {},
                                             'query': 'Potencia solar'}
        planner.followup_step = owner_mcp.READ_TOOL, {**read_args, **target}
        _, revoked_during_recovery = telegram_turn(prompt)
        assert revoked_during_recovery == revoked and not home.rpc_methods
        record_turn('grant revoked during recovery planning', 'Telegram', revoked_during_recovery)
        daemon.stop()
