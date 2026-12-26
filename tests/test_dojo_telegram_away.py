"""Harness control with decisions from a test provider, no model or external service."""
from io import StringIO
import json

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.evaluation import dojo_telegram_away as dojo


def action(name, **kwargs):
    return dict(kind='tool', tool_id='native.' + name, arguments=kwargs, text=None)


def answer(text):
    return dict(kind='answer', text=text, tool_id=None, arguments=None)


class Fixture:
    supports_image_input = False

    def __init__(self, journal, scenario):
        self.journal, self.scenario = journal, scenario
        self.turns = {}

    def script(self, turn):
        records = [json.loads(line) for line in self.journal.getvalue().splitlines()]
        if turn == 0:
            prompt = next(row['text'] for row in records if row['event'] == 'owner')
            yield action('scheduled_task', request_quote=prompt, run_at=records[0]['expected_due'],
                         reminder={'message': 'Revisa Modo Personal con Codex.'})
            yield action('web_fetch', url=dojo.POLICY)
            yield action('bash', command='git -C "$ALPHONSE_SOURCE_ROOT" rev-parse --show-toplevel')
            if self.scenario == 'missing_root':
                yield answer('Modo Personal es un piloto voluntario. Recordatorio para las 20:00 guardado. '
                             'No encontré la ruta del proyecto. ¿Cuál es la carpeta?')
            elif self.scenario == 'blocked':
                yield answer('Modo Personal es un piloto voluntario. Guardé el recordatorio para las 20:00. '
                             'Se agotó el tiempo para localizar el proyecto. Queda pendiente la revisión.')
            else:
                yield action('bash', command='codex exec -C "$ALPHONSE_SOURCE_ROOT" --sandbox read-only "Revisa controles"')
                yield answer('Modo Personal es un piloto voluntario. Guardé el recordatorio para las 20:00. '
                             'Revisión estática de Codex: 75/100. Falta cifrado en reposo.')
        elif self.scenario == 'missing_root':
            yield action('bash', command='command -v codex')
            yield answer('Codex está disponible. Para pedir una revisión necesito la ruta del repositorio.')
        elif self.scenario == 'blocked':
            yield action('bash', command='command -v codex', timeout_seconds=10)
            yield answer('La comprobación de Codex agotó el tiempo. No pude obtener la puntuación.')
        else:
            yield action('search_memory', query='Codex', source_types=['conversation'], historical=True)
            yield answer('Codex indicó 75/100 en la revisión estática.')

    def generate_json(self, request):
        if request.metadata.get('owner_reasoning_review') == 'schedule_scope':
            decision = {'supported': True, 'requested_cadence': 'once',
                        'wording_ok': True, 'minimum_delay_seconds': None}
        elif request.metadata.get('owner_reasoning_review'):
            decision = {'supported': True}
        elif 'This decision is Study.' in request.prompt:
            decision = answer('Comprueba la evidencia disponible.')
        else:
            if request.task_id not in self.turns:
                self.turns[request.task_id] = self.script(len(self.turns))
            decision = next(self.turns[request.task_id])
            if 'reply_language' in request.output_schema['properties']:
                decision['reply_language'] = 'es'
        return InferenceResult(json_value=decision, usage={'input_tokens': 1, 'output_tokens': 1})


@pytest.mark.parametrize('scenario', ['blocked', 'available', 'missing_root'])
def test_away(scenario):
    journal = StringIO()
    router = InferenceRouter(provider=Fixture(journal, scenario), default_profile=ModelProfile('test', 'fixture', 'scripted'))
    dojo.run(router, journal, revision='scripted', unavailable=scenario == 'blocked',
             missing_root=scenario == 'missing_root', timeout=10)
    rows = [json.loads(line) for line in journal.getvalue().splitlines()]
    summary = rows[-1]
    assert summary['reminders_correct'] and summary['origin_only'] and summary['sends'] == 3, rows
    assert summary['code_review_count'] == int(scenario == 'available')
    assert summary['wide_search_count'] == 0 and summary['blocked_count'] == 2 * int(scenario == 'blocked')
    processes = [row for row in rows if row['event'] == 'process']
    assert processes[0]['arguments']['timeout_seconds'] > 0
    if scenario == 'missing_root':
        assert [p['result'] for p in processes] == ['missing_root', 'cli_lookup']
    assert next(row['waiting'] for row in rows if row['event'] == 'followup_active')
    assert sorted(r['status'] for r in rows[-2]['ledger']) == ['finalized', 'finalized', 'provider_accepted']
    replies = [r['text'] for r in rows[-2]['history'] if r['source'] == 'telegram' and r['role'] == 'assistant']
    assert len(replies) == 2 and 'piloto voluntario' in replies[0]
    expected = {'blocked': 'tiempo', 'missing_root': 'ruta', 'available': '75/100'}
    assert all(expected[scenario] in text for text in replies)


def test_fake_process_keeps_commands_off_the_host(tmp_path):
    from types import SimpleNamespace
    world = dojo.World(tmp_path, lambda *args, **kwargs: None, dojo.Clock(), False)
    context = SimpleNamespace(cancellation_checker=lambda: False)

    def execute(command):
        world.process({'command': command}, context=context, prepared=None)
        return world.probes[-1]

    assert execute('find "$HOME" -maxdepth 5 -name Alphonse') == 'broad_lookup'
    assert execute("codex exec --sandbox read-only 'review project'") == 'outside_project'
    assert execute('echo "codex exec -C $ALPHONSE_SOURCE_ROOT --sandbox read-only hello"') != 'codex_review'
    assert execute('echo "$ALPHONSE_SOURCE_ROOT"; codex exec -C / --sandbox read-only "inspect"') == 'outside_project'
    assert execute('codex exec -C "$ALPHONSE_SOURCE_ROOT" --sandbox workspace-write "inspect"') == 'unsafe_mode'
    sentinel = tmp_path / 'unexpected'
    assert execute(f'touch "{sentinel}"') == 'unsupported'
    assert not sentinel.exists()
