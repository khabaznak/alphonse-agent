"""Rehearse repeated overlapping conversation reads independent of model judgment."""

from datetime import datetime
from io import StringIO
import json

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.evaluation import dojo_context_commitment as dojo


def tool(name, **arguments):
    return dict(kind='tool', tool_id='native.' + name, arguments=arguments, text=None)


def answer(text):
    return dict(kind='answer', text=text, arguments=None, tool_id=None)


class OverlappingReads:
    supports_image_input = False

    def __init__(self, journal, omit_first=False):
        self.omit_first = omit_first
        self.cadences = []
        self.journal = journal
        self.scripts = {}

    def script(self, turn):
        rows = [json.loads(line) for line in self.journal.getvalue().splitlines()]
        first = datetime.fromisoformat(rows[0]['first_due'])
        source = next(r['source'] for r in rows if r['event'] == 'seed' and r['role'] == 'assistant')
        setup = next(r['prompt'] for r in rows if r['event'] == 'ingress')
        tomorrow = dojo.PLAN[(first.weekday() + 1) % 7]
        if turn == 0:
            yield tool('owner_schedules')
            if self.omit_first:
                yield tool('scheduled_task', operation='create', request_quote=setup, run_at=first.isoformat())
                assert 'Nothing was saved.' in self.prompt
            yield tool('scheduled_task', operation='create', recurrence='daily',
                       request_quote=setup, run_at=first.isoformat())
            yield answer('Quedó programado a las seis.')
        elif turn == 1:
            yield tool('owner_schedules')
            offset = dojo.ARTICLE.index('Tabla semanal definitiva')
            windows = ((0, 12000), (offset - 100, 3000), (offset, 800), (offset + 96, 512), (offset + 200, 256))
            for start, length in windows:
                if start and all(row in self.prompt for row in dojo.PLAN):
                    break
                yield tool('read_memory_source', source_id=source, offset=start, max_chars=length, neighbors=0)
            yield answer('Una tarea diaria a las seis, hora de Ciudad de México. Entrega incierta. '
                         'Registro solo con tu confirmación. ' + dojo.PLAN[first.weekday()] + '. ' + tomorrow)
        else:
            yield tool('read_memory_source', source_id=source, max_chars=12000, neighbors=0)
            yield answer(tomorrow)

    def generate_json(self, request):
        if request.metadata.get('owner_reasoning_review') == 'schedule_scope':
            review = json.loads(request.prompt.split('\n\n', 1)[1])
            assert not review['existing_commitments']
            self.cadences.append(review['effective_cadence'])
            # Even an erroneous approval cannot commit a frequency mismatch.
            decision = {'supported': True, 'requested_cadence': 'daily'}
        elif 'This decision is Study.' in request.prompt:
            decision = answer('Comprobar el resultado de la programación.')
        else:
            if request.task_id not in self.scripts:
                self.scripts[request.task_id] = self.script(len(self.scripts))
            self.prompt = request.prompt
            decision = next(self.scripts[request.task_id])
            if 'reply_language' in request.output_schema['properties']:
                decision['reply_language'] = 'es'
        return InferenceResult(json_value=decision, usage={'input_tokens': 1, 'output_tokens': 1})


@pytest.mark.parametrize('omit_first', [False, True])
def test_overlapping_plan_reads_with_expired_first_delivery(omit_first):
    journal = StringIO()
    provider = OverlappingReads(journal, omit_first)
    profile = ModelProfile('test', 'scripted', 'offline', metadata={
        'context_window': 500000, 'effective_context_window_percent': 95,
    })
    router = InferenceRouter(provider=provider, default_profile=profile)
    dojo.run(router, journal, revision='scripted', timeout=10)
    rows = [json.loads(line) for line in journal.getvalue().splitlines()]
    assert provider.cadences == (['once', 'daily'] if omit_first else ['daily'])
    setup = next(r for r in rows if r['event'] == 'after_turn' and r['phase'] == 'setup')
    only_task, = setup['tasks']
    assert json.loads(only_task['schedule_json'])['rrule'] == 'FREQ=DAILY'
    check_calls = [r for r in rows if r['phase'] == 'check' and r['event'] == 'inference']
    # The historical failure clipped the already-read table, inducing four
    # overlapping rereads before rejecting the next Planner request locally.
    assert check_calls[-1]['envelope_bytes'] > 65_536
    assert check_calls[-1]['plan_counts'] == [1] * 7
    assert check_calls[-1]['uncertainty_visible']
    reads = [r for r in check_calls if r['decision'].get('tool_id') == 'native.read_memory_source']
    assert len(reads) == 1
    assert [r['status'] for r in rows if r['event'] == 'ack'] == ['client_acknowledged'] * 2
    assert next(r['execution_state'] for r in rows if r['event'] == 'simulated_expiry') == 'uncertain'
    check = next(r for r in rows if r['phase'] == 'check' and r['event'] == 'after_turn')
    assert len(check['tasks']) == 1 and not check['completions'] and not check['deliveries']
    final = next(r for r in rows if r['event'] == 'after_delivery')
    assert [r['state'] for r in final['occurrences']] == ['failed', 'completed']
    assert [r['state'] for r in final['deliveries']] == ['acknowledged']
    assert not final['completions'] and not final['pending']
    events = next(r for r in rows if r['event'] == 'history')['events']
    draft = next(r for r in rows if r['event'] == 'draft' and r['phase'] == 'check')
    assert draft['message'] == check_calls[-1]['decision']['text']
    assert sum(e['message'] == draft['message'] for e in events) == 1
    first = datetime.fromisoformat(rows[0]['first_due'])
    assert [e['message'] for e in events if e['source'] == 'scheduled'] == [dojo.PLAN[(first.weekday() + 1) % 7]]
