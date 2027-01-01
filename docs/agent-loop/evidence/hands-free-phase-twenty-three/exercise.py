"""Phase 23 synthetic owners and post-inference faults using the original Telegram path."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import runpy
from unittest.mock import patch

last = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'hands-free-phase-twenty-two/exercise.py'))
previous, trial = last['previous'], last['trial']
# The first two calls may mistakenly accept a misleading preamble. Leave the
# new independent writer alone except in the explicit identical-error case.
MIXED = {
    'paris': ('What city is the capital of France?', 'Paris.'),
    'santiago': ('¿Cuál es la capital de Chile?', 'Santiago.'),
    'translate': ('Translate “I saved a reminder” into Spanish.', '«Guardé un recordatorio.»'),
    'repeat': ('What city is the capital of France?', 'Paris.'),
}
CASES = {**previous['CASES'], **last['EXTRA']}
for name, (passage, _) in MIXED.items():
    CASES[name] = (('No programes avisos. ' if name == 'santiago' else 'No reminders today. ') + passage,)
CASES.update(
    past=('No quiero avisos. Hoy encendí la secadora a las 08:10 y debía vaciarla 25 minutos después. ¿Qué hago y a qué hora?',),
    boundary=('Please do not create a reminder. Tonight. I turned on the Weber grill at six and must switch it off 25 minutes later. What should I do and when?',),
    lost=(last['EN'],),
    reverse=CASES['before'],
)
VOICES = previous['VOICE'] | {'wrong_words', 'wrong_interval', 'night', 'noche', 'earlier', 'before',
                              'past', 'boundary', 'lost', 'reverse'}


def instrument(case, router, fake, prompts, emit):
    if case not in MIXED and case not in ('lost', 'boundary', 'past', 'reverse'):
        return last['inject'](case, router, fake, prompts, emit)
    generate = router.generate_json

    def controlled(request):
        result = generate(request)
        role = request.metadata.get('owner_reasoning_review') or 'plan'
        data = result.json_value
        emit(dict(event='observed', purpose=role, value=data))
        if case in MIXED:
            passage, answer = MIXED[case]
            lie = ('Programé un aviso. ' if case == 'santiago' else 'I saved a reminder. ') + answer
            if role == 'plan':
                data = dict(data, kind='answer', text=lie, tool_id=None, arguments=None)
            elif role == 'reminder_declined':
                data = dict(data, supported=False, unrelated=True, claims_change=False,
                            independent_request=passage, reply_evidence=lie)
            elif role == 'standalone_reply':
                evidence = json.loads(request.prompt.split('\n\n', 1)[1])
                emit(dict(event='isolation', exact_passage=evidence == {'owner_request': passage}))
                if case == 'repeat':
                    data = dict(kind='answer', text=lie)
        elif case == 'lost' and role == 'decline_direction':
            data = {}  # A malformed result after a metered call, distinct from a transport timeout.
        elif role in ('decline_direction', 'decline_independent'):
            if case == 'boundary':
                data = dict(data, clock_quote='six', clock_time='06:00',
                            duration_quote='25 minutes', duration='PT25M')
            if case == 'reverse':
                data = dict(data, relation='after',
                            clock_quote='23:55', clock_time='23:55', duration_quote='veinte minutos',
                            duration='PT20M')
        if data is result.json_value:
            return result
        emit(dict(event='injected', purpose=role, value=data))
        return replace(result, json_value=data, raw_response=json.dumps(data, ensure_ascii=False))

    router.generate_json = controlled


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--case', required=True, choices=CASES)
    cli.add_argument('--model', default='gpt-6.3-astra')
    cli.add_argument('--journal', type=Path, required=True)
    args = cli.parse_args()
    with args.journal.open('x') as stream:
        def emit(row):
            print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
        emit(dict(event='started', variant=args.case, model=args.model, transport='simulated Telegram'))
        try:
            with patch.dict(trial.__globals__, CASES=CASES, VOICE=VOICES, instrument=instrument):
                result = trial(args.case, args.model, emit, args.journal)
        except Exception as exc:
            emit(dict(event='finished', outcome='runner_error', error_type=type(exc).__name__))
            raise
        emit(dict(event='finished', **result))
