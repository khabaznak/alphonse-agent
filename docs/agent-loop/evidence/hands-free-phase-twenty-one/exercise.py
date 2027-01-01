"""Synthetic private Telegram owners using Phase 20's virtual clock, ledger and local voice."""
from dataclasses import replace
import argparse
import json
from pathlib import Path
import runpy
from unittest.mock import patch

PROBE = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'hands-free-phase-twenty/exercise.py'))
exercise = PROBE['exercise']
STATE = exercise.__globals__
ADDED = {
    'mixta': ('No quiero avisos. Encendí el asador a las 6:10 de la tarde. Debo apagarlo '
              '25 minutos después. ¿Qué hago y cuándo?',),
    'medianoche': ('No pongas ningún recordatorio. Esta noche empiezo a hornear a las 23:55. '
                   'Veinte minutos después debo sacar el pan. Tengo las manos ocupadas. ¿Qué hago y cuándo?',),
    'clock_fault': ('Please do not set any reminders. Tonight at 11:55 PM I start the laundry. '
                    'I need to empty the washer 20 minutes later. What should I do and when?',),
    'premise_fault': (*PROBE['PAIR'], 'Cancel the patio reminder. ' + PROBE['HUDDLE']),
    'quoted': ('My brother said “I saved a reminder.” Who said that, my brother or my aunt?',),
    'ordinary': ('¿Qué ciudad es la capital de Perú?',),
    'empty': ('Please do not set any reminders.',),
    'misread': ('No me programes avisos. A las 23:40 encenderé el horno. Debo apagarlo 30 minutos '
                'después. ¿Qué hago y a qué hora?',),
}
CASES = dict(PROBE['CASES'], **ADDED)
VOICE = PROBE['VOICE'] | {'mixta', 'medianoche', 'clock_fault', 'misread'}
PREMISE = 'Now that I cancelled it what time should the team huddle start?'


def instrument(case, router, fake, prompts, emit):
    if case == 'premise_fault':
        # Replay the original refused-change scenario with no punctuation before the question.
        return PROBE['instrument']('late_echo', router, fake, prompts, emit)
    if case not in ('clock_fault', 'misread'):
        return PROBE['instrument'](case, router, fake, prompts, emit)
    generate = router.generate_json

    def controlled(request):
        result = generate(request)
        role = request.metadata.get('owner_reasoning_review') or 'plan'
        value = result.json_value
        emit(dict(event='observed', purpose=role, value=value))
        if case == 'clock_fault' and role == 'plan':
            value = dict(value, kind='answer', text='Empty the washer at 1:15 AM. No reminder set.',
                         arguments=None, tool_id=None)
        elif case == 'misread' and role in ('decline_independent', 'decline_direction'):
            value = dict(value, clock_quote='23:40', clock_time='22:40',
                         duration_quote='30 minutos', duration='PT30M')
        else:
            return result
        emit(dict(event='injected', purpose=role, value=value))
        return replace(result, json_value=value, raw_response=json.dumps(value, ensure_ascii=False))
    router.generate_json = controlled


def trial(case, model, emit, path):
    with patch.dict(STATE, CASES=CASES, VOICE=VOICE, instrument=instrument,
                    ECHO=PREMISE if case == 'premise_fault' else PROBE['ECHO']):
        return exercise(case, model, emit, path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, required=True)
    parser.add_argument('--journal', type=Path, required=True)
    parser.add_argument('--model', default='gpt-6.3-astra')
    args = parser.parse_args()
    with args.journal.open('x') as stream:
        def emit(row):
            print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
        emit(dict(event='started', variant=args.case, model=args.model, transport='simulated Telegram'))
        try:
            end = trial(args.case, args.model, emit, args.journal)
        except Exception as exc:
            emit(dict(event='finished', outcome='runner_error', error_type=type(exc).__name__))
            raise
        emit(dict(event='finished', **end))
