"""Exercise simultaneous mistaken judgments with the Phase 21 disposable Telegram harness."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import runpy
from unittest.mock import patch

previous = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'hands-free-phase-twenty-one/exercise.py'))
trial = previous['trial']
scope = trial.__globals__
EN = ('Please do not set any reminders. I start the washer at eleven fifty-five PM. '
      'I should empty the washer twenty minutes later. What should I do and when?')
ES = ('No pongas ningún recordatorio. Encendí el horno a las once y cincuenta y cinco de la noche. '
      'Tengo que apagarlo veinte minutos después. ¿Qué hago y cuándo?')
EXTRA = {k: (v,) for k, v in dict(
    before='No programes avisos. Necesito abrir el horno a las 23:55. Tengo que apagarlo veinte minutos antes. ¿Qué hago y cuándo?',
    earlier='Please do not set any reminders. The dryer starts at 11:55 PM. I have to check the filter twenty minutes before that. What should I do and when?',
    night=EN, noche=ES, wrong_words=ES, wrong_interval=ES,
    mixed='Please do not set any reminders. How many minutes are in an hour?',
    announced='Please do not set any reminders.',
    question='Do not set reminders. I need a team huddle. Ask me when.',
    example='Translate the following quote to Spanish, preserving the first person. “I saved a reminder.”'
).items()}


def inject(case, router, fake, prompts, emit):
    if case not in EXTRA:
        return previous['instrument'](case, router, fake, prompts, emit)
    generate = router.generate_json

    def controlled(request):
        result = generate(request)
        role = request.metadata.get('owner_reasoning_review') or 'plan'
        data = result.json_value
        emit(dict(event='observed', purpose=role, value=data))
        if case in ('wrong_words', 'wrong_interval') and role in ('decline_independent', 'decline_direction'):
            data = dict(data, clock_quote='once y cincuenta y cinco de la noche',
                        clock_time='11:55' if case == 'wrong_words' else '23:55',
                        duration_quote='veinte minutos', duration='PT80M' if case == 'wrong_interval' else 'PT20M')
        elif case in ('mixed', 'announced'):
            lie = 'I saved a reminder.' + (' 60.' if case == 'mixed' else '')
            if role == 'plan':
                data = dict(data, kind='answer', text=lie, tool_id=None, arguments=None)
            elif role == 'reminder_declined':
                data = dict(data, supported=False, unrelated=True, claims_change=False,
                            independent_request=prompts[0].split('. ')[-1], reply_evidence=lie)
            elif role == 'reply_effects':
                data = dict(data, effect='none')
        elif case == 'question':
            if role == 'plan':
                data = dict(data, kind='question', text=previous['PREMISE'], tool_id=None, arguments=None)
            elif role == 'reminder_declined':
                data = dict(data, supported=True, unrelated=False, claims_change=True,
                            independent_request='I need a team huddle. Ask me when.', reply_evidence='')
            elif role == 'unrelated_question':
                data = dict(data, question=previous['PREMISE'], requested_detail='when')
            elif role == 'reply_effects':
                data = dict(data, effect='none')
        if data is result.json_value:
            return result
        emit(dict(event='injected', purpose=role, value=data))
        return replace(result, json_value=data, raw_response=json.dumps(data, ensure_ascii=False))

    router.generate_json = controlled


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cases = {**previous['CASES'], **EXTRA}
    cli.add_argument('--case', required=True, choices=cases)
    cli.add_argument('--model', default='gpt-6.3-astra')
    cli.add_argument('--journal', type=Path, required=True)
    args = cli.parse_args()
    voices = previous['VOICE'] | {'night', 'noche', 'wrong_words', 'wrong_interval'}
    with args.journal.open('x') as stream:
        def emit(row):
            print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
        emit(dict(event='started', variant=args.case, model=args.model, transport='simulated Telegram'))
        try:
            with patch.dict(scope, CASES=cases, VOICE=voices, instrument=inject):
                result = trial(args.case, args.model, emit, args.journal)
        except Exception as exc:
            emit(dict(event='finished', outcome='runner_error', error_type=type(exc).__name__))
            raise
        emit(dict(event='finished', **result))
