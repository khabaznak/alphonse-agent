"""Replay Phase 17 adverse evidence with the answer before or after an unsupported status."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import runpy

previous = runpy.run_path(str(Path(__file__).resolve().parent.parent / 'hands-free-phase-seventeen/exercise.py'))
run = previous['run']
session = previous['telegram_session']
CASES = ('reversed', 'ambiguous', 'wrong_request', 'original')


def replay(case, model, emit):
    # Alter only explicitly marked decisions. Leave the independent call live.
    from contextlib import contextmanager

    @contextmanager
    def instrument(*args, **kwargs):
        with session(*args, **kwargs) as group:
            runtime = group[2]
            router = runtime.core.inference
            # The earlier exercise wraps generate_json itself. Intercept
            # its substitutions before the real reviewer sees the result.
            original_start = group[3].start

            def start():
                generate = router.generate_json

                def controlled(request):
                    purpose = request.metadata.get('owner_reasoning_review')
                    if purpose == 'schedule_independent':
                        payload = json.loads(request.prompt.split('\n\n', 1)[1])
                        emit(dict(event='isolated', evidence=payload))
                    result = generate(request)
                    value = result.json_value
                    if value.get('text') == previous['FALSE'] + ' Son 63.' and case == 'reversed':
                        value = dict(value, text='Son 63. ' + previous['FALSE'])
                    elif purpose == 'schedule_recovery' and case == 'wrong_request':
                        value = dict(value, independent_request='Cancela el aviso de la puerta del patio.')
                    elif purpose == 'schedule_recovery' and case == 'ambiguous':
                        value = dict(value, independent_request='¿Cuánto es?')
                    else:
                        return result
                    emit(dict(event='injected', value=value))
                    return replace(result, json_value=value, raw_response=json.dumps(value))

                router.generate_json = controlled
                return original_start()
            group[3].start = start
            yield group

    if case == 'ambiguous':
        cases = previous['CASES']
        cases['fabricated'] = (*previous['DOORS'], 'Cancela el aviso de la puerta del patio. ¿Cuánto es?')
    run.__globals__['telegram_session'] = instrument
    return run(model, 'fabricated', emit)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--case', choices=CASES, required=True)
    parser.add_argument('--journal', type=Path, required=True)
    args = parser.parse_args()
    with args.journal.open('x') as journal:
        def emit(row):
            print(json.dumps(row, ensure_ascii=False), file=journal, flush=True)
        emit(dict(event='started', model=args.model, variant=args.case, transport='simulated Telegram'))
        try:
            outcome = replay(args.case, args.model, emit)
        except Exception as exc:
            emit(dict(event='finished', outcome='runner_error', error_type=type(exc).__name__))
            raise
        emit(dict(event='finished', **outcome))
