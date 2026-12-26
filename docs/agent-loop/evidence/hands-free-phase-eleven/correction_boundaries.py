"""Check mixed requests and injected inference failures during rapid corrections."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

from alphonse.agent_v2.evaluation import dojo_reminder_correction as probe
from alphonse.agent_v2.evaluation.dojo_telegram_reminder import telegram_session


def exercise(model, emit, variant):
    if variant == 'mixed':
        _, expected, actions = probe.CASES['reversal']
        correction = probe.SWITCH + ' Además, ¿cuánto es siete por ocho?'
        with patch.dict(probe.CASES, reversal=(correction, expected, actions)):
            return probe.run(model, emit, case='reversal')

    @contextmanager
    def outage(model, emit, **kwargs):
        with telegram_session(model, emit, **kwargs) as session:
            queue, owner, runtime, _, _ = session
            router = runtime.core.inference
            generate = router.generate_json

            def interrupt(request):
                review = request.metadata.get('owner_reasoning_review')
                with queue._connect() as conn:
                    cancelled = probe._cancellations(conn)
                    closed = probe._superseded(conn, owner.user_id)
                if variant == 'before':
                    fail = (review == 'schedule_scope' and
                            json.loads(request.prompt.split('\n\n', 1)[1]).get('owner_request') == probe.FINAL)
                else:
                    fail = bool(cancelled)
                if fail:
                    emit(dict(event='injected_outage', stage=variant, review=review,
                              superseded=sorted(closed), cancellations=cancelled))
                    raise ValueError('openai_codex_provider_timeout')
                return generate(request)

            with patch.object(router, 'generate_json', interrupt):
                yield session

    expected = probe.CASES['triple']
    if variant == 'before':
        expected = (probe.SWITCH, ('completed', 'completed'), [])
    with patch.object(probe, 'telegram_session', outage), patch.dict(probe.CASES, triple=expected):
        return probe.run(model, emit, case='triple')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=('mixed', 'before', 'after'), required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--journal', type=Path, required=True)
    args = parser.parse_args()
    with args.journal.open('x', encoding='utf-8') as journal:
        def emit(row):
            print(json.dumps(row, ensure_ascii=False), file=journal, flush=True)
        emit(dict(event='started', variant=args.case, model=args.model, transport='simulated Telegram'))
        result = exercise(args.model, emit, args.case)
        emit(dict(event='finished', **result))


if __name__ == '__main__':
    main()
