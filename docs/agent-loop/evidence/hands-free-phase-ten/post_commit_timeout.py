"""Exercise a Telegram reporting outage after the cancellation transaction commits.

Use the configured model for every decision up to commit. The following model
request fails immediately. Inspect the reply and observe both real deadlines.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

from alphonse.agent_v2.evaluation import dojo_reminder_correction as probe
from alphonse.agent_v2.evaluation.dojo_telegram_reminder import telegram_session


@contextmanager
def outage(model, emit, **kwargs):
    with telegram_session(model, emit, **kwargs) as session:
        queue, owner, runtime, daemon, fake = session
        router = runtime.core.inference
        generate = router.generate_json

        def answer(request):
            with queue._connect() as conn:
                cancelled = probe._cancellations(conn)
            if cancelled:
                emit(dict(event='injected_timeout', cancellations=cancelled,
                          review=request.metadata.get('owner_reasoning_review')))
                raise ValueError('openai_codex_provider_timeout')
            return generate(request)

        with patch.object(router, 'generate_json', answer):
            yield session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arrival', choices=['planner', 'review'], required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--journal', type=Path, required=True)
    args = parser.parse_args()
    with args.journal.open('x', encoding='utf-8') as journal:
        def emit(row):
            print(json.dumps(row, ensure_ascii=False), file=journal, flush=True)
        emit(dict(event='started', variant='switch', model=args.model, arrival=args.arrival,
                  transport='simulated Telegram', outage='after verified cancellation'))
        with patch.object(probe, 'telegram_session', outage):
            result = probe.run(args.model, emit, case='switch', arrival=args.arrival)
        emit(dict(event='finished', **result))


if __name__ == '__main__':
    main()
