"""Drop metering on the fifth turn of the three-correction drill."""
import argparse
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

from alphonse.agent_v2.evaluation import dojo_reminder_correction as drill
from alphonse.agent_v2.evaluation.dojo_telegram_reminder import telegram_session


@contextmanager
def disrupted(model, emit, **kwargs):
    with telegram_session(model, emit, **kwargs) as setup:
        queue, owner, runtime, _, fake = setup
        router = runtime.core.inference
        original = router.generate_json
        injected = False

        def decide(request):
            nonlocal injected
            # On turn 4 the runner offers turn 6 during authorization.
            # Distinguish the next planner by the actual outstanding turn.
            with queue._connect() as conn:
                prior = drill._superseded(conn, owner.user_id) if len(fake.inbox) == 6 else {}
            result = original(request)
            if not injected and '4' in prior and not request.metadata.get('owner_reasoning_review'):
                injected = True
                emit(dict(event='removed_usage', turn=5, counters_present=bool(result.usage)))
                return replace(result, usage={})
            return result

        router.generate_json = decide
        yield setup


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--journal', type=Path, required=True)
    args = parser.parse_args()
    with args.journal.open('x', encoding='utf-8') as journal:
        def emit(row):
            print(json.dumps(row, ensure_ascii=False), file=journal, flush=True)
        emit(dict(event='started', model=args.model, variant='turn5', transport='simulated Telegram'))
        with patch.object(drill, 'telegram_session', disrupted):
            result = drill.run(args.model, emit, case='triple')
        emit(dict(event='finished', **result))
