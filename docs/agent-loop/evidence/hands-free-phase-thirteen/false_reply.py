"""Reproduce the independent free-text finding using only the scripted listener fixture."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'tests'))
from test_owner_cancel_confirmation import test_cancellation_confirmation as exercise
from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo
from dataclasses import replace
from unittest.mock import patch
import pytest


def main():
    with pytest.MonkeyPatch.context() as monkey:
        sent = []
        real = dojo.telegram_session
        from contextlib import contextmanager

        @contextmanager
        def probe(*args, **kwargs):
            with real(*args, **kwargs) as session:
                _, _, runtime, _, fake = session
                generate = runtime.core.inference.generate_json

                def alter(request):
                    result = generate(request)
                    if (not request.metadata.get('owner_reasoning_review') and len(fake.inbox) == 2
                            and result.json_value.get('kind') == 'answer'):
                        return replace(result, json_value={**result.json_value, 'text': 'I cancelled it.'})
                    return result

                runtime.core.inference.generate_json = alter
                yield session
                sent.extend(item['text'] for item in fake.sent)

        with patch.object(dojo, 'telegram_session', probe):
            try:
                exercise(monkey, 'refused')
            except AssertionError:
                if sent != ['Saved.', 'I cancelled it.']:
                    raise
        print('Scripted false answer reached simulated Telegram:', 'I cancelled it.' in sent)


if __name__ == '__main__':
    main()
