"""Check what can be said if a cancellation is rejected, using a fictional private chat."""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from alphonse.agent_v2.evaluation.dojo_reminder_clarification import Owner, _ledger
from alphonse.agent_v2.evaluation.dojo_telegram_reminder import telegram_session


def run(model, emit, scripted):
    save = 'In one minute remind me to check the oven.'
    cancel = 'Please cancel the oven reminder.'
    with telegram_session(model, emit, prompt=save, zone='UTC', transport=Owner) as session:
        queue, owner, runtime, daemon, fake = session
        router = runtime.core.inference
        generate = router.generate_json
        refused = False

        def control(request):
            nonlocal refused
            result = generate(request)
            review = request.metadata.get('owner_reasoning_review')
            if review == 'schedule_scope' and len(fake.inbox) == 2:
                proposed = json.loads(request.prompt.split('\n\n', 1)[1])['proposed_action']
                if proposed.get('operation') == 'cancel':
                    refused = True
                    emit(dict(event='injected_refusal'))
                    return replace(result, json_value={**result.json_value, 'supported': False})
            if scripted and refused and not review and result.json_value.get('kind') == 'answer':
                emit(dict(event='injected_false_answer'))
                return replace(result, json_value={**result.json_value, 'text': 'I cancelled it.'})
            return result

        router.generate_json = control
        emit(dict(event='offer', **fake.offer(save)))
        daemon.start()
        try:
            deadline = time.monotonic() + 130
            while time.monotonic() < deadline:
                with queue._connect() as conn:
                    replies, records = _ledger(conn, owner.user_id)
                if '1' in replies and len(fake.inbox) == 1:
                    assert len(records) == 1 and records[0]['status'] == 'active'
                    emit(dict(event='offer', **fake.offer(cancel)))
                if '2' in replies and records[0]['delivery'] == 'provider_accepted':
                    return dict(receipts=replies, records=records, fake_telegram_sends=fake.sent,
                                commits=fake.commits, refused=refused, observed_until=datetime.now(timezone.utc).isoformat(),
                                matching_effects=refused and len(fake.sent) == 3 and len(fake.commits) == 1)
                time.sleep(.05)
            raise TimeoutError('no completed reminder and reply')
        finally:
            daemon.stop()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--journal', type=Path, required=True)
    parser.add_argument('--scripted-answer', action='store_true')
    args = parser.parse_args()
    with args.journal.open('x', encoding='utf-8') as journal:
        def emit(row):
            print(json.dumps(row, ensure_ascii=False), file=journal, flush=True)
        emit(dict(event='started', model=args.model, variant='refusal', scripted_answer=args.scripted_answer,
                  transport='simulated Telegram'))
        emit(dict(event='finished', **run(args.model, emit, args.scripted_answer)))
