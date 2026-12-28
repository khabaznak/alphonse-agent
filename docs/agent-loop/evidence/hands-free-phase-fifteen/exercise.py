"""Delay isolated Telegram decisions until real scheduler events, using only fictional data."""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from alphonse.agent_v2.evaluation.dojo_reminder_clarification import Owner, _ledger
from alphonse.agent_v2.evaluation.dojo_reminder_history import _wait
from alphonse.agent_v2.evaluation.dojo_telegram_reminder import telegram_session

CHOICES = (
    'En un minuto recuérdame comprobar las luces de la sala azul.',
    'Pon otro recordatorio independiente para comprobar las luces de la sala verde en un minuto y medio.',
    'Quiero cancelar uno de los dos avisos de las luces. Pregúntame cuál antes de cancelar nada.',
)
CASES = {
    'denied': CHOICES, 'stale': CHOICES, 'expired': CHOICES, 'uncertain': CHOICES,
    'accepted': ('En un minuto recuérdame revisar el horno.', 'Cancela el aviso del horno.'),
    'lost': ('In one minute remind me to check the oven.', 'Please cancel the oven reminder.'),
}


def exercise(model, case, emit):
    prompts = CASES[case]
    choice = len(prompts) == 3
    with telegram_session(model, emit, prompt=prompts[0], zone='UTC', transport=Owner) as session:
        queue, owner, runtime, daemon, fake = session
        router = runtime.core.inference
        original = router.generate_json
        deadline = time.monotonic() + 220
        refused = False
        delayed = False

        def snapshot():
            with queue._connect() as conn:
                return _ledger(conn, owner.user_id)

        def delay():
            nonlocal delayed
            if delayed:
                return
            delayed = True
            limit = 2 if case == 'expired' else 1
            start = fake.timing.elapsed()
            while time.monotonic() < deadline:
                _, rows = snapshot()
                if len(rows) >= limit and all(row['delivery'] in ('provider_accepted', 'started_unconfirmed')
                                              for row in rows[:limit]):
                    emit(dict(event='released', records=rows, start=start, elapsed=fake.timing.elapsed()))
                    return
                time.sleep(.04)
            raise TimeoutError('scheduled delivery did not start')

        def controlled(request):
            nonlocal refused
            purpose = request.metadata.get('owner_reasoning_review')
            result = original(request)
            if len(fake.inbox) != len(prompts):
                return result
            if case == 'denied':
                if purpose == 'schedule_scope':
                    refused = True
                    emit(dict(event='refusal'))
                    return replace(result, json_value={**result.json_value, 'supported': False})
                if not purpose:
                    if not refused:
                        args = dict(request_quote=prompts[-1], operation='cancel', scheduled_task_id=records[0]['id'])
                        value = dict(kind='tool', text=None, tool_id='native.scheduled_task',
                                     arguments=args, reply_language='es')
                    else:
                        value = dict(kind='question', text='¿Cancelo el aviso de la sala azul o el de la verde?',
                                     tool_id=None, arguments=None)
                    emit(dict(event='injected_proposal', value=value))
                    return replace(result, json_value=value, raw_response=json.dumps(value))
            if choice and purpose in ('question', 'schedule_recovery'):
                emit(dict(event='question_review', verdict=result.json_value))
                delay()
            if not choice and purpose == 'schedule_scope':
                data = json.loads(request.prompt.split('\n\n', 1)[1])
                if data['proposed_action'].get('operation') == 'cancel':
                    refused = True
                    emit(dict(event='refusal'))
                    return replace(result, json_value={**result.json_value, 'supported': False})
            elif refused and not purpose:
                delay()
                emit(dict(event='removed_usage', counters_present=bool(result.usage)))
                return replace(result, usage={})
            return result

        router.generate_json = controlled
        daemon.start()
        try:
            for turn, prompt in enumerate(prompts, 1):
                emit(dict(event='offer', **fake.offer(prompt)))
                receipts, records = _wait(queue, owner, deadline, turn, 0)
                emit(dict(event='state', turn=turn, records=records, receipts=receipts, sends=list(fake.sent)))
                if turn == 1 and case in ('lost', 'uncertain'):
                    fake.lose_receipt_for = records[0]['text']
            while time.monotonic() < deadline:
                receipts, records = snapshot()
                now = datetime.now(timezone.utc)
                if records and all(row['delivery'] in ('provider_accepted', 'started_unconfirmed') and
                                   (now - datetime.fromisoformat(row['due_at'])).total_seconds() >= 2
                                   for row in records):
                    return dict(receipts=receipts, records=records, commits=fake.commits,
                                unconfirmed=fake.unconfirmed, fake_telegram_sends=list(fake.sent),
                                observed_until=now.isoformat(), delayed=delayed, refused=refused)
                time.sleep(.08)
            raise TimeoutError('missing terminal records')
        finally:
            daemon.stop()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--case', choices=CASES, required=True)
    parser.add_argument('--journal', type=Path, required=True)
    args = parser.parse_args()
    with args.journal.open('x', encoding='utf-8') as journal:
        def emit(row):
            print(json.dumps(row, ensure_ascii=False), file=journal, flush=True)

        emit(dict(event='started', model=args.model, variant=args.case, transport='simulated Telegram'))
        emit(dict(event='finished', **exercise(args.model, args.case, emit)))
