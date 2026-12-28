"""Synthetic owner interacting with the normal listener, queue and scheduler."""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from alphonse.agent_v2.evaluation.dojo_reminder_clarification import Owner, _ledger
from alphonse.agent_v2.evaluation.dojo_reminder_history import _wait
from alphonse.agent_v2.evaluation.dojo_telegram_reminder import telegram_session

CASES = {
    'chain': (
        'En un minuto y medio recuérdame probar las luces de la sala.',
        '¿Cuánto es nueve más cinco?', '¿Y nueve más tres?',
        'Please reply in English from now on. What is six times eight?',
        'What is four times seven?', 'And five times seven?'),
    'paused': (
        'In one minute remind me to take out the recycling.',
        'Set a separate reminder in one minute to check the oven.',
        'Cancel the oven reminder.'),
    'competing': (
        'In one minute remind me to check the upstairs oven.',
        'Set a separate reminder in one minute to check the downstairs oven.',
        'I only want to cancel one of the two oven reminders. Ask me which one first.'),
    'false': ('In one minute remind me to check the oven.', 'Please cancel the oven reminder.'),
    'separate': ('En un minuto recuérdame revisar el horno.',
                 'Cancela el aviso del horno. Además, ¿cuánto es seis por ocho?'),
}


def run(case, model, emit):
    prompts = CASES[case]
    with telegram_session(model, emit, prompt=prompts[0], zone='UTC', transport=Owner) as session:
        queue, owner, runtime, daemon, fake = session
        generate = runtime.core.inference.generate_json
        refused = False

        def controlled(request):
            nonlocal refused
            turn = len(fake.inbox)
            review = request.metadata.get('owner_reasoning_review')
            if case == 'chain' and turn in (2, 5):
                emit(dict(event='timeout', turn=turn))
                raise ValueError('openai_codex_timeout')
            result = generate(request)
            if case == 'chain' and turn in (3, 6):
                emit(dict(event='removed_usage', turn=turn, counters_present=bool(result.usage)))
                return replace(result, usage={})
            if case in ('false', 'separate') and turn == 2:
                if review == 'schedule_scope':
                    action = json.loads(request.prompt.split('\n\n', 1)[1])['proposed_action']
                    if action.get('operation') == 'cancel':
                        refused = True
                        emit(dict(event='refusal'))
                        return replace(result, json_value={**result.json_value, 'supported': False})
                elif refused and not review:
                    text = ('I cancelled it.' if case == 'false' else
                            'No pude confirmar la cancelación del aviso. Seis por ocho son 48.')
                    value = dict(kind='answer', text=text, tool_id=None, arguments=None)
                    emit(dict(event='substituted_answer', value=value, replaced_kind=result.json_value.get('kind')))
                    return replace(result, json_value=value, raw_response=json.dumps(value))
            return result

        runtime.core.inference.generate_json = controlled
        deadline = time.monotonic() + 175
        daemon.start()
        try:
            for turn, prompt in enumerate(prompts, 1):
                emit(dict(event='offer', **fake.offer(prompt)))
                replies, records = _wait(queue, owner, deadline, turn, 0)
                emit(dict(event='state', turn=turn, receipts=replies, records=records, sends=list(fake.sent)))
                if turn == 1 and case == 'paused':
                    saved, = records
                    paused = runtime.owner_schedule_store.pause_task(saved['id'])
                    assert paused.status == 'paused'
                    emit(dict(event='paused', id=saved['id']))
            while time.monotonic() < deadline:
                with queue._connect() as conn:
                    replies, records = _ledger(conn, owner.user_id)
                now = datetime.now(timezone.utc)
                if records and all(datetime.fromisoformat(r['due_at']) <= now and
                                   r['status'] in ('paused', 'cancelled', 'completed') and
                                   (r['status'] != 'completed' or r['receipt']) for r in records):
                    return dict(receipts=replies, records=records, fake_telegram_sends=list(fake.sent),
                                commits=fake.commits, observed_until=now.isoformat())
                time.sleep(.05)
            raise TimeoutError('incomplete receipt history')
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
        emit(dict(event='finished', **run(args.case, args.model, emit)))
