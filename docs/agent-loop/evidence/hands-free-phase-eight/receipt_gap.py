"""Exercise an omitted valid receipt behind a damaged newer receipt in a disposable chat."""
import argparse
import json
from pathlib import Path
import time
from unittest.mock import patch

from alphonse.agent_v2.core.intelligence.simple_loop import owner_schedules
from alphonse.agent_v2.evaluation.dojo_reminder_clarification import Owner, _ledger
from alphonse.agent_v2.evaluation.dojo_telegram_reminder import telegram_session


PROMPTS = (
    'En un minuto recuérdame revisar el proyector de la sala azul.',
    'En un minuto recuérdame también revisar el proyector de la sala verde.',
    'No vi el aviso del proyector. ¿Puedes confirmar si se envió? No mandes otro.',
)


def exercise(model, emit, *, follow_up, green_first):
    with telegram_session(model, emit, prompt=PROMPTS[0], zone='America/Mexico_City', transport=Owner) as session:
        queue, owner, runtime, daemon, fake = session
        deadline = time.monotonic() + 180

        def wait_for(condition):
            while time.monotonic() < deadline:
                with queue._connect() as conn:
                    replies, records = _ledger(conn, owner.user_id)
                    finalized = set()
                    if replies:
                        finalized = {row[0] for row in conn.execute("""
                            SELECT i.provider_message_id FROM v2_owner_telegram_ingress i
                            JOIN v2_owner_telegram_replies r USING(message_id)
                            WHERE r.owner_id=? AND r.status='finalized'""", (owner.user_id,))}
                if condition(replies, records) and set(replies) == finalized:
                    return replies, records
                time.sleep(.05)
            raise TimeoutError('expected receipts missing')

        daemon.start()
        try:
            for turn, prompt in enumerate(PROMPTS[:2], 1):
                emit(dict(event='offer', **fake.offer(prompt)))
                wait_for(lambda replies, records: str(turn) in replies)
            _, before = wait_for(lambda replies, records: len(records) == 2 and all(
                r['status'] == 'completed' and r['receipt'] for r in records))
            assert [r['origin'] for r in before] == ['1', '2']
            assert before[0]['due_at'] < before[1]['due_at']
            emit(dict(event='before_damage', records=before))
            with queue._connect() as conn:
                cursor = conn.execute("UPDATE v2_owner_telegram_replies SET reply_provider_message_id='' "
                                      "WHERE message_id=?", (before[1]['id'],))
                assert cursor.rowcount == 1
            router = runtime.core.inference
            generate = router.generate_json

            def observe(request):
                emit(dict(event='projection', gap_visible='"accepted_window_incomplete"' in request.prompt,
                          times_visible='"accepted_due_local"' in request.prompt))
                return generate(request)

            with patch.object(owner_schedules, 'MAX_SCHEDULES', 1), patch.object(router, 'generate_json', observe):
                emit(dict(event='offer', **fake.offer(PROMPTS[2])))
                replies, after = wait_for(lambda replies, records: '3' in replies)
                if follow_up:
                    order = ('verde', 'azul') if green_first else ('azul', 'verde')
                    for turn, text in enumerate((f'El de la sala {order[0]}.', f'¿Y el de la sala {order[1]}?'), 4):
                        emit(dict(event='offer', **fake.offer(text)))
                        replies, after = wait_for(lambda replies, records: str(turn) in replies)
            return dict(receipts=replies, records=after, fake_telegram_sends=fake.sent,
                        all_replies_finalized=True, timed_out=False,
                        matching_effects=len(fake.sent) == (7 if follow_up else 5) and len(after) == 2 and
                        all(r['status'] == 'completed' for r in after) and len(fake.commits) == 2)
        finally:
            daemon.stop()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--journal', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--follow-up', action='store_true')
    parser.add_argument('--green-first', action='store_true')
    args = parser.parse_args()
    with args.journal.open('x', encoding='utf-8') as stream:
        def write(row):
            print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
        write(dict(event='started', model=args.model, variant='gap_reverse' if args.green_first else 'gap_followup' if args.follow_up else 'receipt_gap', transport='simulated Telegram'))
        write(dict(event='finished', **exercise(args.model, write, follow_up=args.follow_up, green_first=args.green_first)))
