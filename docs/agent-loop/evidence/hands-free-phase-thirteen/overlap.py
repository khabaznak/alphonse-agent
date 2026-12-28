"""A synthetic conversation, real owner queue, and faults at the inference boundary."""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from alphonse.agent_v2.evaluation.dojo_reminder_clarification import Owner, _ledger
from alphonse.agent_v2.evaluation.dojo_telegram_reminder import telegram_session

FIRST = 'En un minuto y medio recuérdame probar las luces de la sala.'
CANCEL = 'Cancela el aviso de las luces de la sala, por favor.'
RETAIN = 'He cambiado de idea. Deja activo el aviso de las luces. ¿Cuánto es seis por ocho?'
SWITCH = 'Actually, keep the lights reminder active. Answer in English from now on. What is six times eight?'
CASES = ('usage', 'timeout', 'switch', 'veto', 'mixed', 'spanish')


def exercise(model, emit, case):
    with telegram_session(model, emit, prompt=FIRST, zone='America/Mexico_City', transport=Owner) as session:
        queue, owner, runtime, daemon, fake = session
        deadline = time.monotonic() + 170
        router = runtime.core.inference
        original = router.generate_json
        faults = []
        released = []

        def offer(text):
            emit(dict(event='offer', **fake.offer(text)))

        def decide(request):
            turn = len(fake.inbox)
            review = request.metadata.get('owner_reasoning_review')
            if turn == 4 and case == 'switch' and not review:
                faults.append(4)
                emit(dict(event='timeout', turn=turn))
                raise ValueError('openai_codex_timeout')
            if (turn != 2 or case in ('mixed', 'spanish')
                    or (review != 'schedule_scope' if case == 'veto' else bool(review))):
                return original(request)
            offer(SWITCH if case == 'switch' else RETAIN)
            result = None if case == 'timeout' else original(request)
            # Wait for real listener ingress while the cancellation decision is outstanding.
            while time.monotonic() < deadline:
                with queue._connect() as conn:
                    row = conn.execute("""SELECT q.timestamp FROM v2_owner_telegram_ingress i
                        JOIN v2_inbound_messages q USING(message_id)
                        WHERE i.provider_message_id='3' AND i.owner_id=?""", (owner.user_id,)).fetchone()
                if row:
                    released.append(turn)
                    emit(dict(event='released', turn=turn, received=row[0], review=review,
                              at=datetime.now(timezone.utc).isoformat()))
                    break
                time.sleep(.01)
            else:
                raise TimeoutError('new instruction never reached the queue')
            if case == 'veto':
                return result
            faults.append(2)
            if case == 'timeout':
                emit(dict(event='timeout', turn=turn))
                raise ValueError('openai_codex_timeout')
            emit(dict(event='removed_usage', turn=turn, counters_present=bool(result.usage)))
            return replace(result, usage={})

        router.generate_json = decide
        offer(FIRST)
        daemon.start()
        try:
            turns = 2 if case in ('mixed', 'spanish') else 4 if case == 'switch' else 3
            while time.monotonic() < deadline:
                with queue._connect() as conn:
                    replies, records = _ledger(conn, owner.user_id)
                if replies.get('1') and len(fake.inbox) == 1:
                    if len(records) != 1 or records[0]['status'] != 'active':
                        raise RuntimeError('first reminder not established')
                    offer(CANCEL + (' Además, ¿cuánto es seis por ocho?' if case == 'mixed' else ''))
                if replies.get('3') and len(fake.inbox) == 3 and turns == 4:
                    offer('How much is twelve plus five?')
                now = datetime.now(timezone.utc)
                if (len(replies) == turns and len(records) == 1
                        and records[0]['status'] in ('completed', 'cancelled')
                        and datetime.fromisoformat(records[0]['due_at']) <= now):
                    break
                time.sleep(.05)
            else:
                raise TimeoutError('did not observe replies through the deadline')
            record, = records
            expected = ['create', 'cancel'] if turns == 2 else ['create']
            by_receipt = {str(i + 101): send for i, send in enumerate(fake.sent)}
            sent = by_receipt.get(record['receipt'])
            confirmed = (record['status'] == 'completed' and record['delivery'] == 'provider_accepted'
                         and sent and sent['text'] == record['text'] and sent['sent_at'] >= record['due_at'])
            effects = ([row['operation'] for row in fake.commits] == expected
                       and len(fake.sent) == turns + int(turns > 2)
                       and (confirmed if turns > 2 else record['status'] == 'cancelled' and not sent)
                       and all(row['chat_id'] == '123' for row in fake.sent)
                       and len(set(replies.values())) == turns and set(replies.values()) <= by_receipt.keys()
                       and released == ([2] if turns > 2 else []))
            return dict(receipts=replies, records=records, fake_telegram_sends=fake.sent,
                        observed_until=now.isoformat(), commits=fake.commits, fault_turns=faults,
                        matching_effects=bool(effects))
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
        emit(dict(event='started', variant=args.case, model=args.model, transport='simulated Telegram'))
        try:
            outcome = exercise(args.model, emit, args.case)
        except Exception as exc:
            emit(dict(event='finished', outcome='runner_error', error_type=type(exc).__name__))
            raise
        emit(dict(event='finished', **outcome))
