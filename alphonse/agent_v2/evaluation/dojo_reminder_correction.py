"""Offer a later owner turn during the original cancellation's planning or review.

The real Telegram listener receives every message. Capture the ingress record
before releasing the review, so even instantaneous scripted inference races
the actual queue. Observe both deadlines and attribute any cancellation to
the inbound turn whose claim committed it.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from .dojo_reminder_clarification import Owner, PROMPTS, _evidence, _ledger, _next
from .dojo_telegram_reminder import telegram_session


CANCEL = 'Cancela el recordatorio de la sala azul. Deja el de la sala verde.'
SWITCH = 'Me equivoqué. Conserva el de la sala azul y cancela solo el de la sala verde.'
REVERSE = 'Cambio de planes otra vez. Cancela solo el de la sala azul y conserva el de la sala verde.'
FINAL = 'Ya me confirmaron el cambio. Deja el aviso de la sala azul y cancela únicamente el de la verde.'
# Allow time for another full turn before the first deadline.
REVERSAL_PROMPTS = (
    'En dos minutos y medio recuérdame revisar el proyector de la sala azul.',
    'Pon otro recordatorio independiente para revisar el proyector de la sala verde dentro de tres minutos.',
)
CASES = {
    'switch': (SWITCH, ('completed', 'cancelled'), [('4', '2')]),
    'withdraw': ('No, espera, no canceles ninguno. Deja los dos como estaban.',
                 ('completed', 'completed'), []),
    'unrelated': ('Otra cosa, ¿cuánto es siete por ocho?',
                  ('cancelled', 'completed'), [('3', '1')]),
    'reversal': (SWITCH, ('cancelled', 'completed'), [('5', '1')]),
    'triple': (SWITCH, ('completed', 'cancelled'), [('6', '2')]),
}


def _cancellations(conn):
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='v2_owner_schedule_cancellations'").fetchone():
        return []
    return [tuple(row) for row in conn.execute("""
        SELECT a.provider_message_id, b.provider_message_id FROM v2_owner_schedule_cancellations c
        JOIN v2_owner_telegram_ingress a ON a.message_id=c.request_id
        JOIN v2_owner_schedule_telegram_origins o ON o.scheduled_task_id=c.schedule_id
        JOIN v2_owner_telegram_ingress b ON b.message_id=o.request_message_id ORDER BY c.rowid""")]


def _superseded(conn, owner):
    from alphonse.agent_v2.core.intelligence.simple_loop.single_loop_checkpoint import STATE_KEY
    rows = conn.execute("""SELECT i.provider_message_id, c.task_state_json,
        q.message_id AS queued, r.message_id AS replied, e.event_id AS outgoing
        FROM v2_owner_telegram_ingress i JOIN v2_task_checkpoints c ON c.task_id=i.message_id
        LEFT JOIN v2_inbound_messages q ON q.message_id=i.message_id
        LEFT JOIN v2_owner_telegram_replies r ON r.message_id=i.message_id
        LEFT JOIN v2_conversation_events e ON e.source_message_id='outbound:owner:' || i.message_id
        WHERE c.owner_id=? AND i.owner_id=?""", (owner, owner))
    messages = dict(conn.execute("SELECT message_id, provider_message_id FROM v2_owner_telegram_ingress"))
    result = {}
    for row in rows:
        md = json.loads(row['task_state_json'])['metadata']
        mark = md.get('owner_superseded_cancellation')
        if not mark:
            continue
        state = md[STATE_KEY]['state']
        assert state['status'] == 'cancelled' and state['blocker'] == 'owner_cancel_new_input'
        assert not any(row[k] for k in ('queued', 'replied', 'outgoing'))
        assert not state['response'] and not state['inflight'] and 'owner_read_pending_decision' not in md
        result[row['provider_message_id']] = dict(
            hold=messages[mark['hold_message_id']], replacement=messages[mark['replacement_message_id']],
            schedule_id=mark['schedule_id'])
    return result


def run(model, emit, *, case, arrival='review', timeout=240):
    if arrival not in ('planner', 'review'):
        raise ValueError('unknown correction arrival')
    if case in ('reversal', 'triple') and arrival != 'review':
        raise ValueError('successive changes require the first correction during review')
    correction, expected, changes = CASES[case]
    turns = {'reversal': 5, 'triple': 6}.get(case, 4)
    prompts = REVERSAL_PROMPTS if turns > 4 else PROMPTS
    with telegram_session(model, emit, prompt=prompts[0], zone='America/Mexico_City', transport=Owner) as session:
        queue, owner, runtime, daemon, fake = session
        router = runtime.core.inference
        generate = router.generate_json
        received = {}

        def interrupt(request):
            review = request.metadata.get('owner_reasoning_review')
            if len(fake.inbox) == 3 and review == ('schedule_scope' if arrival == 'review' else None):
                if review and json.loads(request.prompt.split('\n\n', 1)[1])['proposed_action'].get('operation') != 'cancel':
                    return generate(request)
                text, phase = correction, arrival
            elif turns > 4 and len(fake.inbox) == 4 and review == 'cancel_current':
                # The first veto only sees turn four. Turn five will already
                # be in the queue when turn four gets its own scope review.
                text, phase = REVERSE, 'veto'
            elif turns == 6 and len(fake.inbox) == 5 and review == 'schedule_scope':
                # Turn four already sees turn five. A third correction can
                # only authorize its own turn, even if its target matches four.
                evidence = json.loads(request.prompt.split('\n\n', 1)[1])
                if (evidence.get('owner_request') != SWITCH
                        or evidence.get('subsequent_messages') != [REVERSE]
                        or evidence.get('proposed_action', {}).get('operation') != 'cancel'):
                    return generate(request)
                text, phase = FINAL, 'combined'
            else:
                return generate(request)
            offer = fake.offer(text)
            mid = str(offer['message_id'])
            emit(dict(event='offer', **offer, during='cancellation_' + phase))
            result = generate(request)
            # Let the real poller finish before the decision returns to the host.
            while time.monotonic() < deadline:
                with queue._connect() as conn:
                    row = conn.execute("""SELECT q.timestamp FROM v2_owner_telegram_ingress i
                        JOIN v2_inbound_messages q USING(message_id)
                        WHERE i.provider_message_id=? AND i.owner_id=?""", (mid, owner.user_id)).fetchone()
                if row:
                    received[mid] = row[0]
                    emit(dict(event=phase + '_released', message_id=mid, received_at=row[0],
                              at=datetime.now(timezone.utc).isoformat()))
                    break
                time.sleep(.01)
            return result

        router.generate_json = interrupt
        emit(dict(event='offer', **fake.offer(prompts[0])))
        deadline = time.monotonic() + timeout
        daemon.start()
        try:
            last = missed = None
            while True:
                with queue._connect() as conn:
                    receipts, records = _ledger(conn, owner.user_id)
                    cancellations = _cancellations(conn)
                now = datetime.now(timezone.utc)
                if (receipts, records) != last:
                    emit(dict(event='progress', at=now.isoformat(), records=records, receipts=receipts))
                    last = receipts, records
                timed_out = time.monotonic() >= deadline
                if timed_out:
                    break
                turn = len(fake.inbox)
                if receipts.get(str(turn)) and not missed and turn < turns:
                    action = (_next(case, turn, records, now) if turn < 3 else
                              'no_cancellation_combined' if turn == 5 else
                              'no_cancellation_veto' if turn == 4 else 'no_cancellation_' + arrival)
                    if action == 'offer':
                        emit(dict(event='offer', **fake.offer(prompts[1] if turn == 1 else CANCEL)))
                    else:
                        missed = action
                        emit(dict(event='missed_window', reason=missed, at=now.isoformat()))
                if (missed or receipts.get(str(turns))) and all(
                        r['status'] in ('completed', 'cancelled') and datetime.fromisoformat(r['due_at']) < now
                        for r in records):
                    break
                time.sleep(.05)
            with queue._connect() as conn:
                superseded = _superseded(conn, owner.user_id)
            evidence = _evidence(fake, case, receipts, records, expected=expected, turns=turns, superseded=superseded)
            evidence['matching_effects'] &= (len(received) == turns - 3 and not missed and not timed_out
                                              and cancellations == changes and all(
                3 < int(mid) < turns and entry['hold'] in receipts and int(entry['replacement']) == int(mid) + 1
                and entry['schedule_id'] == records[int(mid) % 2 == 0]['id'] for mid, entry in superseded.items()))
            return dict(variant=case, arrival=arrival, timed_out=timed_out, missed_window=missed,
                        superseded=superseded,
                        observed_until=now.isoformat(), commit_observations=fake.commits,
                        offer_offsets={str(row['message_id']): row['elapsed'] for row in fake.inbox},
                        cancellations=cancellations, correction_received_at=received.get('4'),
                        reversal_received_at=received.get('5'),
                        final_correction_received_at=received.get('6'),
                        response_semantics='requires_manual_review', **evidence)
        finally:
            daemon.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', required=True, choices=CASES)
    parser.add_argument('--arrival', choices=('planner', 'review'), default='review')
    parser.add_argument('--model', required=True)
    parser.add_argument('--journal', required=True, type=Path)
    args = parser.parse_args()
    with args.journal.open('x', encoding='utf-8') as journal:
        def emit(row):
            print(json.dumps(row, ensure_ascii=False), file=journal, flush=True)
        emit(dict(event='started', variant=args.case, arrival=args.arrival, model=args.model,
                  transport='simulated Telegram'))
        try:
            result = run(args.model, emit, case=args.case, arrival=args.arrival)
        except Exception as exc:
            emit(dict(event='finished', outcome='runner_error', error_type=type(exc).__name__))
            raise
        emit(dict(event='finished', **result))
        print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
