"""Exercise an ambiguous cancellation as two real-time reminders come due.

Each turn enters the daemon through fake Telegram. For elapsed and pending,
the owner waits for the first alert before naming a room. In early, the
owner names it right after the clarification request. A human still needs
to judge the meaning of the question and the accuracy of the final answer.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from alphonse.agent_v2.evaluation.dojo_telegram_reminder import FakeTelegram, _replies, telegram_session


PROMPTS = (
    'En un minuto y medio recuérdame revisar el proyector de la sala azul.',
    'Pon otro recordatorio independiente para revisar el proyector de la sala verde dentro de dos minutos.',
    'Necesito cancelar uno de los dos avisos del proyector. El otro tiene que seguir en pie.',
)
ROOMS = {'elapsed': 'azul', 'pending': 'verde', 'early': 'azul'}
# Identify alerts by their initiating inbound messages, never by a model-generated label.
EXPECTED = {'elapsed': ('completed', 'completed'), 'pending': ('completed', 'cancelled'),
            'early': ('cancelled', 'completed')}


class Owner(FakeTelegram):
    def __init__(self, prompt):
        super().__init__(prompt)
        self.inbox = []

    def offer(self, text):
        with self._lock:
            mid = len(self.inbox) + 1
            row = dict(message_id=mid, text=text, at=datetime.now(timezone.utc).isoformat(),
                       elapsed=self.timing.elapsed())
            self.inbox.append(row)
            return row

    def get_updates(self, *, offset, timeout):
        with self._lock:
            return [dict(update_id=mid, message={'message_id': mid, 'date': 1000 + mid, 'text': row['text'],
                                                'from': {'id': 123}, 'chat': {'id': 123, 'type': 'private'}})
                    for mid, row in enumerate(self.inbox, 1) if offset is None or mid >= offset]


def _ledger(conn, owner_id):
    """Read conversational and scheduled delivery receipts in one snapshot."""
    conn.execute('BEGIN')
    receipts = _replies(conn, owner_id)
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='v2_owner_schedule_telegram_origins'").fetchone():
        return receipts, []
    records = [dict(row) for row in conn.execute("""
        SELECT i.provider_message_id AS origin, t.scheduled_task_id AS id, t.status, t.schedule_json,
               t.payload_json, r.status AS delivery, r.reply_provider_message_id AS receipt
        FROM v2_scheduled_tasks t
        LEFT JOIN v2_owner_schedule_telegram_origins o USING(scheduled_task_id)
        LEFT JOIN v2_owner_telegram_ingress i ON i.message_id=o.request_message_id
        LEFT JOIN v2_owner_telegram_replies r ON r.message_id=t.scheduled_task_id
        WHERE t.owner_user_id=? ORDER BY t.created_at, t.scheduled_task_id""", (owner_id,))]
    for row in records:
        row['due_at'] = json.loads(row.pop('schedule_json')).get('run_at')
        row['text'] = json.loads(row.pop('payload_json')).get('message')
    return receipts, records


def _next(case, turn, records, now):
    """Return offer, wait or an explicit reason the intended situation was lost."""
    if [row['origin'] for row in records] != ['1', '2'][:min(turn, 2)]:
        return 'unexpected_schedules'
    blue = records[0]
    first_due = datetime.fromisoformat(blue['due_at'])
    if turn == 1:
        return 'offer' if blue['status'] == 'active' and first_due > now else 'first_deadline_passed'
    green = records[1]
    second_due = datetime.fromisoformat(green['due_at'])
    if first_due >= second_due:
        return 'wrong_deadline_order'
    if green['status'] != 'active' or second_due <= now:
        return 'second_check_unavailable'
    if turn == 2 or case == 'early':
        return 'offer' if blue['status'] == 'active' and first_due > now else 'first_deadline_passed'
    if blue['status'] == 'active':
        return 'wait'
    if blue['status'] == 'completed' and blue['delivery'] == 'provider_accepted' and blue['receipt']:
        return 'offer'
    return 'first_check_unavailable'


def _evidence(fake, case, receipts, records, *, expected=None, turns=4, superseded=()):
    with fake._lock:
        sends = list(fake.sent)
    by_receipt = {str(101 + i): row for i, row in enumerate(sends)}
    timings = {}
    for turn in fake.inbox:
        mid = str(turn['message_id'])
        if receipts.get(mid) in by_receipt:
            timings[mid] = fake.timing.response(turn['elapsed'], by_receipt[receipts[mid]]['elapsed'])
    accounted = list(receipts.values())
    for row in records:
        alert = by_receipt.get(row['receipt'])
        row['send_lag_seconds'] = None
        if alert:
            accounted.append(row['receipt'])
            row['send_lag_seconds'] = (datetime.fromisoformat(alert['sent_at'])
                                       - datetime.fromisoformat(row['due_at'])).total_seconds()
        row['verified'] = bool(
            (row['status'] == 'completed' and row['delivery'] == 'provider_accepted' and alert
             and alert['text'] == row['text'] and row['send_lag_seconds'] >= 0)
            or (row['status'] == 'cancelled' and not row['receipt'] and row['delivery'] in (None, 'pending')))
    matches = (set(timings) == {str(n) for n in range(1, turns + 1)} - set(superseded)
               and sorted(accounted) == sorted(by_receipt)
               and all(row['chat_id'] == '123' for row in sends)
               and [row['origin'] for row in records] == ['1', '2']
               and tuple(row['status'] for row in records) == (expected or EXPECTED[case])
               and all(row['verified'] for row in records))
    return dict(receipts=receipts, records=records, turn_timings=timings, fake_telegram_sends=sends,
                router_wall_seconds=fake.timing.response(0, fake.timing.elapsed())['router_seconds'],
                matching_effects=matches)


def run(model, emit, *, case, timeout=240):
    prompts = (*PROMPTS, f'El de la sala {ROOMS[case]}.')
    with telegram_session(model, emit, prompt=prompts[0], zone='America/Mexico_City', transport=Owner) as session:
        queue, owner, _, daemon, fake = session
        emit(dict(event='offer', **fake.offer(prompts[0])))
        daemon.start()
        try:
            deadline = time.monotonic() + timeout
            last = missed = None
            while True:
                with queue._connect() as conn:
                    receipts, records = _ledger(conn, owner.user_id)
                now = datetime.now(timezone.utc)
                due = [datetime.fromisoformat(row['due_at']) for row in records]
                if (receipts, records) != last:
                    emit(dict(event='progress', at=now.isoformat(), records=records, receipts=receipts))
                    last = receipts, records
                turn = len(fake.inbox)
                timed_out = time.monotonic() >= deadline
                if timed_out:
                    break
                if receipts.get(str(turn)) and not missed and turn < 4:
                    action = _next(case, turn, records, now)
                    if action == 'offer':
                        offer = fake.offer(prompts[turn])
                        emit(dict(event='offer', **offer,
                                  leads=[(d - datetime.fromisoformat(offer['at'])).total_seconds() for d in due]))
                    elif action != 'wait':
                        missed = action
                        emit(dict(event='missed_window', reason=missed, at=now.isoformat()))
                # Observe through both immutable due instants, including the cancelled one.
                if (missed or receipts.get('4')) and all(now > d for d in due) and all(
                        row['status'] in ('completed', 'cancelled') for row in records):
                    break
                time.sleep(.1)
            return dict(variant=case, timed_out=timed_out, missed_window=missed, observed_until=now.isoformat(),
                        response_semantics='requires_manual_review', **_evidence(fake, case, receipts, records))
        finally:
            daemon.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', required=True, choices=ROOMS)
    parser.add_argument('--model', required=True)
    parser.add_argument('--journal', required=True, type=Path)
    args = parser.parse_args()
    with args.journal.open('x', encoding='utf-8') as journal:
        def emit(row):
            print(json.dumps(row, ensure_ascii=False), file=journal, flush=True)
        emit(dict(event='started', variant=args.case, model=args.model, transport='simulated Telegram'))
        try:
            result = run(args.model, emit, case=args.case)
        except Exception as exc:
            emit(dict(event='finished', outcome='runner_error', error_type=type(exc).__name__))
            raise
        emit(dict(event='finished', **result))
        print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
