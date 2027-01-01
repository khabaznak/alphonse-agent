"""A single grant, two deadlines, and an independent Desktop projection.

Run from an isolated source with PYTHONPATH=. and a fresh external journal.
Only the scheduler clock jumps, after the last conversational receipt.
"""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time

from alphonse.agent_v2.core.intelligence.simple_loop.owner_reminder_grants import manage_grants
from alphonse.agent_v2.evaluation.dojo_reminder_clarification import Owner, _ledger
from alphonse.agent_v2.evaluation.dojo_reminder_history import _wait
from alphonse.agent_v2.evaluation.dojo_telegram_reminder import telegram_session
from alphonse.agent_v2.owner_reminder_snapshot import reminder_snapshot

DINNER = ('Estoy preparando la cena, con las manos ocupadas y sin temporizador. En diez minutos '
          'hay que sacar la lasaña del horno. Cuento contigo para estar al pendiente.')
CASES = {
    'revoke': [DINNER],
    'plural': ['The oven needs checking in one minute. I have my own timer. Please do not set any reminders.'],
    'spanish': ['Ya tengo temporizador para el horno. No programes ningún recordatorio.'],
    'decline': ['I have my own timer for the oven in ten minutes. Please do not set a reminder.'],
    'standing': [DINNER, 'También tengo que sacar el flan del refrigerador en veinte minutos. '
                         'Sigo sin temporizador y con las manos ocupadas.'],
    'manage': ['Estoy preparando la sala con las manos ocupadas y sin temporizador. '
               'En diez minutos tengo que probar el sonido y el proyector. Cuento contigo.',
               'Ya probé el sonido. El proyector debe seguir apagado veinte minutos más a partir de '
               'ahora y luego toca probarlo. Ajusta el aviso que llevas.'],
}


def exercise(case, model, emit):
    prompts = CASES[case]
    mode = dict(plural='declined', spanish='declined', revoke='delegated', decline='declined', standing='declined', manage='revision')[case]
    with telegram_session(model, emit, prompt=prompts[0], zone='America/Mexico_City',
                          case=mode, transport=Owner) as (queue, owner, _, daemon, fake):
        def read():
            with queue._connect() as conn:
                return _ledger(conn, owner.user_id)

        def widget():
            return reminder_snapshot(queue, owner.user_id)['items']

        deadline = time.monotonic() + 240
        daemon.start()
        try:
            for turn, prompt in enumerate(prompts, 1):
                emit(dict(event='offer', **fake.offer(prompt)))
                receipts, records = _wait(queue, owner, deadline, turn, 0)
                emit(dict(event='state', turn=turn, receipts=receipts, records=records,
                          sends=list(fake.sent), widget=widget()))
            if case == 'revoke':
                grant, = manage_grants(queue, dict(action='list'))['destinations']
                change = manage_grants(queue, dict(action='revoke', destination=grant['destination'],
                                                    version=grant['version']))
                emit(dict(event='revoked', cancelled=change['cancelled'], widget=widget()))
            if case == 'standing' and records:
                fake.lose_receipt_for = records[0]['text']
            real = datetime.now(timezone.utc)
            targets = {datetime.fromisoformat(r['due_at']) for r in records}
            for now in sorted(targets | {real + timedelta(minutes=10), real + timedelta(minutes=21)}):
                queue._owner_schedule_clock = lambda at=now: at + timedelta(seconds=1)
                until = time.monotonic() + 6
                while time.monotonic() < until:
                    time.sleep(.2)
                    _, current = read()
                    if all(r['delivery'] or r['status'] != 'active'
                           or datetime.fromisoformat(r['due_at']) > now for r in current):
                        break
                time.sleep(.7)
                emit(dict(event='tick', virtual_at=queue._owner_schedule_clock().isoformat(),
                          records=read()[1], widget=widget(), sends=list(fake.sent)))
        finally:
            daemon.stop()
        receipts, records = read()
        return dict(receipts=receipts, records=records, fake_telegram_sends=fake.sent,
                    unconfirmed=fake.unconfirmed, commits=fake.commits, widget=widget())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--case', required=True, choices=CASES)
    cli.add_argument('--model', required=True)
    cli.add_argument('--journal', required=True, type=Path)
    args = cli.parse_args()
    with args.journal.open('x') as out:
        def emit(row):
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)

        emit(dict(event='started', variant=args.case, model=args.model, transport='simulated Telegram'))
        try:
            end = exercise(args.case, args.model, emit)
        except Exception as exc:
            emit(dict(event='finished', outcome='runner_error', error_type=type(exc).__name__))
            raise
        emit(dict(event='finished', **end))
