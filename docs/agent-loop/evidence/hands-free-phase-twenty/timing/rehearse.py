"""Measure real calls while skipping calendar idle time in synthetic Telegram."""
from argparse import ArgumentParser
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic, sleep

from alphonse.agent_v2.evaluation.dojo_reminder_clarification import Owner, _ledger
from alphonse.agent_v2.evaluation.dojo_reminder_history import _wait
from alphonse.agent_v2.evaluation.dojo_telegram_reminder import telegram_session

MODEL = 'gpt-6.3-astra'
CREATE = 'In ten minutes remind me to check the guest list.'
CANCEL = 'Please cancel the guest list reminder now.'
DECLINE = 'Ya tengo mi propio temporizador. No programes ningún recordatorio.'


def digest():
    source = sha256()
    for p in sorted(Path('alphonse/agent_v2').rglob('*.py')):
        source.update(str(p).encode() + b'\0' + p.read_bytes() + b'\0')
    return source.hexdigest()


def rehearse(lead, emit):
    for prompts in ((CREATE, CANCEL), (DECLINE,)):
        with telegram_session(MODEL, emit, prompt=prompts[0], zone='UTC', transport=Owner) as session:
            queue, owner, _, daemon, fake = session
            emit(dict(event='session', wall=datetime.now(timezone.utc).isoformat()))
            daemon.start()
            try:
                for n, prompt in enumerate(prompts, 1):
                    if n == 2:
                        reminder, = records
                        due = datetime.fromisoformat(reminder['due_at'])
                        start = monotonic()
                        # Skip only the idle interval. A real second spent
                        # on inference consumes one second of remaining lead.
                        queue._owner_schedule_clock = lambda: due + timedelta(seconds=monotonic() - start - lead)
                    emit(dict(event='offer', **fake.offer(prompt), virtual=queue._owner_schedule_clock().isoformat()))
                    receipts, records = _wait(queue, owner, monotonic()+150, n, 0)
                    emit(dict(event='reply', virtual=queue._owner_schedule_clock().isoformat(),
                              receipts=receipts, records=records, sends=list(fake.sent)))
                if len(prompts) == 2:
                    sleep(max(0, start+lead+2-monotonic()))
                else:
                    now = datetime.now(timezone.utc) + timedelta(minutes=21)
                    queue._owner_schedule_clock = lambda: now
                    sleep(.8)
            finally:
                daemon.stop()
            with queue._connect() as conn:
                receipts, records = _ledger(conn, owner.user_id)
            emit(dict(event='finished', virtual=queue._owner_schedule_clock().isoformat(),
                      receipts=receipts, records=records, commits=fake.commits,
                      sends=fake.sent, unconfirmed=fake.unconfirmed))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('journal', type=Path)
    cli.add_argument('lead', type=int, choices=(10,12))
    args = cli.parse_args()
    with args.journal.open('x') as journal:
        def log(row):
            if row['event'] in {'session','offer','reply','finished','model_failure','model_decision','started'}:
                print(json.dumps(row, ensure_ascii=False), file=journal, flush=True)
        log(dict(event='started', source=digest(), model=MODEL, lead=args.lead, transport='synthetic'))
        rehearse(args.lead, log)
