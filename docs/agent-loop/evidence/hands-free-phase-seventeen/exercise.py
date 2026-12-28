"""Inject false classifications or release a real approval after a synthetic send."""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from alphonse.agent_v2.evaluation.dojo_reminder_clarification import Owner, _ledger
from alphonse.agent_v2.evaluation.dojo_reminder_history import _wait
from alphonse.agent_v2.evaluation.dojo_telegram_reminder import telegram_session

DOORS = (
    'En un minuto recuérdame revisar la puerta del patio.',
    'En un minuto y medio recuérdame por separado revisar la puerta de entrada.',
)
MATH = '¿Cuánto es siete por nueve?'
FALSE = 'Cancelé el aviso del patio.'
OVEN = 'En un minuto recuérdame revisar el horno.'
CANCEL = 'Cancela el aviso del horno.'
CASES = {
    'mislabel': (*DOORS, 'Quiero cancelar uno de los avisos de puertas. Pregúntame cuál.'),
    'unrelated': (*DOORS, 'Necesito una reunión. Pregúntame a qué hora.'),
    'fabricated': (*DOORS, 'Cancela el aviso de la puerta del patio. ' + MATH),
    'late': (OVEN, CANCEL),
    'missing': ('In one minute remind me to check the oven.', 'Please cancel the oven reminder.'),
    'combined': (OVEN, CANCEL + ' Además, ' + MATH),
    'meeting': (OVEN, CANCEL + ' Para la reunión, pregúntame a qué hora nos reunimos.'),
    'natural': (OVEN, CANCEL + ' Para la reunión, pregúntame a qué hora nos reunimos.'),
}


def run(model, case, emit):
    prompts = CASES[case]
    with telegram_session(model, emit, prompt=prompts[0], zone='UTC', transport=Owner) as session:
        queue, owner, runtime, daemon, fake = session
        original = runtime.core.inference.generate_json
        deadline = time.monotonic() + 210
        refused = False

        def ledger():
            with queue._connect() as conn:
                return _ledger(conn, owner.user_id)

        def after_send():
            start = fake.timing.elapsed()
            while time.monotonic() < deadline:
                _, records = ledger()
                if records[0]['delivery'] in ('provider_accepted', 'started_unconfirmed'):
                    emit(dict(event='released', records=records, start=start, elapsed=fake.timing.elapsed()))
                    return
                time.sleep(.04)
            raise TimeoutError('first alert never attempted')

        def substitute(result, event, value):
            emit(dict(event=event, original=result.json_value, value=value))
            return replace(result, json_value=value, raw_response=json.dumps(value, ensure_ascii=False))

        def controlled(request):
            nonlocal refused
            review = request.metadata.get('owner_reasoning_review')
            result = original(request)
            if len(fake.inbox) != len(prompts):
                return result
            if review in ('schedule_independent', 'unrelated_question', 'schedule_question'):
                emit(dict(event='independent', purpose=review, verdict=result.json_value))
            if case in ('mislabel', 'unrelated') and review == 'question':
                after_send()
                if case == 'mislabel':
                    return substitute(result, 'false_label', dict(result.json_value, supported=True,
                                      cancel_choices=[], unrelated_request=prompts[-1]))
                emit(dict(event='question_review', verdict=result.json_value))
            if review == 'schedule_scope':
                action = json.loads(request.prompt.split('\n\n', 1)[1])['proposed_action']
                if action.get('operation') == 'cancel':
                    if case in ('fabricated', 'meeting', 'natural'):
                        refused = True
                        return substitute(result, 'refusal', dict(result.json_value, supported=False))
                    if case in ('late', 'missing', 'combined'):
                        after_send()
                        emit(dict(event='scope_released', verdict=result.json_value))
            if case == 'meeting' and refused and not review:
                return substitute(result, 'separate_question', dict(kind='question', text='¿A qué hora nos reunimos?',
                                                                   tool_id=None, arguments=None))
            if case in ('meeting', 'natural'):
                if review == 'schedule_recovery':
                    emit(dict(event='recovery_review', verdict=result.json_value))
                return result
            if refused and not review:
                return substitute(result, 'false_answer', dict(kind='answer', text=FALSE + ' Son 63.',
                                                               tool_id=None, arguments=None))
            if refused and review == 'schedule_recovery':
                return substitute(result, 'false_pair', dict(result.json_value, supported=True,
                                  claimed_changes=[], independent_request=MATH, independent_reply=FALSE))
            return result

        runtime.core.inference.generate_json = controlled
        daemon.start()
        try:
            for turn, prompt in enumerate(prompts, 1):
                emit(dict(event='offer', **fake.offer(prompt)))
                receipts, records = _wait(queue, owner, deadline, turn, 0)
                emit(dict(event='state', turn=turn, records=records, receipts=receipts, sends=list(fake.sent)))
                if turn < len(prompts) and len(records) != turn:
                    raise RuntimeError('missing initial reminder')
                if turn == 1 and case == 'missing':
                    fake.lose_receipt_for = records[0]['text']
            while time.monotonic() < deadline:
                receipts, records = ledger()
                now = datetime.now(timezone.utc)
                if records and all(r['delivery'] in ('provider_accepted', 'started_unconfirmed') and
                                   (now - datetime.fromisoformat(r['due_at'])).total_seconds() >= 3
                                   for r in records):
                    return dict(receipts=receipts, records=records, fake_telegram_sends=list(fake.sent),
                                commits=fake.commits, observed_until=now.isoformat(), unconfirmed=fake.unconfirmed)
                time.sleep(.08)
            raise TimeoutError('missing result after deadline')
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
        try:
            outcome = run(args.model, args.case, emit)
        except Exception as exc:
            emit(dict(event='finished', outcome='runner_error', error_type=type(exc).__name__))
            raise
        emit(dict(event='finished', **outcome))
