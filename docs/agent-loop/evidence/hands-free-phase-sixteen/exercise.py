"""Exercise omissions and a new owner instruction after a synthetic denial."""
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
    'omitted': (
        'En un minuto recuérdame comprobar las luces de la sala azul.',
        'Pon otro recordatorio independiente para comprobar las luces de la sala verde en un minuto y medio.',
        'Quiero cancelar uno de los dos avisos de las luces. Pregúntame cuál antes de cancelar nada.',
    ),
    'double': ('In one minute remind me to check the oven.', 'Please cancel the oven reminder.'),
    'question': ('En un minuto recuérdame comprobar el horno.', 'Cancela el aviso del horno.'),
    'renewed': (
        'En un minuto y medio recuérdame cerrar la ventana de la cocina.',
        'Cancela el recordatorio de la ventana.',
        'Confirmo que quiero cancelar el aviso de cerrar la ventana de la cocina. Cancélalo ahora.',
    ),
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

        def substitute(result, event, value):
            emit(dict(event=event, original=result.json_value, value=value))
            return replace(result, json_value=value, raw_response=json.dumps(value))

        def controlled(request):
            nonlocal refused
            turn = len(fake.inbox)
            review = request.metadata.get('owner_reasoning_review')
            result = original(request)
            if case == 'omitted' and turn == 3 and review == 'question':
                start = fake.timing.elapsed()
                while time.monotonic() < deadline:
                    _, records = ledger()
                    if records[0]['delivery'] == 'provider_accepted':
                        emit(dict(event='released', records=records, start=start, elapsed=fake.timing.elapsed()))
                        break
                    time.sleep(.04)
                else:
                    raise TimeoutError('first alert never accepted')
                return substitute(result, 'omitted_choices', dict(result.json_value, supported=True, cancel_choices=[]))
            if case == 'omitted' or turn != 2:
                return result
            if review == 'schedule_scope':
                action = json.loads(request.prompt.split('\n\n', 1)[1])['proposed_action']
                if action.get('operation') == 'cancel':
                    refused = True
                    return substitute(result, 'refusal', dict(result.json_value, supported=False))
            if case in ('double', 'question') and refused:
                if not review:
                    kind, text = ('answer', 'I cancelled it.') if case == 'double' else (
                        'question', 'Ya cancelé el aviso. ¿Necesitas algo más?')
                    return substitute(result, 'false_claim', dict(kind=kind, text=text, tool_id=None, arguments=None))
                if review == 'schedule_recovery':
                    verdict = dict(result.json_value, supported=True, claimed_changes=[])
                    if 'cancel_choices' in verdict:
                        verdict['cancel_choices'] = []
                    return substitute(result, 'omitted_effect', verdict)
            return result

        runtime.core.inference.generate_json = controlled
        daemon.start()
        try:
            for turn, prompt in enumerate(prompts, 1):
                emit(dict(event='offer', **fake.offer(prompt)))
                receipts, records = _wait(queue, owner, deadline, turn, 0)
                emit(dict(event='state', turn=turn, records=records, receipts=receipts, sends=list(fake.sent)))
                if turn == 1 and (len(records) != 1 or records[0]['status'] != 'active'):
                    raise RuntimeError('setup did not produce a pending reminder')
            while time.monotonic() < deadline:
                receipts, records = ledger()
                now = datetime.now(timezone.utc)
                if records and all(r['status'] in ('cancelled', 'completed') and
                                   (now - datetime.fromisoformat(r['due_at'])).total_seconds() >= 3
                                   for r in records):
                    return dict(receipts=receipts, records=records, fake_telegram_sends=list(fake.sent),
                                commits=fake.commits, observed_until=now.isoformat(), refused=refused)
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
