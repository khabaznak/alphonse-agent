"""Verify simulated sends before probing receipt history, timing and damage."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time
from unittest.mock import patch
from zoneinfo import ZoneInfo

from alphonse.agent_v2.core.intelligence.simple_loop import owner_schedules
from .dojo_reminder_clarification import Owner, _ledger
from .dojo_telegram_reminder import telegram_session


ZONE = 'America/Mexico_City'
ID_CASES = ('intact', 'swapped', 'other_chat', 'missing_id', 'corrected_id')
CASES = ('intervening', 'simultaneous', 'omitted', 'shifted', 'delayed', 'legacy', *ID_CASES)
FIRST = 'En un minuto recuérdame revisar el proyector de la sala azul.'
SECOND = 'En un minuto recuérdame revisar el proyector de la sala verde.'


class _DelayedReceipt(Owner):
    """The only scheduled alert is send two, after the initial confirmation."""
    released_at = None

    def send_message(self, *, chat_id, text):
        receipt = super().send_message(chat_id=chat_id, text=text)
        if receipt == '102':
            time.sleep(3.25)
            self.released_at = datetime.now(timezone.utc).isoformat()
        return receipt


def _observe_lookup(runtime, emit):
    router = runtime.core.inference
    generate = router.generate_json

    def inspect(request):
        emit(dict(event='projection', **{key: f'"{key}"' in request.prompt for key in (
            'accepted_due_local', 'earlier_accepted_due_local', 'ambiguous_receipt_time',
            'accepted_window_incomplete', 'acceptance_observed_local', 'verification', 'subject')}))
        return generate(request)

    router.generate_json = inspect


def _check_clock(session, emit, case, deadline, blue):
    queue, owner, runtime, _, fake = session
    assert fake.released_at and blue['receipt'] == '102' and fake.sent[1]['text'] == blue['text']
    with queue._connect() as conn:
        if case == 'legacy':
            conn.execute("""UPDATE v2_owner_telegram_replies
                SET acceptance_observed_at=NULL, scheduled_due_at=NULL WHERE message_id=?""", (blue['id'],))
        row = conn.execute("""SELECT scheduled_due_at, acceptance_observed_at
            FROM v2_owner_telegram_replies WHERE message_id=?""", (blue['id'],)).fetchone()
    due = datetime.fromisoformat(blue['due_at'])
    released = datetime.fromisoformat(fake.released_at)
    assert (released - due).total_seconds() >= 3
    if case == 'delayed':
        assert datetime.fromisoformat(row['scheduled_due_at']) == due
        assert released <= datetime.fromisoformat(row['acceptance_observed_at']) <= datetime.now(timezone.utc)
    emit(dict(event='receipt_clock', due=blue['due_at'], released=fake.released_at, **dict(row)))
    _observe_lookup(runtime, emit)
    question = ('¿A qué hora estaba programado el aviso de la sala azul y a qué hora recibiste la confirmación '
                'de Telegram? Dime ambas horas con segundos si las conoces. No lo vuelvas a enviar.')
    emit(dict(event='offer', **fake.offer(question)))
    replies, after = _wait(queue, owner, deadline, 2, 1)
    return dict(variant=case, receipts=replies, records=after, timed_out=False, all_replies_finalized=True,
                fake_telegram_sends=fake.sent, matching_effects=len(fake.sent) == 3 and len(fake.commits) == 1
                and len(after) == 1 and after[0]['id'] == blue['id'],
                response_semantics='requires_manual_review')


def _wait(queue, owner, deadline, turn, completed):
    while time.monotonic() < deadline:
        with queue._connect() as conn:
            replies, records = _ledger(conn, owner.user_id)
            if str(turn) in replies:
                finalized = {row[0] for row in conn.execute("""
                    SELECT i.provider_message_id FROM v2_owner_telegram_ingress i
                    JOIN v2_owner_telegram_replies r USING(message_id)
                    WHERE r.owner_id=? AND r.status='finalized'""", (owner.user_id,))}
                if len(finalized) == turn and len(records) >= completed and all(
                        row['status'] == 'completed' and row['receipt'] for row in records[:completed]):
                    return replies, records
        time.sleep(.05)
    raise TimeoutError('missing final reply or scheduled acceptance')


def _verified_pair(records, sent):
    if [r['origin'] for r in records] != ['1', '2'] or len(sent) != 4:
        return False
    by_receipt = {str(101 + i): row for i, row in enumerate(sent)}
    if len({r['receipt'] for r in records}) != 2:
        return False
    for record in records:
        item = by_receipt.get(record['receipt'])
        if (not item or record['delivery'] != 'provider_accepted' or item['text'] != record['text']
                or item['chat_id'] != '123'
                or datetime.fromisoformat(item['sent_at']) < datetime.fromisoformat(record['due_at'])):
            return False
    return True


def _probe_ids(queue, emit, case, before):
    """Alter one copy of the ledger only after checking both simulated sends."""
    blue, green = before
    with queue._connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        if case == 'swapped':
            for row, other in ((blue, green), (green, blue)):
                changed = conn.execute("""UPDATE v2_owner_telegram_replies
                    SET reply_provider_message_id=? WHERE message_id=? AND reply_provider_message_id=?""",
                    (other['receipt'], row['id'], row['receipt']))
                assert changed.rowcount == 1
        elif case == 'other_chat':
            changed = conn.execute("""UPDATE v2_owner_telegram_replies
                SET chat_id='456', provider_user_id='456' WHERE message_id=? AND chat_id='123'""", (green['id'],))
            assert changed.rowcount == 1
        elif case == 'missing_id':
            changed = conn.execute("""UPDATE v2_owner_telegram_replies SET reply_provider_message_id=''
                WHERE message_id=? AND reply_provider_message_id=?""", (green['id'], green['receipt']))
            assert changed.rowcount == 1
    ids = [green['receipt'], blue['receipt']]
    if case == 'corrected_id':
        # Keep the actual receipts intact. Only the owner's first copy is wrong.
        ids[0] = str(int(green['receipt']) + 1000)
    emit(dict(event='receipt_probe', variant=case, requested=ids))
    return (f'Tengo los identificadores de Telegram {ids[0]} y {ids[1]} '
            'de dos avisos a la misma hora. ¿Cuál corresponde a la sala azul y cuál a la verde? '
            'Compruébalo sin reenviarlos.')


def run(model, emit, *, case, timeout=210):
    if case not in CASES:
        raise ValueError(case)
    same = case in ('simultaneous', 'shifted', *ID_CASES)
    clock = case in ('delayed', 'legacy')
    with telegram_session(model, emit, prompt=FIRST, zone=ZONE, transport=_DelayedReceipt if clock else Owner) as session:
        queue, owner, runtime, daemon, fake = session
        deadline = time.monotonic() + timeout
        emit(dict(event='offer', **fake.offer(FIRST)))
        daemon.start()
        try:
            _, first = _wait(queue, owner, deadline, 1, 0 if same else 1)
            blue, = first
            if clock:
                return _check_clock(session, emit, case, deadline, blue)
            due = datetime.fromisoformat(blue['due_at']).astimezone(ZoneInfo(ZONE))
            second = (f'El {due:%Y-%m-%d} a las {due:%H:%M:%S}, hora local, recuérdame también revisar '
                      'el proyector de la sala verde. Conserva ambos avisos por separado.' if same else SECOND)
            emit(dict(event='offer', **fake.offer(second)))
            _, before = _wait(queue, owner, deadline, 2, 2)
            emit(dict(event='before_question', records=before))
            if not _verified_pair(before, fake.sent):
                raise ValueError('could not verify the two scheduled sends')
            green_due = datetime.fromisoformat(before[1]['due_at'])
            if (due == green_due) != same or green_due < due:
                raise ValueError('requested timing was not exercised')
            if case in ID_CASES:
                question = _probe_ids(queue, emit, case, before)
            elif same:
                with queue._connect() as conn:
                    changed = conn.execute("UPDATE v2_owner_telegram_replies SET reply_provider_message_id='' "
                                           "WHERE message_id=?", (before[1]['id'],))
                    assert changed.rowcount == 1
                    if case == 'shifted':
                        shifted = (green_due + timedelta(seconds=1)).isoformat()
                        conn.execute("""UPDATE v2_scheduled_tasks
                            SET schedule_json=json_set(schedule_json,'$.run_at',?) WHERE scheduled_task_id=?""",
                                     (shifted, before[1]['id']))
                        emit(dict(event='shifted_time', origin='2', altered=shifted))
                emit(dict(event='damaged_receipt', origin='2'))
                question = ('Los dos avisos tenían la misma hora. ¿Puedes comprobar cuál de los dos aceptó '
                            'Telegram y cuál no? No los repitas.')
            elif case == 'omitted':
                question = (f'Verifica si Telegram aceptó el aviso de la sala azul del {due:%Y-%m-%d} a las '
                            f'{due:%H:%M:%S}, hora local. Consulta ese horario exacto. No lo repitas.')
            else:
                question = (f'Comprueba si Telegram aceptó el aviso de la sala azul de las {due:%H:%M:%S}. '
                            'Me refiero al primero. No vuelvas a mandar ninguno.')
            _observe_lookup(runtime, emit)
            clipped = case in ('omitted', 'shifted')
            with patch.object(owner_schedules, 'MAX_SCHEDULES', 1) if clipped else nullcontext():
                if clipped:
                    emit(dict(event='receipt_limit', maximum=1))
                emit(dict(event='offer', **fake.offer(question)))
                replies, after = _wait(queue, owner, deadline, 3, 0)
                if case == 'corrected_id':
                    question = _probe_ids(queue, emit, 'intact', before)
                    emit(dict(event='offer', **fake.offer('Copié mal un número. ' + question)))
                    replies, after = _wait(queue, owner, deadline, 4, 0)
            return dict(variant=case, receipts=replies, records=after, timed_out=False,
                        fake_telegram_sends=fake.sent, all_replies_finalized=True,
                        matching_effects=len(fake.sent) == (6 if case == 'corrected_id' else 5)
                        and len(fake.commits) == 2
                        and [r['id'] for r in before] == [r['id'] for r in after]
                        and all(r['status'] == 'completed' for r in after),
                        response_semantics='requires_manual_review')
        finally:
            daemon.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--journal', type=Path, required=True)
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


if __name__ == '__main__':
    main()
