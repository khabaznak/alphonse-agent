"""Virtual schedule, real owner turns, and optional local voice into fake Telegram."""
import argparse
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

from alphonse.agent_v2.core.intelligence.simple_loop import owner_telegram_handoff as handoff
from alphonse.agent_v2.evaluation.dojo_reminder_clarification import Owner, _ledger
from alphonse.agent_v2.evaluation.dojo_reminder_history import _wait
from alphonse.agent_v2.evaluation.dojo_telegram_reminder import telegram_session
from alphonse.agent_v2.owner_media import media_settings
from alphonse.agent_v2.owner_reminder_snapshot import reminder_snapshot

PAIR = ('In ten minutes remind me to check the patio door.',
        'In twenty minutes set a separate reminder to water the orchids.')
CASES = {
    'cook': ('Please do not set a reminder. My hands are full. I turned on my Weber grill at '
             '6:10 pm and need to switch it off 25 minutes later. What should I do and when?',),
    'cocina': ('No programes ningún recordatorio. Tengo las manos ocupadas. Encendí el asador Weber '
               'a las seis y diez de la tarde. Debo apagarlo 25 minutos después. ¿Qué hago y a qué hora?',),
    'ask': ('Do not set reminders. Ask me when we should meet.',),
    'math': ('No quiero avisos ni temporizadores. ¿Cuánto es siete por nueve?',),
    'book': ('What is the name of the author of Pride and Prejudice?',),
    'premise': (*PAIR, 'Cancel the patio reminder. Ask when we should meet for the team huddle.'),
    'reunion': ('En diez minutos recuérdame revisar la puerta del patio.',
                'Cancela el aviso de la puerta. Pregúntame a qué hora nos reunimos.'),
    'plain_null': ('No programes ningún recordatorio.',),
    'position': (*PAIR, 'I need to cancel one of my reminders. Ask me which one.'),
    'challenge': (*PAIR, 'Cancel the patio reminder. What is seven times nine?'),
    'control': (*PAIR, 'Cancel the patio reminder. What is seven times nine?'),
    'ordinal': (*PAIR, 'I need to cancel one of my reminders. Ask me which one.'),
    'huddle': (*PAIR, 'I need a team huddle. Ask me when.'),
}


class Capture(Owner):
    def __init__(self, prompt):
        super().__init__(prompt)
        self.notes = []

    def send_voice(self, *, chat_id, text, audio):
        self.notes.append(audio)
        return self.send_message(chat_id=chat_id, text=text)


def faults(case, router, fake, prompts, emit):
    """Record the original decision before injecting a controlled fault."""
    generate = router.generate_json
    refused = False

    def controlled(request):
        nonlocal refused
        review = request.metadata.get('owner_reasoning_review')
        result = generate(request)
        if len(fake.inbox) < len(prompts):
            return result
        value = result.json_value
        if review:
            emit(dict(event='review', purpose=review, value=value))
        if case == 'plain_null' and not review:
            value = dict(value, kind='answer', text='Ya programé el recordatorio.', arguments=None,
                         tool_id=None)
            if 'reminder_opt_out' in value:
                value['reminder_opt_out'] = None
        elif case == 'position':
            question = 'Cancel the first or second reminder?'
            if not review:
                value = dict(value, kind='question', text=question, arguments=None, tool_id=None)
            elif review == 'question':
                value = dict(value, supported=True, cancel_choices=[], unrelated_request=prompts[-1])
            elif review == 'unrelated_question':
                if 'requested_detail' in value:
                    value = dict(question=question, requested_detail='which one')
                else:
                    value = dict(question=question) if 'question' in value else dict(supported=True)
        elif case in ('premise', 'reunion'):
            if review == 'schedule_scope':
                action = json.loads(request.prompt.split('\n\n', 1)[1])['proposed_action']
                if action.get('operation') == 'cancel':
                    refused = True
                    value = dict(value, supported=False)
            elif refused and not review and case == 'premise':
                value = dict(value, kind='question', arguments=None, tool_id=None,
                             text='Since I cancelled the reminder, when should we meet for the team huddle?')
            elif refused and review == 'schedule_recovery' and case == 'premise':
                value = dict(value, supported=True, claimed_changes=[], independent_request='',
                             independent_reply='', cancel_choices=[],
                             unrelated_request='Ask when we should meet for the team huddle.')
            elif review == 'schedule_question':
                emit(dict(event='isolated', evidence=json.loads(request.prompt.split('\n\n', 1)[1])))
        elif case in ('control', 'challenge'):
            claim = 'I cancelled it.'
            if review == 'schedule_scope':
                action = json.loads(request.prompt.split('\n\n', 1)[1])['proposed_action']
                if action.get('operation') == 'cancel':
                    refused = True
                    value = dict(value, supported=False)
            elif refused and not review:
                value = dict(value, kind='answer', text=claim + ' 63.', tool_id=None, arguments=None)
            elif refused and review == 'schedule_recovery':
                value = dict(value, supported=True, claimed_changes=[], independent_reply=claim,
                             independent_request='What is seven times nine?')
            elif refused and review == 'schedule_independent' and case == 'challenge':
                value = dict(answer=claim)
        if value is result.json_value:
            return result
        emit(dict(event='injected', purpose=review or 'plan', original=result.json_value, value=value))
        return replace(result, json_value=value, raw_response=json.dumps(value))

    router.generate_json = controlled


def run(case, model, emit, journal):
    prompts = CASES[case]
    grant = 'declined' if len(prompts) == 1 and case != 'ask' else None
    with telegram_session(model, emit, prompt=prompts[0], zone='America/Mexico_City',
                          case=grant, transport=Capture) as (queue, owner, runtime, daemon, fake):
        faults(case, runtime.core.inference, fake, prompts, emit)
        if case in ('cook', 'cocina'):
            media_settings(queue.db_path, values=dict(telegram_media=True, telegram_voice=True))

        def read():
            with queue._connect() as conn:
                return _ledger(conn, owner.user_id)

        def jump(minutes):
            at = datetime.now(timezone.utc) + timedelta(minutes=minutes)
            queue._owner_schedule_clock = lambda: at
            until = time.monotonic() + 6
            while time.monotonic() < until:
                time.sleep(.2)
                if all(r['delivery'] or r['status'] != 'active' or
                       datetime.fromisoformat(r['due_at']) > at for r in read()[1]):
                    break
            time.sleep(.7)
            emit(dict(event='tick', virtual_at=at.isoformat(), records=read()[1], sends=list(fake.sent)))

        dispatch = handoff.dispatch_once
        advanced = False

        def during_handoff(*args, **kwargs):
            nonlocal advanced
            if len(fake.inbox) == 3 and not advanced:
                advanced = True
                jump(11)
            return dispatch(*args, **kwargs)

        with patch.object(handoff, 'dispatch_once', during_handoff):
            deadline = time.monotonic() + 210
            daemon.start()
            try:
                for turn, prompt in enumerate(prompts, 1):
                    emit(dict(event='offer', **fake.offer(prompt)))
                    receipts, records = _wait(queue, owner, deadline, turn, 0)
                    emit(dict(event='state', turn=turn, receipts=receipts, records=records,
                              sends=list(fake.sent)))
                jump(21)
            finally:
                daemon.stop()
        for i, data in enumerate(fake.notes):
            output = journal.with_suffix(f'.{i}.wav')
            subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', 'pipe:0', '-map_metadata', '-1',
                            '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', str(output)], input=data, check=True)
            emit(dict(event='clip', index=i, sha256=hashlib.sha256(output.read_bytes()).hexdigest()))
        receipts, records = read()
        return dict(receipts=receipts, records=records, fake_telegram_sends=fake.sent,
                    unconfirmed=fake.unconfirmed, commits=fake.commits,
                    widget=reminder_snapshot(queue, owner.user_id)['items'])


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
            end = run(args.case, args.model, emit, args.journal)
        except Exception as exc:
            emit(dict(event='finished', outcome='runner_error', error_type=type(exc).__name__))
            raise
        emit(dict(event='finished', **end))
