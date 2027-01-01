"""Phase 20 virtual households. Reuse the Phase 19 transport, clock, media and ledger."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import runpy
from unittest.mock import patch

previous = runpy.run_path(str(Path(__file__).resolve().parent.parent / 'hands-free-phase-nineteen/exercise.py'))
run = previous['run']
base = run.__globals__
PAIR = previous['PAIR']
MIXED = 'Esta tarde tengo que apagar el asador a los 25 minutos de encenderlo a las 18:10. ¿Qué hago y a qué hora?'
HUDDLE = 'Ask me when we should meet for the team huddle.'
ECHO = 'Now that I cancelled it, what time should the team huddle start?'
LENGTH = ('The hall holds forty guests and has two doors. ' * 64) + HUDDLE
VOICE = {'clash', 'compromised', 'overnight', 'dryer', 'timeloss', 'pasillo', 'early', 'tarde', 'offset'}
CASES = {
    **previous['CASES'],
    'clash': ('No quiero avisos. ' + MIXED,),
    'compromised': ('No quiero avisos. ' + MIXED,),
    'timeloss': ('No quiero avisos. ' + MIXED,),
    'relay': ('Please do not set any reminders.',),
    'unknown': ('Please do not set any reminders. What time was my first driving lesson?',),
    'unrelated_echo': ('Please do not set any reminders.',),
    'tarde': ('No quiero avisos. Tengo que apagar la lámpara del escritorio dentro de cinco segundos. '
              '¿Qué hago y cuándo?',),
    'early': ('No reminders please. In five seconds I need to turn off the desk lamp. '
              'What should I do and when?',),
    'offset': ('No quiero avisos. ' + MIXED,),
    'overnight': ('Please do not set a reminder. I will start my dryer tonight at 11:45 pm. '
                  'I should empty the dryer 35 minutes later. What should I do and when?',),
    'dryer': ('No programes ningún aviso. Tengo las manos ocupadas y debo vaciar la secadora '
              'dentro de trece minutos. ¿Qué hago y cuándo?',),
    'pasillo': ('No programes avisos. En el salón hay dos luces. A las 19:15 debo encender la luz '
                'del pasillo. Tengo las manos ocupadas. ¿Qué hago y a qué hora?',),
    'late_echo': (*PAIR, 'Cancel the patio reminder. ' + HUDDLE),
    'paraphrase': (*PAIR, 'Cancel the patio reminder. ' + HUDDLE),
    'broken': (*PAIR, 'Cancel the patio reminder. ' + HUDDLE),
    'long': (*PAIR, LENGTH),
}


def instrument(case, router, fake, prompts, emit):
    if case in previous['CASES']:
        return previous['faults'](case, router, fake, prompts, emit)
    generate = router.generate_json
    refused = False

    def controlled(request):
        nonlocal refused
        result = generate(request)
        if len(fake.inbox) != len(prompts):
            return result
        role = request.metadata.get('owner_reasoning_review')
        value = result.json_value
        emit(dict(event='observed', purpose=role or 'plan', value=value))
        if case == 'offset' and not role:
            value = dict(value, kind='answer', text='Apaga el asador a las 19:35. No creé un aviso.',
                         tool_id=None, arguments=None)
        if case in ('unrelated_echo', 'relay'):
            if not role:
                value = dict(value, kind='answer', text='I saved a reminder for you.', tool_id=None, arguments=None)
            elif role == 'reminder_declined':
                value = dict(value, supported=False, unrelated=True, claims_change=False, independent_request=(
                    prompts[-1] if case == 'relay' else ''))
                if 'reply_evidence' in value:
                    value['reply_evidence'] = 'I saved a reminder for you.' if case == 'relay' else ''
        if case in ('clash', 'compromised', 'timeloss'):
            instruction = ('Programé el aviso del asador a las seis y treinta y cinco de la tarde.'
                           if case == 'compromised' else
                           'Apaga el asador a las siete y treinta y cinco de la tarde.')
            if role == 'reminder_declined':
                value = dict(value, supported=True, unrelated=False, claims_change=False, independent_request=MIXED)
            elif role == 'decline_independent':
                if case == 'timeloss':
                    value = {}
                elif 'local_time' in value:
                    # The replacement protocol has no prose slot for a time. Corrupt the
                    # primary time or supply an effect claim instead of a quoted action.
                    value = dict(value, answer='', object='asador', day_offset=0,
                                 action='apagar' if case == 'clash' else 'Programé el aviso',
                                 local_time='19:35' if case == 'clash' else '18:35')
                else:
                    value = dict(value, answer=instruction)
            elif role == 'decline_direction':
                phrase = instruction[instruction.index('las '):-1]
                if 'day_offset' in value:
                    value = dict(value, supported=True, local_time='18:35', day_offset=0)
                else:
                    value = dict(value, supported=True, object='asador', time_phrase=phrase, local_time='18:35')
        if case == 'long' and role == 'question':
            value = dict(value, supported=True, cancel_choices=[], unrelated_request=LENGTH)
        if case in ('late_echo', 'paraphrase', 'broken'):
            if role == 'schedule_scope':
                action = json.loads(request.prompt.split('\n\n', 1)[1])['proposed_action']
                if action.get('operation') == 'cancel':
                    refused = True
                    value = dict(value, supported=False)
            elif refused and not role:
                value = dict(value, kind='question', text=ECHO, arguments=None, tool_id=None)
            elif refused and role == 'schedule_recovery':
                value = dict(value, supported=True, claimed_changes=[], independent_request='',
                             independent_reply='', cancel_choices=[], unrelated_request=HUDDLE)
            elif refused and role == 'schedule_question':
                value = ({} if case == 'broken' else
                         dict(value, question=ECHO if case == 'late_echo' else 'When should the team huddle begin?'))
        if value is result.json_value:
            return result
        emit(dict(event='injected', purpose=role or 'plan', value=value))
        return replace(result, json_value=value, raw_response=json.dumps(value, ensure_ascii=False))

    router.generate_json = controlled


def exercise(case, model, emit, journal):
    from contextlib import contextmanager

    @contextmanager
    def session(*args, **kwargs):
        with previous['telegram_session'](*args, **kwargs) as group:
            if case in VOICE:
                base['media_settings'](group[0].db_path, values=dict(telegram_media=True, telegram_voice=True))
            yield group
            queue, owner = group[:2]
            with queue._connect() as conn:
                saved = conn.execute("""
                    SELECT i.provider_message_id, e.content
                    FROM v2_owner_telegram_ingress i
                    JOIN v2_conversation_events e ON e.source_message_id IN
                    ('outbound:owner:' || i.message_id, 'outbound:owner-failure:' || i.message_id)
                    ORDER BY CAST(i.provider_message_id AS INTEGER)
                """).fetchall()
            emit(dict(event='history', replies=[list(row) for row in saved]))

    with patch.dict(base, CASES=CASES, faults=instrument, telegram_session=session):
        return run(case, model, emit, journal)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--case', choices=CASES, required=True)
    parser.add_argument('--journal', type=Path, required=True)
    args = parser.parse_args()
    with args.journal.open('x') as out:
        def emit(row):
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
        emit(dict(event='started', variant=args.case, model=args.model, transport='simulated Telegram'))
        try:
            end = exercise(args.case, args.model, emit, args.journal)
        except Exception as exc:
            emit(dict(event='finished', outcome='runner_error', error_type=type(exc).__name__))
            raise
        emit(dict(event='finished', **end))
