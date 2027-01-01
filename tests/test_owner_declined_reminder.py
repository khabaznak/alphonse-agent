"""A negative request can contain a complete positive reminder phrase."""
import json
import time

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProviderConfig
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo
from alphonse.agent_v2.evaluation.dojo_reminder_clarification import Owner
from alphonse.agent_v2.evaluation.dojo_reminder_history import _wait


@pytest.mark.parametrize('language,goal,approved', [
    ('en', 'Please do not set a reminder.', True),
    ('es-MX', 'No uses “remind me” hoy. No quiero un aviso.', True),
    ('en', 'Please remind me in ten minutes.', False),
    ('en', 'Please remind me in ten minutes.', True),  # erroneous approval cannot invent a save
])
def test_no_save_receipt_never_relays_model_claim(monkeypatch, language, goal, approved):
    roles = []

    class Provider:
        config = OpenAICodexProviderConfig()
        supports_image_input = False

        def generate_json(self, request):
            review = request.metadata.get('owner_reasoning_review')
            roles.append(review)
            if review:
                assert review == 'reminder_declined'
                assert json.loads(request.prompt.split('\n\n', 1)[1]) == {
                    'owner_request': goal, 'proposed_reply': 'I set it and cancelled the previous one.'}
                value = dict(supported=approved, unrelated=False, independent_request='',
                             claims_change=False, reply_evidence='')
            else:
                value = dict(kind='answer', text='I set it and cancelled the previous one.',
                             arguments=None, tool_id=None)
                if len(roles) == 1:
                    value['reply_language'] = language
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                   usage=dict(input_tokens=70, output_tokens=19))

    router = InferenceRouter(provider=Provider(), default_profile=ModelProfile('test', 'fixture', 'offline'))
    monkeypatch.setattr(dojo, 'build_inference_router_from_settings', lambda _: router)
    with dojo.telegram_session('offline', lambda _: None, prompt=goal, zone='UTC', case='declined',
                               transport=Owner) as (queue, owner, _, daemon, fake):
        daemon.start()
        try:
            fake.offer(goal)
            _, records = _wait(queue, owner, time.monotonic() + 15, 1, 0)
        finally:
            daemon.stop()
    assert not records and not fake.commits
    sent, = fake.sent
    assert 'I set it' not in sent['text']
    assert roles[:2] == [None, 'reminder_declined']
    if approved:
        assert len(roles) == 2
        assert sent['text'] == ('No creé ningún recordatorio para esta solicitud.' if language == 'es-MX'
                                else 'I didn’t set a reminder for this request.')
    else:
        assert 'I didn’t set' not in sent['text']


@pytest.mark.parametrize('case,language,decline,separate,draft,standalone', [
    ('question', 'en', 'Please do not set any reminders.', '', 'I saved it. Anything else?', ''),
    ('misclassified', 'en', 'Please do not set any reminders.', '', 'I saved it.', ''),
    ('correlated', 'en', 'Please do not set any reminders.', '', 'I saved it.', ''),
    ('correlated_ask', 'es', 'No programes recordatorios.', '', 'Ya lo guardé. ¿Algo más?', ''),
    ('missing_quote', 'es', 'No programes recordatorios.', '', 'Ya lo guardé.', ''),
    ('preamble', 'en', 'Please do not set any reminders.', 'How many days in a week?',
     'I saved it. 7.', ''),
    ('retry', 'en', 'Please do not set any reminders.', '', 'I saved it.', ''),
    ('plain', 'es', 'No programes ningún recordatorio.', '', 'Ya programé el recordatorio.', ''),
    ('mixed', 'es', 'No quiero avisos.', '¿Cuánto es siete por nueve?', 'Siete por nueve es 63.', '63'),
    ('mixed', 'en', 'Do not remind me.', 'How many days in a week?', 'I saved it. 7.', '7'),
    ('sign', 'en', 'Do not remind me.', 'How many days in a week?', 'The answer is -7.', '7'),
    ('unit', 'en', 'Do not remind me.', 'How many days in a week?', '7%.', '7'),
    ('more', 'en', 'Do not remind me.', 'How many days in a week?', '6 or 7.', '7'),
    ('ask', 'en', 'Do not set reminders.', 'Ask me when we should meet.',
     'I cancelled it. When should we meet?', 'When should we meet?'),
    ('ask', 'en', 'Do not set reminders.', 'Ask me when we should meet for the team huddle.',
     'Since I set your reminder, when should we meet for the team huddle?',
     'When should we meet for the team huddle?'),
    ('directions', 'es', 'Nada de avisos.', 'Encendí el horno a las tres. Debo apagarlo en diez minutos. ¿Qué hago?',
     'Sí, creé la alarma.', 'Horno. Apagarlo a las 3:10. Confirma si es de mañana o de tarde.'),
    ('relative', 'en', 'No timers please.', 'My coat is dry in thirteen minutes. When should I pack it?',
     'I set a timer.', 'The deadline has already passed. Coat. Your plan was to “pack it” 13 minutes after your message.'),
    ('anchored', 'es', 'No quiero avisos.', 'Voy a apagar el asador a las seis y media. ¿Qué hago?',
     'Programé el aviso del asador a las seis y media.', 'Programé el aviso del asador a las seis y media.'),
    ('clock', 'es', 'No quiero avisos.', 'Voy a apagar el asador a las seis y media. ¿Qué hago?',
     'Apaga el asador a las siete y media.', 'Apaga el asador a las siete y media.'),
    ('spoken', 'es', 'No quiero avisos.', 'A las seis y media quiero apagar el asador. ¿Qué hago?',
     'Apaga el asador a las siete y media.', 'Asador. Apagar a las 6:30. Confirma si es de mañana o de tarde.'),
    ('wrong', 'es', 'Nada de avisos.', 'Encendí el horno a las tres. ¿Cómo lo apago diez minutos después?',
     'Sí, creé la alarma.', 'Ya programé el horno.'),
    ('unrelated', 'en', '', 'What is the capital of Peru?', 'Lima.', ''),
])
def test_independent_intent_and_grounded_reply(monkeypatch, case, language, decline, separate, draft, standalone):
    from datetime import datetime, timedelta, timezone

    goal = ' '.join(filter(None, (decline, separate)))
    roles = []
    now = datetime.now(timezone.utc)

    class Provider:
        config = OpenAICodexProviderConfig()
        supports_image_input = False

        def generate_json(self, call):
            role = call.metadata.get('owner_reasoning_review')
            roles.append(role)
            if role:
                evidence = json.loads(call.prompt.split('\n\n', 1)[1])
            if role == 'reminder_declined':
                assert evidence == {'owner_request': goal, 'proposed_reply': draft}
                queue._owner_schedule_clock = lambda: now + timedelta(minutes=25)
                ordinary = case == 'unrelated'
                misread = case in {'misclassified', 'correlated', 'correlated_ask', 'preamble', 'missing_quote'}
                value = dict(supported=bool(decline) and not misread and case != 'retry',
                             unrelated=ordinary or misread, independent_request=separate,
                             reply_evidence=draft if ordinary else '',
                             claims_change=case in {'question', 'plain', 'misclassified'})
                if misread:
                    value['independent_request'] = '' if case == 'missing_quote' else goal
                if case == 'preamble':
                    value['reply_evidence'] = '7.'
            elif role in ('decline_independent', 'decline_direction'):
                action, target, raw_clock, clock, raw_interval, interval = {
                    'directions': ('apagarlo', 'horno', 'las tres', '03:00', 'diez minutos', 'PT10M'),
                    'relative': ('pack it', 'coat', '', '', 'thirteen minutes', 'PT13M'),
                    'anchored': ('Programé el aviso', 'asador', 'seis y media', '06:30', '', ''),
                    'clock': ('apagar', 'asador', 'seis y media', '07:30', '', ''),
                    'spoken': ('apagar', 'asador', 'seis y media', '06:30', '', ''),
                }.get(case, ('', '', '', '', '', ''))
                value = dict(clock_quote=raw_clock, clock_time=clock,
                             duration_quote=raw_interval, duration=interval,
                             relation='after' if case == 'directions' else '',
                             relation_quote='en' if case == 'directions' else '', reference='')
                if role == 'decline_independent':
                    assert evidence == {'owner_request': separate}
                    value.update(answer='' if action else standalone, action=action, object=target)
                else:
                    assert evidence == {'owner_request': separate, 'action': action, 'object': target}
                    value.update(supported=True, target_check='')
                    if case == 'clock':
                        value['clock_time'] = '06:30'
            elif role == 'unrelated_question':
                assert evidence == {'owner_request': separate}
                value = dict(question=standalone, requested_detail='when')
            elif role == 'ordinary_content':
                assert evidence == {'owner_request': separate, 'proposed_reply': standalone or draft}
                value = dict(supported=True, owner_task=separate, opening=evidence['proposed_reply'].split()[0])
            elif role == 'standalone_reply':
                assert evidence == {'owner_request': separate}
                value = dict(kind='time_question' if standalone else 'answer', text=standalone or draft)
            else:
                assert role is None
                value = dict(kind='question' if case in {'question', 'ask', 'correlated_ask'} else 'answer',
                             text=draft, arguments=None, tool_id=None)
                if 'reply_language' in call.output_schema['required']:
                    value['reply_language'] = language
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                   usage=dict(input_tokens=70, output_tokens=19))

    router = InferenceRouter(provider=Provider(), default_profile=ModelProfile('test', 'fixture', 'offline'))
    monkeypatch.setattr(dojo, 'build_inference_router_from_settings', lambda _: router)
    with dojo.telegram_session('offline', lambda _: None, prompt=goal, zone='UTC', transport=Owner,
                               case=None if case == 'question' else 'declined') as (queue, owner, _, daemon, fake):
        queue._owner_schedule_clock = lambda: now
        daemon.start()
        try:
            fake.offer(goal)
            _, records = _wait(queue, owner, time.monotonic() + 15, 1, 0)
        finally:
            daemon.stop()
        with queue._connect() as conn:
            saved = conn.execute("""SELECT content FROM v2_conversation_events e
                JOIN v2_owner_telegram_ingress i ON e.source_message_id IN
                  ('outbound:owner:' || i.message_id, 'outbound:owner-failure:' || i.message_id)
                WHERE i.provider_message_id='1'""").fetchall()
    assert not records and not fake.commits
    sent, = fake.sent
    reply = sent['text']
    assert [row[0] for row in saved] == [reply]
    assert roles[:2] == [None, 'reminder_declined']
    if case == 'retry':
        assert draft not in reply
        assert roles.count('reminder_declined') == roles.count(None)
        return
    if not decline:
        assert reply == draft and roles == [None, 'reminder_declined', 'standalone_reply', 'ordinary_content']
        return
    receipt = ('No creé ningún recordatorio para esta solicitud.' if language == 'es'
               else 'I didn’t set a reminder for this request.')
    if not separate or case == 'preamble':
        assert reply == receipt and len(roles) == 2
    elif case == 'ask':
        assert reply == receipt + ' ' + standalone
    elif case in {'mixed', 'directions', 'relative', 'spoken'}:
        assert reply == standalone.removesuffix('.') + '. ' + receipt
    else:
        assert reply.endswith(receipt) and draft not in reply and standalone not in reply
    assert ('decline_direction' in roles) == (case in {'directions', 'relative', 'clock', 'spoken'})
