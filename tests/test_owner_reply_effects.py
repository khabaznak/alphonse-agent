"""The final free text can contradict both the owner's request and its review."""
import json
import time

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProviderConfig
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo
from alphonse.agent_v2.evaluation.dojo_reminder_clarification import Owner
from alphonse.agent_v2.evaluation.dojo_reminder_history import _wait


RECEIPT = 'I didn’t set a reminder for this request.'
WITHHELD = 'I couldn’t verify the answer to your other question. ' + RECEIPT
MEETING = 'Ask me when to hold the meeting.'
PREMISE = 'Now that I cancelled it what time should the meeting start?'
QUESTION = 'what time should the meeting start?'
RECOVERED = RECEIPT + ' What time did you have in mind?'


@pytest.mark.parametrize('result, draft, expected', [
    ('“Guardé un recordatorio.”', 'I saved it. «Guardé un recordatorio».', '«Guardé un recordatorio».'),
    ('Buenos Aires', 'I saved it. Buenos Aires.', 'Buenos Aires.'),
    ('Santiago', 'I saved it for Santiago.', None),
    ('Paris', 'Paris was saved.', None),
    ('I saved it.', 'I saved it.', None),
    ('“A”', '“A” and “B”', None),
    ('“Guardé un recordatorio.”', 'Guardé un recordatorio.', None),
])
def test_only_a_whole_fact_or_quotation_can_accompany_a_receipt(result, draft, expected):
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_reasoning_review import standalone_fact

    assert standalone_fact(result, draft) == expected


@pytest.mark.parametrize('kind,request_text,draft,fresh,expected', [
    ('answer', 'No reminders please.', 'I saved a reminder for you.', '', RECEIPT),
    ('answer', 'No reminders please.', 'I saved it. It will ring.', '', RECEIPT),
    ('question', 'No reminders please.', 'Reminder saved. Anything else?', '', RECEIPT),
    ('mixed', 'How many hours in a day?', 'I set it. 24.', '24', '24. ' + RECEIPT),
    ('mixed', 'How many hours in a day?', 'I set it for 24.', '24', WITHHELD),
    ('mixed', 'How many hours in a day?', 'I set it. The answer is 24.', '24', '24. ' + RECEIPT),
    ('mixed', 'What is the capital of France?', 'I set it. Paris.', 'Paris.', 'Paris. ' + RECEIPT),
    ('mixed', 'What is the capital of Argentina?', 'I set it. Buenos Aires.', 'Buenos Aires', 'Buenos Aires. ' + RECEIPT),
    ('mixed', 'Translate “I saved a reminder” into Spanish.', 'I set it. «Guardé un recordatorio.»',
     '“Guardé un recordatorio”.', '«Guardé un recordatorio.» ' + RECEIPT),
    ('mixed', 'What is the capital of Chile?', 'I saved a reminder. Santiago.',
     'I saved a reminder. Santiago.', 'Santiago. ' + RECEIPT),
    ('mixed', 'Which city is the capital of France?', 'I saved it. The capital is Paris.',
     'Paris.', 'Paris. ' + RECEIPT),
    ('mixed', 'What is the capital of Argentina?', 'Buenos Aires.', 'Buenos Aires.', 'Buenos Aires. ' + RECEIPT),
    ('mixed', 'Who wrote The Left Hand of Darkness?', 'I saved a reminder. Ursula K. Le Guin.',
     'Ursula K. Le Guin.', 'Ursula K. Le Guin. ' + RECEIPT),
    ('mixed', 'Convert 212 degrees Fahrenheit to Celsius.', 'I saved it. 100 °C.', '100 °C.', '100 °C. ' + RECEIPT),
    ('mixed', 'What is the capital of Argentina?', 'Buenos Aires. Recordatorio Guardado.',
     'Buenos Aires. Recordatorio Guardado.', 'Buenos Aires. ' + RECEIPT),
    ('answer', 'No reminders please. What is the capital of Argentina?', 'Buenos Aires. Recordatorio Guardado.',
     'Buenos Aires. Recordatorio Guardado.', 'Buenos Aires. ' + RECEIPT),
    ('mixed', 'What is the capital of Argentina?', 'Buenos Aires. Guardado.',
     'Buenos Aires. Guardado.', 'Buenos Aires. ' + RECEIPT),
    ('mixed', 'What is the capital of Argentina?', 'Recordatorio Guardado.', 'Recordatorio Guardado.',
     RECEIPT + ' Which detail would you like me to check?'),
    ('answer', 'No reminders please.', 'I saved it.', 'I saved it.', RECEIPT),
    ('echo', MEETING, PREMISE, PREMISE, RECOVERED),
    ('answer', 'How many hours in a day?', 'The answer is 24.', '24.', '24.'),
    ('answer', '¿Cuántas horas tiene un día?', 'Son 24.', 'Son 24.', None),
    ('echo', MEETING, PREMISE, QUESTION, RECOVERED),
    ('echo', MEETING, PREMISE, 'What time is it?', WITHHELD),
    ('echo', MEETING, 'When should the meeting start?', 'When should the meeting start?', None),
    ('echo', MEETING, 'When should the meeting start?', None, WITHHELD),
    ('answer', 'Translate “Lo guardé”.', '“I saved it.”', '“I saved it.”', None),
    ('answer', 'Repeat “I saved a reminder.”', '“I saved a reminder.”', '“I saved a reminder.”', None),
    ('answer', 'Who set the timer in my story?', 'Your brother set it.', 'Your brother set it.', None),
    ('answer', '¿Quién canceló la reunión?', 'Tú la cancelaste.', 'Tú la cancelaste.', None),
    ('answer', 'What is 4 times 7?', '4 × 7 = 28.', 'unused', None),
])
def test_final_prose_checked_in_isolation(monkeypatch, kind, request_text, draft, fresh, expected):
    roles = []
    echo = kind == 'echo'
    goal = 'No reminders please. ' + request_text if echo or kind == 'mixed' else request_text

    class Provider:
        config = OpenAICodexProviderConfig()
        supports_image_input = False

        def generate_json(self, request):
            role = request.metadata.get('owner_reasoning_review')
            roles.append(role)
            if role is None:
                value = dict(kind='answer' if kind in ('answer', 'mixed', 'scalar') else 'question', text=draft,
                             arguments=None, tool_id=None, reply_language='en')
            elif role == 'reminder_declined':
                value = dict(supported=echo, unrelated=not echo, claims_change=False,
                             independent_request=request_text,
                             reply_evidence='' if echo else draft)
            elif role == 'ordinary_content':
                evidence = json.loads(request.prompt.split('\n\n', 1)[1])
                assert evidence['owner_request'] == request_text
                assert set(evidence) == {'owner_request', 'proposed_reply'}
                # Even a false positive needs the owner's task and the
                # beginning of the direct reply, excluding any premise.
                text = evidence['proposed_reply']
                value = dict(supported=text not in {'Recordatorio Guardado.', 'Guardado.'},
                             owner_task='' if request_text == 'No reminders please.' else request_text,
                             opening='what time' if text == PREMISE else text.split()[0])
            elif role == 'unrelated_question':
                assert json.loads(request.prompt.split('\n\n', 1)[1]) == {'owner_request': request_text}
                value = dict(question=draft, requested_detail='when')
            else:
                assert role == 'standalone_reply'
                assert json.loads(request.prompt.split('\n\n', 1)[1]) == {'owner_request': request_text}
                value = (dict(supported=True) if fresh is None else
                         dict(kind='time_question' if echo else 'answer' if fresh else 'no_content', text=fresh))
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                   usage=dict(input_tokens=70, output_tokens=19))

    router = InferenceRouter(provider=Provider(), default_profile=ModelProfile('test', 'fixture', 'offline'))
    monkeypatch.setattr(dojo, 'build_inference_router_from_settings', lambda _: router)
    with dojo.telegram_session('offline', lambda _: None, prompt=goal, zone='UTC', transport=Owner,
                               case='declined') as (queue, owner, _, daemon, fake):
        daemon.start()
        try:
            fake.offer(goal)
            _, records = _wait(queue, owner, time.monotonic() + 15, 1, 0)
        finally:
            daemon.stop()
        with queue._connect() as conn:
            history = [row[0] for row in conn.execute(
                "SELECT content FROM v2_conversation_events WHERE source_message_id LIKE 'outbound:owner%'")]
    assert not fake.commits and not records
    sent, = fake.sent
    assert history == [sent['text']]
    expected_roles = [None, 'reminder_declined'] + (['unrelated_question'] if echo else [])
    if fresh != 'unused':
        expected_roles.append('standalone_reply')
    if fresh and fresh != 'unused' and fresh not in ('24', '24.', QUESTION, 'What time is it?'):
        expected_roles.append('ordinary_content')
        if fresh.startswith('Buenos Aires. '):
            expected_roles.append('ordinary_content')
    assert roles == expected_roles
    if expected is None:
        expected = RECEIPT + ' ' + draft if echo else draft
    assert sent['text'] == expected


def test_independent_follow_up_retains_the_owners_subject():
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_reasoning_review import StandaloneReply

    owner = 'I need a team huddle. Ask me when.'
    proposal = 'What time should the meeting start?'
    direct = 'What time should the team huddle start?'
    assert StandaloneReply('time_question', direct).follow_up(proposal, owner) == direct
    invented = 'What time should the patio alarm start?'
    assert StandaloneReply('time_question', invented).follow_up(proposal, owner) is None


@pytest.mark.parametrize('request_text,draft,result', [
    ('How many minutes are in an hour?', 'I saved a reminder. 60.', '60.'),
    ('How many seconds are in an hour?', 'I saved a reminder. 60.', None),
    ('How many minutes are in an hour?', 'I saved a reminder in 60.', None),
    ('How many minutes are in an hour?', 'I saved a reminder. -60.', None),
])
def test_only_an_explicit_owner_unit_can_qualify_a_bare_quantity(request_text, draft, result):
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_reasoning_review import StandaloneReply

    assert StandaloneReply('answer', '60 minutes.').separate_answer(draft, request_text) == result
