"""Drive real listener, scheduler and handoff with a synthetic clock and scripted planner."""

from datetime import datetime, timedelta, timezone
import json
import time

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProviderConfig
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.intelligence.simple_loop import owner_telegram_handoff as handoff
from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo
from alphonse.agent_v2.evaluation.dojo_reminder_clarification import Owner, _ledger
from alphonse.agent_v2.evaluation.dojo_reminder_history import _wait


@pytest.mark.parametrize('case', ['review', 'planner', 'dispatch', 'lost', 'both', 'paused', 'other', 'invalid',
                                  'legacy', 'shifted', 'denied', 'denied_lost'])
def test_verify_options_before_asking(monkeypatch, case):
    prompts = ['Remind me in one minute to check the blue room.',
               'In three minutes separately remind me to check the green room.',
               'Please cancel one of those reminders. Ask me which one.']
    labels = ['Check the blue room.', 'Check the green room.']
    question = 'Which reminder should I cancel, blue or green?'
    if case == 'other':
        prompts[-1] = 'Ask me what my name is.'
        question = 'What is your name?'
    if case == 'planner':
        prompts[-1] = 'Quiero cancelar uno de los avisos. Pregúntame cuál.'
        question = '¿Cancelo el azul o el verde?'
    calls = []
    advanced = []
    missing = case in ('lost', 'denied_lost')

    def advance():
        if case == 'paused':
            runtime.owner_schedule_store.pause_task(records[0]['id'])
        else:
            if missing:
                fake.lose_receipt_for = labels[0]
            count = 2 if case == 'both' else 1
            future = datetime.now(timezone.utc) + timedelta(minutes=2 * count)
            queue._owner_schedule_clock = lambda: future
            while time.monotonic() < deadline:
                with queue._connect() as conn:
                    _, current = _ledger(conn, owner.user_id)
                if all(r['delivery'] == ('started_unconfirmed' if missing else 'provider_accepted')
                       for r in current[:count]):
                    break
                time.sleep(.02)
            else:
                raise TimeoutError('missed reminder window')
            if case in ('legacy', 'shifted'):
                field = 'reminder_receipt_sha256' if case == 'legacy' else 'scheduled_due_at'
                with queue._connect() as conn:
                    conn.execute(f'UPDATE v2_owner_telegram_replies SET {field}=? WHERE message_id=?',
                                 (None if case == 'legacy' else future.isoformat(), records[0]['id']))
        advanced.append(case)

    class Provider:
        config = OpenAICodexProviderConfig()
        supports_image_input = False

        def generate_json(self, request):
            review = request.metadata.get('owner_reasoning_review')
            turn = len(fake.inbox)
            first = turn not in calls
            calls.append(turn)
            if review == 'schedule_scope' and turn == 3:
                value = dict(supported=False)
            elif review == 'schedule_scope':
                value = dict(supported=True, requested_cadence='once', wording_ok=True, minimum_delay_seconds=None)
            elif review == 'ordinary_content':
                assert json.loads(request.prompt.split('\n\n', 1)[1]) == {
                    'owner_request': prompts[-1], 'proposed_reply': question}
                value = dict(supported=case == 'other', owner_task=prompts[-1], opening=question.split()[0])
            elif review == 'standalone_reply':
                assert json.loads(request.prompt.split('\n\n', 1)[1]) == {
                    'owner_request': prompts[-1]}
                value = dict(kind='question', text=question)
            elif review == 'unrelated_question':
                value = dict(question=question if case == 'other' else '', requested_detail='name')
            elif review in ('question', 'schedule_recovery'):
                data = json.loads(request.prompt.split('\n\n', 1)[1])
                ids = [r['scheduled_task_id'] for r in data['reminder_options']]
                if case not in ('planner', 'dispatch', 'invalid'):
                    advance()
                value = dict(supported=True, cancel_choices=[] if case == 'other' else ids,
                             unrelated_request=prompts[-1] if case == 'other' else '')
                if review == 'schedule_recovery':
                    value.update(claimed_changes=[], independent_request='', independent_reply='')
                if case == 'invalid':
                    value['cancel_choices'] = ['foreign']
            elif turn < 3 and first:
                due = datetime.now(timezone.utc) + timedelta(minutes=2 * turn - 1)
                args = dict(request_quote=prompts[turn - 1], run_at=due.isoformat(),
                            reminder={'message': labels[turn - 1]})
                value = dict(kind='tool', tool_id='native.scheduled_task', text=None, arguments=args)
            elif turn < 3:
                value = dict(kind='answer', text='Saved.', arguments=None, tool_id=None)
            elif case.startswith('denied') and first:
                args = dict(request_quote=prompts[-1], operation='cancel', scheduled_task_id=records[0]['id'])
                value = dict(kind='tool', tool_id='native.scheduled_task', text=None, arguments=args, reply_language='en')
            else:
                if case == 'planner':
                    advance()
                value = dict(kind='question', text=question, arguments=None, tool_id=None)
                if first:
                    value['reply_language'] = 'es' if case == 'planner' else 'en'
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    router = InferenceRouter(provider=Provider(), default_profile=ModelProfile('test', 'fixture', 'offline'))
    monkeypatch.setattr(dojo, 'build_inference_router_from_settings', lambda _: router)
    if case == 'dispatch':
        dispatch = handoff.dispatch_once

        def delayed(path, mid, **kwargs):
            if len(fake.inbox) == 3 and not advanced:
                advance()
            return dispatch(path, mid, **kwargs)

        monkeypatch.setattr(handoff, 'dispatch_once', delayed)
    with dojo.telegram_session('offline', lambda _: None, prompt=prompts[0], zone='UTC', transport=Owner) as session:
        queue, owner, runtime, daemon, fake = session
        deadline = time.monotonic() + 15
        daemon.start()
        try:
            for turn, prompt in enumerate(prompts, 1):
                fake.offer(prompt)
                replies, records = _wait(queue, owner, deadline, turn, 0)
        finally:
            daemon.stop()

    reply = fake.sent[int(replies['3']) - 101]['text']
    assert [c['operation'] for c in fake.commits] == ['create', 'create']
    assert advanced == ([] if case == 'invalid' else [case])
    assert len(fake.sent) == 3 + (0 if case in ('invalid', 'paused') else 2 if case == 'both' else 1)
    assert records[1]['status'] == ('completed' if case == 'both' else 'active')
    if case == 'other':
        assert reply == question
        return
    assert question not in reply and labels[0] not in reply
    if case in ('invalid', 'paused', 'both'):
        assert labels[1] not in reply
    else:
        assert labels[1] in reply
    if missing or case in ('legacy', 'shifted'):
        assert 'without confirmation' in reply and 'accepted' not in reply
    elif case == 'planner':
        assert 'Telegram ya aceptó' in reply and f'«{labels[1]}»\nPara cancelarlo' in reply
    elif case == 'both':
        assert 'Telegram already accepted 2 alerts' in reply and 'pending' not in reply
    elif case in ('review', 'dispatch', 'denied'):
        assert 'Telegram already accepted' in reply and 'name it' in reply
