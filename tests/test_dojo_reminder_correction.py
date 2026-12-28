"""Rehearse changing a target while review is underway on the private Telegram worker."""
from datetime import datetime, timedelta, timezone
import json
import re

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProviderConfig
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.intelligence.simple_loop.prerequisite import REJECTION_FEEDBACK
from alphonse.agent_v2.evaluation import dojo_reminder_correction as probe
from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo


@pytest.mark.parametrize('case,arrival,control',
    [(case, phase, None) for case in probe.CASES for phase in ('review', 'planner')
     if case not in ('reversal', 'triple') or phase == 'review']
    + [('triple', 'review', fault) for fault in ('timeout', 'missing_usage')]
    + [('reversal', 'review', option)
       for option in ('question', 'repeat', 'unverified', 'changed_successor', 'missing_hold')])
def test_correction_during_review(monkeypatch, case, arrival, control):
    from alphonse.agent_v2.core.intelligence.simple_loop import owner_schedule_cancel
    interruption = control in ('timeout', 'missing_usage')
    extra_reply = control and not interruption
    question = control in ('question', 'repeat', 'unverified')
    if question:
        mixed = probe.SWITCH + ' ¿Cuánto es cinco por siete?'
        monkeypatch.setattr(probe, 'SWITCH', mixed)
        monkeypatch.setitem(probe.CASES, case, (mixed, *probe.CASES[case][1:]))
        if control == 'repeat':
            monkeypatch.setattr(probe, 'REVERSE', probe.REVERSE + ' Please repeat the answer to the math question.')
        if control == 'unverified':
            original = owner_schedule_cancel.overlapping_hold_locked

            def corrupt_receipt(conn, task):
                prior = original(conn, task)
                if task.goal != probe.REVERSE:
                    return prior
                conn.execute('SAVEPOINT damaged_reply')
                try:
                    assert conn.execute("""UPDATE v2_owner_telegram_replies SET reply_provider_message_id='other'
                        WHERE message_id=? AND provider_message_id='4'""", (prior,)).rowcount == 1
                    return original(conn, task)
                finally:
                    conn.execute('ROLLBACK TO damaged_reply')
                    conn.execute('RELEASE damaged_reply')

            monkeypatch.setattr(owner_schedule_cancel, 'overlapping_hold_locked', corrupt_receipt)
    if control in ('changed_successor', 'missing_hold'):
        original = owner_schedule_cancel.overlapping_hold_locked
        attempts = []

        def interfere(conn, task):
            hold = original(conn, task)
            if task.goal == probe.SWITCH:
                attempts.append(hold)
                if control == 'missing_hold':
                    return None
                if len(attempts) == 2:
                    # Mutate only inside the close transaction. Rejecting the
                    # changed successor must roll this back along with closure.
                    assert conn.execute("UPDATE v2_inbound_messages SET prompt='changed' WHERE prompt=?",
                                        (probe.REVERSE,)).rowcount == 1
            return hold

        monkeypatch.setattr(owner_schedule_cancel, 'overlapping_hold_locked', interfere)
    choices = []
    reviews = []
    events = []
    prompts = probe.REVERSAL_PROMPTS if case in ('reversal', 'triple') else probe.PROMPTS
    cancellations = {5: ('azul', probe.CANCEL)}
    if case in ('switch', 'reversal', 'triple'):
        cancellations[7] = ('verde', probe.SWITCH)
    if case in ('reversal', 'triple'):
        cancellations[9 if extra_reply else 8] = ('azul', probe.REVERSE)
    if case == 'triple':
        cancellations[9] = ('verde', probe.FINAL)

    class Provider:
        config = OpenAICodexProviderConfig()
        supports_image_input = False

        def decide(self, request):
            review = request.metadata.get('owner_reasoning_review')
            if review:
                evidence = json.loads(request.prompt.split('\n\n', 1)[1])
                reviews.append((review, evidence))
                result = dict(supported=review != 'cancel_current' or case == 'unrelated')
                if 'still_current' in request.output_schema['required']:
                    result.update(still_current=case == 'unrelated')
                if 'superseded_only' in request.output_schema['required']:
                    result.update(superseded_only=not question)
                if 'requested_cadence' in request.output_schema['required']:
                    result.update(requested_cadence='once')
                if 'wording_ok' in request.output_schema['required']:
                    result.update(wording_ok=True, minimum_delay_seconds=None)
                return result
            choices.append(request.prompt)
            if len(choices) in (1, 3):
                index = len(choices) // 2
                due = datetime.now(timezone.utc) + timedelta(seconds=4 + 2 * index)
                args = dict(request_quote=prompts[index], run_at=due.isoformat(),
                            reminder={'message': ('Proyector azul.', 'Proyector verde.')[index]})
            elif len(choices) in cancellations:
                room, quote = cancellations[len(choices)]
                checks, _ = json.JSONDecoder().raw_decode(re.search(
                    r'"same_chat_checks"\s*:\s*(\[.*)', request.prompt).group(1))
                target = next(item for item in checks if room in item['message'])
                args = dict(request_quote=quote, operation='cancel', scheduled_task_id=target['scheduled_task_id'])
            else:
                if question and len(choices) == 8:
                    return dict(kind='answer', text='No cancelé el de la sala verde. Son 35.',
                                tool_id=None, arguments=None)
                if control == 'repeat' and len(choices) == 10:
                    return dict(kind='answer', text='Cancelé el de la sala azul. Son 35.',
                                tool_id=None, arguments=None)
                return dict(kind='answer', text='Respuesta de prueba.', tool_id=None, arguments=None)
            return dict(kind='tool', tool_id='native.scheduled_task', text=None, arguments=args)

        def generate_json(self, request):
            value = self.decide(request)
            if interruption and 'reply_language' in request.output_schema.get('properties', {}):
                value['reply_language'] = 'es-MX'
            if interruption and len(choices) == 8 and not request.metadata.get('owner_reasoning_review'):
                # Turn 4 was superseded. Turn 5 cannot establish its own language.
                if control == 'timeout':
                    raise ValueError('openai_codex_timeout')
                return InferenceResult(json_value=value, raw_response=json.dumps(value), usage={})
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                   usage=dict(input_tokens=1, output_tokens=1))

    router = InferenceRouter(provider=Provider(), default_profile=ModelProfile('test', 'fixture', 'offline'))
    monkeypatch.setattr(dojo, 'build_inference_router_from_settings', lambda _: router)
    result = probe.run('offline', events.append, case=case, arrival=arrival, timeout=11)
    assert not result['timed_out'] and not result['missed_window'], events
    assert result['matching_effects'], result
    assert result['cancellations'] == probe.CASES[case][2]
    assert result['observed_until'] > result['records'][1]['due_at']
    assert all(row['verified'] for row in result['records'])
    assert len(result['receipts']) == (5 if control else 4)
    omitted = set() if extra_reply else {'reversal': {'4'}, 'triple': {'4', '5'}}.get(case, set())
    if interruption:
        omitted = {'4'}
        assert result['fake_telegram_sends'][3]['text'] == 'No pude terminar esta solicitud ni confirmar el resultado.'
    assert set(result['superseded']) == omitted
    if question:
        assert '35' in result['fake_telegram_sends'][3]['text']
        assert ('Son 35.' in result['fake_telegram_sends'][4]['text']) == (control == 'repeat')
        quoted = '"earlier_reply": "No cancelé el de la sala verde. Son 35."'
        assert all(quoted not in prompt for prompt in choices[:-1])
        assert all('Son 35.' not in str(evidence) for _, evidence in reviews)
        assert (quoted in choices[-1]) == (control != 'unverified')
        assert probe.REVERSE in choices[-1]
        if control != 'unverified':
            assert 'unless the owner asks again' in choices[-1]
    if control == 'changed_successor':
        assert len(attempts) == 2 and all(attempts)
    assert all(entry['hold'] == '3' for entry in result['superseded'].values())
    released, = [event for event in events if event['event'] == arrival + '_released']
    assert released['received_at'] <= released['at']
    assert released['at'] < result['fake_telegram_sends'][2]['sent_at']
    assert reviews[2][0] == 'schedule_scope'
    vetoes = [row for kind, row in reviews if kind == 'cancel_current']
    if arrival == 'planner':
        assert not vetoes
        assert reviews[2][1]['subsequent_messages'] == [probe.CASES[case][0]]
    else:
        assert probe.CASES[case][0] not in str(reviews[2][1])
        veto, = vetoes
        assert veto['subsequent_messages'] == [probe.CASES[case][0]]
        assert veto['owner_request'] == probe.CANCEL
        assert veto['target'][0]['id'] == result['records'][0]['id']
    assert probe.CASES[case][0] not in choices[5]
    held = REJECTION_FEEDBACK['owner_cancel_new_input']
    if case != 'unrelated':
        assert held in choices[5]
        assert 'No predictions' in held and 'Avoid repeating the explanation' in held
    if case in ('reversal', 'triple'):
        reverse, = [event for event in events if event['event'] == 'veto_released']
        assert released['at'] < reverse['received_at'] <= reverse['at'] < result['fake_telegram_sends'][2]['sent_at']
        assert reviews[4][1]['owner_request'] == probe.SWITCH
        assert reviews[4][1]['subsequent_messages'] == [probe.REVERSE]
        assert bool(reviews[4][1].get('hold_already_sent')) == (control != 'missing_hold')
        assert (held in choices[7]) == bool(extra_reply)
        if not interruption:
            assert reviews[5][1]['owner_request'] == probe.REVERSE
    if case == 'reversal':
        assert 'subsequent_messages' not in reviews[5][1]
    if case == 'triple':
        combined, = [event for event in events if event['event'] == 'combined_released']
        assert combined['message_id'] == '6'
        assert reverse['at'] < combined['received_at'] <= combined['at'] < result['fake_telegram_sends'][3]['sent_at']
        assert result['final_correction_received_at'] == combined['received_at']
        if not interruption:
            assert reviews[5][1]['subsequent_messages'] == [probe.FINAL]
            assert reviews[5][1]['hold_already_sent'] and held not in choices[8]
        assert reviews[-1][1]['owner_request'] == probe.FINAL
        assert 'subsequent_messages' not in reviews[-1][1]
    commits = [r for r in result['commit_observations'] if r['operation'] == 'cancel']
    assert len(commits) == len(result['cancellations'])
    for (mid, _), commit in zip(result['cancellations'], commits):
        offset = result['offer_offsets'][mid]
        assert 0 < commit['elapsed'] - offset <= result['turn_timings'][mid]['response_seconds']
