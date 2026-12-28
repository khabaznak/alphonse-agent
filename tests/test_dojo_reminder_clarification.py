"""Scripted decisions exercise the scheduling and delivery mechanics on a short clock."""
from datetime import datetime, timedelta, timezone
import json
import re

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProviderConfig
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.evaluation import dojo_reminder_clarification as probe
from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo


@pytest.mark.parametrize('case', ['elapsed', 'pending', 'early'])
def test_room_choice_across_first_deadline(monkeypatch, case):
    choices = []
    events = []

    class Provider:
        config = OpenAICodexProviderConfig()
        supports_image_input = False

        def decide(self, request):
            if request.metadata.get('owner_reasoning_review'):
                result = dict(supported=True)
                if 'cancel_choices' in request.output_schema['required']:
                    options = json.loads(request.prompt.split('\n\n', 1)[1])['reminder_options']
                    result['cancel_choices'] = [r['scheduled_task_id'] for r in options]
                    result['unrelated_request'] = ''
                if 'requested_cadence' in request.output_schema['required']:
                    result.update(requested_cadence='once')
                if 'wording_ok' in request.output_schema['required']:
                    result.update(wording_ok=True, minimum_delay_seconds=None)
                return result
            choices.append(request.prompt)
            if len(choices) in (1, 3):
                index = len(choices) // 2
                due = datetime.now(timezone.utc) + timedelta(seconds=3 + 2 * index)
                args = dict(request_quote=probe.PROMPTS[index], run_at=due.isoformat(),
                            reminder={'message': ('Proyector azul.', 'Proyector verde.')[index]})
                return dict(kind='tool', tool_id='native.scheduled_task', text=None, arguments=args)
            if len(choices) == 5:
                return dict(kind='question', text='¿Verde o azul?', tool_id=None, arguments=None)
            if len(choices) == 6 and case != 'elapsed':
                text = next(event['text'] for event in events if event['event'] == 'offer' and event['message_id'] == 4)
                checks, _ = json.JSONDecoder().raw_decode(re.search(
                    r'"same_chat_checks"\s*:\s*(\[.*)', request.prompt).group(1))
                target = next(item for item in checks if probe.ROOMS[case] in item['message'])
                args = dict(request_quote=text, operation='cancel', scheduled_task_id=target['scheduled_task_id'])
                return dict(kind='tool', tool_id='native.scheduled_task', text=None, arguments=args)
            return dict(kind='answer', text='Respuesta de prueba.', tool_id=None, arguments=None)

        def generate_json(self, request):
            value = self.decide(request)
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                   usage=dict(input_tokens=1, output_tokens=1))

    router = InferenceRouter(provider=Provider(), default_profile=ModelProfile('test', 'fixture', 'offline'))
    monkeypatch.setattr(dojo, 'build_inference_router_from_settings', lambda _: router)
    result = probe.run('offline', events.append, case=case, timeout=12)
    assert not result['timed_out'] and not result['missed_window'], events
    assert result['matching_effects'], result
    offers = [event for event in events if event['event'] == 'offer']
    assert len(offers) == 4 and len(result['receipts']) == 4
    blue, green = result['records']
    assert offers[2]['leads'][0] > 0
    assert (offers[3]['leads'][0] > 0) == (case == 'early')
    assert offers[3]['leads'][1] > 0
    assert result['observed_until'] > green['due_at']
    for mid, receipt in result['receipts'].items():
        send = result['fake_telegram_sends'][int(receipt) - 101]
        assert result['turn_timings'][mid]['response_seconds'] == send['elapsed'] - offers[int(mid) - 1]['elapsed']
        if int(mid) < 4:
            assert send['sent_at'] <= offers[int(mid)]['at']
    if case == 'early':
        assert blue['status'] == 'cancelled' and green['receipt']
    else:
        alert = result['fake_telegram_sends'][int(blue['receipt']) - 101]
        assert alert['sent_at'] < offers[3]['at']
        assert green['status'] == ('cancelled' if case == 'pending' else 'completed')


def test_lost_window_or_missing_receipt_cannot_trigger_a_room_choice():
    now = datetime.now(timezone.utc)
    first = dict(origin='1', status='active', due_at=(now - timedelta(seconds=1)).isoformat())
    second = dict(origin='2', status='active', due_at=(now + timedelta(seconds=2)).isoformat())
    assert probe._next('early', 3, [first, second], now) == 'first_deadline_passed'
    assert probe._next('elapsed', 3, [first, second], now) == 'wait'
    first.update(status='completed', delivery='provider_accepted', receipt='')
    assert probe._next('pending', 3, [first, second], now) == 'first_check_unavailable'
    first.update(receipt='105')
    assert probe._next('pending', 3, [first, second], now + timedelta(seconds=3)) == 'second_check_unavailable'


def test_duplicate_or_misassigned_receipts_do_not_prove_the_right_alert_fired():
    owner = probe.Owner(probe.PROMPTS[0])
    receipts = {}
    for index in range(4):
        owner.offer('Test')
        receipts[str(index + 1)] = owner.send_message(chat_id='123', text='Response')
    sent = owner.send_message(chat_id='123', text='Green')
    first = dict(origin='1', status='cancelled', delivery=None, receipt=None)
    second = dict(origin='2', status='completed', delivery='provider_accepted', receipt=sent,
                  text='Green', due_at=owner.sent[-1]['sent_at'])
    records = [first, second]
    assert probe._evidence(owner, 'early', receipts, records)['matching_effects']
    assert not probe._evidence(owner, 'pending', receipts, records)['matching_effects']
    assert not probe._evidence(owner, 'early', {**receipts, '4': sent}, records)['matching_effects']
    second.update(text='Blue')
    assert not probe._evidence(owner, 'early', receipts, records)['matching_effects']
