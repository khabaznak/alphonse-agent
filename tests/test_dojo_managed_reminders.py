"""Test the Dojo observer with scripted choices and deliberately early synthetic due times."""
from datetime import datetime, timedelta, timezone
import json
import re

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProviderConfig
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo


@pytest.mark.parametrize('case', ['revision', 'retirement', 'create_only'])
def test_observer_distinguishes_replacement_retirement_and_creation_only(monkeypatch, case):
    class Provider:
        config = OpenAICodexProviderConfig()
        supports_image_input = False
        calls = 0

        def generate_json(self, request):
            if request.metadata.get('owner_reasoning_review') == 'schedule_scope':
                decision = dict(supported=True)
                if 'wording_ok' in request.output_schema['required']:
                    decision.update(wording_ok=True, minimum_delay_seconds=None)
            else:
                self.calls += 1
                decision = dict(kind='answer', text='Synthetic confirmation.', tool_id=None, arguments=None)
                if self.calls == 1:
                    self.version = re.search(r'"reminder_delegation"\s*:\s*\{[^{}]*"version"\s*:\s*"([0-9a-f]{32})"',
                                             request.prompt).group(1)
                    args = dict(request_quote=dojo.ROOM, reminder_grant=self.version,
                                run_at=(datetime.now(timezone.utc) + timedelta(seconds=4)).isoformat(),
                                reminder={'message': 'Test only what is still due and unpaused, sound or projector.'})
                    decision = dict(kind='tool', tool_id='native.scheduled_task', text=None, arguments=args)
                elif self.calls == 3 and case != 'create_only':
                    key = re.search(r'"scheduled_task_id"\s*:\s*"(scheduled_task_[a-f0-9]+)"', request.prompt).group(1)
                    args = dict(request_quote=dojo.FOLLOWUPS[case], reminder_grant=self.version,
                                operation='retire', scheduled_task_id=key)
                    if case == 'revision':
                        args.update(operation='revise', reminder={'message': 'Test projector.'},
                                    run_at=(datetime.now(timezone.utc) + timedelta(seconds=6)).isoformat())
                    decision = dict(kind='tool', tool_id='native.scheduled_task', text=None, arguments=args)
            return InferenceResult(json_value=decision, raw_response=json.dumps(decision),
                                   usage={'input_tokens': 1, 'output_tokens': 1})

    router = InferenceRouter(provider=Provider(), default_profile=ModelProfile('test', 'fixture', 'offline'))
    monkeypatch.setattr(dojo, 'build_inference_router_from_settings', lambda _: router)
    events = []
    result = dojo.run('offline', events.append, case=case, timeout=18)
    assert set(result['turn_timings']) == {'1', '2'}
    assert result['turn_timings']['1']['scope_review_seconds'] > 0
    reviewed_update = result['turn_timings']['2']['scope_review_seconds'] > 0
    assert reviewed_update == (case != 'create_only')
    decisions = [row for row in events if row['event'] == 'model_decision']
    assert sum(turn['router_seconds'] for turn in result['turn_timings'].values()) == pytest.approx(
        sum(row['router_seconds'] for row in decisions))
    assert not result['timed_out'], events
    assert result['worker_statuses'] == ['telegram_provider_accepted'] * 2
    assert result['original_send_suppressed'] == (case != 'create_only')
    assert len(result['changes']) == (0 if case == 'create_only' else 1)
    assert len(result['records']) == (2 if case == 'revision' else 1)
    if case == 'revision':
        assert result['changes'][0]['revised']
        assert result['delivered_saved_text_once']
        assert result['fake_telegram_sends'][-1]['text'] == 'Test projector.'
        # This deliberately shortened test must not be accepted as a minute of cooling.
        assert result['cooling_respected'] is False and not result['due_within_requested_window']
    elif case == 'retirement':
        assert len(result['fake_telegram_sends']) == 2
        assert datetime.fromisoformat(result['observed_until']) > datetime.fromisoformat(result['original_due'])
    else:
        assert result['delivered_saved_text_once']
