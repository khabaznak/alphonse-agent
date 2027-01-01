"""Scripted reviewer decisions through the private reminder path."""
from datetime import datetime, timedelta, timezone
import json
import re
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProviderConfig
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.intelligence.simple_loop.owner_reasoning_review import (
    ReasoningReviewUnavailable, review_owner_proposal,
)
from alphonse.agent_v2.core.intelligence.simple_loop.prerequisite import ActionRejected
from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo
from alphonse.agent_v2.owner_media import spoken_reply


def result(value):
    return InferenceResult(json_value=value, raw_response=json.dumps(value),
                           usage={'input_tokens': 100, 'output_tokens': 20})


def review_revision(verdict):
    atomic = Mock(steering_decision_stale=False)
    atomic.task = SimpleNamespace(task_id='t', user='owner', project_id='')
    atomic.settle_model.return_value.budget.usage.return_value = {'unknown_usage': False}
    router = Mock()
    router.generate_json.return_value = result(verdict)
    evidence = {'owner_time': {}, 'grant': {'manage': True},
                'proposed_action': {'operation': 'revise', 'reminder': {'message': 'Check A and B.'}}}
    try:
        return review_owner_proposal(atomic, router=router, decision={}, fingerprint='test',
                                     purpose='schedule_scope', instructions='Review', evidence=evidence,
                                     cancelled=lambda: False, now_ms=lambda: 1)
    finally:
        router.generate_json.assert_called_once()
        atomic.settle_model.assert_called_once()


@pytest.mark.parametrize('invalid', [
    {}, {'wording_ok': True}, {'minimum_delay_seconds': None},
    {'wording_ok': 1, 'minimum_delay_seconds': None},
    {'wording_ok': True, 'minimum_delay_seconds': False},
    {'wording_ok': True, 'minimum_delay_seconds': '60'},
])
def test_incomplete_or_malformed_review_cannot_approve_a_revision(invalid):
    with pytest.raises(ReasoningReviewUnavailable):
        review_revision({'supported': True, **invalid})


def test_rewording_feedback_does_not_override_a_scope_denial():
    review = {'wording_ok': False, 'minimum_delay_seconds': None}
    with pytest.raises(ActionRejected, match='owner_reminder_wording'):
        review_revision(dict(review, supported=True))
    assert review_revision(dict(review, supported=False)) is False


@pytest.mark.parametrize(('case', 'attempts'), [
    ('create_only', 1), ('manual', 1),
    ('create_only', 2), ('manual', 2), ('unchanged', 2),
])
def test_one_message_saved_and_delivered_with_one_review_per_attempt(monkeypatch, case, attempts):
    # Script both judgments. The real-model Dojo separately assesses whether
    # the reviewer spots a late condition without a scripted verdict.
    if case == 'unchanged':
        literal = 'Check the locks and lights.'
        monkeypatch.setitem(dojo.CASES, case, ('In one minute remind me with these exact words: ' + literal, 'UTC'))
        rejected, accepted = 'Check any remaining locks and lights.', literal
    else:
        if case == 'manual':
            monkeypatch.setitem(dojo.CASES, case, ('Remind me in one minute to check the locks and lights.', 'UTC'))
            condition = 'Only for items due now, excluding finished or paused work,'
            action = 'check the locks and lights.'
        else:
            condition = 'Solo para lo que toque ahora, sin lo terminado ni en pausa,'
            action = 'prueba el sonido y el proyector.'
        rejected = action.capitalize() + ' ' + condition[:-1] + '.'
        accepted = condition + '\n' + action

    class Provider:
        config = OpenAICodexProviderConfig()
        supports_image_input = False
        calls = 0
        reviews = 0
        progress_reviews = 0

        def generate_json(self, request):
            if request.metadata.get('owner_reasoning_review') == 'ordinary_content':
                evidence = json.loads(request.prompt.split('\n\n', 1)[1])
                return result(dict(supported=evidence['proposed_reply'] == 'Synthetic response.',
                                   owner_task=evidence['owner_request'], opening='Synthetic'))
            if request.metadata.get('owner_reasoning_review') == 'standalone_reply':
                evidence = json.loads(request.prompt.split('\n\n', 1)[1])
                assert set(evidence) == {'owner_request'}
                return result(dict(kind='answer', text='Synthetic response.'))
            if request.metadata.get('owner_reasoning_review') == 'reminder_declined':
                self.progress_reviews += 1
                evidence = json.loads(request.prompt.split('\n\n', 1)[1])
                return result(dict(supported=False, unrelated=True, claims_change=False,
                                   independent_request=evidence['owner_request'],
                                   reply_evidence=evidence['proposed_reply']))
            if request.metadata.get('owner_reasoning_review') == 'schedule_scope':
                self.reviews += 1
                evidence = json.loads(request.prompt.split('\n\n', 1)[1])
                message = evidence['proposed_action']['reminder']['message']
                assert not evidence['existing_commitments']
                assert 'wording_ok' in request.output_schema['required']
                assert 'verbatim match' in request.prompt and 'excludes paused work' in request.prompt
                assert 'before the full condition' in request.prompt
                review = dict(supported=True, minimum_delay_seconds=None, wording_ok=message == accepted)
                if case != 'create_only':
                    review['requested_cadence'] = 'once'
                return result(review)
            self.calls += 1
            if self.calls <= attempts:
                if self.calls == 1:
                    assert 'Start with a condition applying to each item independently' in request.prompt
                    assert 'Before any instruction or item name, explicitly exclude completed and paused work' in request.prompt
                    assert 'Then give the action and items in that same sentence' in request.prompt
                    assert 'Name each check as the unit of the opening condition' in request.prompt
                    self.args = dict(request_quote=dojo.CASES[case][0],
                                     run_at=(datetime.now(timezone.utc) + timedelta(seconds=4)).isoformat())
                    if case == 'create_only':
                        self.args['reminder_grant'] = re.search(
                            r'"reminder_delegation"\s*:\s*\{[^{}]*"version"\s*:\s*"([0-9a-f]{32})"',
                            request.prompt).group(1)
                else:
                    assert 'Correct the notification text' in request.prompt
                    assert 'full condition before any instruction' in request.prompt
                args = dict(self.args, reminder={'message': accepted if self.calls == attempts else rejected})
                return result(dict(kind='tool', tool_id='native.scheduled_task', text=None, arguments=args))
            return result(dict(kind='answer', text='Synthetic response.', tool_id=None, arguments=None))

    provider = Provider()
    router = InferenceRouter(provider=provider, default_profile=ModelProfile('test', 'fixture', 'offline'))
    monkeypatch.setattr(dojo, 'build_inference_router_from_settings', lambda _: router)
    events = []
    observed = dojo.run('offline', events.append, case=case, timeout=12)
    assert not observed['timed_out'] and observed['schedule_count'] == 1, events
    assert provider.reviews == attempts and not observed['changes']
    # Each proposal, the receipt-based answer and (for create_only) a separate progress update.
    assert provider.progress_reviews == int(case == 'create_only')
    assert provider.calls == attempts + (2 if case == 'create_only' else 1)
    assert observed['delivered_saved_text_once']
    alert, = [row['text'] for row in observed['fake_telegram_sends'] if row['text'] != 'Synthetic response.']
    assert alert == accepted
    if case != 'unchanged':
        assert alert.splitlines()[0] == condition
        spoken = spoken_reply(alert)
        assert spoken[:spoken.index(action)] == condition + '\n'
        assert spoken_reply(rejected).startswith(action.capitalize())
