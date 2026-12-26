"""One independent scope review, then either a verified receipt or another Planner decision."""
from datetime import datetime, timedelta, timezone
import json
from zoneinfo import ZoneInfo
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from test_owner_telegram_handoff import ready
from test_owner_reminder_management import _fixture, _review

from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProviderConfig
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.intelligence.simple_loop import owner_telegram_handoff
from alphonse.agent_v2.core.intelligence.simple_loop.owner_reasoning_review import (
    ReasoningReviewUnavailable, review_owner_proposal,
)
from alphonse.agent_v2.core.intelligence.simple_loop.prerequisite import ActionRejected
from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_create import (
    reminder_confirmation, telegram_reminder_arguments,
)
from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo


@pytest.mark.parametrize('case', ['simple', 'mixed', 'draft', 'refused', 'withdrawn', 'changed'])
def test_direct_save_only_uses_a_reviewed_confirmation(monkeypatch, case):
    zone = 'America/Mexico_City'
    goal = 'En cuatro segundos recuérdame revisar el horno.'
    if case == 'mixed':
        goal += ' ¿Cuánto es siete por ocho?'
    monkeypatch.setitem(dojo.CASES, 'explicit', (goal, zone))
    template = 'Guardé el aviso del horno para el {date} a las {time}.'
    message = 'Revisa el horno.'
    fallback = 'Guardé el aviso. Siete por ocho son 56.' if case == 'mixed' else 'Aviso guardado.'
    calls = []
    approved = case in {'simple', 'withdrawn', 'changed'}
    staged = []
    if case in {'withdrawn', 'changed'}:
        dispatch = owner_telegram_handoff.dispatch_telegram_reply
        def change_before_dispatch(checkpoint, context, **kwargs):
            with checkpoint.queue._connect() as conn:
                staged.append(conn.execute('SELECT text FROM v2_owner_telegram_replies WHERE message_id=?',
                                           (checkpoint.task.message_id,)).fetchone()[0])
                if case == 'withdrawn':
                    conn.execute("UPDATE v2_scheduled_tasks SET status='cancelled', next_run_at=NULL")
                else:
                    conn.execute("UPDATE v2_scheduled_tasks SET payload_json='{}'")
            return dispatch(checkpoint, context, **kwargs)
        monkeypatch.setattr(owner_telegram_handoff, 'dispatch_telegram_reply', change_before_dispatch)

    class Provider:
        config = OpenAICodexProviderConfig()
        supports_image_input = False

        def generate_json(self, request):
            calls.append(request.metadata.get('owner_reasoning_review') or 'plan')
            if len(calls) == 1:
                self.due = datetime.now(timezone.utc).replace(microsecond=0) + timedelta(seconds=5)
                local = self.due.astimezone(ZoneInfo(zone))
                self.reply = f'Guardé el aviso del horno para el {local:%Y-%m-%d} a las {local:%H:%M:%S}.'
                args = dict(request_quote=goal, run_at=self.due.isoformat(),
                            reminder=dict(message=message, confirmation=template if case != 'draft' else 'No placeholders'))
                value = dict(kind='tool', tool_id='native.scheduled_task', text=None, arguments=args)
            elif len(calls) == 2:
                evidence = json.loads(request.prompt.split('\n\n', 1)[1])
                value = dict(supported=True, requested_cadence='once', minimum_delay_seconds=4, wording_ok=True)
                if case != 'draft':
                    assert evidence['receipt_if_saved'] == self.reply
                    assert evidence['proposed_action'] == {
                        'request_quote': goal, 'run_at': self.due.isoformat(), 'reminder': {'message': message, 'confirmation': template}}
                    assert evidence['owner_request'] == goal and evidence['owner_timezone'] == zone
                    assert evidence['effective_cadence'] == 'once' and 'owner_time' in evidence
                    assert 'receipt_completes_request' in request.output_schema['required']
                    value.update(receipt_completes_request=approved)
                else:
                    assert 'receipt_if_saved' not in evidence
            else:
                assert message in request.prompt
                value = dict(kind='answer', text=fallback, tool_id=None, arguments=None)
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    provider = Provider()
    router = InferenceRouter(provider=provider, default_profile=ModelProfile('test', 'fixture', 'offline'))
    monkeypatch.setattr(dojo, 'build_inference_router_from_settings', lambda _: router)
    events = []
    observed = dojo.run('offline', events.append, case='explicit', timeout=9)
    assert observed['schedule_count'] == 1, events
    assert calls == ['plan', 'schedule_scope'] + ([] if approved else ['plan'])
    if case in {'withdrawn', 'changed'}:
        assert staged == [provider.reply]
        assert not any(item['text'] in {provider.reply, message} for item in observed['fake_telegram_sends'])
        return
    assert not observed['timed_out']
    assert observed['delivered_saved_text_once']
    assert json.loads(observed['records'][0]['payload_json']) == {'message': message}
    assert [item['text'] for item in observed['fake_telegram_sends']] == [
        provider.reply if case == 'simple' else fallback, message]


@pytest.mark.parametrize('invalid', [False, 2, [], 'x' * 301])
def test_optional_text_never_relaxes_argument_shape(invalid):
    with pytest.raises(ValueError):
        telegram_reminder_arguments({'reminder': {'message': 'Check', 'confirmation': invalid}}, optional_draft=True)
    with pytest.raises(ValueError):
        telegram_reminder_arguments({'reminder': {'message': 'Check', 'another': invalid}}, optional_draft=True)


def test_delegated_reminder_must_continue_after_save():
    args = {'reminder_grant': 'a' * 32,
            'reminder': {'message': 'Check', 'confirmation': 'Saved for {date} at {time}'}}
    assert reminder_confirmation(args, '2026-02-01T16:20:00Z', 'UTC') is None


@pytest.mark.parametrize('draft', ['Guardé el aviso para {date} a las {time}.', 'No time'])
def test_revision_never_stores_a_conversational_draft_as_an_alert(ready, draft):
    atomic, store, _, _, args = _fixture(ready)
    args['reminder']['confirmation'] = draft
    state, _, effect = atomic.manage_owner_reminder(**_review(atomic, store, args))
    assert state.status == 'running'
    assert store.get_task(effect['replacement_id']).payload == {'message': 'Test sound'}


@pytest.mark.parametrize('invalid', ['denied', 'cadence', 'delay', 'wording', 'malformed'])
def test_confirmation_cannot_override_scope_review(invalid):
    verdict = dict(supported=True, requested_cadence='once', minimum_delay_seconds=60,
                   wording_ok=True, receipt_completes_request=True)
    verdict.update({'denied': {'supported': False}, 'cadence': {'requested_cadence': 'daily'},
                    'delay': {'minimum_delay_seconds': 61}, 'wording': {'wording_ok': False},
                    'malformed': {'receipt_completes_request': 1}}[invalid])
    atomic = Mock(steering_decision_stale=False)
    atomic.task = SimpleNamespace(task_id='check', user='owner', project_id='')
    atomic.settle_model.return_value.budget.usage.return_value = {'unknown_usage': False}
    router = Mock()
    router.generate_json.return_value = InferenceResult(json_value=verdict, raw_response=json.dumps(verdict),
                                                        usage={'input_tokens': 100, 'output_tokens': 10})
    def review():
        return review_owner_proposal(atomic, router=router, decision={}, fingerprint='test',
            purpose='schedule_scope', instructions='Review',
            evidence={'effective_cadence': 'once', 'owner_time': {'proposed_delay_seconds': 60},
                      'proposed_action': {'reminder': {'message': 'Check the oven'}},
                      'receipt_if_saved': 'Oven check saved for 2026-12-26 at 10:20:15.'},
            cancelled=lambda: False, now_ms=lambda: 1)
    if invalid == 'denied':
        assert review() is False
    else:
        with pytest.raises(ReasoningReviewUnavailable if invalid == 'malformed' else ActionRejected):
            review()
