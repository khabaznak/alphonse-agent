"""Offline capacity checks, with no provider account or vocabulary download."""
from types import SimpleNamespace
import json

import pytest

from alphonse.agent_v2.core.inference import model_context
from alphonse.agent_v2.core.inference.model_context import ModelContext
from alphonse.agent_v2.core.inference.models import ModelContextRejected, ModelProfile
from alphonse.agent_v2.core.inference.openai_codex import _raise_terminal_rejection
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.intelligence.simple_loop.router_candidate_chooser import RouterCandidateChooser
from alphonse.agent_v2.core.intelligence.task_state import TaskState
from alphonse.agent_v2.inference_settings import InferenceSettingsRecord, build_inference_router_from_settings


def test_capacity_bound_to_active_profile_not_catalog_maximum(tmp_path, monkeypatch):
    path = tmp_path / 'catalog.json'
    monkeypatch.setenv('ALPHONSE_V2_CODEX_MODELS_CACHE_PATH', str(path))
    monkeypatch.setattr(model_context, '_offline_encoding', lambda: None)
    path.write_text(json.dumps({'models': [
        {'slug': 'small', 'context_window': 10_000},
        {'slug': 'selected', 'context_window': 500_000, 'max_context_window': 872_000,
         'effective_context_window_percent': 95}]}))
    def resolve(name):
        return build_inference_router_from_settings(InferenceSettingsRecord(model_id=name))
    router = resolve('selected')
    small = ModelContext.for_router(resolve('small'))
    assert small.input_tokens + small.output_tokens == 10_000
    assert ModelContext.for_router(resolve('other')).window_tokens is None
    path.write_text('invalid')
    old = ModelContext.for_router(router)
    assert old.input_tokens + old.output_tokens == 475_000
    assert ModelContext.for_router(resolve('selected')).window_tokens is None


@pytest.mark.parametrize('metadata', [
    {'context_window': True}, {'context_window': -1}, {'context_window': '500000'},
    {'context_window': 50000, 'effective_context_window_percent': 101},
    {'context_window': 50000, 'max_context_window': 40000},
])
def test_invalid_window_never_invents_capacity(metadata):
    ctx = ModelContext.for_router(SimpleNamespace(default_profile=ModelProfile('test','model','id',metadata=metadata)))
    assert ctx.window_tokens is None
    assert ctx.fits('á' * 40000)


def test_token_preflight_includes_schema_and_multibyte_source():
    class UnicodeCounter:
        def encode_ordinary(self, text):
            return list(text)
    ctx = ModelContext(120_000, UnicodeCounter())
    router = InferenceRouter(provider=object(), default_profile=ModelProfile('test', 'model', 'id'))
    def prepare():
        chooser = RouterCandidateChooser(router=router, task=TaskState(task_id='t', user='owner'),
                                         tools=(), capacity=ctx)
        return chooser.prepare('桜' * 40_000, ctx.output_tokens)
    assert callable(prepare())
    assert 40_000 < ctx.request_tokens < 120_000
    ctx.window_tokens = ctx.request_tokens + ctx.output_tokens
    assert callable(prepare())
    ctx.window_tokens -= 1
    with pytest.raises(ValueError, match='input_exceeds_reservation'):
        prepare()
    assert ctx.measure('桜', {'type': 'string'}) == 1 + len(json.dumps({'type': 'string'}))


def test_offline_fallback_does_not_fetch_missing_or_corrupt_vocabulary(tmp_path, monkeypatch):
    monkeypatch.setenv('TIKTOKEN_CACHE_DIR', str(tmp_path))
    assert model_context._offline_encoding.__wrapped__() is None
    (tmp_path / model_context.sha1(model_context._VOCAB.encode()).hexdigest()).write_bytes(b'corrupt')
    assert model_context._offline_encoding.__wrapped__() is None
    assert ModelContext(100).count('桜') == 3


def test_provider_refusal_requires_terminal_code_and_preserves_unknown_usage():
    event = dict(type='turn.failed', error={'code': 'context_length_exceeded', 'message': 'sensitive'})
    with pytest.raises(ModelContextRejected) as caught:
        _raise_terminal_rejection(json.dumps(event))
    assert caught.value.usage == {} and 'sensitive' not in str(caught.value)
    event['usage'] = {'input_tokens': 33, 'output_tokens': 0, 'other': 'private'}
    with pytest.raises(ModelContextRejected) as caught:
        _raise_terminal_rejection(json.dumps(event))
    assert caught.value.usage == {'input_tokens': 33, 'output_tokens': 0}
    _raise_terminal_rejection(json.dumps({'type': 'turn.completed'}) + '\n' + json.dumps(event))
    _raise_terminal_rejection(json.dumps({'type': 'turn.failed', 'error': {'message': 'context_length_exceeded'}}))


@pytest.mark.parametrize('usage', [{}, {'input_tokens': 71, 'output_tokens': 0}])
def test_refused_review_preserves_known_usage(usage):
    from unittest.mock import Mock
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_reasoning_review import (
        ReviewContextExceeded, review_owner_proposal,
    )
    atomic = Mock(steering_decision_stale=False)
    atomic.task = SimpleNamespace(task_id='test', user='owner', project_id='')
    router = Mock()
    router.generate_json.side_effect = ModelContextRejected(usage)
    with pytest.raises(ReviewContextExceeded):
        review_owner_proposal(atomic, router=router, decision={}, fingerprint='test', purpose='schedule_scope',
                              instructions='Check', evidence={}, cancelled=lambda: False, now_ms=lambda: 1)
    settled = atomic.settle_model.call_args.kwargs
    assert settled['outcome'] == 'failure'
    assert all(settled[key] == usage.get(key) for key in ('input_tokens', 'output_tokens'))


@pytest.mark.parametrize('usage', [{}, {'input_tokens': 71, 'output_tokens': 0}])
def test_private_batch_keeps_room_for_normal_decision_and_settles_refusal(monkeypatch, usage):
    from unittest.mock import Mock
    from alphonse.agent_v2.core.intelligence.simple_loop import owner_gmail_search as gmail
    from alphonse.agent_v2.core.intelligence.simple_loop.task_budget import BudgetLimits, TaskBudget

    monkeypatch.setattr(gmail, '_gmail_model_evidence', lambda *args, **kwargs: {})
    chooser = Mock(capacity=ModelContext(475000, request_tokens=3000, decision_tokens=9000))
    chooser.prepare.return_value.side_effect = ModelContextRejected(usage)
    atomic = Mock(steering_decision_stale=False)
    atomic.steering_context.return_value = []
    def check(available_input, available_output):
        final = dict(actions=0, model_calls=1, input_tokens=16384, output_tokens=2048)
        limits = BudgetLimits(dict(actions=None, model_calls=3, input_tokens=available_input + 16384,
                                   output_tokens=available_output + 2048), final, None, 0)
        atomic.load.return_value = [SimpleNamespace(budget=TaskBudget(limits, started_at_ms=0))]
        return gmail.review_gmail_batch(chooser, atomic, arguments={}, messages=[], guard=lambda: None,
                                        deadline=None, now_ms=lambda: 1)
    normal = chooser.capacity.output_tokens
    assert check(12000, normal + 2047) == (None, 'gmail_summary_budget')
    assert check(11999, normal + 2048) == (None, 'gmail_summary_budget')
    atomic.reserve_gmail_batch_model.assert_not_called()
    assert check(12000, normal + 2048) == (None, 'gmail_provider_context_limit')
    assert atomic.reserve_gmail_batch_model.call_args.kwargs['amounts']['input_tokens'] == 3000
    settled = atomic.settle_gmail_batch_model.call_args.kwargs
    assert settled['outcome'] == 'failure'
    assert all(settled[key] == usage.get(key) for key in ('input_tokens', 'output_tokens'))


def test_rereading_first_page_does_not_undo_a_full_receipt():
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_conversation_coverage import conversation_coverage_gaps
    from alphonse.agent_v2.core.tools.registry.native.memory import READ_MEMORY_SOURCE_TOOL_ID
    state = SimpleNamespace(evidence_sources=['first', 'expansion'], actor='owner')
    bindings = {key: dict(tool_id=READ_MEMORY_SOURCE_TOOL_ID, actor='owner', arguments=dict(source_id='plan'),
                          conversation_window=dict(scope='message', start=0, end=end, total=9000))
                for key, end in [('first', 9000), ('expansion', 80)]}
    assert conversation_coverage_gaps(bindings, state) == {}
    state.evidence_sources = ['expansion']
    assert conversation_coverage_gaps(bindings, state)['expansion']['checked'] == 80


@pytest.mark.parametrize('requested,effective', [('once', 'daily'), ('other_or_unclear', 'daily'),
                                                  ('other_or_unclear', 'once')])
def test_cadence_gate_rejects_broadening_and_ambiguity(requested, effective):
    from unittest.mock import Mock
    from alphonse.agent_v2.core.inference.models import InferenceResult
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_reasoning_review import review_owner_proposal
    from alphonse.agent_v2.core.intelligence.simple_loop.prerequisite import ActionRejected

    atomic = Mock(steering_decision_stale=False)
    atomic.task = SimpleNamespace(task_id='t', user='owner', project_id='')
    atomic.settle_model.return_value.budget.usage.return_value = {'unknown_usage': False}
    router = Mock()
    router.generate_json.return_value = InferenceResult(
        json_value={'requested_cadence': requested, 'supported': True},
        usage={'input_tokens': 111, 'output_tokens': 19})
    with pytest.raises(ActionRejected, match='owner_schedule_cadence_mismatch'):
        review_owner_proposal(atomic, router=router, decision={}, fingerprint='test', purpose='schedule_scope',
                              instructions='Check', evidence={'effective_cadence': effective},
                              cancelled=lambda: False, now_ms=lambda: 1)
    atomic.settle_model.assert_called_once()
