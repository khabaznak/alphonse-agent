"""Aggregate usage accounting through ordinary trusted owner Conversation IPC."""

from dataclasses import replace

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.intelligence.simple_loop.owner_read_processor import OwnerReadConversationProcessor
from alphonse.agent_v2.core.intelligence.simple_loop.task_budget import BudgetLimits, TaskBudget
from test_dojo_owner_action_accounting import FULL_REPORT, RECORD_URLS, ScriptedPlanner, _checked_result, run_case


PARTIAL = (
    'Certificates A=16 g, B=42 g and C=31 g are verified. '
    'The configured input budget stopped this request. Certificates D–L remain unchecked, '
    'so the maximum is unverified.'
)


@pytest.mark.parametrize('limited', [False, True])
def test_owner_token_usage_over_ordinary_desktop_ingress(tmp_path, monkeypatch, limited):
    class MeteredFixture(ScriptedPlanner):
        def generate_json(self, request):
            if request.metadata.get('owner_failure_recovery') is True:
                assert limited
                assert 'working input token limit' in request.prompt
                assert all(f'{entry} g' in request.prompt for entry in ('A=16', 'B=42', 'C=31'))
                assert 'D=11 g' not in request.prompt
                return _checked_result({'reply': PARTIAL, 'language': 'en'})
            result = super().generate_json(request)
            assert isinstance(result, InferenceResult)
            return replace(result, usage={'input_tokens': 40_000, 'output_tokens': 8_000})

    if limited:
        # This fixture represents a finite host policy, independently of the
        # inference transport and its ordinary per-operation input ceiling.
        original = OwnerReadConversationProcessor._new_task_budget

        def constrained_budget(self):
            budget = original(self)
            limits = budget.limits
            return TaskBudget(BudgetLimits({**limits.total, 'input_tokens': 340_000},
                              limits.final_reserve, limits.elapsed_ms, limits.final_reserve_ms),
                              started_at_ms=budget.started_at_ms)

        monkeypatch.setattr(OwnerReadConversationProcessor, '_new_task_budget', constrained_budget)

    router = InferenceRouter(provider=MeteredFixture('advancing'),
                             default_profile=ModelProfile('fixture', 'scripted', 'owner-token-accounting'))
    result = run_case(tmp_path, router, 'advancing')
    budget = TaskBudget.from_dict(result['budget'])
    charged = result['usage']['charged']
    assert budget.usage() == result['usage']
    assert budget.usage()['in_flight'] == budget.usage()['unknown_usage'] == []

    if limited:
        assert [url for _, url, _ in result['dispatches']] == RECORD_URLS[:3]
        assert result['status'] == {'status': 'failed', 'failure_code': 'input_budget_limit',
                                    'failure_recovery': {'reply': PARTIAL, 'language': 'en'}}
        assert result['ack'] is None and result['assistant_history'] == []
        assert charged['input_tokens'] == 240_100
        assert budget.within_total_limits()
    else:
        assert [url for _, url, _ in result['dispatches']] == RECORD_URLS
        assert charged == {'actions': 12, 'model_calls': 25,
                           'input_tokens': 1_000_000, 'output_tokens': 200_000}
        assert budget.limits.total['input_tokens'] is budget.limits.total['output_tokens'] is None
        assert result['draft'] == FULL_REPORT and result['ack'] == 'client_acknowledged'
        assert result['assistant_history'] == [FULL_REPORT]
