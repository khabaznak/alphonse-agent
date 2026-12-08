"""Aggregate usage accounting through ordinary trusted owner Conversation IPC."""

from dataclasses import replace
import json

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.intelligence.simple_loop.owner_read_processor import OwnerReadConversationProcessor
from alphonse.agent_v2.core.intelligence.simple_loop.task_budget import BudgetLimits, TaskBudget
from test_owner_gmail import f  # noqa: F401
from test_dojo_owner_action_accounting import GOAL, FULL_REPORT, RECORD_URLS, ScriptedPlanner, _checked_result, run_case


PARTIAL = (
    'Certificates A=16 g, B=42 g and C=31 g are verified. '
    'The configured input budget stopped this request. Certificates D–L remain unchecked, '
    'so the maximum is unverified.'
)


@pytest.mark.parametrize('mode', ['unlimited', 'finite', 'wrong_language', 'invalid', 'model_unavailable'])
def test_owner_token_usage_over_ordinary_desktop_ingress(tmp_path, monkeypatch, mode):
    limited = mode != 'unlimited'
    chosen_language = []
    copy_calls = []

    class MeteredFixture(ScriptedPlanner):
        def generate_json(self, request):
            if request.metadata.get('owner_failure_recovery') is True:
                assert limited
                assert list(request.output_schema['properties']) == ['language', 'reply']
                assert request.output_schema['properties']['language']['enum'] == ['en']
                assert request.prompt.index(json.dumps(GOAL)) < request.prompt.index('"recorded_observations"')
                assert 'working input token limit' in request.prompt
                assert all(f'{entry} g' in request.prompt for entry in ('A=16', 'B=42', 'C=31'))
                assert 'D=11 g' not in request.prompt
                copy_calls.append(request)
                if mode == 'model_unavailable':
                    raise ValueError('private synthetic provider diagnostic')
                language = 'es' if mode == 'wrong_language' else 'en'
                reply = {'reply': PARTIAL, 'language': language} if mode != 'invalid' else {'reply': PARTIAL}
                return _checked_result(reply)
            result = super().generate_json(request)
            assert isinstance(result, InferenceResult)
            if 'reply_language' in request.output_schema['properties']:
                assert limited and not chosen_language
                chosen_language.append('en')
                result = _checked_result({**result.json_value, 'reply_language': 'en'})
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
    result = run_case(tmp_path, router, 'advancing', refresh_owner_history=limited)
    budget = TaskBudget.from_dict(result['budget'])
    charged = result['usage']['charged']
    assert budget.usage() == result['usage']
    assert budget.usage()['in_flight'] == []

    if limited:
        assert [url for _, url, _ in result['dispatches']] == RECORD_URLS[:3]
        assert result['status']['status'] == 'failed'
        assert result['status']['failure_code'] == 'input_budget_limit'
        recovery = result['status']['failure_recovery']
        if mode == 'finite':
            assert recovery == {'reply': PARTIAL, 'language': 'en'}
        else:
            assert recovery['kind'] == 'partial' and recovery['interruption'] == 'input_budget_limit'
            assert recovery['scope_unverified'] is True and recovery['open_checks'] == 1
            assert recovery['next_action'] is None and recovery['language'] == 'en'
            assert recovery['rows'] == [
                {'source': 'web', 'status': 'confirmed', 'hostname': 'example.test',
                 'excerpt': f'Official displayed certificate: kit {finding} g.'}
                for finding in ('A=16', 'B=42', 'C=31')
            ]
            assert 'D=11 g' not in str(recovery) and '/pantry/record' not in str(recovery)
        [original] = result['checked_history']
        assert original['content'] == GOAL
        assert original['failure_code'] == 'input_budget_limit' and original['failure_recovery'] == recovery
        assert chosen_language == ['en'] and len(copy_calls) == 1
        assert result['ack'] is None and result['assistant_history'] == []
        if mode == 'model_unavailable':
            assert charged['input_tokens'] == 240_000 + 16_384
            assert budget.usage()['unknown_usage']
        else:
            assert charged['input_tokens'] == 240_100
            assert budget.usage()['unknown_usage'] == []
            assert budget.within_total_limits()
    else:
        assert not chosen_language
        assert [url for _, url, _ in result['dispatches']] == RECORD_URLS
        assert charged == {'actions': 12, 'model_calls': 25,
                           'input_tokens': 1_000_000, 'output_tokens': 200_000}
        assert budget.limits.total['input_tokens'] is budget.limits.total['output_tokens'] is None
        assert result['draft'] == FULL_REPORT and result['ack'] == 'client_acknowledged'
        assert result['assistant_history'] == [FULL_REPORT]

def test_reported_provider_quota_preserves_verified_owner_progress(f):
    from tempfile import TemporaryDirectory
    from pathlib import Path

    from alphonse.agent_v2.core.intelligence.simple_loop.owner_integration_inventory import INVENTORY_TOOL_ID
    from alphonse.agent_v2.core.intelligence.simple_loop.study import REVISE_CHECKS_TOOL_ID
    from test_owner_calendar import calendar_worker, worker_status

    f.store.upsert(integration_id='synthetic-integration', provider_key='synthetic-integration',
                   display_name='Disposable integration', config={}, secrets={'private': 'quota-fixture-canary'}, enabled=True)
    calls = []

    class FixtureProvider:
        supports_image_input = False

        def generate_json(self, request):
            calls.append(request)
            if len(calls) == 1:
                return _checked_result({'kind': 'tool', 'tool_id': INVENTORY_TOOL_ID, 'arguments': {}, 'text': None})
            if len(calls) == 2:
                return _checked_result({'kind': 'tool', 'tool_id': REVISE_CHECKS_TOOL_ID,
                    'arguments': {'checks': ['Check whether the public status endpoint is reachable.']}, 'text': None})
            raise ValueError('openai_codex_usage_quota')

    with TemporaryDirectory(dir='/private/tmp', prefix='x319-quota-') as directory:
        root = Path(directory)
        with calendar_worker(f, root, None, FixtureProvider(), socket=True) as (daemon, _, _, client):
            message_id = client.request('experimental_owner_ingress',
                prompt='List the enabled integrations and check the public status endpoint.')['message_id']
            assert worker_status(lambda: daemon.owner_message_status(message_id), timeout=12) == 'failed'
            result = client.request('experimental_owner_status', message_id=message_id)
            assert result['failure_code'] == 'model_provider_quota'
            report = result['failure_recovery']
            assert report['interruption'] == 'model_provider_quota'
            assert {'source': 'inventory', 'status': 'configured', 'provider': 'synthetic-integration',
                    'count': 1} in report['rows']
            assert report['open_checks'] == 1
            assert 'quota-fixture-canary' not in str(report)
            assert len(calls) == 3
        with calendar_worker(f, root, None, FixtureProvider(), socket=True) as (_, _, _, client):
            history = client.request('desktop_conversation_history', user='owner', include_private_cards=True)['messages']
            [original] = [message for message in history if message['id'] == message_id]
            assert original['failure_recovery'] == report
            assert len(calls) == 3


def test_structured_provider_quota_at_opening_survives_authenticated_history(f, monkeypatch):
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace

    from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProvider
    from test_owner_calendar import calendar_worker, worker_status

    commands = []

    def fake_run(command, **_options):
        if command[-2:] == ['login', 'status']:
            return SimpleNamespace(returncode=0, stdout='Logged in using ChatGPT', stderr='')
        commands.append(command)
        error = {'type': 'turn.failed', 'error': {'code': 'insufficient_quota', 'message': 'private provider diagnostic'}}
        return SimpleNamespace(returncode=1, stdout=json.dumps(error), stderr='private stderr canary')

    monkeypatch.setattr('alphonse.agent_v2.core.inference.openai_codex.shutil.which', lambda _: '/bin/codex')
    monkeypatch.setattr('alphonse.agent_v2.core.inference.openai_codex.subprocess.run', fake_run)
    monkeypatch.setattr('alphonse.agent_v2.core.inference.openai_codex._run_interruptible', fake_run)

    with TemporaryDirectory(dir='/private/tmp', prefix='a319q-') as directory:
        root = Path(directory)
        with calendar_worker(f, root, None, OpenAICodexProvider(), socket=True) as (daemon, _, _, client):
            original = client.request('experimental_owner_ingress', prompt='Comprueba las integraciones.')['message_id']
            assert worker_status(lambda: daemon.owner_message_status(original), timeout=12) == 'failed'
            live = client.request('experimental_owner_status', message_id=original)
            assert live['failure_code'] == 'model_provider_quota'
            report = live['failure_recovery']
            assert report['interruption'] == 'model_provider_quota'
            assert report['scope_unverified'] is True and report['rows'] == []
            assert report['next_action'] is None
            assert len(commands) == 1 and 'private' not in json.dumps(report)

        with calendar_worker(f, root, None, OpenAICodexProvider(), socket=True) as (_, _, _, client):
            checked = client.request('desktop_conversation_history', user='owner', include_private_cards=True)
            [row] = checked['messages']
            assert row['id'] == original and row['content'] == 'Comprueba las integraciones.'
            assert row['failure_code'] == 'model_provider_quota' and row['failure_recovery'] == report
            assert len(commands) == 1
