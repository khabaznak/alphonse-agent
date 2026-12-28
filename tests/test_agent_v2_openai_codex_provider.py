from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphonse.agent_v2.core.core import ToolDescriptor
from alphonse.agent_v2.core.core import ToolKind
from alphonse.agent_v2.core.inference import InferencePurpose
from alphonse.agent_v2.core.inference import InferenceRequest
from alphonse.agent_v2.core.inference import ModelProfile
from alphonse.agent_v2.core.inference import OpenAICodexProvider
from alphonse.agent_v2.core.inference import OpenAICodexProviderConfig
from alphonse.agent_v2.core.inference.openai_codex import _run_interruptible


def test_simple_loop_wire_encodes_and_decodes_arbitrary_tool_arguments(monkeypatch):
    from alphonse.agent_v2.core.intelligence.simple_loop.candidate_decision_policy import action_schema
    def run(_self, _prompt, request):
        assert request.output_schema['properties']['arguments'] == {'type': ['string', 'null']}
        assert 'encode the arguments object as a JSON string' in request.prompt
        return json.dumps({'kind': 'tool', 'tool_id': 'native.example',
                           'arguments': json.dumps({'query': 'apples', 'limit': 3}), 'text': None}), {}
    monkeypatch.setattr(OpenAICodexProvider, '_run_codex_with_usage', run)
    result = OpenAICodexProvider().generate_json(InferenceRequest(
        prompt='fixture', purpose=InferencePurpose.SIMPLE_LOOP_ACTION, output_schema=action_schema()))
    assert result.json_value['arguments'] == {'query': 'apples', 'limit': 3}


@pytest.mark.parametrize('include_reply_language', [False, True])
def test_simple_loop_wire_preserves_mcp_continuation_and_reply_language(monkeypatch, include_reply_language):
    from alphonse.agent_v2.core.intelligence.simple_loop.candidate_decision_policy import action_schema

    wire = {'kind': 'tool', 'tool_id': 'native.owner_mcp_write', 'arguments': '{}', 'text': None,
            'activity_intent': 'make_change', 'post_write_check': 'enabled_integrations'}
    if include_reply_language:
        wire['reply_language'] = 'es'

    def run(_self, _prompt, request):
        properties = request.output_schema['properties']
        assert properties['arguments'] == {'type': ['string', 'null']}
        assert 'enabled_integrations' in properties['post_write_check']['enum']
        assert ('reply_language' in properties) == include_reply_language
        return json.dumps(wire), {}

    monkeypatch.setattr(OpenAICodexProvider, '_run_codex_with_usage', run)
    schema = action_schema(include_activity_intent=True, include_mcp_inventory_check=True,
                           include_reply_language=include_reply_language)
    result = OpenAICodexProvider().generate_json(InferenceRequest(
        prompt='fixture', purpose=InferencePurpose.SIMPLE_LOOP_ACTION, output_schema=schema))
    assert result.json_value == {**wire, 'arguments': {}}


@pytest.mark.parametrize(('arguments', 'stage'), [
    ('[]', 'arguments_not_object'), ('not json', 'arguments_invalid_json'),
    ({'bad': 'object'}, 'arguments_not_string'),
])
def test_simple_loop_wire_rejects_invalid_encoded_arguments(monkeypatch, arguments, stage):
    from alphonse.agent_v2.core.intelligence.simple_loop.candidate_decision_policy import action_schema
    from alphonse.agent_v2.core.inference.router import _simple_loop_failure_category, _simple_loop_failure_detail
    monkeypatch.setattr(OpenAICodexProvider, '_run_codex_with_usage', lambda *_: (
        json.dumps({'kind': 'tool', 'tool_id': 'native.example', 'arguments': arguments, 'text': None}), {}))
    with pytest.raises(ValueError, match='^openai_codex_invalid_json$') as caught:
        OpenAICodexProvider().generate_json(InferenceRequest(
            prompt='fixture', purpose=InferencePurpose.SIMPLE_LOOP_ACTION, output_schema=action_schema()))
    assert _simple_loop_failure_category(caught.value) == 'invalid_response'
    assert _simple_loop_failure_detail(caught.value) == stage


def test_simple_loop_invalid_outer_response_exposes_only_fixed_stage(monkeypatch):
    from alphonse.agent_v2.core.intelligence.simple_loop.candidate_decision_policy import action_schema
    from alphonse.agent_v2.core.inference.router import _simple_loop_failure_detail
    monkeypatch.setattr(OpenAICodexProvider, '_run_codex_with_usage', lambda *_: ('private synthetic content', {}))
    with pytest.raises(ValueError, match='^openai_codex_invalid_json$') as caught:
        OpenAICodexProvider().generate_json(InferenceRequest(
            prompt='fixture', purpose=InferencePurpose.SIMPLE_LOOP_ACTION, output_schema=action_schema()))
    assert _simple_loop_failure_detail(caught.value) == 'outer_object'
    caught.value.response_stage = 'private synthetic content'
    assert _simple_loop_failure_detail(caught.value) is None


def test_codex_provider_markdown_maps_stdout_to_content(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["input"] = kwargs["input"]
        captured["cwd"] = kwargs["cwd"]
        captured["timeout"] = kwargs["timeout"]
        return SimpleNamespace(returncode=0, stdout="1.- [ ] File exists\n", stderr="")

    monkeypatch.setattr("alphonse.agent_v2.core.inference.openai_codex.shutil.which", lambda _bin: "/bin/codex")
    monkeypatch.setattr("alphonse.agent_v2.core.inference.openai_codex.subprocess.run", fake_run)

    provider = OpenAICodexProvider(OpenAICodexProviderConfig())
    result = provider.generate_markdown(
        InferenceRequest(
            prompt="Generate acceptance criteria",
            purpose=InferencePurpose.ACCEPTANCE_CRITERIA,
            project_id="alpha",
            user="alex",
            task_id="task-1",
            model_profile=ModelProfile(provider="openai_codex", model="gpt-plus", profile_id="plus"),
        )
    )

    assert result.content == "1.- [ ] File exists"
    assert captured["command"] == ["codex", "exec", "--skip-git-repo-check", "--model", "gpt-plus"]
    assert "alphonse-codex-" in str(captured["cwd"])
    assert captured.get("timeout") is None
    envelope = json.loads(str(captured["input"]))
    assert envelope["purpose"] == "acceptance_criteria"
    assert envelope["project_id"] == "alpha"
    assert envelope["user"] == "alex"
    assert envelope["task_id"] == "task-1"
    assert envelope["prompt"] == "Generate acceptance criteria"


def test_codex_provider_ignores_environment_model(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        return SimpleNamespace(returncode=0, stdout="OK", stderr="")

    monkeypatch.setenv("OPENAI_CODEX_MODEL", "environment-model")
    monkeypatch.setattr("alphonse.agent_v2.core.inference.openai_codex.shutil.which", lambda _bin: "/bin/codex")
    monkeypatch.setattr("alphonse.agent_v2.core.inference.openai_codex.subprocess.run", fake_run)

    OpenAICodexProvider().generate_markdown(
        InferenceRequest(
            prompt="Validate default",
            purpose=InferencePurpose.ACCEPTANCE_CRITERIA,
            model_profile=ModelProfile(provider="openai_codex", model="", profile_id="default"),
        )
    )

    assert "--model" not in captured["command"]


def test_codex_provider_can_require_saved_explicit_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_CODEX_MODEL", "environment-model")
    monkeypatch.setattr("alphonse.agent_v2.core.inference.openai_codex.shutil.which", lambda _bin: "/bin/codex")
    provider = OpenAICodexProvider(OpenAICodexProviderConfig(require_explicit_model=True))
    with pytest.raises(ValueError, match="openai_codex_model_not_configured"):
        provider.generate_markdown(InferenceRequest(prompt="Prompt", purpose=InferencePurpose.ACCEPTANCE_CRITERIA))


def test_codex_provider_json_parses_fenced_json(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(command, **kwargs):
        return SimpleNamespace(returncode=0, stdout='```json\n{"ok": true}\n```', stderr="")

    monkeypatch.setattr("alphonse.agent_v2.core.inference.openai_codex.shutil.which", lambda _bin: "/bin/codex")
    monkeypatch.setattr("alphonse.agent_v2.core.inference.openai_codex.subprocess.run", fake_run)

    result = OpenAICodexProvider().generate_json(
        InferenceRequest(prompt="Return JSON", purpose=InferencePurpose.CRITERIA_REVIEW)
    )

    assert result.json_value == {"ok": True}


@pytest.mark.parametrize('reconnect', [False, True])
def test_simple_loop_provider_returns_cli_reported_usage_without_raw_trace(monkeypatch, reconnect):
    private_marker = 'synthetic-sensitive-source'
    seen = []
    def fake_run(command, **kwargs):
        seen.append((command, kwargs))
        assert 'OPENAI_API_KEY' not in kwargs['env']
        if command[-2:] == ['login', 'status']:
            return SimpleNamespace(returncode=0, stdout='Logged in using ChatGPT', stderr='')
        assert '--json' in command
        assert '--ignore-user-config' in command and '--sandbox' in command
        assert ('-c', 'web_search="disabled"') in list(zip(command, command[1:]))
        assert ('--disable', 'shell_tool') in list(zip(command, command[1:]))
        assert ('--disable', 'unified_exec') in list(zip(command, command[1:]))
        for feature in ('apps', 'browser_use', 'tool_suggest'):
            assert ('--disable', feature) in list(zip(command, command[1:]))
        Path(command[command.index('--output-last-message') + 1]).write_text('{"kind":"answer"}')
        trace = '\n'.join(json.dumps(event) for event in [
            *([{'type': 'error', 'message': f'Reconnecting... 1/1 '
                f'(stream disconnected before completion: {private_marker})'}] if reconnect else []),
            {'type': 'item.completed', 'item': {'type': 'agent_message', 'text': private_marker}},
            {'type': 'turn.completed', 'usage': {'input_tokens': 100, 'cached_input_tokens': 25,
                                                  'output_tokens': 15}},
        ])
        return SimpleNamespace(returncode=0, stdout=trace, stderr='')
    monkeypatch.setattr('alphonse.agent_v2.core.inference.openai_codex.shutil.which', lambda _: '/bin/codex')
    monkeypatch.setattr('alphonse.agent_v2.core.inference.openai_codex.subprocess.run', fake_run)
    monkeypatch.setenv('OPENAI_API_KEY', 'synthetic-key-never-forwarded')
    result = OpenAICodexProvider().generate_json(InferenceRequest(
        prompt='fixture', purpose=InferencePurpose.SIMPLE_LOOP_ACTION))
    assert result.json_value == {'kind': 'answer'}
    assert result.usage == {'input_tokens': 100, 'output_tokens': 15}
    assert private_marker not in repr(result)
    assert len(seen) == 2 and seen[0][1]['env'] == seen[1][1]['env']


@pytest.mark.parametrize('login', ['Logged in using an API key', '', 'Logged in using ChatGPT\nLogged in using an API key'])
def test_simple_loop_requires_unambiguous_chatgpt_login_without_dispatch(monkeypatch, login):
    calls = []
    def fake_run(command, **kwargs):
        calls.append(command)
        assert 'OPENAI_API_KEY' not in kwargs['env']
        return SimpleNamespace(returncode=0, stdout=login, stderr='')
    monkeypatch.setenv('OPENAI_API_KEY', 'synthetic-key-never-forwarded')
    monkeypatch.setattr('alphonse.agent_v2.core.inference.openai_codex.shutil.which', lambda _: '/bin/codex')
    monkeypatch.setattr('alphonse.agent_v2.core.inference.openai_codex.subprocess.run', fake_run)
    with pytest.raises(ValueError, match='subscription_auth_unverified'):
        OpenAICodexProvider().generate_json(InferenceRequest(prompt='fixture', purpose=InferencePurpose.SIMPLE_LOOP_ACTION))
    assert len(calls) == 1 and calls[0][-2:] == ['login', 'status']


def test_consecutive_decisions_recheck_account_and_never_share_a_session(monkeypatch):
    directories = []
    prompts = []

    def fake_run(command, *, cwd, **kwargs):
        if command[-2:] == ['login', 'status']:
            assert not any(path.exists() for path in directories)
            directories.append(Path(cwd))
            account = 'ChatGPT' if len(directories) <= 2 else 'an API key'
            return SimpleNamespace(returncode=0, stdout=f'Logged in using {account}', stderr='')
        assert Path(cwd) == directories[-1]
        assert 'exec' in command and '--ephemeral' in command and '--ignore-user-config' in command
        assert 'resume' not in command and '--remote' not in command
        assert ('--sandbox', 'read-only') in zip(command, command[1:])
        prompts.append(kwargs['input'])
        Path(command[command.index('--output-last-message') + 1]).write_text('{"kind":"answer"}')
        return SimpleNamespace(returncode=0, stdout='', stderr='')

    monkeypatch.setattr('alphonse.agent_v2.core.inference.openai_codex.shutil.which', lambda _: '/bin/codex')
    monkeypatch.setattr('alphonse.agent_v2.core.inference.openai_codex.subprocess.run', fake_run)
    provider = OpenAICodexProvider()
    for prompt in ('first-private-decision', 'second-private-decision'):
        provider.generate_json(InferenceRequest(prompt=prompt, purpose=InferencePurpose.SIMPLE_LOOP_ACTION))
    with pytest.raises(ValueError, match='subscription_auth_unverified'):
        provider.generate_json(InferenceRequest(prompt='third', purpose=InferencePurpose.SIMPLE_LOOP_ACTION))
    assert len(set(directories)) == 3 and not any(path.exists() for path in directories)
    assert len(prompts) == 2 and 'first-private-decision' not in prompts[1]


@pytest.mark.parametrize(('terminal_event', 'diagnostic'), [
    ({'type': 'turn.failed', 'error': {'code': 'insufficient_quota', 'message': 'disposable detail'}},
     'openai_codex_usage_quota'),
    ({'type': 'turn.failed', 'error': {'message': 'quota in private model output'}},
     'openai_codex_exec_failed'),
    ({'type': 'item.completed', 'item': {'type': 'agent_message', 'text': 'insufficient_quota'}},
     'openai_codex_exec_failed'),
])
def test_simple_loop_provider_preserves_only_confirmed_quota(monkeypatch, terminal_event, diagnostic):
    def fake_run(command, **_kwargs):
        if command[-2:] == ['login', 'status']:
            return SimpleNamespace(returncode=0, stdout='Logged in using ChatGPT', stderr='')
        return SimpleNamespace(returncode=1, stdout=json.dumps(terminal_event), stderr='private stderr')

    monkeypatch.setattr('alphonse.agent_v2.core.inference.openai_codex.shutil.which', lambda _: '/bin/codex')
    monkeypatch.setattr('alphonse.agent_v2.core.inference.openai_codex.subprocess.run', fake_run)
    with pytest.raises(ValueError, match=diagnostic) as failure:
        OpenAICodexProvider().generate_json(InferenceRequest(prompt='fixture', purpose=InferencePurpose.SIMPLE_LOOP_ACTION))
    assert 'private' not in str(failure.value) and 'disposable detail' not in str(failure.value)


def test_simple_loop_interruptible_dispatch_uses_same_scrubbed_environment(monkeypatch):
    seen = {}
    def login(command, **kwargs):
        seen['auth_env'] = kwargs['env']
        return SimpleNamespace(returncode=0, stdout='Logged in using ChatGPT', stderr='')
    def interruptible(command, **kwargs):
        seen['dispatch_env'] = kwargs['env']
        Path(command[command.index('--output-last-message') + 1]).write_text('{"kind":"answer"}')
        return SimpleNamespace(returncode=0, stderr='', stdout=json.dumps(
            {'type': 'turn.completed', 'usage': {'input_tokens': 5, 'output_tokens': 1}}))
    monkeypatch.setenv('OPENAI_API_KEY', 'synthetic-key-never-forwarded')
    monkeypatch.setattr('alphonse.agent_v2.core.inference.openai_codex.shutil.which', lambda _: '/bin/codex')
    monkeypatch.setattr('alphonse.agent_v2.core.inference.openai_codex.subprocess.run', login)
    monkeypatch.setattr('alphonse.agent_v2.core.inference.openai_codex._run_interruptible', interruptible)
    result = OpenAICodexProvider().generate_json(InferenceRequest(
        prompt='fixture', purpose=InferencePurpose.SIMPLE_LOOP_ACTION, cancel_checker=lambda: False))
    assert seen['auth_env'] == seen['dispatch_env']
    assert 'OPENAI_API_KEY' not in seen['dispatch_env']
    assert result.usage == {'input_tokens': 5, 'output_tokens': 1}


@pytest.mark.parametrize('events', [
    [{'type': 'turn.completed', 'usage': {'input_tokens': 1, 'output_tokens': 2}},
     {'type': 'turn.completed', 'usage': {'input_tokens': 1, 'output_tokens': 2}}],
    [{'type': 'turn.completed', 'usage': {'input_tokens': 1, 'output_tokens': 2}}, {'type': 'error'}],
    [{'type': 'turn.completed', 'usage': {'input_tokens': True, 'output_tokens': -1}}],
    [{'type': 'turn.completed'}],
])
def test_cli_usage_remains_unknown_for_ambiguous_or_invalid_events(events):
    from alphonse.agent_v2.core.inference.openai_codex import _reported_codex_usage
    assert _reported_codex_usage('\n'.join(json.dumps(e) for e in events)) == {}


_RECONNECT = {
    'type': 'error',
    'message': 'Reconnecting... 1/1 (stream disconnected before completion: stream closed before response.completed)',
}
_COMPLETED_WITH_USAGE = {
    'type': 'turn.completed',
    'usage': {'input_tokens': 101, 'output_tokens': 7, 'cached_input_tokens': 4},
}


_RATE_LIMIT_RETRY = 'Reconnecting... 1/5 (exceeded retry limit, last status: 429 Too Many Requests)'


@pytest.mark.parametrize('message', [_RECONNECT['message'], 'Reconnecting... 1/5', _RATE_LIMIT_RETRY])
def test_cli_usage_retains_actual_counters_after_a_recovered_transport_retry(message):
    from alphonse.agent_v2.core.inference.openai_codex import _reported_codex_usage

    events = [{'type': 'thread.started'}, {'type': 'turn.started'}, {'type': 'error', 'message': message},
              {'type': 'item.completed'}, _COMPLETED_WITH_USAGE]
    assert _reported_codex_usage('\n'.join(json.dumps(event) for event in events)) == {
        'input_tokens': 101, 'output_tokens': 7,
    }


@pytest.mark.parametrize('events', [
    [_RECONNECT, {'type': 'turn.failed'}],
    [{'type': 'error', 'message': _RATE_LIMIT_RETRY}, {'type': 'turn.failed'}],
    [{'type': 'error', 'message': 'exceeded retry limit, last status: 429 Too Many Requests'}, _COMPLETED_WITH_USAGE],
    [_RECONNECT, {'type': 'error', 'message': 'fatal error'}, _COMPLETED_WITH_USAGE],
    [_RECONNECT, _COMPLETED_WITH_USAGE, _COMPLETED_WITH_USAGE],
    [_RECONNECT, {'type': 'turn.completed', 'usage': {'input_tokens': 0, 'output_tokens': 0}}],
    [_RECONNECT, {'type': 'turn.completed', 'usage': {'input_tokens': 101, 'output_tokens': True}}],
    [_RECONNECT, {'type': 'turn.completed', 'usage': {'input_tokens': 101}}],
    [{**_RECONNECT, 'willRetry': False}, _COMPLETED_WITH_USAGE],
    [{'type': 'error', 'message': 'Reconnecting... 2/1'}, _COMPLETED_WITH_USAGE],
    [{'type': 'error', 'message': 'Reconnecting... ١/٥'}, _COMPLETED_WITH_USAGE],
    [{'type': 'error', 'message': 'Reconnecting... 1/5 (terminal outage)'}, _COMPLETED_WITH_USAGE],
    [{'type': 'error', 'message': _RATE_LIMIT_RETRY.replace('429 Too Many Requests', '503 Service Unavailable')},
     _COMPLETED_WITH_USAGE],
    [{'type': 'error', 'message': _RATE_LIMIT_RETRY[:-1] + ', request id: fixture)'}, _COMPLETED_WITH_USAGE],
])
def test_cli_usage_does_not_settle_from_an_ambiguous_reconnect_trace(events):
    from alphonse.agent_v2.core.inference.openai_codex import _reported_codex_usage

    assert _reported_codex_usage('\n'.join(json.dumps(event) for event in events)) == {}


def test_cli_usage_does_not_fill_missing_counters_or_accept_malformed_trace():
    from alphonse.agent_v2.core.inference.openai_codex import _reported_codex_usage
    assert _reported_codex_usage('{"type":"turn.completed","usage":{"input_tokens":3}}') == {'input_tokens': 3}
    assert _reported_codex_usage('{"type":"turn.completed","usage":{"input_tokens":3}}\n{') == {}


@pytest.mark.parametrize('separator', ['\u0085', '\u2028', '\u2029'])
def test_cli_unicode_string_is_not_an_event_boundary(separator):
    from alphonse.agent_v2.core.inference.openai_codex import _reported_codex_usage, _raise_terminal_rejection

    data = json.dumps({'type': 'item.completed', 'item': {'text': 'private' + separator + 'content'}},
                      ensure_ascii=False)
    assert _reported_codex_usage(data + '\r\n' + json.dumps(_COMPLETED_WITH_USAGE)) == {
        'input_tokens': 101, 'output_tokens': 7}
    assert _reported_codex_usage(data + separator + json.dumps(_COMPLETED_WITH_USAGE)) == {}
    failure = {'type': 'turn.failed', 'error': {'code': 'usage_limit_reached'}}
    with pytest.raises(ValueError, match='^openai_codex_usage_quota$'):
        _raise_terminal_rejection(data + '\n' + json.dumps(failure))


@pytest.mark.parametrize(('trace', 'reason'), [
    ('{', 'cli_invalid_trace'),
    ('{"type":"turn.started"}', 'cli_unconfirmed_completion'),
    ('{"type":"turn.completed"}', 'cli_unconfirmed_counters'),
    ('{"type":"turn.completed","usage":{"input_tokens":0,"output_tokens":0}}', 'cli_unconfirmed_counters'),
    ('{"type":"error","message":"private"}\n' + json.dumps(_COMPLETED_WITH_USAGE), 'cli_unrecognized_errors'),
])
def test_incomplete_usage_exposes_only_safe_shape(trace, reason):
    from alphonse.agent_v2.core.inference.openai_codex import _reported_codex_usage
    from alphonse.agent_v2.core.inference.timing import capture_inference_timing

    with capture_inference_timing() as timing:
        assert _reported_codex_usage(trace) == {}
    assert timing[reason] == 1
    assert 'private' not in repr(timing)


def test_concurrent_turns_isolate_recovered_event_missing_usage_and_timeout(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from alphonse.agent_v2.core.inference import openai_codex as cli
    from alphonse.agent_v2.core.inference.timing import capture_inference_timing

    starts = []
    barrier = Barrier(3, timeout=10)
    provider = OpenAICodexProvider()

    def run(command, **kw):
        if command[-2:] == ['login', 'status']:
            return SimpleNamespace(returncode=0, stdout='Logged in using ChatGPT', stderr='')
        case = json.loads(kw['input'])['prompt']
        starts.append((case, kw['cwd']))
        barrier.wait()
        Path(command[command.index('--output-last-message') + 1]).write_text('{"kind":"answer"}')
        item = {'type': 'item.completed', 'item': {'text': 'private\u2028detail'}}
        error = _RECONNECT if case != 'ambiguous' else {'type': 'error', 'message': 'Reconnecting... private'}
        trace = '\n'.join(json.dumps(e, ensure_ascii=False) for e in (item, error, _COMPLETED_WITH_USAGE))
        if case == 'timeout':
            raise subprocess.TimeoutExpired(command, 1, output=trace.encode())
        return SimpleNamespace(returncode=0, stdout=trace, stderr='private stderr')

    monkeypatch.setattr(cli, '_resolve_cli', lambda _: ('fixture-cli', None))
    monkeypatch.setattr(cli.subprocess, 'run', run)

    def decide(case):
        with capture_inference_timing() as timing:
            request = InferenceRequest(prompt=case, purpose=InferencePurpose.SIMPLE_LOOP_ACTION)
            if case == 'timeout':
                with pytest.raises(ValueError, match='^openai_codex_timeout$'):
                    provider.generate_json(request)
                return None, timing
            return provider.generate_json(request).usage, timing

    with ThreadPoolExecutor(max_workers=3) as pool:
        valid, ambiguous, timeout = pool.map(decide, ('valid', 'ambiguous', 'timeout'))
    assert len(starts) == len({directory for _, directory in starts}) == 3
    assert valid[0] == {'input_tokens': 101, 'output_tokens': 7} and valid[1]['cli_reconnects'] == 1
    assert ambiguous[0] == {} and ambiguous[1]['cli_unrecognized_reconnects'] == 1
    assert timeout[0] is None and timeout[1]['cli_reconnects'] == 1
    assert 'cached_input_tokens' not in ambiguous[1] and 'cached_input_tokens' not in timeout[1]
    assert 'private' not in repr((valid, ambiguous, timeout))


def test_codex_provider_plan_tool_call_transports_tools_and_normalizes_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, str] = {}
    planned = {
        "tool_id": "tool-1",
        "tool_name": "write_file",
        "arguments": {"path": "a.txt"},
        "internal_state": "Writing the file.",
    }

    def fake_run(command, **kwargs):
        captured["input"] = kwargs["input"]
        return SimpleNamespace(returncode=0, stdout=json.dumps(planned), stderr="")

    monkeypatch.setattr("alphonse.agent_v2.core.inference.openai_codex.shutil.which", lambda _bin: "/bin/codex")
    monkeypatch.setattr("alphonse.agent_v2.core.inference.openai_codex.subprocess.run", fake_run)

    result = OpenAICodexProvider().plan_tool_call(
        InferenceRequest(
            prompt="Plan",
            purpose=InferencePurpose.TOOL_PLANNING,
            tools=(
                ToolDescriptor(
                    tool_id="tool-1",
                    name="write_file",
                    kind=ToolKind.NATIVE,
                    description="Writes files",
                    argument_schema={"type": "object"},
                ),
            ),
        )
    )

    assert result.tool_call == planned
    assert result.json_value == planned
    envelope = json.loads(captured["input"])
    assert envelope["purpose"] == "tool_planning"
    assert envelope["tools"][0]["tool_id"] == "tool-1"
    assert envelope["tools"][0]["tool_name"] == "write_file"


def test_codex_provider_missing_cli_raises_controlled_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("alphonse.agent_v2.core.inference.openai_codex.shutil.which", lambda _bin: None)
    monkeypatch.setattr("alphonse.agent_v2.core.inference.openai_codex._MACOS_HOMEBREW_CODEX", ())

    with pytest.raises(ValueError, match="openai_codex_cli_missing"):
        OpenAICodexProvider().generate_markdown(
            InferenceRequest(prompt="Prompt", purpose=InferencePurpose.ACCEPTANCE_CRITERIA)
        )


def test_gui_path_falls_back_to_homebrew_launcher_with_node_path(monkeypatch, tmp_path):
    from alphonse.agent_v2.core.inference import openai_codex as module
    cli = tmp_path / 'brew' / 'bin' / 'codex'
    cli.parent.mkdir(parents=True)
    cli.write_text('fixture')
    cli.chmod(0o755)
    monkeypatch.setattr(module.sys, 'platform', 'darwin')
    monkeypatch.setattr(module, '_MACOS_HOMEBREW_CODEX', (str(cli),))
    monkeypatch.setattr(module.shutil, 'which', lambda _: None)
    monkeypatch.setenv('PATH', '/usr/bin:/bin')
    monkeypatch.setenv('OPENAI_API_KEY', 'never-forwarded')
    calls = []
    def fake_run(command, **kwargs):
        calls.append((command, kwargs['env']))
        if command[-2:] == ['login', 'status']:
            return SimpleNamespace(returncode=0, stdout='Logged in using ChatGPT', stderr='')
        Path(command[command.index('--output-last-message') + 1]).write_text('{"kind":"answer"}')
        return SimpleNamespace(returncode=0, stderr='', stdout=json.dumps(
            {'type': 'turn.completed', 'usage': {'input_tokens': 5, 'output_tokens': 1}}))
    monkeypatch.setattr(module.subprocess, 'run', fake_run)
    result = OpenAICodexProvider().generate_json(InferenceRequest(prompt='fixture', purpose=InferencePurpose.SIMPLE_LOOP_ACTION))
    assert result.json_value == {'kind': 'answer'}
    assert len(calls) == 2
    assert all(command[0] == str(cli) for command, _ in calls)
    assert all(env['PATH'] == str(cli.parent) + ':/usr/bin:/bin' and 'OPENAI_API_KEY' not in env for _, env in calls)


def test_explicit_missing_cli_does_not_fall_back(monkeypatch, tmp_path):
    from alphonse.agent_v2.core.inference import openai_codex as module
    cli = tmp_path / 'codex'
    cli.write_text('fixture')
    cli.chmod(0o755)
    monkeypatch.setattr(module.sys, 'platform', 'darwin')
    monkeypatch.setattr(module, '_MACOS_HOMEBREW_CODEX', (str(cli),))
    monkeypatch.setattr(module.shutil, 'which', lambda _: None)
    with pytest.raises(ValueError, match='openai_codex_cli_missing'):
        OpenAICodexProvider(OpenAICodexProviderConfig(cli_bin='/missing/custom-codex')).generate_markdown(
            InferenceRequest(prompt='fixture', purpose=InferencePurpose.ACCEPTANCE_CRITERIA))


def test_explicit_homebrew_cli_gets_interpreter_path(monkeypatch, tmp_path):
    from alphonse.agent_v2.core.inference import openai_codex as module
    cli = str(tmp_path / 'bin' / 'codex')
    monkeypatch.setattr(module.sys, 'platform', 'darwin')
    monkeypatch.setattr(module, '_MACOS_HOMEBREW_CODEX', (cli,))
    monkeypatch.setattr(module.shutil, 'which', lambda value: value)
    assert module._resolve_cli(cli) == (cli, str(tmp_path / 'bin'))


def test_codex_provider_auth_failure_raises_controlled_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(command, **kwargs):
        return SimpleNamespace(returncode=1, stdout="", stderr="please login first")

    monkeypatch.setattr("alphonse.agent_v2.core.inference.openai_codex.shutil.which", lambda _bin: "/bin/codex")
    monkeypatch.setattr("alphonse.agent_v2.core.inference.openai_codex.subprocess.run", fake_run)

    with pytest.raises(ValueError, match="openai_codex_auth_required"):
        OpenAICodexProvider().generate_markdown(
            InferenceRequest(prompt="Prompt", purpose=InferencePurpose.ACCEPTANCE_CRITERIA)
        )


@pytest.mark.parametrize("stderr", [
    "Review the user's authorization requirements.\nERROR: connection closed",
    "MCP startup failed: authentication failed\nERROR: connection closed",
    "For login help see the documentation.\nERROR: connection closed",
])
def test_codex_provider_does_not_mislabel_auth_mentions(monkeypatch, stderr):
    monkeypatch.setattr("alphonse.agent_v2.core.inference.openai_codex.shutil.which", lambda _: "/bin/codex")
    monkeypatch.setattr("alphonse.agent_v2.core.inference.openai_codex.subprocess.run", lambda *args, **kwargs: SimpleNamespace(returncode=2, stdout="", stderr=stderr))
    with pytest.raises(ValueError, match="openai_codex_exec_failed: exit_code=2"):
        OpenAICodexProvider().generate_markdown(InferenceRequest(prompt="Prompt", purpose=InferencePurpose.ACCEPTANCE_CRITERIA))


def test_codex_provider_reports_when_cli_upgrade_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(command, **kwargs):
        return SimpleNamespace(returncode=1, stdout="", stderr="This model requires a newer version of Codex")

    monkeypatch.setattr("alphonse.agent_v2.core.inference.openai_codex.shutil.which", lambda _bin: "/bin/codex")
    monkeypatch.setattr("alphonse.agent_v2.core.inference.openai_codex.subprocess.run", fake_run)

    with pytest.raises(ValueError, match="openai_codex_cli_upgrade_required"):
        OpenAICodexProvider().generate_markdown(
            InferenceRequest(prompt="Prompt", purpose=InferencePurpose.ACCEPTANCE_CRITERIA)
        )


@pytest.mark.parametrize("diagnostic", [
    "ERROR: The model `gpt-5.5` does not exist or you do not have access to it.",
    "ERROR: The 'gpt-5.5' model is not supported when using Codex with a ChatGPT account.",
])
def test_codex_provider_reports_ambiguous_model_access_rejection(monkeypatch: pytest.MonkeyPatch, diagnostic: str) -> None:
    def fake_run(command, **kwargs):
        return SimpleNamespace(
            returncode=1,
            stdout="",
            stderr=diagnostic,
        )

    monkeypatch.setattr("alphonse.agent_v2.core.inference.openai_codex.shutil.which", lambda _bin: "/bin/codex")
    monkeypatch.setattr("alphonse.agent_v2.core.inference.openai_codex.subprocess.run", fake_run)

    with pytest.raises(ValueError, match=r"openai_codex_model_access_rejected: gpt-5\.5"):
        OpenAICodexProvider().generate_markdown(
            InferenceRequest(
                prompt="Prompt",
                purpose=InferencePurpose.ACCEPTANCE_CRITERIA,
                model_profile=ModelProfile(provider="openai_codex", model="gpt-5.5", profile_id="saved"),
            )
        )


def test_codex_provider_timeout_raises_controlled_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(command, **kwargs):
        raise subprocess.TimeoutExpired(command, timeout=1)

    monkeypatch.setattr("alphonse.agent_v2.core.inference.openai_codex.shutil.which", lambda _bin: "/bin/codex")
    monkeypatch.setattr("alphonse.agent_v2.core.inference.openai_codex.subprocess.run", fake_run)

    with pytest.raises(ValueError, match="openai_codex_timeout"):
        OpenAICodexProvider(OpenAICodexProviderConfig(timeout_seconds=1)).generate_markdown(
            InferenceRequest(prompt="Prompt", purpose=InferencePurpose.ACCEPTANCE_CRITERIA)
        )


def test_codex_provider_empty_stdout_raises_controlled_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(command, **kwargs):
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("alphonse.agent_v2.core.inference.openai_codex.shutil.which", lambda _bin: "/bin/codex")
    monkeypatch.setattr("alphonse.agent_v2.core.inference.openai_codex.subprocess.run", fake_run)

    with pytest.raises(ValueError, match="openai_codex_empty_response"):
        OpenAICodexProvider().generate_markdown(
            InferenceRequest(prompt="Prompt", purpose=InferencePurpose.ACCEPTANCE_CRITERIA)
        )


def test_codex_provider_invalid_json_raises_controlled_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(command, **kwargs):
        return SimpleNamespace(returncode=0, stdout="not json", stderr="")

    monkeypatch.setattr("alphonse.agent_v2.core.inference.openai_codex.shutil.which", lambda _bin: "/bin/codex")
    monkeypatch.setattr("alphonse.agent_v2.core.inference.openai_codex.subprocess.run", fake_run)

    with pytest.raises(ValueError, match="openai_codex_invalid_json"):
        OpenAICodexProvider().generate_json(
            InferenceRequest(prompt="Prompt", purpose=InferencePurpose.CRITERIA_REVIEW)
        )


def test_codex_provider_nonzero_exit_raises_controlled_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(command, **kwargs):
        return SimpleNamespace(returncode=2, stdout="", stderr="boom")

    monkeypatch.setattr("alphonse.agent_v2.core.inference.openai_codex.shutil.which", lambda _bin: "/bin/codex")
    monkeypatch.setattr("alphonse.agent_v2.core.inference.openai_codex.subprocess.run", fake_run)

    with pytest.raises(ValueError, match="openai_codex_exec_failed: exit_code=2"):
        OpenAICodexProvider().generate_markdown(
            InferenceRequest(prompt="Prompt", purpose=InferencePurpose.ACCEPTANCE_CRITERIA)
        )


def test_codex_provider_passes_live_cancellation_to_interruptible_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    checker = lambda: True
    captured = {}

    def fake_interruptible(command, **kwargs):
        captured["checker"] = kwargs["cancel_checker"]
        raise ValueError("inference_cancelled")

    monkeypatch.setattr("alphonse.agent_v2.core.inference.openai_codex.shutil.which", lambda _bin: "/bin/codex")
    monkeypatch.setattr("alphonse.agent_v2.core.inference.openai_codex._run_interruptible", fake_interruptible)

    with pytest.raises(ValueError, match="inference_cancelled"):
        OpenAICodexProvider().generate_markdown(InferenceRequest(
            prompt="Prompt", purpose=InferencePurpose.ACCEPTANCE_CRITERIA, cancel_checker=checker,
        ))

    assert captured["checker"] is checker


def test_interruptible_runner_delivers_large_prompt_after_initial_poll_timeout(tmp_path) -> None:
    prompt = "large prompt\n" * 100_000

    completed = _run_interruptible(
        [
            sys.executable,
            "-c",
            "import sys, time; time.sleep(0.2); data = sys.stdin.read(); print(len(data))",
        ],
        prompt=prompt,
        timeout_seconds=2,
        cwd=str(tmp_path),
    )

    assert completed.returncode == 0
    assert completed.stdout.strip() == str(len(prompt))


@pytest.mark.parametrize('output', [
    '{"phase_id":"fixture","subgoals":[{"subgoal_id":"reply","completion":{"kind":"output_present"}}],"}',
    '```json\n{"phase_id":"fixture","subgoals":[{"subgoal_id":"reply"}],"}\n```',
    '{"tool_id":"native.bash","arguments":{"command":"fixture --version"},',
    '[{"subgoal_id":"nested"}]',
    '```json\n[{"subgoal_id":"nested"}]\n```',
])
def test_malformed_outer_response_never_becomes_valid_nested_object(output):
    from alphonse.agent_v2.core.inference.openai_codex import _try_parse_json_object
    assert _try_parse_json_object(output) is None


def test_json_extraction_preserves_complete_outer_object_with_prose_wrapper():
    from alphonse.agent_v2.core.inference.openai_codex import _try_parse_json_object
    assert _try_parse_json_object('Result:\n{"phase_id":"fixture","subgoals":[{"subgoal_id":"reply"}]}\nEnd.') == {
        'phase_id': 'fixture', 'subgoals': [{'subgoal_id': 'reply'}],
    }


@pytest.mark.parametrize('output', [
    'prefix {"tool_id":"native.browser_workflow_fill","arguments":{}}',
    '{"tool_id":"native.browser_workflow_fill","arguments":{}} trailing',
    '{"tool_id":"native.browser_workflow_fill","arguments":{"secret":"fixture"}',
    '```json\n{"tool_id":"native.browser_workflow_fill"}\n```',
])
def test_tactical_provider_rejects_partial_or_wrapped_json_without_exposing_output(monkeypatch, output):
    provider = OpenAICodexProvider()
    monkeypatch.setattr(provider, '_run_codex', lambda *_: output)
    with pytest.raises(ValueError) as caught:
        provider.generate_json(InferenceRequest(prompt='fixture', purpose=InferencePurpose.TACTICAL_ACTION))
    assert str(caught.value) == 'openai_codex_invalid_json'


def test_tactical_provider_distinguishes_non_object_from_bad_encoding(monkeypatch):
    provider = OpenAICodexProvider()
    monkeypatch.setattr(provider, '_run_codex', lambda *_: '[{"tool_id":"fixture"}]')
    with pytest.raises(ValueError, match='^openai_codex_invalid_tactical_schema$'):
        provider.generate_json(InferenceRequest(prompt='fixture', purpose=InferencePurpose.TACTICAL_ACTION))


def test_tactical_provider_accepts_complete_object(monkeypatch):
    provider = OpenAICodexProvider()
    from alphonse.agent_v2.core.inference.tactical_wire import SCHEMA
    wire = {"action": {"tool_id": "fixture", "arguments_json": "{}", "acceptance_questions": []},
            "actions": [], "browser_fill_sequence": [], "uncertainty_assessment": None}
    def run(_prompt, request):
        assert request.output_schema == SCHEMA
        return json.dumps(wire)
    monkeypatch.setattr(provider, '_run_codex', run)
    result = provider.generate_json(InferenceRequest(prompt='fixture', purpose=InferencePurpose.TACTICAL_ACTION))
    assert result.json_value == {'tool_id': 'fixture', 'arguments': {}, 'acceptance_questions': []}
    assert result.raw_response is None
