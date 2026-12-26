"""Disposable CLI probes. No Codex installation, credentials or network required."""
from __future__ import annotations

from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from alphonse.agent_v2.core.inference import openai_codex as cli
from alphonse.agent_v2.core.inference.models import InferencePurpose, InferenceRequest, ModelProfile
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.inference.timing import capture_inference_timing, measurements
from alphonse.agent_v2.core.intelligence.simple_loop.candidate_decision_policy import action_schema


def test_timing_is_per_call_and_never_publishes_raw_data(monkeypatch):
    launches = []
    telemetry = []
    monkeypatch.setattr(cli, '_resolve_cli', lambda _: ('fixture-cli', None))

    def login(command, **kw):
        launches.append(command[-2:])
        return SimpleNamespace(stdout='Logged in using ChatGPT', stderr='private login', returncode=0)

    def spawn(command, **kw):
        launches.append('model')
        Path(command[command.index('--output-last-message') + 1]).write_text('{"kind":"answer"}')
        marker = b'{"type":"thread.started","id":"private thread"}\n{"type":"turn.started"}\n'
        samples = iter([marker[:-1], marker, None])

        def communicate(timeout):
            sample = next(samples)
            if sample is not None:
                raise subprocess.TimeoutExpired(command, timeout, output=sample)
            usage = dict(input_tokens=32, output_tokens=4, cached_input_tokens=17)
            return marker.decode() + json.dumps(dict(type='turn.completed', usage=usage)), 'private stderr'

        return SimpleNamespace(communicate=communicate, returncode=0)

    monkeypatch.setattr(cli.subprocess, 'run', login)
    monkeypatch.setattr(cli.subprocess, 'Popen', spawn)
    router = InferenceRouter(provider=cli.OpenAICodexProvider(), telemetry_sink=telemetry.append,
                             default_profile=ModelProfile('openai_codex', 'test', 'fixture'))
    request = InferenceRequest(prompt='private prompt', purpose=InferencePurpose.SIMPLE_LOOP_ACTION,
                               cancel_checker=lambda: False)
    with capture_inference_timing() as times:
        result = router.generate_json(request)
    assert measurements() is None
    assert set(times) == {'router_setup_s', 'provider_s', 'auth_s', 'spawn_s', 'process_s',
                          'turn_started_by_s', 'wire_s', 'cached_input_tokens'}
    assert all(isinstance(v, (int, float)) and v >= 0 for v in times.values())
    assert times['turn_started_by_s'] <= times['process_s'] <= times['provider_s']
    assert times['cached_input_tokens'] == 17
    assert result.usage == {'input_tokens': 32, 'output_tokens': 4}
    assert 'private' not in repr(times) + repr(telemetry)
    assert 'cached_input_tokens' not in repr(telemetry)
    with capture_inference_timing() as outer:
        with pytest.raises(ValueError, match='inference_cancelled'), capture_inference_timing() as failed:
            router.generate_json(InferenceRequest(prompt='private prompt', purpose=request.purpose,
                                                  cancel_checker=lambda: True))
        assert set(failed) == {'router_setup_s', 'provider_s', 'wire_s'}
        assert not outer
    router.generate_json(request)
    assert launches == [['login', 'status'], 'model'] * 2


@pytest.mark.parametrize('output', [
    None, b'{"type":"turn.started"}', b'invalid turn.started\n',
    b'{"type":"item.completed","text":"turn.started"}\n', b'["turn.started"]\n',
])
def test_marker_requires_a_complete_top_level_event(output):
    assert not cli._turn_started(output)


@pytest.mark.parametrize('cached', [True, -1, 9, None, '3'])
def test_cached_tokens_are_optional_and_do_not_change_the_ledger(cached):
    event = dict(type='turn.completed', usage=dict(input_tokens=8, output_tokens=1, cached_input_tokens=cached))
    with capture_inference_timing() as times:
        assert cli._reported_codex_usage(json.dumps(event)) == dict(input_tokens=8, output_tokens=1)
    assert not times


def test_real_subprocess_cancellation_after_cli_marker(tmp_path):
    script = """import time
print('{"type":"turn.started"}', flush=True)
time.sleep(10)
"""
    with capture_inference_timing() as times, pytest.raises(ValueError, match='inference_cancelled'):
        cli._run_interruptible([sys.executable, '-c', script, '--json'], prompt='private',
                               timeout_seconds=4, cwd=str(tmp_path),
                               cancel_checker=lambda: 'turn_started_by_s' in times)
    assert 0 < times['turn_started_by_s'] <= times['process_s']


@pytest.mark.parametrize('intent,language,inventory', product([False, True], repeat=3))
def test_schema_selection_still_compares_the_entire_schema(intent, language, inventory):
    schema = action_schema(include_activity_intent=intent, include_reply_language=language,
                           include_mcp_inventory_check=inventory)
    request = InferenceRequest(prompt='fixture', purpose=InferencePurpose.SIMPLE_LOOP_ACTION, output_schema=schema)
    wire, encoded = cli._codex_json_request(request)
    assert encoded and wire.output_schema['properties']['arguments']['type'] == ['string', 'null']
    assert schema['properties']['arguments']['type'] == ['object', 'null']
    schema['additionalProperties'] = True
    assert cli._codex_json_request(request) == (request, False)
