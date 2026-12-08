from __future__ import annotations

from typing import Any

import pytest

from alphonse.agent_v2.core.core import CoreLoopContext, ToolDescriptor, ToolKind
from alphonse.agent_v2.core.inference import InferencePurpose, InferenceRequest, InferenceResult
from alphonse.agent_v2.core.inference import InferenceRouter, ModelProfile
from alphonse.agent_v2.core.intelligence.task_state import TaskState
from alphonse.agent_v2.core.messages import InMemoryMessageQueue
from alphonse.agent_v2.core.tools.invocation import ToolInvocationService
from alphonse.agent_v2.core.tools.registry import InMemoryToolRegistry, ToolDefinition
from alphonse.agent_v2.runtime import build_runtime_host


class _Provider:
    def generate_markdown(self, request: InferenceRequest) -> InferenceResult:
        return InferenceResult(content="done", usage={"input_tokens": 12, "output_tokens": 2})

    def generate_json(self, request: InferenceRequest) -> InferenceResult:
        return InferenceResult(json_value={"done": True})

    def plan_tool_call(self, request: InferenceRequest) -> InferenceResult:
        raise RuntimeError("provider unavailable")


def _request() -> InferenceRequest:
    tool = ToolDescriptor(
        tool_id="native.read",
        name="read",
        kind=ToolKind.NATIVE,
        argument_schema={"type": "object", "properties": {"path": {"type": "string"}}},
    )
    return InferenceRequest(
        prompt="Read one record",
        purpose=InferencePurpose.TOOL_PLANNING,
        task_id="task-1",
        project_id="home",
        tools=(tool,),
        metadata={"phase_id": "locate", "api_token": "do-not-log"},
    )


def test_inference_router_emits_bounded_success_and_failure_telemetry() -> None:
    events: list[dict[str, Any]] = []
    router = InferenceRouter(
        provider=_Provider(),
        default_profile=ModelProfile(provider="test", model="model", profile_id="profile"),
        telemetry_sink=events.append,
    )

    markdown_request = _request()
    router.generate_markdown(markdown_request)
    with pytest.raises(RuntimeError, match="provider unavailable"):
        router.plan_tool_call(markdown_request)

    assert [event["status"] for event in events] == ["success", "failed"]
    success = events[0]
    assert success["purpose"] == "tool_planning"
    assert success["task_id"] == "task-1"
    assert success["tool_count"] == 1
    assert success["tool_schema_tokens_estimate"] > 0
    assert success["provider_usage"] == {"input_tokens": 12, "output_tokens": 2}
    assert success["metadata"]["api_token"] == "[redacted]"
    assert "Read one record" not in str(success)


def test_simple_loop_provider_failure_does_not_leak_source_data_to_telemetry() -> None:
    class FailingProvider(_Provider):
        def generate_json(self, request: InferenceRequest) -> InferenceResult:
            raise ValueError("synthetic-private-source-data")

    events: list[dict[str, Any]] = []
    router = InferenceRouter(provider=FailingProvider(),
        default_profile=ModelProfile(provider="test", model="model", profile_id="profile"),
        telemetry_sink=events.append)
    request = InferenceRequest(prompt="synthetic request", purpose=InferencePurpose.SIMPLE_LOOP_ACTION)
    with pytest.raises(ValueError):
        router.generate_json(request)
    assert events[0]["error"] == "simple_loop_provider_error"
    assert "synthetic-private-source-data" not in str(events)


@pytest.mark.parametrize(('error', 'category'), [
    ('openai_codex_cli_missing', 'cli_missing'),
    ('openai_codex_subscription_auth_unverified', 'subscription_auth_unverified'),
    ('openai_codex_timeout', 'provider_timeout'),
    ('synthetic-private-source-data', 'provider_error'),
    ('openai_codex_cli_missing synthetic-private-source-data', 'provider_error'),
])
def test_simple_loop_failure_diagnostics_are_allowlisted(error, category, caplog):
    class FailingProvider(_Provider):
        def generate_json(self, request):
            raise ValueError(error)
    events = []
    router = InferenceRouter(provider=FailingProvider(),
        default_profile=ModelProfile(provider='test', model='model', profile_id='profile'),
        telemetry_sink=events.append)
    with pytest.raises(ValueError):
        router.generate_json(InferenceRequest(prompt='synthetic-private-prompt', purpose=InferencePurpose.SIMPLE_LOOP_ACTION))
    assert events[0]['error'] == 'simple_loop_' + category
    assert 'category=' + category in caplog.text
    assert 'synthetic-private' not in caplog.text
    assert 'synthetic-private' not in str(events)


def test_tool_invocation_emits_result_scope_and_failures() -> None:
    events: list[dict[str, Any]] = []
    registry = InMemoryToolRegistry()
    registry.register(ToolDefinition(
        descriptor=ToolDescriptor(
            tool_id="native.edit", name="edit", kind=ToolKind.NATIVE,
            argument_schema={"type": "object", "required": ["path"]},
        ),
        callable=lambda arguments: {"affected_paths": [arguments["path"]]},
    ))
    context = CoreLoopContext(
        messages=InMemoryMessageQueue(), tools=registry, telemetry_sink=events.append,
    )
    service = ToolInvocationService(context=context, task=TaskState(task_id="task", project_id="home"))

    service.execute_or_raise("native.edit", {"path": "backlog.md"})
    with pytest.raises(ValueError, match="tool_arguments_invalid"):
        service.execute_or_raise("native.edit", {})

    assert [event["status"] for event in events] == ["success", "failed"]
    assert events[0]["metadata"]["affected_paths"] == ["backlog.md"]
    assert events[1]["tool_id"] == "native.edit"


def test_runtime_collects_router_telemetry_without_discarding_injected_sink() -> None:
    injected: list[dict[str, Any]] = []
    router = InferenceRouter(
        provider=_Provider(),
        default_profile=ModelProfile(provider="test", model="model", profile_id="profile"),
        telemetry_sink=injected.append,
    )
    runtime = build_runtime_host(inference=router)

    runtime.core.inference.generate_markdown(_request())

    assert len(injected) == 1
    assert len(runtime.telemetry_events) == 1
    assert runtime.telemetry_events[0]["event_type"] == "inference"


@pytest.mark.parametrize('fail', [False, True])
def test_owner_invocation_keeps_unvalidated_adapter_details_out_of_events(fail):
    canary = 'synthetic-private-result-or-exception'
    telemetry, ui_events = [], []

    def read(_arguments):
        if fail:
            raise RuntimeError(canary)
        return {'affected_paths': [canary]}

    registry = InMemoryToolRegistry()
    registry.register(ToolDefinition(
        descriptor=ToolDescriptor(tool_id='native.fixture_read', name='read', kind=ToolKind.NATIVE, read_only=True),
        callable=read,
    ))
    context = CoreLoopContext(messages=InMemoryMessageQueue(), tools=registry,
                              telemetry_sink=telemetry.append, ui_event_sink=ui_events.append)
    service = ToolInvocationService(context=context, task=TaskState(task_id='task', user='owner'))
    result = service.invoke('native.fixture_read', {}, protect_diagnostics=True)

    assert result['status'] == ('failed' if fail else 'success')
    assert canary in str(result)
    assert canary not in str(telemetry) and canary not in str(ui_events)
    assert ui_events[-1].payload['redacted'] is True
