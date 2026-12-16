"""Model and request contracts for v2 inference routing."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from alphonse.agent_v2.core.core import ToolDescriptor


RESPONSE_PARSE_STAGES = frozenset({
    'outer_object', 'arguments_not_string', 'arguments_invalid_json', 'arguments_not_object',
})


class ModelContextRejected(ValueError):
    """A structured provider rejection. Missing usage stays unknown."""

    def __init__(self, usage):
        super().__init__('provider_context_length_exceeded')
        self.usage = {key: usage[key] for key in ('input_tokens', 'output_tokens')
                      if isinstance(usage, dict) and type(usage.get(key)) is int and usage[key] >= 0}


class ModelResponseParseError(ValueError):
    """A rejected response with only allowlisted diagnostics and reported usage."""

    def __init__(self, stage: str, usage: dict[str, int]) -> None:
        if type(stage) is not str or stage not in RESPONSE_PARSE_STAGES:
            raise ValueError('model_response_parse_stage_invalid')
        super().__init__('openai_codex_invalid_json')
        self.response_stage = stage
        self.usage = {key: usage[key] for key in ('input_tokens', 'output_tokens')
                      if key in usage and type(usage[key]) is int and usage[key] >= 0}


class InferencePurpose(str, Enum):
    """Reason a CAPD node is asking for inference."""

    ACCEPTANCE_CRITERIA = "acceptance_criteria"
    CRITERIA_REVIEW = "criteria_review"
    TOOL_PLANNING = "tool_planning"
    TACTICAL_ACTION = "tactical_action"
    SIMPLE_LOOP_ACTION = "simple_loop_action"
    PHASE_REVIEW = "phase_review"
    STRATEGIC_ACT = "strategic_act"
    FINAL_RESPONSE = "final_response"
    PHASE_PLANNING = "phase_planning"
    TASK_UNDERSTANDING = "task_understanding"
    MEMORY_COMPACTION = "memory_compaction"
    MEMORY_EXTRACTION = "memory_extraction"


@dataclass(frozen=True)
class ModelProfile:
    """Resolved model/provider capability profile."""

    provider: str
    model: str
    profile_id: str
    supports_tool_calling: bool = False
    supports_structured_output: bool = False
    supports_json_mode: bool = False
    cost_tier: str = "standard"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class InferenceImage:
    """Authorized immutable image bytes; never included in text telemetry."""

    asset_id: str
    mime_type: str
    content: bytes = field(repr=False)


@dataclass(frozen=True)
class InferenceRequest:
    """One model request from a CAPD node."""

    prompt: str
    purpose: InferencePurpose
    project_id: str = ""
    user: str | None = None
    task_id: str | None = None
    tools: tuple[ToolDescriptor, ...] = ()
    model_profile: ModelProfile | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    cancel_checker: Callable[[], bool] | None = field(default=None, repr=False, compare=False)
    images: tuple[InferenceImage, ...] = ()
    output_schema: dict[str, Any] | None = None
    context_manifests: tuple[dict[str, Any], ...] = field(default=(), repr=False, compare=False)
    input_sources: tuple[dict[str, Any], ...] = field(default=(), repr=False, compare=False)


@dataclass(frozen=True)
class InferenceResult:
    """Normalized result returned by an inference provider."""

    content: str = ""
    json_value: Any = None
    tool_call: dict[str, Any] | None = None
    model_profile: ModelProfile | None = None
    raw_response: Any = None
    usage: dict[str, Any] = field(default_factory=dict)
