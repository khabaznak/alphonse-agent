"""Candidate chooser using the configured inference router.

This adapter does not register an engine or authorize tools. Its caller must
authenticate the task owner, select allowed tools, and enforce access,
argument validation, cancellation and durable publication independently.
Visible byte bounds are not provider token limits.
"""
from __future__ import annotations

from copy import deepcopy
import json
import logging
from typing import Callable

from alphonse.agent_v2.core.core import ToolDescriptor, ToolKind
from alphonse.agent_v2.core.inference.model_context import ModelContext
from alphonse.agent_v2.core.inference.models import InferenceResult, ModelContextRejected, ModelResponseParseError
from alphonse.agent_v2.core.inference.openai_codex import _codex_json_request, _json_envelope
from alphonse.agent_v2.core.inference.router import InferenceRouter, _simple_loop_failure_category
from alphonse.agent_v2.core.intelligence.task_state import TaskState
from .candidate_decision_policy import (
    action_schema, make_request, normalize_action, reply_language_tag, reply_schema, validate_source_progress,
)
from .owner_disposable_handoff import OWNER_DISPOSABLE_HANDOFF_TOOL_ID
from .owner_mcp import WRITE_TOOL
from .owner_mcp_inventory import POST_WRITE_CHECK


logger = logging.getLogger(__name__)


class RouterCandidateChooser:
    """Choose a candidate action against an explicitly supplied tool catalog."""

    def __init__(self, *, router: InferenceRouter, task: TaskState, tools: tuple[ToolDescriptor, ...],
                 max_input_tokens: int | None = None, capacity: ModelContext | None = None,
                 cancellation_checker: Callable[[], bool] | None = None,
                 observation_progress: Callable[[], dict[str, list[str]]] | None = None,
                 allow_owner_reminder: bool = False, allow_disposable_bash: bool = False,
                 allow_owner_schedule: bool = False, allow_owner_host_bash: bool = False,
                 allow_disposable_handoff: bool = False, allow_owner_mcp_write: bool = False,
                 allow_owner_timer: bool = False,
                 allow_owner_monitor: bool = False,
                 private_mail_summary: bool = False, answer_only: bool = False, output_schema: dict | None = None):
        self.capacity = capacity
        if (not isinstance(router, InferenceRouter)
                or (capacity is not None and (not isinstance(capacity, ModelContext) or max_input_tokens is not None))
                or (capacity is None and (type(max_input_tokens) is not int or max_input_tokens <= 0))):
            raise ValueError('candidate_router_configuration_invalid')
        if (not isinstance(task, TaskState) or not isinstance(task.task_id, str) or not task.task_id.strip()
                or not isinstance(task.user, str) or not task.user.strip()
                or not isinstance(task.project_id, str)):
            raise ValueError('candidate_router_task_identity_invalid')
        if cancellation_checker is not None and not callable(cancellation_checker):
            raise ValueError('candidate_router_configuration_invalid')
        if observation_progress is not None and not callable(observation_progress):
            raise ValueError('candidate_router_configuration_invalid')
        if (type(allow_owner_reminder) is not bool or type(allow_disposable_bash) is not bool
                or type(allow_owner_schedule) is not bool or type(allow_owner_host_bash) is not bool
                or type(allow_disposable_handoff) is not bool or type(allow_owner_mcp_write) is not bool
                or type(allow_owner_timer) is not bool
                or type(allow_owner_monitor) is not bool):
            raise ValueError('candidate_router_configuration_invalid')
        if not isinstance(tools, tuple):
            raise ValueError('candidate_router_tools_invalid')
        if (type(private_mail_summary) is not bool or type(answer_only) is not bool
                or ((private_mail_summary or answer_only) and (tools or output_schema is not None))):
            raise ValueError('candidate_router_configuration_invalid')
        self.private_mail_summary = private_mail_summary
        self.answer_only = answer_only or private_mail_summary
        catalog = []
        seen = set()
        for tool in tools:
            if (not isinstance(tool, ToolDescriptor) or tool.kind is not ToolKind.NATIVE
                    or (tool.read_only is not True and not (tool.read_only is False and
                        ((allow_owner_reminder and tool.tool_id == 'native.owner_reminder_create') or
                         (allow_owner_schedule and tool.tool_id == 'native.scheduled_task') or
                         (allow_owner_timer and tool.tool_id == 'native.owner_timer') or
                         (allow_owner_monitor and tool.tool_id == 'native.owner_monitor') or
                         (allow_disposable_handoff and tool.tool_id == OWNER_DISPOSABLE_HANDOFF_TOOL_ID) or
                         (allow_owner_mcp_write and tool.tool_id == WRITE_TOOL) or
                         ((allow_disposable_bash or allow_owner_host_bash) and tool.tool_id == 'native.bash'))))
                    or not isinstance(tool.tool_id, str)
                    or not tool.tool_id.strip() or tool.tool_id in seen
                    or not isinstance(tool.description, str) or not isinstance(tool.argument_schema, dict)):
                raise ValueError('candidate_router_tools_invalid')
            seen.add(tool.tool_id)
            catalog.append({'tool_id': tool.tool_id, 'description': tool.description,
                            'argument_schema': deepcopy(tool.argument_schema)})
        try:
            self._catalog_json = json.dumps(catalog, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError('candidate_router_tools_invalid') from exc
        if output_schema is not None and not isinstance(output_schema, dict):
            raise ValueError('candidate_router_configuration_invalid')
        if output_schema is not None:
            self._output_schema = deepcopy(output_schema)
        elif catalog:
            self._output_schema = action_schema(include_activity_intent=True)
        else:
            self._output_schema = reply_schema(answer_only=self.answer_only)
        self._catalog = catalog
        self._tool_ids = frozenset(seen)
        self.router = router
        self._task = task
        self._identity = (task.task_id, task.user, task.project_id)
        self.max_input_tokens = capacity.input_tokens if capacity else max_input_tokens
        self.cancellation_checker = cancellation_checker
        # Optional host callback must provide only currently authorized labels
        # for recorded observations and discoverable unread sources. The chooser
        # validates structure, not the host's authority or data provenance.
        self.observation_progress = observation_progress

    def _cancelled(self) -> bool:
        if self.cancellation_checker is None:
            return False
        try:
            return self.cancellation_checker() is not False
        except Exception:
            return True

    def __call__(self, projection: str, max_output_tokens: int) -> dict:
        return self.prepare(projection, max_output_tokens)()

    def prepare(self, projection: str, max_output_tokens: int, *,
                reply_language_sink: Callable[[str], None] | None = None,
                study_only: bool = False) -> Callable[[], dict]:
        """Check the exact request before the host reserves a provider call."""
        if not isinstance(projection, str) or type(max_output_tokens) is not int or max_output_tokens <= 0:
            raise ValueError('candidate_router_request_invalid')
        if self._cancelled():
            raise ValueError('candidate_router_cancelled')
        if (self._task.task_id, self._task.user, self._task.project_id) != self._identity:
            raise ValueError('candidate_router_task_identity_changed')
        if self.answer_only and (study_only or reply_language_sink is not None):
            raise ValueError('candidate_router_configuration_invalid')
        try:
            progress = (validate_source_progress(self.observation_progress())
                        if self.observation_progress is not None else None)
            schema = (action_schema(include_activity_intent=bool(self._catalog), include_reply_language=True,
                                    include_mcp_inventory_check=POST_WRITE_CHECK in self._output_schema.get('properties', {}))
                      if reply_language_sink is not None else deepcopy(self._output_schema))
            if 'owner_media' in self._task.metadata:
                from alphonse.agent_v2.owner_media import media_guidance
                guidance = media_guidance()
                if not guidance:
                    raise ValueError('owner_media_unavailable')
                projection += guidance
            request = make_request(projection=projection, catalog=self._catalog, output_schema=schema,
                cancellation_checker=self.cancellation_checker,
                task_id=self._identity[0], user=self._identity[1], project_id=self._identity[2],
                source_progress=progress, private_mail_summary=self.private_mail_summary, study_only=study_only)
        except Exception:
            raise ValueError('candidate_router_source_progress_unavailable') from None
        if (self._task.task_id, self._task.user, self._task.project_id) != self._identity:
            raise ValueError('candidate_router_task_identity_changed')
        if self._cancelled():
            raise ValueError('candidate_router_cancelled')
        # This matches the existing Codex JSON transport, but cannot attest
        # framing of another provider or hidden provider tokens.
        envelope = _json_envelope(request)
        envelope_bytes = len(envelope.encode('utf-8'))
        size = (self.capacity.measure(envelope, _codex_json_request(request)[0].output_schema)
                if self.capacity is not None else envelope_bytes)
        if self.max_input_tokens is not None and size > self.max_input_tokens:
            catalog_bytes = len(json.dumps(self._catalog, ensure_ascii=False).encode('utf-8')) if self._catalog and not study_only else 0
            context_bytes = len(projection.encode('utf-8'))
            instructions_bytes = len(request.prompt.encode('utf-8')) - context_bytes - catalog_bytes
            logger.info('candidate_router_input_preflight phase=%s envelope_bytes=%d estimated_tokens=%d ceiling_tokens=%d '
                        'context_bytes=%d instructions_bytes=%d catalog_bytes=%d schema_bytes=%d',
                        'study' if study_only else 'choice', envelope_bytes, size, self.max_input_tokens,
                        context_bytes, instructions_bytes, catalog_bytes,
                        len(json.dumps(request.output_schema).encode('utf-8')))
            raise ValueError('candidate_router_input_exceeds_reservation')
        if self.capacity is not None:
            self.capacity.request_tokens = size
        if reply_language_sink is None:
            return lambda: self._generate(request, max_output_tokens)
        return lambda: self._generate(request, max_output_tokens, reply_language_sink)

    def _generate(self, request, max_output_tokens: int, reply_language_sink=None) -> dict:
        if self._cancelled():
            raise ValueError('candidate_router_cancelled')
        if (self._task.task_id, self._task.user, self._task.project_id) != self._identity:
            raise ValueError('candidate_router_task_identity_changed')
        try:
            result = self.router.generate_json(request)
        except Exception as exc:
            # Forward only fixed categories, never raw provider output or
            # exception strings, into the claim-bound failure checkpoint.
            if type(exc) is ModelContextRejected:
                raise ModelContextRejected(exc.usage) from None
            if type(exc) is ModelResponseParseError:
                raise ModelResponseParseError(exc.response_stage, exc.usage) from None
            category = _simple_loop_failure_category(exc)
            allowed = {'model_not_configured', 'cli_missing', 'subscription_auth_unverified',
                       'authentication_required', 'cli_upgrade_required', 'provider_timeout',
                       'provider_usage_quota', 'empty_response', 'invalid_response', 'cancelled'}
            if category in allowed:
                raise ValueError('candidate_router_provider_' + category) from None
            raise ValueError('candidate_router_unavailable') from None
        if self._cancelled():
            raise ValueError('candidate_router_cancelled')
        if (self._task.task_id, self._task.user, self._task.project_id) != self._identity:
            raise ValueError('candidate_router_task_identity_changed')
        if not isinstance(result, InferenceResult):
            raise ValueError('candidate_router_result_invalid')
        usage = result.usage if isinstance(result.usage, dict) else {}
        raw = result.raw_response if isinstance(result.raw_response, str) else ''
        def output_size(text):
            return self.capacity.count(text) if self.capacity else len(text.encode('utf-8'))

        if output_size(raw) > max_output_tokens:
            raise ValueError('candidate_router_output_exceeds_reservation')
        if not isinstance(result.json_value, dict):
            raise ModelResponseParseError('outer_object', usage)
        try:
            rendered = json.dumps(result.json_value, ensure_ascii=False, allow_nan=False)
        except (ValueError, TypeError):
            raise ModelResponseParseError('outer_object', usage) from None
        if output_size(rendered) > max_output_tokens:
            raise ValueError('candidate_router_output_exceeds_reservation')
        selected = dict(result.json_value)
        language = reply_language_tag(selected.pop('reply_language', None)) if reply_language_sink is not None else None
        decision = normalize_action(selected, self._tool_ids,
            include_mcp_inventory_check=POST_WRITE_CHECK in self._output_schema.get('properties', {}))
        if self.answer_only and (decision['kind'] != 'answer' or set(selected) != set(request.output_schema['required'])):
            decision = {'kind': 'invalid'}
        if language is not None and decision['kind'] != 'invalid':
            reply_language_sink(language)
        decision['usage'] = {key: usage.get(key) if type(usage.get(key)) is int and usage[key] >= 0 else None
                             for key in ('input_tokens', 'output_tokens')}
        return decision
