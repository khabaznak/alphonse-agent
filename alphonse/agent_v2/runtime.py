"""Daemon-owned v2 runtime construction and lifecycle primitives."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Callable

from alphonse.agent_v2.care_widgets import CareRecords

from alphonse.agent_v2.core.core import AlphonseCore
from alphonse.agent_v2.core.core import CoreActivityEvent
from alphonse.agent_v2.core.core import CoreUiEvent
from alphonse.agent_v2.core.core import IntelligenceProcessor
from alphonse.agent_v2.core.core import MemoryRecord
from alphonse.agent_v2.core.core import PromptFile
from alphonse.agent_v2.core.core import StateSnapshot
from alphonse.agent_v2.core.core import ToolDescriptor
from alphonse.agent_v2.core.core import ToolRegistry
from alphonse.agent_v2.core.inference import InferenceRouter
from alphonse.agent_v2.core.intelligence.engine_router import EngineRoutingProcessor
from alphonse.agent_v2.intelligence_engine_settings import SQLiteIntelligenceEngineSettingsStore
from alphonse.agent_v2.core.io import IntegrationIdentity
from alphonse.agent_v2.core.io import SQLiteOutboundStore
from alphonse.agent_v2.core.io import V2IdentityResolver
from alphonse.agent_v2.core.io import CommunicationRouter
from alphonse.agent_v2.core.io import SQLiteCommunicationThreadStore
from alphonse.agent_v2.core.io import build_outbox_delivery_sink
from alphonse.agent_v2.core.messages import CommunicationChannel
from alphonse.agent_v2.core.messages import InMemoryMessageQueue
from alphonse.agent_v2.core.projects import ProjectStore
from alphonse.agent_v2.core.questions import SQLiteQuestionStore
from alphonse.agent_v2.core.scheduled_tasks import ScheduledTaskStore
from alphonse.agent_v2.core.state import reset_state
from alphonse.agent_v2.core.tools.registry.native import build_native_tool_registry
from alphonse.agent_v2.core.programs import ProgramRunner
from alphonse.agent_v2.integrations import IntegrationRegistry
from alphonse.agent_v2.integrations import SQLiteIntegrationStore
from alphonse.agent_v2.integrations import build_default_integration_registry
from alphonse.agent_v2.integrations.presence import PresenceProjector
from alphonse.agent_v2.inference_settings import InferenceSettingsRecord
from alphonse.agent_v2.inference_settings import SQLiteInferenceSettingsStore
from alphonse.agent_v2.inference_settings import build_inference_router_from_settings
from alphonse.agent_v2.agent_config import AgentConfigPromptLoader
from alphonse.agent_v2.agent_config import AgentConfigStore
from alphonse.agent_v2.agent_config import packaged_agent_config_dir
from alphonse.agent_v2.services.project_sessions import ProjectInboundRouter
from alphonse.agent_v2.services.project_sessions import SQLiteProjectSessionStore
from alphonse.agent_v2.users import V2UserStore
from alphonse.agent_v2.web_tools_settings import SQLiteWebToolsSettingsStore
from alphonse.agent_v2.code_mode_settings import SQLiteCodeModeSettingsStore
from alphonse.agent_v2.media_tools_settings import SQLiteMediaToolsSettingsStore
from alphonse.agent_v2.assets import SQLiteAssetStore
from alphonse.agent_v2.artifacts import SQLiteArtifactStore
from alphonse.agent_v2.skill_bindings import SkillBindings
from alphonse.agent_v2.project_checks import ProjectCheckService
from alphonse.agent_v2.artifact_resources import ArtifactResources
from alphonse.agent_v2.skills import SkillStore
from alphonse.agent_v2.memory_settings import SQLiteMemorySettingsStore
from alphonse.agent_v2.core.memory import LedgerMemory
from alphonse.agent_v2.core.memory.daily_ledger import DailyLedgerProjector
from alphonse.agent_v2.core.tools.registry.native.memory import build_search_memory_tool_definition, build_read_memory_source_tool_definition
from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.memory_sessions import SQLiteMemorySessionStore
from alphonse.agent_v2.system_one import SQLiteSystemOneSettingsStore
from alphonse.agent_v2.system_one import SystemOneSettings
from alphonse.agent_v2.system_one import build_system_one_provider


logger = logging.getLogger(__name__)


@dataclass
class InMemoryInternalState:
    value: StateSnapshot = field(default_factory=StateSnapshot)

    def update(self, snapshot: StateSnapshot) -> None:
        self.value = snapshot

    def snapshot(self) -> StateSnapshot:
        return self.value


class NullPromptLoader:
    def load(self, name: str) -> PromptFile:
        return PromptFile(name=name, content="")


class NullMemory:
    def write(self, record: MemoryRecord) -> None:
        _ = record

    def read(self, path: str) -> MemoryRecord | None:
        _ = path
        return None


@dataclass
class V2RuntimeHost:
    """Long-lived runtime shared by daemon and interface clients."""

    user: str
    queue: Any
    channel: CommunicationChannel
    visible_state: InMemoryInternalState
    processor: IntelligenceProcessor
    core: AlphonseCore
    question_store: SQLiteQuestionStore
    project_store: ProjectStore
    schedule_store: ScheduledTaskStore
    owner_schedule_store: ScheduledTaskStore | None
    outbox: SQLiteOutboundStore
    identity_resolver: V2IdentityResolver
    integration_store: SQLiteIntegrationStore
    integration_registry: IntegrationRegistry
    presence_projector: PresenceProjector
    inference_settings_store: SQLiteInferenceSettingsStore
    intelligence_engine_settings_store: SQLiteIntelligenceEngineSettingsStore
    agent_config_store: AgentConfigStore
    project_session_store: SQLiteProjectSessionStore
    memory_session_store: SQLiteMemorySessionStore
    inbound_router: ProjectInboundRouter
    user_store: V2UserStore
    web_tools_settings_store: SQLiteWebToolsSettingsStore
    code_mode_settings_store: SQLiteCodeModeSettingsStore
    media_tools_settings_store: SQLiteMediaToolsSettingsStore
    asset_store: SQLiteAssetStore
    artifact_store: SQLiteArtifactStore
    memory_settings_store: SQLiteMemorySettingsStore
    system_one_settings_store: SQLiteSystemOneSettingsStore
    skill_store: SkillStore
    communication_router: CommunicationRouter
    conversation_store: SQLiteConversationStore
    project_checks: ProjectCheckService | None = None
    coding_skill_service: Any | None = None
    coding_skill_error: str = ""
    integration_management: Any | None = None
    mcp_management: Any | None = None
    owner_gmail_service: Any | None = None
    owner_outlook_service: Any | None = None
    owner_calendar_service: Any | None = None
    owner_gmail_search_service: Any | None = None
    # #6 installs the protected native adapter; skill selection grants no access.
    care_records: CareRecords | None = None
    integration_runtimes: list[Any] = field(default_factory=list)
    active_project_id: str = ""
    ui_events: list[CoreUiEvent] = field(default_factory=list)
    activity_events: list[CoreActivityEvent] = field(default_factory=list)
    telemetry_events: list[dict[str, Any]] = field(default_factory=list)

    def record_telemetry(self, event: dict[str, Any]) -> None:
        _record_runtime_telemetry(self.telemetry_events, event)


def build_runtime_host(
    *,
    user: str = "local",
    user_store: V2UserStore | None = None,
    inference: InferenceRouter | None = None,
    tools: ToolRegistry | None = None,
    processor: IntelligenceProcessor | None = None,
    question_store: SQLiteQuestionStore | None = None,
    project_store: ProjectStore | None = None,
    schedule_store: ScheduledTaskStore | None = None,
    outbox: SQLiteOutboundStore | None = None,
    identity_resolver: V2IdentityResolver | None = None,
    integration_store: SQLiteIntegrationStore | None = None,
    integration_registry: IntegrationRegistry | None = None,
    inference_settings_store: SQLiteInferenceSettingsStore | None = None,
    intelligence_engine_settings_store: SQLiteIntelligenceEngineSettingsStore | None = None,
    agent_config_store: AgentConfigStore | None = None,
    project_session_store: SQLiteProjectSessionStore | None = None,
    memory_session_store: SQLiteMemorySessionStore | None = None,
    messages: Any | None = None,
    web_tools_settings_store: SQLiteWebToolsSettingsStore | None = None,
    code_mode_settings_store: SQLiteCodeModeSettingsStore | None = None,
    media_tools_settings_store: SQLiteMediaToolsSettingsStore | None = None,
    asset_store: SQLiteAssetStore | None = None,
    artifact_store: SQLiteArtifactStore | None = None,
    memory_settings_store: SQLiteMemorySettingsStore | None = None,
    system_one_settings_store: SQLiteSystemOneSettingsStore | None = None,
    communication_thread_store: SQLiteCommunicationThreadStore | None = None,
    conversation_store: SQLiteConversationStore | None = None,
    skill_store: SkillStore | None = None,
    coding_skill_service: Any | None = None,
    experimental_owner_read: bool = False,
    owner_selected_draft_sink: Callable[[Any], None] | None = None,
) -> V2RuntimeHost:
    if type(experimental_owner_read) is not bool or (not experimental_owner_read and owner_selected_draft_sink is not None):
        raise ValueError('owner_read_runtime_configuration_invalid')
    if experimental_owner_read and (processor is not None or not callable(owner_selected_draft_sink)):
        raise ValueError('owner_read_runtime_configuration_invalid')
    reset_state()
    provided_tools = tools is not None
    queue = messages or InMemoryMessageQueue()
    user_store = user_store or V2UserStore()
    conversation_store = conversation_store or SQLiteConversationStore()
    skill_store = skill_store or SkillStore(user_store.skills_root())
    coding_skill_error = ""
    if coding_skill_service is None:
        from alphonse.agent_v2.coding_skill_runtime import build_configured_coding_skill_service
        try:
            coding_skill_service = build_configured_coding_skill_service(users=user_store, skills=skill_store)
        except (ValueError, OSError, sqlite3.Error) as exc:
            reason = str(exc)
            coding_skill_error = reason if reason.startswith(('coding_skill_', 'coding_container_', 'coding_agent_')) else 'coding_skill_configuration_unavailable'
            logger.warning('Codex skill delegation unavailable: %s', coding_skill_error)
    intelligence_engine_settings_store = intelligence_engine_settings_store or SQLiteIntelligenceEngineSettingsStore()
    channel = CommunicationChannel(
        queue,
        conversation_store=conversation_store,
        intelligence_engine_provider=lambda project_id: intelligence_engine_settings_store.get().engine_for(project_id),
    )
    visible_state = InMemoryInternalState()
    if processor is None and not experimental_owner_read:
        # An embedded host must register a processor explicitly. The daemon
        # installs the claim-bound owner worker below; legacy stamps never
        # silently run as new simple-loop work.
        processor = EngineRoutingProcessor()
    web_tools_settings_store = web_tools_settings_store or SQLiteWebToolsSettingsStore()
    code_mode_settings_store = code_mode_settings_store or SQLiteCodeModeSettingsStore()
    media_tools_settings_store = media_tools_settings_store or SQLiteMediaToolsSettingsStore()
    asset_store = asset_store or SQLiteAssetStore(users_root=user_store.users_root)
    artifact_store = artifact_store or SQLiteArtifactStore()
    # Generic embedded/test hosts are intentionally ephemeral. The daemon
    # injects the durable store explicitly.
    memory_settings_store = memory_settings_store or SQLiteMemorySettingsStore()
    system_one_settings_store = system_one_settings_store or SQLiteSystemOneSettingsStore()
    tools = tools or build_native_tool_registry(web_tools_settings_store.get(), asset_store, media_tools_settings_store.get(), artifact_store, user_store=user_store, skill_store=skill_store)
    inference_settings_store = inference_settings_store or SQLiteInferenceSettingsStore()
    # The persistent daemon passes `AgentConfigStore.default()`.
    # Generic test and helper runtimes only need the package defaults.
    agent_config_store = agent_config_store or AgentConfigStore(packaged_agent_config_dir())
    project_session_store = project_session_store or SQLiteProjectSessionStore()
    memory_session_store = memory_session_store or SQLiteMemorySessionStore()
    inference = inference or build_inference_router_from_settings(inference_settings_store.get())
    question_store = question_store or SQLiteQuestionStore()
    outbox = outbox or SQLiteOutboundStore()
    if experimental_owner_read:
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_integration_inventory import build_inventory_tool
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_clock import OWNER_CLOCK_TOOL_ID, build_owner_clock_tool_definition
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedules import OWNER_SCHEDULES_TOOL_ID, build_owner_schedules_tool_definition
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail import OWNER_GMAIL_TOOL_ID, build_owner_gmail_tool_definition
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_reminder_create import OWNER_REMINDER_CREATE_TOOL_ID, build_owner_reminder_create_tool_definition
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_monitor import OWNER_MONITOR_TOOL_ID, build_monitor_tool_definition
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_named_skill import OWNER_NAMED_SKILL_TOOL_ID, build_owner_named_skill_tool_definition
        if tools.get(OWNER_CLOCK_TOOL_ID) is not None:
            raise ValueError('owner_clock_tool_conflict')
        tools.register(build_owner_clock_tool_definition())
        tools.register(build_inventory_tool())
        if tools.get(OWNER_SCHEDULES_TOOL_ID) is not None:
            raise ValueError('owner_schedules_tool_conflict')
        tools.register(build_owner_schedules_tool_definition())
        if tools.get(OWNER_REMINDER_CREATE_TOOL_ID) is not None:
            raise ValueError('owner_reminder_tool_conflict')
        tools.register(build_owner_reminder_create_tool_definition())
        if tools.get(OWNER_MONITOR_TOOL_ID) is not None:
            raise ValueError('owner_monitor_tool_conflict')
        tools.register(build_monitor_tool_definition())
        if tools.get(OWNER_GMAIL_TOOL_ID) is not None:
            raise ValueError('owner_gmail_tool_conflict')
        tools.register(build_owner_gmail_tool_definition())
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_outlook import (
            OWNER_OUTLOOK_TOOL_ID, build_owner_outlook_tool_definition,
        )
        if tools.get(OWNER_OUTLOOK_TOOL_ID) is not None:
            raise ValueError('owner_outlook_tool_conflict')
        tools.register(build_owner_outlook_tool_definition())
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_calendar import (
            OWNER_CALENDAR_TOOL_ID, build_owner_calendar_tool_definition,
        )
        if tools.get(OWNER_CALENDAR_TOOL_ID) is not None:
            raise ValueError('owner_calendar_tool_conflict')
        tools.register(build_owner_calendar_tool_definition())
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_calendar_edit import (
            OWNER_CALENDAR_EDIT_TOOL_ID, build_owner_calendar_edit_tool_definition,
        )
        if tools.get(OWNER_CALENDAR_EDIT_TOOL_ID) is not None:
            raise ValueError('owner_calendar_edit_tool_conflict')
        tools.register(build_owner_calendar_edit_tool_definition())
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail_search import (
            OWNER_GMAIL_SEARCH_TOOL_ID, build_owner_gmail_search_tool_definition,
        )
        if tools.get(OWNER_GMAIL_SEARCH_TOOL_ID) is not None:
            raise ValueError('owner_gmail_search_tool_conflict')
        tools.register(build_owner_gmail_search_tool_definition())
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_mcp import build_tool_definitions as build_mcp_tools
        for definition in build_mcp_tools():
            if tools.get(definition.descriptor.tool_id) is not None:
                raise ValueError('owner_mcp_tool_conflict')
            tools.register(definition)
        if tools.get(OWNER_NAMED_SKILL_TOOL_ID) is not None:
            raise ValueError('owner_named_skill_tool_conflict')
        tools.register(build_owner_named_skill_tool_definition())
        # The daemon supplies the fenced owner worker and durable stores;
        # embedded hosts must opt in and provide the selected-draft sink.
        from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_read_processor import (
            OwnerReadConversationProcessor, authorize_trusted_owner_claim,
        )
        from alphonse.agent_v2.core.intelligence.simple_loop.single_loop_checkpoint import ExperimentalCheckpointStore
        from alphonse.agent_v2.core.intelligence.simple_loop.task_budget import SQLiteTaskBudgetStore
        try:
            if (type(queue) is not SQLiteMessageQueue or queue.experimental_claim_fencing is not True
                    or queue.db_path == ':memory:' or user_store.db_path == ':memory:'
                    or question_store.db_path == ':memory:' or conversation_store.db_path == ':memory:'
                    or type(outbox) is not SQLiteOutboundStore or outbox.db_path == ':memory:'
                    or not os.path.samefile(queue.db_path, user_store.db_path)
                    or not os.path.samefile(queue.db_path, question_store.db_path)
                    or not os.path.samefile(queue.db_path, conversation_store.db_path)
                    or not os.path.samefile(queue.db_path, outbox.db_path)):
                raise ValueError('owner_read_runtime_store_mismatch')
        except (AttributeError, OSError):
            raise ValueError('owner_read_runtime_store_mismatch') from None

        def _atomic_only_checkpoint(*_args: Any) -> None:
            raise RuntimeError('owner_read_unfenced_checkpoint_forbidden')

        candidate = OwnerReadConversationProcessor(
            users=user_store, budgets=SQLiteTaskBudgetStore(queue.db_path),
            authorize_claim=authorize_trusted_owner_claim, save_checkpoint=_atomic_only_checkpoint,
            atomic_checkpoints=ExperimentalCheckpointStore(question_store),
            selected_draft_sink=owner_selected_draft_sink,
        )
        # Retired-engine stamps never dispatch to the owner processor.
        processor = EngineRoutingProcessor(owner_read_candidate=candidate)
    project_store = project_store or ProjectStore()
    artifact_store.capture_legacy_roots(project_store)
    artifact_resources = ArtifactResources(artifact_store, skill_store, project_store, repository_root=user_store.artifacts_root, is_admin=user_store.is_admin)
    if user_store.workspace_root() is not None:
        artifact_resources.ensure_repository()
    # Legacy rows remain solely for migration/provenance and privacy guards.
    schedule_store = schedule_store or ScheduledTaskStore()
    owner_schedule_store = (ScheduledTaskStore(queue.db_path)
        if experimental_owner_read and getattr(queue, 'db_path', ':memory:') != ':memory:' else None)
    def _scheduled_delivery_allowed(message: Any) -> bool:
        metadata = message.metadata
        scheduled = schedule_store.get_task(str(metadata.get("scheduled_task_id") or ""))
        if scheduled is None:
            return False
        if scheduled.status == "cancelled":
            schedule_store.mark_occurrence_cancelled(str(metadata.get("occurrence_key") or ""))
            return False
        if (scheduled.status not in {"active", "paused", "completed"}
                or not schedule_store.occurrence_belongs_to_schedule(
                    occurrence_key=str(metadata.get("occurrence_key") or ""),
                    scheduled_task_id=scheduled.scheduled_task_id,
                )):
            return False
        if metadata.get("scheduled_question"):
            question = question_store.get_question(message.question_id) if message.question_id else None
            if question is None or question.status != "pending":
                if question is not None and question.status in {"cancelled", "expired"}:
                    schedule_store.mark_occurrence_cancelled(str(metadata.get("occurrence_key") or ""))
                return False
        recipient = str(scheduled.origin_channel.get("reminder_recipient_user_id") or "").strip()
        if metadata.get("scheduled_delivery_evidence") or metadata.get("scheduled_question"):
            recipient = str(message.audience_user_id or "")
        if recipient:
            if recipient != message.audience_user_id:
                schedule_store.mark_occurrence_failed(str(metadata.get("occurrence_key") or ""), error="scheduled_delivery_recipient_changed")
                return False
            resolved = communication_router.resolver.resolve_outbound_address(
                alphonse_user_id=recipient, preferred_integration_id=message.integration_id,
            )
            address = resolved.address if resolved.resolved else None
            permitted = bool(address is not None and address.alphonse_user_id == recipient and
                             (address.integration_id, address.provider_key, address.channel_target) ==
                             (message.integration_id, message.provider_key, message.channel_target))
            if not permitted:
                schedule_store.mark_occurrence_failed(str(metadata.get("occurrence_key") or ""), error="scheduled_delivery_recipient_unavailable")
            return permitted
        return True
    outbox.scheduled_delivery_guard = _scheduled_delivery_allowed
    integration_store = integration_store or SQLiteIntegrationStore()
    skill_bindings = SkillBindings(integration_store, user_store, skill_store)
    artifact_resources.bindings = skill_bindings
    communication_thread_store = communication_thread_store or SQLiteCommunicationThreadStore()
    def _compact_memory(source: str) -> str:
        from alphonse.agent_v2.core.inference import InferencePurpose, InferenceRequest
        result = inference.generate_markdown(InferenceRequest(
            prompt="Summarize this conversation ledger for the next ledger. Preserve active context, decisions, commitments, and unresolved work. Return concise Markdown only.\n\n" + source,
            purpose=InferencePurpose.MEMORY_COMPACTION,
        ))
        return str(result.content or "")

    def _summarize_daily_conversation(source: str) -> str:
        from alphonse.agent_v2.core.inference import InferencePurpose, InferenceRequest
        result = inference.generate_markdown(InferenceRequest(
            prompt=(
                "Write a brief narrative summary of the previous day's household conversation. "
                "Preserve time-sensitive facts, decisions, commitments, and unresolved questions. "
                "Do not add facts. Return Markdown only.\n\n" + source
            ),
            purpose=InferencePurpose.MEMORY_COMPACTION,
        ))
        return str(result.content or "")

    conversation_store.set_daily_ledger_projector(DailyLedgerProjector(
        conversation_store=conversation_store,
        users_root=user_store.users_root,
        timezone_provider=user_store.timezone,
        summarizer=_summarize_daily_conversation,
    ))
    from alphonse.agent_v2.core.memory.knowledge import KnowledgeMemory, KnowledgeStore
    from alphonse.agent_v2.core.memory.extraction import extraction_prompt

    def _extract_knowledge(payload: dict[str, Any], owner: str, *, cancel_checker: Callable | None = None) -> Any:
        from alphonse.agent_v2.core.inference import InferencePurpose, InferenceRequest
        # Do not pay for extraction when bounded review is unavailable/disabled.
        if core.system_one is None:
            raise RuntimeError("knowledge_review_unavailable")
        return core.inference.generate_json(InferenceRequest(
            prompt=extraction_prompt(payload), purpose=InferencePurpose.MEMORY_EXTRACTION, user=owner,
            cancel_checker=cancel_checker,
        )).json_value

    def _review_knowledge(payload: dict[str, Any], candidates: list[dict[str, Any]]) -> list[bool]:
        provider = core.system_one
        if provider is None:
            raise RuntimeError("knowledge_review_unavailable")
        return provider.review_memory_candidates(payload, candidates)

    def _compare_knowledge(pairs: list[Any]) -> list[str]:
        if core.system_one is None:
            raise RuntimeError("knowledge_review_unavailable")
        return core.system_one.compare_memory_claims(pairs)

    def _select_knowledge_support(source: Any, existing: list[Any]) -> list[str]:
        if core.system_one is None:
            raise RuntimeError("knowledge_review_unavailable")
        return core.system_one.select_memory_support(source, existing)

    knowledge = KnowledgeMemory(
        store=KnowledgeStore(conversation_store.db_path), conversations=conversation_store,
        extractor=_extract_knowledge, reviewer=_review_knowledge,
        schedule_resolver=lambda schedule_id, owner: schedule_store.get_task_for_owner(schedule_id, owner_user_id=owner),
        comparison_reviewer=_compare_knowledge, support_selector=_select_knowledge_support,
    )
    memory = LedgerMemory(
        users_root=user_store.users_root,
        settings_store=memory_settings_store,
        summarizer=_compact_memory,
        knowledge=knowledge,
        project_root_provider=lambda project_id: (
            project.root_path if (project := project_store.get_project(project_id, requester_is_admin=True)) is not None else None
        ),
        closed_session_ids_provider=lambda project_id: {
            item.session_id for item in memory_session_store.list(project_id, include_closed=True, include_system=True) if item.status == "closed"
        },
    )
    register_tool = getattr(tools, "register", None)
    if callable(register_tool) and getattr(tools, "get_definition", lambda _name: None)("native.search_memory") is None:
        register_tool(build_search_memory_tool_definition())
    if callable(register_tool) and getattr(tools, "get_definition", lambda _name: None)("native.read_memory_source") is None:
        register_tool(build_read_memory_source_tool_definition())
    integration_registry = integration_registry or build_default_integration_registry()
    presence_projector = PresenceProjector()
    identity_resolver = identity_resolver or build_identity_resolver(integration_store, user_store=user_store)
    communication_router = CommunicationRouter(users=user_store, resolver=identity_resolver, outbox=outbox, threads=communication_thread_store)
    delivery_sink = build_outbox_delivery_sink(
        outbox=outbox,
        identity_resolver=identity_resolver,
        communication_router=communication_router,
        conversation_store=conversation_store,
    )
    inbound_router = ProjectInboundRouter(
        channel=channel,
        outbox=outbox,
        projects=project_store,
        sessions=project_session_store,
        memory_sessions=memory_session_store,
        question_store=question_store,
        memory=memory,
        is_admin=user_store.is_admin,
        managed_root=user_store.managed_project_root,
        communication_router=communication_router,
        correlation_authorizer=lambda correlation_id, respondent_user_id: question_store.is_pending_correlation_respondent(
            correlation_id=correlation_id,
            respondent_user_id=respondent_user_id,
        ),
    )
    ui_events: list[CoreUiEvent] = []
    activity_events: list[CoreActivityEvent] = []
    telemetry_events: list[dict[str, Any]] = []
    telemetry_sink = lambda event: _record_runtime_telemetry(telemetry_events, event)
    _append_router_telemetry_sink(inference, telemetry_sink)

    def _activity_sink(event: CoreActivityEvent) -> None:
        presence_projector.on_activity(event)
        activity_events.append(event)

    core = AlphonseCore(
        intelligence=processor,
        messages=queue,
        tools=tools,
        prompts=AgentConfigPromptLoader.from_store(agent_config_store),
        state=visible_state,
        memory=memory,
        conversation_store=conversation_store,
        inference=inference,
        ui_event_sink=ui_events.append,
        question_store=question_store,
        project_store=project_store,
        schedule_store=schedule_store,
        delivery_sink=delivery_sink,
        user_context_provider=user_store.read_user_context,
        user_timezone_provider=lambda user_id: user_store.timezone(user_id),
        identity_resolver=identity_resolver,
        program_runner=ProgramRunner(settings_provider=code_mode_settings_store.get),
        activity_sink=_activity_sink,
        telemetry_sink=telemetry_sink,
        system_one=build_system_one_provider(system_one_settings_store.get()),
        skill_store=skill_store,
        artifact_resources=artifact_resources,
        skill_bindings=skill_bindings,
        asset_store=asset_store,
    )
    runtime = V2RuntimeHost(
        project_checks=ProjectCheckService(project_store, skill_bindings),
        user=str(user or (user_store.admin_user().user_id if user_store.admin_user() else "local")).strip() or "local",
        queue=queue,
        channel=channel,
        visible_state=visible_state,
        processor=processor,
        core=core,
        question_store=question_store,
        project_store=project_store,
        schedule_store=schedule_store,
        owner_schedule_store=owner_schedule_store,
        outbox=outbox,
        identity_resolver=identity_resolver,
        integration_store=integration_store,
        integration_registry=integration_registry,
        presence_projector=presence_projector,
        inference_settings_store=inference_settings_store,
        intelligence_engine_settings_store=intelligence_engine_settings_store,
        agent_config_store=agent_config_store,
        project_session_store=project_session_store,
        memory_session_store=memory_session_store,
        inbound_router=inbound_router,
        user_store=user_store,
        web_tools_settings_store=web_tools_settings_store,
        code_mode_settings_store=code_mode_settings_store,
        media_tools_settings_store=media_tools_settings_store,
        asset_store=asset_store,
        artifact_store=artifact_store,
        memory_settings_store=memory_settings_store,
        system_one_settings_store=system_one_settings_store,
        skill_store=skill_store,
        coding_skill_service=coding_skill_service,
        coding_skill_error=coding_skill_error,
        communication_router=communication_router,
        conversation_store=conversation_store,
        ui_events=ui_events,
        activity_events=activity_events,
        telemetry_events=telemetry_events,
    )
    from alphonse.agent_v2.integration_management import IntegrationManagement
    from alphonse.agent_v2.integrations.mcp_management import McpManagement
    runtime.integration_management = IntegrationManagement(runtime)
    runtime.mcp_management = McpManagement(runtime.integration_store, runtime.user_store)
    if not provided_tools:
        refresh_runtime_artifacts(runtime)
    return runtime


def refresh_runtime_web_tools(runtime: V2RuntimeHost) -> None:
    """Apply Web Tools settings to tasks started after this call."""
    refresh_runtime_artifacts(runtime)


def refresh_runtime_media_tools(runtime: V2RuntimeHost) -> None:
    """Apply verified local media-tool settings to tasks started after this call."""
    refresh_runtime_artifacts(runtime)


def refresh_runtime_artifacts(runtime: V2RuntimeHost) -> None:
    """Refresh native management tools after artifact catalog or skill changes."""
    registry = build_native_tool_registry(runtime.web_tools_settings_store.get(), runtime.asset_store, runtime.media_tools_settings_store.get(), runtime.artifact_store, lambda: refresh_runtime_artifacts(runtime), runtime.user_store, runtime.skill_store, management_runtime=runtime, coding_skill_service=runtime.coding_skill_service)
    # Preserve the opt-in owner's native capability across catalog refreshes.
    if isinstance(runtime.processor, EngineRoutingProcessor) and runtime.processor.owner_read_candidate is not None:
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_integration_inventory import build_inventory_tool
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_clock import build_owner_clock_tool_definition
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedules import build_owner_schedules_tool_definition
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail import build_owner_gmail_tool_definition
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_reminder_create import build_owner_reminder_create_tool_definition
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_named_skill import build_owner_named_skill_tool_definition
        registry.register(build_owner_clock_tool_definition())
        registry.register(build_inventory_tool())
        registry.register(build_owner_schedules_tool_definition())
        registry.register(build_owner_reminder_create_tool_definition())
        registry.register(build_owner_gmail_tool_definition())
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_outlook import build_owner_outlook_tool_definition
        registry.register(build_owner_outlook_tool_definition())
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_calendar import build_owner_calendar_tool_definition
        registry.register(build_owner_calendar_tool_definition())
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_calendar_edit import build_owner_calendar_edit_tool_definition
        registry.register(build_owner_calendar_edit_tool_definition())
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail_search import build_owner_gmail_search_tool_definition
        registry.register(build_owner_gmail_search_tool_definition())
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_mcp import build_tool_definitions as build_mcp_tools
        for definition in build_mcp_tools():
            registry.register(definition)
        registry.register(build_owner_named_skill_tool_definition())
    # Artifact programs are not members of the executable tool registry.
    runtime.core.tools = registry


def build_default_runtime_inference_router() -> InferenceRouter:
    return build_inference_router_from_settings(SQLiteInferenceSettingsStore().get())


def refresh_runtime_inference(runtime: V2RuntimeHost, settings: InferenceSettingsRecord | None = None) -> InferenceSettingsRecord:
    """Apply saved settings to subsequently started core tasks.

    `AlphonseCore.step` captures its router in its loop context, so replacing the
    router here cannot alter a task already being processed.
    """
    selected = settings or runtime.inference_settings_store.get()
    router = build_inference_router_from_settings(selected)
    _append_router_telemetry_sink(router, runtime.record_telemetry)
    runtime.core.inference = router
    return selected


def refresh_runtime_system_one(runtime: V2RuntimeHost, settings: SystemOneSettings | None = None) -> SystemOneSettings:
    """Apply validated System One settings to tasks started after this call."""
    selected = settings or runtime.system_one_settings_store.get()
    runtime.core.system_one = build_system_one_provider(selected)
    return selected


def _append_router_telemetry_sink(router: InferenceRouter, sink: Callable[[dict[str, Any]], None]) -> None:
    """Fan runtime collection into a router without discarding an injected sink."""
    existing = router.telemetry_sink
    if existing is None:
        router.telemetry_sink = sink
        return
    if existing is sink:
        return

    def _fanout(event: dict[str, Any]) -> None:
        existing(event)
        sink(event)

    router.telemetry_sink = _fanout


def _record_runtime_telemetry(events: list[dict[str, Any]], event: dict[str, Any]) -> None:
    item = dict(event)
    events.append(item)
    if len(events) > 2_000:
        del events[:-2_000]
    logger.info("execution_telemetry %s", json.dumps(item, ensure_ascii=False, sort_keys=True, default=str))


def build_identity_resolver(store: SQLiteIntegrationStore, *, user_store: V2UserStore | None = None) -> V2IdentityResolver:
    # Desktop is the local interface. Keep the historic ``tui`` identity for
    # already-stored addresses, while preferring Desktop for provider defaults.
    identities = [IntegrationIdentity("desktop", "tui"), IntegrationIdentity("tui", "tui")]
    identities.extend(
        IntegrationIdentity(record.integration_id, record.provider_key)
        for record in store.list_enabled()
    )
    return V2IdentityResolver(tuple(identities), user_store=user_store)


def refresh_runtime_identity_resolver(runtime: V2RuntimeHost) -> None:
    runtime.identity_resolver = build_identity_resolver(runtime.integration_store, user_store=runtime.user_store)
    runtime.communication_router.resolver = runtime.identity_resolver
    runtime.core.delivery_sink = build_outbox_delivery_sink(
        outbox=runtime.outbox,
        identity_resolver=runtime.identity_resolver,
        communication_router=runtime.communication_router,
        conversation_store=runtime.conversation_store,
    )


def start_runtime_integrations(
    runtime: V2RuntimeHost,
    *,
    on_message_queued: Any | None = None,
    on_outbox_delivered: Any | None = None,
    on_outbox_failed: Any | None = None,
) -> list[Any]:
    stop_runtime_integrations(runtime)
    refresh_runtime_identity_resolver(runtime)
    started: list[Any] = []
    for record in runtime.integration_store.list_enabled():
        descriptor = runtime.integration_registry.get(record.provider_key)
        if descriptor is None or descriptor.runtime_factory is None:
            continue
        try:
            integration_runtime = descriptor.runtime_factory(
                record=record,
                channel=runtime.channel,
                inbound_router=runtime.inbound_router,
                outbox=runtime.outbox,
                identity_resolver=runtime.identity_resolver,
                owner_user_id=runtime.user,
                on_message_queued=on_message_queued,
                on_outbox_delivered=on_outbox_delivered,
                on_outbox_failed=on_outbox_failed,
                presence_projector=runtime.presence_projector,
                access_request_store=runtime.user_store,
                asset_store=runtime.asset_store,
                stt_settings_provider=lambda: runtime.media_tools_settings_store.get().stt,
            )
            integration_runtime.start()
        except Exception:
            continue
        presence_adapter = getattr(integration_runtime, "presence_adapter", None)
        if presence_adapter is not None:
            runtime.presence_projector.register(record.integration_id, presence_adapter)
        started.append(integration_runtime)
    runtime.integration_runtimes = started
    return started


def stop_runtime_integrations(runtime: V2RuntimeHost) -> None:
    for integration_runtime in list(runtime.integration_runtimes):
        integration_id = str(getattr(integration_runtime, "integration_id", "") or "").strip()
        if integration_id:
            runtime.presence_projector.unregister(integration_id)
        stop = getattr(integration_runtime, "stop", None)
        if callable(stop):
            stop()
    runtime.integration_runtimes = []
