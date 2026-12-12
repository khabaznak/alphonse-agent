"""Revalidate durable owner-read observations before candidate recovery.

This is a read-only component, not an enabled daemon recovery path. It never
replays an in-flight operation or settles an uncertain model call or delivery.
"""
from __future__ import annotations
from datetime import datetime

import json
import hmac

from alphonse.agent_v2.core.core import CoreLoopContext
from alphonse.agent_v2.core.tools.registry.native.memory import (
    READ_MEMORY_SOURCE_TOOL_ID, SEARCH_MEMORY_TOOL_ID, revalidate_conversation_observation,
    execute_search_memory, execute_read_memory_source, conversation_read_sequences, conversation_search_sequences,
)
from .owner_atomic_checkpoint import OwnerAtomicCheckpoint, observation_digest, valid_tool_outcome_binding
from .owner_mcp_reply import delivery_budget_fits, unresolved_delivery_usage
from .owner_tool_outcome import owner_history_read_binding, withdrawable_read_field, withdrawable_read_receipt
from .owner_clock import OWNER_CLOCK_TOOL_ID, valid_clock_observation
from .owner_household_context import HOUSEHOLD_TOOL_ID, execute_household
from .owner_integration_inventory import INVENTORY_TOOL_ID, valid_inventory
from .owner_reminder_create import OWNER_REMINDER_CREATE_TOOL_ID, REMINDER_REJECTION, valid_reminder_observation
from .owner_disposable_handoff import DisposableHandoffService, OWNER_DISPOSABLE_HANDOFF_TOOL_ID
from .owner_schedule_create import SCHEDULED_TASK_TOOL_ID, valid_schedule_observation
from .owner_schedule_cancel import valid_cancel_observation
from .owner_gmail import OWNER_GMAIL_TOOL_ID, valid_owner_gmail
from .owner_outlook import OWNER_OUTLOOK_TOOL_ID, valid_owner_outlook
from .owner_calendar import OWNER_CALENDAR_TOOL_ID, valid_owner_calendar
from .owner_calendar_edit import OWNER_CALENDAR_EDIT_TOOL_ID, valid_calendar_edit_observation
from .owner_gmail_search import OWNER_GMAIL_SEARCH_TOOL_ID, valid_owner_gmail_search
from . import owner_mcp
from .owner_mcp_inventory import ENABLED_INTEGRATIONS, POST_WRITE_CHECK, verified_power_result
from .owner_schedules import OWNER_SCHEDULES_TOOL_ID, execute_owner_schedules, valid_schedules_observation
from alphonse.agent_v2.core.tools.registry.native.skill_catalog import SKILL_CATALOG_TOOL_ID, execute_skill_catalog, validate_skill_catalog_observation
from .owner_named_skill import OWNER_NAMED_SKILL_TOOL_ID, execute_owner_named_skill, validate_owner_named_skill
from .owner_knowledge_snapshot import (OWNER_KNOWLEDGE_TOOL_ID, snapshot_owner_knowledge,
                                       owner_knowledge_projection)
from .dojo_bash_guard import valid_dojo_observation, valid_dojo_session
from .owner_web import WEB_TOOL_IDS, valid_web_observation


class OwnerRecoveryUnavailable(Exception):
    """No durable owner state can safely be exposed for continuation."""


class _PrivateReadUnavailable(OwnerRecoveryUnavailable):
    """A known private read failed its current authority check."""

    def __init__(self, evidence_ref):
        self.evidence_ref = evidence_ref
        super().__init__('owner_recovery_unavailable')


def restore_owner_read_observations(checkpoint: OwnerAtomicCheckpoint, context: CoreLoopContext, *, expected_version: int,
                                    allow_completed: bool = False, withheld_private_reads: set[str] | None = None,
                                    managed_gmail_acquisition=None):
    """Load a quiescent checkpoint and re-read each actor-bound source.

    The two claim-bound loads bracket source I/O, but cannot prevent source or
    authority changes immediately afterwards. The eventual host must recheck
    at every use and must fence subsequent writes. No uncertain call is retried.
    """
    if (type(checkpoint) is not OwnerAtomicCheckpoint or not isinstance(context, CoreLoopContext)
            or context.messages is not checkpoint.queue or context.claim_receipt is not checkpoint.receipt
            or not callable(context.cancellation_checker) or context.conversation_store is None
            or type(expected_version) is not int or expected_version < 1):
        raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
    try:
        if context.cancellation_checker() is not False:
            raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
        saved, bindings = checkpoint.load(expected_version=expected_version)
        state = saved.state
        if (withheld_private_reads is not None and (not allow_completed
                or checkpoint.scheduled_origin or checkpoint.telegram_origin or withheld_private_reads)):
            raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
        managed_gmail = False
        if managed_gmail_acquisition is not None:
            if managed_gmail_acquisition.checkpoint is not checkpoint or allow_completed:
                raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
            managed_gmail = bool(managed_gmail_acquisition.resume_arguments())
        if (type(allow_completed) is not bool
                or state.status not in ({'running', 'completed', 'waiting_user'} if allow_completed else {'running'})
                or (state.inflight and not managed_gmail) or (unresolved_delivery_usage(saved.budget) if allow_completed
                                      else saved.budget.usage()['unknown_usage'])):
            raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
        # A reservation is an estimate; only actual aggregate work usage can
        # establish whether the task still fits while preserving final reserve.
        if not (delivery_budget_fits(saved.budget) if allow_completed else saved.budget.within_work_limits()):
            raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
        # Recheck the live owner claim and exact checkpoint before every
        # source operation. A single check around the complete batch would
        # allow later reads after revocation during an earlier read. SQLite
        # cannot fence access to a separate conversation store between this
        # point-in-time check and the actual read.
        def canonical(value):
            return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)

        def recheck():
            if context.cancellation_checker() is not False:
                raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
            current, current_bindings = checkpoint.load(expected_version=expected_version)
            if (canonical(saved.state.snapshot()) != canonical(current.state.snapshot())
                    or canonical(saved.budget.to_dict()) != canonical(current.budget.to_dict())
                    or canonical(bindings) != canonical(current_bindings)):
                raise OwnerRecoveryUnavailable('owner_recovery_unavailable')

        def mark_unavailable(ref, binding, observation):
            if (not withdrawable_read_receipt(binding['tool_id'], binding['arguments'], observation)
                    or observation_digest(observation) != binding['observation_sha256']):
                raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
            recheck()
            if withheld_private_reads is None:
                raise _PrivateReadUnavailable(ref)
            withheld_private_reads.add(ref)

        execution = context.tool_execution_context(checkpoint.task)
        service = getattr(context, '_dojo_handoff_service', None)

        def valid_handoff(args, observation):
            return (type(service) is DisposableHandoffService and isinstance(observation, dict)
                    and set(args) == {'worker', 'target', 'operation'}
                    and all(observation.get(key) == args[key] for key in args)
                    and service.valid_observation(actor=state.actor, parent_id=state.task_id, observation=observation))

        # Once the atomic scheduled effect is committed, its original clock is
        # historical evidence, not a fresh instruction to schedule again.
        historical_schedule_clock = (allow_completed and state.status == 'completed'
            and any(isinstance(item, dict) and item.get('tool_id') == SCHEDULED_TASK_TOOL_ID
                    for item in bindings.values()))
        deferred = getattr(context, 'owner_deferred_resume', None)
        historical_refs = frozenset(deferred['evidence_refs']) if deferred else frozenset()
        delivery_as_of = (datetime.fromisoformat(deferred['delivery_as_of'])
                          if allow_completed and deferred and 'delivery_as_of' in deferred else None)
        historical_clock = historical_schedule_clock or bool(historical_refs) or delivery_as_of is not None
        reconstructed = {}
        for ref in state.evidence_sources:
            item = bindings[ref]
            if isinstance(item, dict) and 'tool_outcome' in item:
                recheck()
                if not valid_tool_outcome_binding(item, state.actor, context):
                    raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
                reconstructed[ref] = {'actor': state.actor, 'tool_id': item['tool_id'],
                                      'arguments': item['arguments'], 'observation': item['tool_outcome']}
                continue
            host_bash = (isinstance(item, dict) and item.get('tool_id') == 'native.bash'
                         and 'host_bash_observation' in item)
            reminder_rejected = (isinstance(item, dict) and item.get('tool_id') == OWNER_REMINDER_CREATE_TOOL_ID
                                 and 'reminder_rejection' in item)
            keys = {'actor', 'tool_id', 'arguments', 'observation_sha256'}
            if (isinstance(item, dict) and item.get('tool_id') in {SEARCH_MEMORY_TOOL_ID, READ_MEMORY_SOURCE_TOOL_ID}
                    and 'conversation_window' in item):
                keys.add('conversation_window')
                if 'conversation_source_ids' in item:
                    keys.add('conversation_source_ids')
                if 'conversation_source_views' in item:
                    keys.add('conversation_source_views')
            if isinstance(item, dict) and item.get('tool_id') == OWNER_CLOCK_TOOL_ID:
                keys.add('clock_observation')
            if isinstance(item, dict) and item.get('tool_id') == INVENTORY_TOOL_ID:
                keys.add('inventory_observation')
            if isinstance(item, dict) and item.get('tool_id') == OWNER_GMAIL_TOOL_ID:
                keys.add('gmail_observation')
            if isinstance(item, dict) and item.get('tool_id') == OWNER_OUTLOOK_TOOL_ID:
                keys.add('outlook_observation')
            if isinstance(item, dict) and item.get('tool_id') == OWNER_CALENDAR_TOOL_ID:
                keys.add('calendar_observation')
            if isinstance(item, dict) and item.get('tool_id') == OWNER_CALENDAR_EDIT_TOOL_ID:
                keys.add('calendar_edit_observation')
            if isinstance(item, dict) and item.get('tool_id') == OWNER_GMAIL_SEARCH_TOOL_ID:
                keys.add('gmail_search_observation')
            if isinstance(item, dict) and item.get('tool_id') in owner_mcp.MCP_TOOLS:
                keys.add('mcp_observation')
                if POST_WRITE_CHECK in item:
                    if (item['tool_id'] != owner_mcp.WRITE_TOOL or checkpoint.telegram_origin or checkpoint.scheduled_origin
                            or item[POST_WRITE_CHECK] != ENABLED_INTEGRATIONS
                            or not verified_power_result(item.get('mcp_observation'))):
                        raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
                    keys.add(POST_WRITE_CHECK)
            if isinstance(item, dict) and item.get('tool_id') == OWNER_REMINDER_CREATE_TOOL_ID:
                keys.add('reminder_rejection' if reminder_rejected else 'reminder_observation')
            if isinstance(item, dict) and item.get('tool_id') == OWNER_DISPOSABLE_HANDOFF_TOOL_ID:
                keys.add('handoff_observation')
            if isinstance(item, dict) and item.get('tool_id') == SCHEDULED_TASK_TOOL_ID:
                keys.add('schedule_observation')
            if isinstance(item, dict) and item.get('tool_id') == OWNER_KNOWLEDGE_TOOL_ID:
                keys.add('knowledge_snapshot_digest')
            if isinstance(item, dict) and item.get('tool_id') in WEB_TOOL_IDS:
                keys.add('web_observation')
            if host_bash:
                keys.add('host_bash_observation')
            elif isinstance(item, dict) and item.get('tool_id') == 'native.bash':
                keys.update({'dojo_bash_observation', 'dojo_session_id'})
            if not isinstance(item, dict) or set(item) != keys:
                raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
            args = item['arguments']
            tool = item['tool_id']
            if (item['actor'] != state.actor or not isinstance(args, dict)
                    or not isinstance(item['observation_sha256'], str)):
                raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
            if tool in WEB_TOOL_IDS:
                recheck()
                observation = item['web_observation']
                if not valid_web_observation(state.actor, tool, args, observation,
                                             context=context, task=checkpoint.task):
                    raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
            elif tool == 'native.bash':
                recheck()
                if host_bash:
                    from .owner_host_bash import valid_host_binding
                    with checkpoint._transaction() as conn:
                        # Recovery may inspect a paused checkpoint, but cannot
                        # mutate it or dispatch while its pause marker exists.
                        _, raw, _, _ = checkpoint._load(conn, expected_version, allow_paused=True)
                        history = raw['metadata'].get('owner_host_bash_history', [])
                    if not valid_host_binding(checkpoint, context, item, history):
                        raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
                    observation = item['host_bash_observation']
                else:
                    if (not valid_dojo_session(context, item['dojo_session_id'])
                            or set(args) != {'command'} or not isinstance(args['command'], str)
                            or not args['command'].strip() or len(args['command'].encode()) > 16384):
                        raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
                    observation = item['dojo_bash_observation']
                    if not valid_dojo_observation(observation):
                        raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
            elif tool == OWNER_KNOWLEDGE_TOOL_ID:
                recheck()
                if args != {} or not isinstance(item['knowledge_snapshot_digest'], str):
                    raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
                snapshot = snapshot_owner_knowledge(checkpoint.queue, checkpoint.receipt, checkpoint.task,
                    cancellation_checker=context.cancellation_checker, clock=checkpoint.clock)
                observation = owner_knowledge_projection(snapshot)
                if (observation is None or not hmac.compare_digest(snapshot.digest, item['knowledge_snapshot_digest'])):
                    raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
            elif tool == OWNER_CLOCK_TOOL_ID:
                recheck()
                observation = item['clock_observation']
                if not valid_clock_observation(state.actor, args, observation, context=execution,
                                               allow_expired=historical_clock):
                    raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
            elif tool == HOUSEHOLD_TOOL_ID:
                recheck()
                observation = execute_household(args, context=execution)
            elif tool == INVENTORY_TOOL_ID:
                recheck()
                observation = item['inventory_observation']
                if not valid_inventory(state.actor, args, observation, context=execution, historical=True):
                    raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
            elif tool == OWNER_REMINDER_CREATE_TOOL_ID:
                recheck()
                observation = item['reminder_rejection'] if reminder_rejected else item['reminder_observation']
                if reminder_rejected:
                    if args != {} or observation != REMINDER_REJECTION or type(service) is not DisposableHandoffService:
                        raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
                elif not valid_reminder_observation(state.actor, args, observation, context=execution):
                    raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
            elif tool == OWNER_DISPOSABLE_HANDOFF_TOOL_ID:
                recheck()
                observation = item['handoff_observation']
                if not valid_handoff(args, observation):
                    raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
            elif tool == SCHEDULED_TASK_TOOL_ID:
                recheck()
                observation = item['schedule_observation']
                if not (valid_cancel_observation if args.get('operation') == 'cancel' else valid_schedule_observation)(
                        state.actor, args, observation, context=execution):
                    raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
            elif tool == OWNER_GMAIL_TOOL_ID:
                recheck()
                observation = item['gmail_observation']
                if not valid_owner_gmail(state.actor, args, observation, context=execution):
                    mark_unavailable(ref, item, observation)
                    continue
            elif tool == OWNER_OUTLOOK_TOOL_ID:
                recheck()
                observation = item['outlook_observation']
                if not valid_owner_outlook(state.actor, args, observation, context=execution):
                    mark_unavailable(ref, item, observation)
                    continue
            elif tool == OWNER_CALENDAR_TOOL_ID:
                recheck()
                observation = item['calendar_observation']
                if not valid_owner_calendar(state.actor, args, observation, context=execution):
                    mark_unavailable(ref, item, observation)
                    continue
            elif tool == OWNER_CALENDAR_EDIT_TOOL_ID:
                recheck()
                observation = item['calendar_edit_observation']
                if (checkpoint.scheduled_origin or not valid_calendar_edit_observation(observation)
                        or context.owner_calendar_edit_service is None):
                    raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
            elif tool == OWNER_GMAIL_SEARCH_TOOL_ID:
                recheck()
                observation = item['gmail_search_observation']
                if not valid_owner_gmail_search(state.actor, args, observation, context=execution,
                                               historical=ref in historical_refs, presented_at=delivery_as_of):
                    mark_unavailable(ref, item, observation)
                    continue
            elif tool in owner_mcp.MCP_TOOLS:
                recheck()
                observation = item['mcp_observation']
                if not owner_mcp.valid_binding(tool, args, observation, checkpoint.task, context):
                    mark_unavailable(ref, item, observation)
                    continue
            elif tool == OWNER_SCHEDULES_TOOL_ID:
                recheck()
                observation = execute_owner_schedules(args, context=execution)
            elif tool == SKILL_CATALOG_TOOL_ID:
                recheck()
                observation = execute_skill_catalog(args, context=execution)
            elif tool == OWNER_NAMED_SKILL_TOOL_ID:
                recheck()
                observation = execute_owner_named_skill(args, context=execution)
            elif tool in {SEARCH_MEMORY_TOOL_ID, READ_MEMORY_SOURCE_TOOL_ID}:
                if tool == SEARCH_MEMORY_TOOL_ID:
                    if args.get('source_types') != ['conversation'] or type(args.get('offset', 0)) is not int or args.get('offset', 0) < 0:
                        raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
                    reader = execute_search_memory
                else:
                    if not isinstance(args.get('source_id'), str) or not args['source_id'].startswith('conversation:'):
                        raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
                    reader = execute_read_memory_source
                recheck()
                if (not checkpoint.scheduled_origin and not checkpoint.telegram_origin
                        and checkpoint.history_read_withdrawn(ref, context, expected_version=expected_version)):
                    if withheld_private_reads is None:
                        raise _PrivateReadUnavailable(ref)
                    withheld_private_reads.add(ref)
                    continue
                observation = reader(args, context=execution)
            else:
                raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
            if 'conversation_window' in item:
                from .owner_conversation_coverage import conversation_source_ids, conversation_window
                if (conversation_window(state.actor, tool, args, observation) != item['conversation_window']
                        or ('conversation_source_ids' in item
                            and conversation_source_ids(tool, observation) != item['conversation_source_ids'])):
                    raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
            # Revalidation itself re-reads the source, so authorize it
            # separately instead of continuing after a mid-read revocation.
            recheck()
            if not hmac.compare_digest(observation_digest(observation), item['observation_sha256']):
                raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
            valid = (valid_web_observation(state.actor, tool, args, observation,
                                                  context=context, task=checkpoint.task)
                            if tool in WEB_TOOL_IDS else
                            True if tool == 'native.bash' and host_bash else
                            valid_dojo_session(context, item['dojo_session_id']) and valid_dojo_observation(observation)
                            if tool == 'native.bash' else True if tool == OWNER_KNOWLEDGE_TOOL_ID else
                            valid_clock_observation(state.actor, args, observation, context=execution,
                                                    allow_expired=historical_clock)
                            if tool == OWNER_CLOCK_TOOL_ID else
                            execute_household(args, context=execution) == observation if tool == HOUSEHOLD_TOOL_ID else
                            valid_inventory(state.actor, args, observation, context=execution, historical=True)
                            if tool == INVENTORY_TOOL_ID else
                            (reminder_rejected or valid_reminder_observation(state.actor, args, observation, context=execution))
                            if tool == OWNER_REMINDER_CREATE_TOOL_ID else
                            valid_handoff(args, observation) if tool == OWNER_DISPOSABLE_HANDOFF_TOOL_ID else
                            (valid_cancel_observation if args.get('operation') == 'cancel' else valid_schedule_observation)(
                                state.actor, args, observation, context=execution)
                            if tool == SCHEDULED_TASK_TOOL_ID else
                            valid_owner_gmail(state.actor, args, observation, context=execution)
                            if tool == OWNER_GMAIL_TOOL_ID else
                            valid_owner_outlook(state.actor, args, observation, context=execution)
                            if tool == OWNER_OUTLOOK_TOOL_ID else
                            valid_owner_calendar(state.actor, args, observation, context=execution)
                            if tool == OWNER_CALENDAR_TOOL_ID else
                            valid_calendar_edit_observation(observation)
                            if tool == OWNER_CALENDAR_EDIT_TOOL_ID else
                            valid_owner_gmail_search(state.actor, args, observation, context=execution,
                                                    historical=ref in historical_refs, presented_at=delivery_as_of)
                            if tool == OWNER_GMAIL_SEARCH_TOOL_ID else
                            True if tool in owner_mcp.MCP_TOOLS else
                            valid_schedules_observation(state.actor, args, observation, context=execution)
                            if tool == OWNER_SCHEDULES_TOOL_ID else
                            validate_skill_catalog_observation(state.actor, tool, args, observation, context=execution)
                            if tool == SKILL_CATALOG_TOOL_ID else
                            validate_owner_named_skill(state.actor, args, observation, context=execution)
                            if tool == OWNER_NAMED_SKILL_TOOL_ID else
                            revalidate_conversation_observation(state.actor, tool, args, observation,
                                                               context=execution, allow_excerpt_truncation=True,
                                                               allow_read_chunks=True, allow_search_overflow=True,
                                                               allow_search_pages=True))
            if not valid:
                if withdrawable_read_field(tool) is not None:
                    mark_unavailable(ref, item, observation)
                    continue
                raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
            recheck()
            reconstructed[ref] = {'actor': state.actor, 'tool_id': tool, 'arguments': args, 'observation': observation}
            if tool == OWNER_KNOWLEDGE_TOOL_ID:
                reconstructed[ref]['knowledge_snapshot_digest'] = item['knowledge_snapshot_digest']
        source_observations = {ref: (item['tool_id'], item['arguments'], item['observation'])
                               for ref, item in reconstructed.items() if 'tool_outcome' not in bindings[ref]}
        conversation_read_sequences(state.actor, source_observations)
        conversation_search_sequences(state.actor, source_observations)
        recheck()
        return saved, reconstructed
    except _PrivateReadUnavailable:
        raise
    except Exception:
        raise OwnerRecoveryUnavailable('owner_recovery_unavailable') from None


def restore_owner_running_work(checkpoint: OwnerAtomicCheckpoint, context: CoreLoopContext, *, expected_version: int):
    """Keep still-authorized work when an independently recorded private read goes stale."""
    if (type(checkpoint) is not OwnerAtomicCheckpoint or not isinstance(context, CoreLoopContext)
            or context.messages is not checkpoint.queue or context.claim_receipt is not checkpoint.receipt
            or checkpoint.scheduled_origin or checkpoint.telegram_origin):
        return restore_owner_read_observations(checkpoint, context, expected_version=expected_version)
    try:
        if checkpoint.version != expected_version:
            raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
        while True:
            version = checkpoint.version
            try:
                return restore_owner_read_observations(checkpoint, context, expected_version=version)
            except _PrivateReadUnavailable as failure:
                saved, bindings = checkpoint.load(expected_version=version)
                binding = bindings[failure.evidence_ref]
                tool = binding['tool_id']
                field = withdrawable_read_field(tool)
                if (saved.state.status != 'running' or saved.state.inflight
                        or (field is None and not owner_history_read_binding(tool))
                        or context.cancellation_checker() is not False):
                    raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
                # A retry requires a fenced transition of a previously
                # available receipt. A withheld receipt cannot take this path.
                checkpoint.withhold_read_observation(evidence_ref=failure.evidence_ref, tool_id=tool,
                    arguments=binding['arguments'], observation=binding.get(field), context=context)
                if checkpoint.version <= version:
                    raise OwnerRecoveryUnavailable('owner_recovery_unavailable')
    except Exception:
        raise OwnerRecoveryUnavailable('owner_recovery_unavailable') from None
