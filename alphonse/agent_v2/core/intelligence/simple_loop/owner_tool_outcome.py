"""Content-free execution outcomes for the direct Desktop owner turn."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
import sqlite3

from alphonse.agent_v2.core.core import ToolDescriptor, ToolKind


_TOOL_OUTCOME_REASONS = {
    'denied': frozenset({'not_dispatched', 'effect_reconciliation_required',
                         'candidate_evidence_changed_or_revoked', 'candidate_evidence_recheck_failed',
                         'candidate_evidence_access_unverified', 'candidate_evidence_storage_unavailable'}),
    'incomplete': frozenset({'invalid_result', 'candidate_evidence_changed_or_revoked',
                             'candidate_evidence_recheck_failed', 'candidate_evidence_access_unverified',
                             'candidate_evidence_storage_unavailable'}),
    'unconfirmed': frozenset({'effect_unconfirmed'}),
    'failed': frozenset({'read_unavailable', 'invalid_result'}),
    'pending': frozenset({'pending'}),
    'withheld': frozenset({'evidence_unavailable'}),
}


def is_tool_outcome(observation: object) -> bool:
    """Keep exception text, provider content, and unbounded fields out of receipts."""
    return (isinstance(observation, dict) and set(observation) == {'status', 'reason'}
            and isinstance(observation['status'], str) and isinstance(observation['reason'], str)
            and observation['reason'] in _TOOL_OUTCOME_REASONS.get(observation['status'], ()))


def owner_history_read_binding(tool):
    from alphonse.agent_v2.core.tools.registry.native.memory import READ_MEMORY_SOURCE_TOOL_ID, SEARCH_MEMORY_TOOL_ID

    return tool in {READ_MEMORY_SOURCE_TOOL_ID, SEARCH_MEMORY_TOOL_ID}


def owner_history_source_ids(actor, binding):
    """Return exact source IDs from the sealed, bounded owner observation."""
    from alphonse.agent_v2.core.tools.registry.native.memory import READ_MEMORY_SOURCE_TOOL_ID

    if (not isinstance(binding, dict)
            or set(binding) - {'conversation_window', 'conversation_source_ids', 'conversation_source_views'}
                != {'actor', 'tool_id', 'arguments', 'observation_sha256'}
            or binding['actor'] != actor or not owner_history_read_binding(binding['tool_id'])
            or not isinstance(binding['arguments'], dict)
            or not isinstance(binding['observation_sha256'], str)
            or not re.fullmatch(r'[0-9a-f]{64}', binding['observation_sha256'])):
        return ()
    direct = binding['tool_id'] == READ_MEMORY_SOURCE_TOOL_ID
    anchor = binding['arguments'].get('source_id') if direct else None
    window = binding.get('conversation_window')
    if window is not None:
        if (not isinstance(window, dict) or set(window) != {'scope', 'start', 'end', 'total'}
                or window['scope'] != ('message' if direct else 'search_matches')
                or any(type(window[key]) is not int for key in ('start', 'end', 'total'))
                or not 0 <= window['start'] <= window['end'] <= window['total']
                or window['start'] != binding['arguments'].get('offset', 0)):
            return ()
    known_ids = binding.get('conversation_source_ids')
    if known_ids is None:
        if not direct:
            return ()
        known_ids = [anchor]
    elif (window is None or not isinstance(known_ids, list)
          or (direct and (not known_ids or known_ids[0] != anchor or len(known_ids) > 11))
          or (not direct and (len(known_ids) != window['end'] - window['start'] or len(known_ids) > 30))):
        return ()
    if any(not isinstance(source, str) or not source.startswith('conversation:')
           or not 13 < len(source) <= 256 for source in known_ids):
        return ()
    event_ids = tuple(source.removeprefix('conversation:') for source in known_ids)
    views = binding.get('conversation_source_views', {})
    if (not isinstance(views, dict) or not views.keys() <= set(event_ids)
            or any(not isinstance(view, dict) or set(view) != {'kind', 'sha256'}
                   or view['kind'] not in ('conversation', 'gmail') or not isinstance(view['sha256'], str)
                   or not re.fullmatch(r'[0-9a-f]{64}', view['sha256']) for view in views.values())):
        return ()
    return event_ids


def owner_history_read_deleted(conn, actor, binding):
    # Only an exact owner tombstone proves deletion.
    event_ids = owner_history_source_ids(actor, binding)
    if not event_ids:
        return False
    row = conn.execute('''SELECT 1 FROM v2_conversation_tombstones t
        WHERE t.owner_user_id=? AND t.event_id IN (SELECT value FROM json_each(?))
          AND NOT EXISTS (SELECT 1 FROM v2_conversation_events e WHERE e.event_id=t.event_id)
        LIMIT 1''', (actor, json.dumps(event_ids))).fetchone()
    return row is not None


def withdrawable_read_field(tool_id: str) -> str | None:
    """Identify private reads with independently recheckable grants."""
    from .owner_calendar import OWNER_CALENDAR_TOOL_ID
    from .owner_outlook import OWNER_OUTLOOK_TOOL_ID
    from .owner_gmail import OWNER_GMAIL_TOOL_ID
    from .owner_gmail_search import OWNER_GMAIL_SEARCH_TOOL_ID
    from .owner_mcp import CONNECTION_TOOL, READ_TOOL

    return {
        OWNER_CALENDAR_TOOL_ID: 'calendar_observation',
        OWNER_OUTLOOK_TOOL_ID: 'outlook_observation',
        OWNER_GMAIL_TOOL_ID: 'gmail_observation',
        OWNER_GMAIL_SEARCH_TOOL_ID: 'gmail_search_observation',
        READ_TOOL: 'mcp_observation',
        CONNECTION_TOOL: 'mcp_observation',
    }.get(tool_id)


def withdrawable_read_receipt(tool, arguments, payload):
    from .owner_gmail import OWNER_GMAIL_TOOL_ID, saved_gmail_count_receipt, saved_gmail_failure_receipt
    from .owner_gmail_search import OWNER_GMAIL_SEARCH_TOOL_ID, saved_gmail_search_receipt
    from . import owner_mcp

    if not isinstance(arguments, dict) or not isinstance(payload, dict):
        return False
    if tool == OWNER_GMAIL_TOOL_ID:
        return (saved_gmail_count_receipt(arguments, payload)
                or saved_gmail_failure_receipt(arguments, payload))
    if tool == OWNER_GMAIL_SEARCH_TOOL_ID:
        return saved_gmail_search_receipt(arguments, payload)
    if tool == owner_mcp.CONNECTION_TOOL:
        return owner_mcp.valid_tool_result(tool, payload, arguments=arguments)
    if tool == owner_mcp.READ_TOOL:
        from alphonse.agent_v2.core.tools.invocation import ToolInvocationService

        try:
            ToolInvocationService._validate(owner_mcp._READ_SCHEMA, arguments)
        except (TypeError, ValueError):
            return False
        return (owner_mcp._valid_argument_keys(arguments)
                and (payload.get('status') in {'complete', 'unavailable'} or (owner_mcp.is_lookup_result(payload)
                     and payload.get('coverage') != 'unavailable'))
                and owner_mcp.valid_tool_result(tool, payload, arguments=arguments))
    return withdrawable_read_field(tool) is not None and payload.get('status') in {'complete', 'partial'}


def can_record_tool_outcome(descriptor: ToolDescriptor | None) -> bool:
    """Only native reads with no staged effect can settle a content-free outcome."""
    from .owner_calendar_edit import OWNER_CALENDAR_EDIT_TOOL_ID
    from .owner_deferred_work import DEFER_TOOL_ID
    from .owner_knowledge_snapshot import OWNER_KNOWLEDGE_TOOL_ID
    from .owner_mcp import SETUP_TOOL
    from .study import REVISE_CHECKS_TOOL_ID

    return (descriptor is not None and descriptor.kind is ToolKind.NATIVE and descriptor.read_only is True
            and descriptor.tool_id not in {OWNER_CALENDAR_EDIT_TOOL_ID, DEFER_TOOL_ID, OWNER_KNOWLEDGE_TOOL_ID,
                                           SETUP_TOOL, REVISE_CHECKS_TOOL_ID})


def supports_tool_outcome(tool_id: str, context) -> bool:
    registry = getattr(context, 'tools', None)
    descriptor = registry.get(tool_id) if registry is not None else None
    return can_record_tool_outcome(descriptor) and descriptor.tool_id == tool_id


@dataclass(frozen=True)
class PendingOwnerRead:
    """A private registered adapter's pending read reference.

    The correlation is an operation identifier, never a credential.
    """

    correlation: str = field(repr=False)

    def __post_init__(self):
        if not valid_pending_correlation(self.correlation):
            raise ValueError('owner_pending_correlation_invalid')


def valid_pending_correlation(value: object) -> bool:
    return (type(value) is str and 0 < len(value) <= 512
            and value.isprintable() and bool(value.strip()))


def accepts_pending_read(descriptor: ToolDescriptor | None) -> bool:
    return (can_record_tool_outcome(descriptor) and descriptor.metadata.get('sensitive_content') is True
            and descriptor.metadata.get('owner_pending_read') is True)


def supports_execution_outcome(tool_id: str, status: str, context) -> bool:
    from .owner_mcp import WRITE_TOOL

    if tool_id == WRITE_TOOL:
        return status in {'denied', 'unconfirmed'} and getattr(context, 'owner_mcp_service', None) is not None
    return status != 'unconfirmed' and supports_tool_outcome(tool_id, context)


def calendar_outcome_scope(conn, actor, tool_id):
    """Bind content-free read reporting to this exact eligible Calendar scope."""
    from .owner_atomic_checkpoint import observation_digest
    from .owner_calendar import OWNER_CALENDAR_TOOL_ID, _binding

    if tool_id == OWNER_CALENDAR_TOOL_ID:
        try:
            authority, _ = _binding(conn, actor)
        except sqlite3.OperationalError:
            return None
        return observation_digest(authority) if authority is not None else None
    return None


def valid_calendar_outcome_scope(tool_id, value):
    from .owner_calendar import OWNER_CALENDAR_TOOL_ID

    return tool_id == OWNER_CALENDAR_TOOL_ID and isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def withdrawn_read_source(binding):
    """Return the fixed source family of a previously verified read."""
    tool_id = binding.get('tool_id')
    previous = binding.get('withheld_observation_sha256')
    if (not isinstance(tool_id, str) or not isinstance(previous, str)
            or not re.fullmatch(r'[0-9a-f]{64}', previous)
            or previous == binding.get('observation_sha256')):
        return None
    if owner_history_read_binding(tool_id):
        return 'conversation'
    field = withdrawable_read_field(tool_id)
    return field.partition('_')[0] if field else None


def scoped_read_source(conn, actor, binding):
    """Return a fixed label, generic evidence, or the loss of an attested source."""
    from .owner_atomic_checkpoint import observation_digest

    outcome = binding.get('tool_outcome')
    if (binding.get('actor') == actor and is_tool_outcome(outcome) and outcome['status'] == 'withheld'
            and binding.get('observation_sha256') == observation_digest(outcome)):
        return withdrawn_read_source(binding) or 'evidence'
    scope = binding.get('source_scope_sha256')
    if scope is None:
        return 'evidence'
    tool_id = binding.get('tool_id')
    if (valid_calendar_outcome_scope(tool_id, scope)
            and scope == calendar_outcome_scope(conn, actor, tool_id)):
        return 'calendar'
    return 'withheld'


def device_state_guidance(conn, actor, bindings, mcp_service):
    """Offer a read-only check for an unresolved, still-authorized power operation."""
    from .owner_atomic_checkpoint import observation_digest
    from .owner_mcp import WRITE_TOOL, _valid_argument_keys, expected_power_state, power_target
    from .owner_mcp_effect_fence import current_blocker

    if mcp_service is None:
        return None
    for item in bindings.values():
        if not isinstance(item, dict) or item.get('actor') != actor or item.get('tool_id') != WRITE_TOOL:
            continue
        outcome = item.get('tool_outcome')
        arguments = item.get('arguments')
        if (not is_tool_outcome(outcome)
                or item.get('observation_sha256') != observation_digest(outcome)
                or not _valid_argument_keys(arguments)):
            continue
        if outcome['reason'] == 'effect_reconciliation_required':
            if not expected_power_state(arguments['tool_name']) or power_target(arguments['arguments']) is None:
                continue
            blocker = current_blocker(conn, mcp_service, actor, arguments)
            if blocker is not None and blocker['power_selector'] is not None:
                return 'check_device_state'
            continue
        if (outcome['reason'] != 'effect_unconfirmed'
                or not expected_power_state(arguments['tool_name'])
                or power_target(arguments['arguments']) is None):
            continue
        if mcp_service.valid_write_grant_locked(conn, actor, server_id=arguments['server_id'],
                revision=arguments['revision'], tool_name=arguments['tool_name']):
            return 'check_device_state'
    return None


def denied_read_sources(conn, actor, rejections):
    from .prerequisite import READ_DISPATCH_REFUSALS

    return {scoped_read_source(conn, actor,
                               {'tool_id': item.get('tool'), 'source_scope_sha256': item.get('source_scope_sha256')})
            for item in rejections.values()
            if isinstance(item, dict) and isinstance(item.get('reason'), str)
            and item['reason'] in READ_DISPATCH_REFUSALS}
