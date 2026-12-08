"""Content-free execution outcomes for the direct Desktop owner turn."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
import sqlite3

from alphonse.agent_v2.core.core import ToolDescriptor, ToolKind


_TOOL_OUTCOME_REASONS = {
    'denied': frozenset({'not_dispatched', 'effect_reconciliation_required'}),
    'incomplete': frozenset({'invalid_result'}),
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


def status_only_read_field(tool_id: str) -> str | None:
    """Identify reads whose protected content stays outside the planner projection."""
    from .owner_calendar import OWNER_CALENDAR_TOOL_ID
    from .owner_outlook import OWNER_OUTLOOK_TOOL_ID

    return {
        OWNER_CALENDAR_TOOL_ID: 'calendar_observation',
        OWNER_OUTLOOK_TOOL_ID: 'outlook_observation',
    }.get(tool_id)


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


def scoped_read_source(conn, actor, binding):
    """Return a fixed label, generic evidence, or the loss of an attested source."""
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
    from .prerequisite import READ_NOT_DISPATCHED

    return {scoped_read_source(conn, actor,
                               {'tool_id': item.get('tool'), 'source_scope_sha256': item.get('source_scope_sha256')})
            for item in rejections.values()
            if isinstance(item, dict) and item.get('reason') == READ_NOT_DISPATCHED}
