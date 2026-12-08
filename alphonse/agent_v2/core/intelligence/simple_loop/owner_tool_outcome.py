"""Content-free execution outcomes for the direct Desktop owner turn."""
from __future__ import annotations

from dataclasses import dataclass, field

from alphonse.agent_v2.core.core import ToolDescriptor, ToolKind


_TOOL_OUTCOME_REASONS = {
    'denied': frozenset({'not_dispatched'}),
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
