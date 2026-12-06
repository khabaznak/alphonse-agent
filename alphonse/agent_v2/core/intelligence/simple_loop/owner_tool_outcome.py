"""Content-free outcomes for read attempts that provide no source data."""
from __future__ import annotations

from alphonse.agent_v2.core.core import ToolDescriptor, ToolKind


_TOOL_OUTCOME_REASONS = {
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
