"""Task-local working checks proposed during the loop's study step."""

from alphonse.agent_v2.core.core import ToolDescriptor, ToolKind

REVISE_CHECKS_TOOL_ID = 'native.owner_revise_progress_checks'

REVISE_CHECKS_DESCRIPTOR = ToolDescriptor(
    REVISE_CHECKS_TOOL_ID, 'owner_revise_progress_checks', ToolKind.NATIVE,
    description='Record or revise working checks for progress on the current task. For a goal with '
                'several parts, identify the outstanding outcomes and the evidence that would satisfy '
                'them. The original user goal, permissions and budget still apply. '
                'This records a checklist only. Each item still needs evidence.',
    argument_schema={'type': 'object', 'additionalProperties': False, 'required': ['checks'],
                     'properties': {'checks': {'type': 'array',
                                               'items': {'type': 'string', 'minLength': 1}}}},
    read_only=True,
)


def valid_working_checks(checks) -> bool:
    return (isinstance(checks, list)
            and all(isinstance(check, str) and check and check == check.strip() for check in checks)
            and len(checks) == len(set(checks)))


def revised_checks(decision: dict) -> list[str]:
    args = decision.get('arguments')
    if (decision.get('kind') != 'tool' or decision.get('tool_id') != REVISE_CHECKS_TOOL_ID
            or not isinstance(args, dict) or set(args) != {'checks'} or not valid_working_checks(args['checks'])):
        raise ValueError('candidate_working_checks_invalid')
    return list(args['checks'])
