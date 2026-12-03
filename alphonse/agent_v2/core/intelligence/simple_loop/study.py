"""Task-local working checks proposed during the loop's study step."""

from alphonse.agent_v2.core.core import ToolDescriptor, ToolKind

REVISE_CHECKS_TOOL_ID = 'native.owner_revise_progress_checks'
MAX_CHECKS = 8
MAX_CHECK_LENGTH = 240

REVISE_CHECKS_DESCRIPTOR = ToolDescriptor(
    REVISE_CHECKS_TOOL_ID, 'owner_revise_progress_checks', ToolKind.NATIVE,
    description='Record revised working checks for progress on the current task when evidence '
                'makes the old checks incomplete or misleading. Use concrete outcomes or evidence '
                'that would show progress. The original user goal, permissions and budget still apply. '
                'This records a checklist only. Each item still needs evidence.',
    argument_schema={'type': 'object', 'additionalProperties': False, 'required': ['checks'],
                     'properties': {'checks': {'type': 'array', 'maxItems': MAX_CHECKS,
                                               'items': {'type': 'string', 'minLength': 1,
                                                         'maxLength': MAX_CHECK_LENGTH}}}},
    read_only=True,
)


def valid_working_checks(checks) -> bool:
    return (isinstance(checks, list) and len(checks) <= MAX_CHECKS
            and all(isinstance(check, str) and check == check.strip() and 0 < len(check) <= MAX_CHECK_LENGTH
                    for check in checks)
            and len(checks) == len(set(checks)))


def revised_checks(decision: dict) -> list[str]:
    args = decision.get('arguments')
    if (decision.get('kind') != 'tool' or decision.get('tool_id') != REVISE_CHECKS_TOOL_ID
            or not isinstance(args, dict) or set(args) != {'checks'} or not valid_working_checks(args['checks'])):
        raise ValueError('candidate_working_checks_invalid')
    return list(args['checks'])
