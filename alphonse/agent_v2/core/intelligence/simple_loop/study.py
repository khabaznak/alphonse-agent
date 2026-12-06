"""Task-local working checks proposed during the loop's study step."""

from alphonse.agent_v2.core.core import ToolDescriptor, ToolKind

REVISE_CHECKS_TOOL_ID = 'native.owner_revise_progress_checks'

STUDY_INSTRUCTIONS = (
    '\nStudy the observations against each requested outcome and its acceptance evidence. '
    'Establish the scope of a multi-part request from authorized evidence when available. '
    'Track which parts are verified, which still need checking, and why. A failed or pending '
    'tool call is a finding, and its effect or underlying state may be unverified. '
    'Continue independent authorized work while a part is blocked. Retry a temporary problem '
    'when the next attempt is safe and likely to add evidence. Reconcile uncertain effects '
    'before repeating actions. Consider other routes or revise the working checks when the '
    'plan no longer fits the evidence. If progress depends on a future condition, defer '
    'when authorized and identify what to recheck. Ask the user only for input that currently '
    'unblocks an outcome. Report the verified findings and gaps even when part of the work '
    'cannot finish.'
)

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
