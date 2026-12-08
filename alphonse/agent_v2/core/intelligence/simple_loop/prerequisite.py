"""Feedback for host refusals before an action or communication is sent."""

import hashlib
import json


class MissingPrerequisite(Exception):
    """A fenced operation refused before making any effect; recovery is safe."""

    def __init__(self, code):
        if code not in {'owner_clock', 'owner_schedules', 'owner_schedule_time'}:
            raise ValueError('unknown_prerequisite')
        self.code = code
        super().__init__(code)


FEEDBACK = {
    'owner_clock': 'The previous action was not executed because a current owner clock observation is required. '
                   'Use the available clock tool, then reconsider the request and the action.',
    'owner_schedules': 'The previous action was not executed because a current schedule list is required. '
                       'Use owner_schedules to identify the intended task; ask if it is ambiguous.',
    'owner_schedule_time': 'The previous action was not executed because its scheduled time was invalid or not in the future. '
                           'Use the clock and supply an actual ISO datetime with an explicit offset, or ask if the requested time is unclear.',
}


QUESTION_REJECTED = 'candidate_question_not_verified'
QUESTION_PROPOSAL = 'follow-up question'
QUESTION_PRIVATE_REPLY = 'question_requires_private_reply'
QUESTION_SKILL_LOOKUP = 'question_requires_named_skill_lookup'
QUESTION_AUTHORITY_CHANGED = 'question_authority_changed'
QUESTION_REFUSALS = frozenset({QUESTION_REJECTED, QUESTION_PRIVATE_REPLY, QUESTION_SKILL_LOOKUP})
READ_NOT_DISPATCHED = 'read_not_dispatched'
MCP_QUERY_REQUIRES_LIVE_CONTEXT = 'mcp_query_requires_live_context'
READ_DISPATCH_REFUSALS = frozenset({READ_NOT_DISPATCHED, MCP_QUERY_REQUIRES_LIVE_CONTEXT})
EFFECT_RECONCILIATION_REQUIRED = 'effect_reconciliation_required'
PENDING_RESULT_OUTSTANDING = 'pending_result_outstanding'
READ_ALREADY_PENDING = 'read_already_pending'
READ_SCOPE_CHECKED = 'read_scope_already_checked'
STUDY_READ_REFUSALS = frozenset({READ_ALREADY_PENDING, READ_SCOPE_CHECKED})

REJECTION_FEEDBACK = {
    PENDING_RESULT_OUTSTANDING: 'That source is still handling an equivalent request. No new operation was started. '
                                'Use independent evidence or report the pending result.',
    EFFECT_RECONCILIATION_REQUIRED: 'A recorded action may have changed external state. The proposed action '
                                    'was not run. Use an independently authorized read to check the current '
                                    'state, or report what remains unconfirmed. Continue independent reads.',
    READ_NOT_DISPATCHED: 'The proposed read was not run. Its arguments or current access did not satisfy the '
                         'host checks. Use the authorized evidence already available, correct the request if '
                         'possible, or report what could not be checked.',
    MCP_QUERY_REQUIRES_LIVE_CONTEXT: 'The proposed MCP read was not run because it included a top-level query. '
                                     'That field is only for GetLiveContext. For another approved tool, omit '
                                     'top-level query and use the tool’s input_schema inside arguments. '
                                     'Use an empty arguments object if the tool accepts no input.',
    READ_ALREADY_PENDING: 'That read already has a pending outcome for the same target. No second '
                          'operation was started. Use a genuinely independent source or report the '
                          'pending condition and verified findings.',
    READ_SCOPE_CHECKED: 'That search scope has already returned the same observed sources. No new '
                        'search was dispatched. Use the existing observations or choose an independent '
                        'source that can establish a specific missing fact.',
    QUESTION_REJECTED: 'The proposed question was withheld because the host could not '
                                       'verify it was free of unconfirmed effect claims. Reconsider the goal '
                                       'with the evidence already gathered. Continue the work if possible. '
                                       'Ask only for an essential missing detail, or explain the specific '
                                       'blocker and what remains undone in the owner’s language.',
    QUESTION_PRIVATE_REPLY: 'This result is restricted to the private answer path. Use the authorized '
                            'observations to give the owner a useful answer in that format.',
    QUESTION_SKILL_LOOKUP: 'The requested skill has no verified lookup result yet. Use owner_named_skill '
                           'to check it, then proceed based on the observed result.',
    'owner_reminder_request_invalid': 'The reminder proposal could not be matched to the exact current request. '
                                      'Check the quoted request and the proposed reminder text.',
    'owner_reminder_time_invalid': 'The proposed reminder time is invalid for the owner clock and timezone. '
                                   'Recompute it or ask about an unresolved time.',
    'owner_reminder_scope_unconfirmed': 'The proposed reminder could not be verified against the owner request. '
                                         'Recheck whether the content, due time, and one-time scope are clear.',
    'owner_reminder_already_saved': 'An exact saved receipt already covers this reminder. Use that receipt '
                                    'to check the outcome, then continue with the remaining work.',
    'owner_reminder_time_expired': 'The reminder became due before it could be saved. '
                                   'Check what time the owner wanted and ask if a different time is needed.',
    'owner_schedule_request_invalid': 'The scheduled action did not match the current request. '
                                      'Check the requested action and quote the current request exactly.',
    'owner_monitor_arguments_invalid': 'No monitor change was made. Check the literal query and requested action. '
                                       'Ask for an essential missing detail.',
    'owner_monitor_time_invalid': 'The question was not postponed. Use the owner clock to verify the requested return time.',
    'owner_monitor_state_changed': 'The monitor or question changed before this action could be applied. '
                                   'Do not claim it was applied. Direct the owner to the latest decision in Work.',
    'owner_monitor_inbox_unavailable': 'Starting an Inbox monitor needs one accessible Gmail Inbox content grant. '
                                       'Explain the access requirement without claiming a check occurred.',
    'owner_monitor_not_authorized': 'No monitor change was made. The proposed action did not match the '
                                   'current owner request and its authorized scope.',
    'owner_monitor_unavailable': 'No monitor change was made. This operation needs a direct Desktop owner request.',
}


class ActionRejected(Exception):
    """A trusted host refusal before dispatch or a persistent effect."""

    def __init__(self, code):
        if code not in REJECTION_FEEDBACK:
            raise ValueError('unknown_action_rejection')
        self.code = code
        super().__init__(code)


def proposal_key(decision: dict, *, reason: str = '', scope_key: str = '') -> str:
    """Identify a proposal independently of model usage and activity labels."""
    if decision.get('kind') == 'question':
        decision = {'tool_id': QUESTION_PROPOSAL, 'arguments': {'text': decision['text'].strip()}}
        if reason and reason != QUESTION_REJECTED:
            decision['arguments']['reason'] = reason
    identity = [decision['tool_id'], decision['arguments']]
    if scope_key:
        identity.append(scope_key)
    encoded = json.dumps(identity, sort_keys=True, allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()
