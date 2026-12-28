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
    'owner_schedule_time': 'The previous action was not executed because its proposed time was invalid or not in the future. '
                           'Check the date and time in the owner request and authorized context. If they establish the requested '
                           'time, correct the proposal using the clock if needed and an ISO datetime with an explicit offset. '
                           'If an essential date or time is missing, ask a focused question for that detail in the owner’s language. '
                           'Do not invent a time or ask the owner to repeat a time already established.',
}


QUESTION_REJECTED = 'candidate_question_not_verified'
QUESTION_PROPOSAL = 'follow-up question'
QUESTION_PRIVATE_REPLY = 'question_requires_private_reply'
QUESTION_SKILL_LOOKUP = 'question_requires_named_skill_lookup'
QUESTION_AUTHORITY_CHANGED = 'question_authority_changed'
QUESTION_REFUSALS = frozenset({QUESTION_REJECTED, QUESTION_PRIVATE_REPLY, QUESTION_SKILL_LOOKUP})
READ_NOT_DISPATCHED = 'read_not_dispatched'
MCP_QUERY_REQUIRES_LIVE_CONTEXT = 'mcp_query_requires_live_context'
MCP_OPERATION_NOT_AUTHORIZED = 'mcp_operation_not_authorized'
MCP_OPERATION_REVIEW_UNAVAILABLE = 'mcp_operation_review_unavailable'
MCP_OPERATION_REFUSALS = frozenset({MCP_OPERATION_NOT_AUTHORIZED, MCP_OPERATION_REVIEW_UNAVAILABLE})
READ_DISPATCH_REFUSALS = frozenset({READ_NOT_DISPATCHED, MCP_QUERY_REQUIRES_LIVE_CONTEXT, *MCP_OPERATION_REFUSALS})
EFFECT_RECONCILIATION_REQUIRED = 'effect_reconciliation_required'
PENDING_RESULT_OUTSTANDING = 'pending_result_outstanding'
READ_ALREADY_PENDING = 'read_already_pending'
READ_SCOPE_CHECKED = 'read_scope_already_checked'
READ_RETRY_UNCHANGED = 'read_retry_unchanged'
STUDY_READ_REFUSALS = frozenset({READ_ALREADY_PENDING, READ_SCOPE_CHECKED})
DECISION_FORMAT_INVALID = 'decision_format_invalid'
ANSWER_NOT_VERIFIED = 'answer_not_verified'
ANSWER_SOURCE_INCOMPLETE = 'answer_conversation_source_incomplete'
ANSWER_SOURCE_TEXT_MISSING = 'answer_conversation_source_text_missing'
ANSWER_SEARCH_SCOPE_UNREVIEWED = 'answer_conversation_search_scope_unreviewed'
CONVERSATION_REVIEW_FEEDBACK = {
    'answer_conversation_fact_unverified': (
        'The visible Conversation evidence did not establish the requested fact. '
        'Read the relevant original message or report independently verified progress and qualify what remains unknown. '
        'For a local change, check the same target separately without repeating the change.'),
    'answer_conversation_latest_unverified': (
        'The evidence did not establish the latest owner update. Check the relevant newer owner messages '
        'or say which historical fact you can verify and which update is still uncertain.'),
    'answer_conversation_coverage_overstated': (
        'The proposed answer claimed more Conversation coverage than the evidence supports. '
        'Qualify the answer to match what was checked or continue the relevant search.'),
}
ANSWER_REFUSALS = frozenset({ANSWER_NOT_VERIFIED, ANSWER_SOURCE_INCOMPLETE, ANSWER_SOURCE_TEXT_MISSING,
                             ANSWER_SEARCH_SCOPE_UNREVIEWED, *CONVERSATION_REVIEW_FEEDBACK})
PARSE_REPAIR_EFFECT_WITHHELD = 'parse_repair_effect_withheld'
DUPLICATE_PROPOSAL_WITHHELD = 'duplicate_proposal_withheld'
RECOVERY_REFUSALS = frozenset({DECISION_FORMAT_INVALID, *ANSWER_REFUSALS,
                              PARSE_REPAIR_EFFECT_WITHHELD, DUPLICATE_PROPOSAL_WITHHELD, *FEEDBACK})

EVIDENCE_RECHECK_REFUSALS = frozenset({
    'candidate_evidence_changed_or_revoked', 'candidate_evidence_recheck_failed',
    'candidate_evidence_access_unverified', 'candidate_evidence_storage_unavailable',
})

REJECTION_FEEDBACK = {
    **FEEDBACK,
    'candidate_evidence_changed_or_revoked': (
        'The evidence no longer matched the decision context before dispatch. Reconsider the action using the current evidence.'),
    'candidate_evidence_recheck_failed': (
        'The attempt to recheck the evidence failed before dispatch. Its contents and currentness are unverified.'),
    'candidate_evidence_access_unverified': (
        'Evidence access could not be established before dispatch. Work only from sources currently authorized.'),
    'candidate_evidence_storage_unavailable': (
        'Local storage could not supply the evidence before dispatch. Preserve independent verified results.'),
    DECISION_FORMAT_INVALID: 'The next decision could not be read or validated. Its contents were not used.',
    ANSWER_NOT_VERIFIED: 'The proposed answer did not pass grounding checks and was not delivered.',
    ANSWER_SOURCE_INCOMPLETE: (
        'A Conversation source read still has unread text. Use its next offset to finish reading it.'),
    ANSWER_SOURCE_TEXT_MISSING: (
        'Verification had no usable original text from the relevant Conversation results. '
        'Use a locator to read the original message or open the omitted range that contains the needed fact. '
        'For independent local progress, check the requested target separately without repeating the change.'),
    ANSWER_SEARCH_SCOPE_UNREVIEWED: (
        'A Conversation search is unfinished and this request path could not review an alternate source. '
        'Continue the relevant search or explain what could not be checked.'),
    **CONVERSATION_REVIEW_FEEDBACK,
    PARSE_REPAIR_EFFECT_WITHHELD: 'The proposed action was withheld because repair can only check evidence.',
    DUPLICATE_PROPOSAL_WITHHELD: 'The same already refused action was not executed. Correct it or pursue a different route.',
    READ_RETRY_UNCHANGED: 'The failed read still has the same arguments and conditions. The immediate '
                          'repeat was not dispatched. Use a different authorized source or explain the gap.',
    PENDING_RESULT_OUTSTANDING: 'That source is still handling an equivalent request. No new operation was started. '
                                'Use independent evidence or report the pending result.',
    EFFECT_RECONCILIATION_REQUIRED: 'A recorded action may have changed external state. The proposed action '
                                    'was not run. Use an independently authorized read to check the current '
                                    'state, or report what remains unconfirmed. Continue independent reads.',
    READ_NOT_DISPATCHED: 'The proposed read was not run. Its arguments or current access did not satisfy the '
                         'host checks. Use the authorized evidence already available, correct the request if '
                         'possible, or report what could not be checked.',
    MCP_OPERATION_NOT_AUTHORIZED: 'The proposed MCP operation was not run because it is outside the '
                                  'current owner request. Report the result of any authorized connection '
                                  'check. Use an approved read for any requested information when available.',
    MCP_OPERATION_REVIEW_UNAVAILABLE: 'The proposed MCP operation was not run because current request '
                                      'authority could not be verified. Report any independent findings.',
    MCP_QUERY_REQUIRES_LIVE_CONTEXT: 'The proposed MCP read was not run because it included a top-level query. '
                                     'That field is only for GetLiveContext. For another approved tool, omit '
                                     'top-level query and use the tool’s input_schema inside arguments. '
                                     'Use an empty arguments object if the tool accepts no input. '
                                     'Re-read the entire current owner request and corrections before retrying. '
                                     'If the owner also asked which integrations are enabled in Settings, '
                                     'set the corrected read’s top-level independent_checks to '
                                     '["enabled_integrations"], even if the rejected proposal omitted it or '
                                     'the inventory was already checked. Omit it for a standalone read.',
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
                                         'Recheck whether the content, due time, cadence and destination are clear.',
    'owner_reminder_already_saved': 'An exact saved receipt already covers this reminder. Use that receipt '
                                    'to check the outcome, then continue with the remaining work.',
    'owner_reminder_time_expired': 'The reminder became due before it could be saved. '
                                   'Check what time the owner wanted and ask if a different time is needed.',
    'owner_schedule_reply_time_unresolved': 'No task was scheduled. The exact earlier task still needs a timing '
                                            'detail. If the owner needs to supply it, use an answer to explain the '
                                            'missing detail and point back to the original question for the reply.',
    'owner_schedule_clarification_unverified': 'No task was scheduled. The targeted reply did not establish a '
                                               'time for the exact earlier task. Recheck the owner’s intent.',
    'owner_schedule_clarification_already_used': 'This specific scheduling clarification already has a saved task. '
                                                 'No second task was created.',
    'owner_schedule_scope_too_large': 'No change made. The scheduling review could not fit a single '
                                      'comparison. Report that limitation and check existing work before retrying.',
    'owner_reminder_wording': 'No change made. Correct the notification text and retry within the same '
                              'authority if still timely. Preserve expressly requested literal text exactly. '
                              'Otherwise for a list, put the full condition before any instruction or item '
                              'names. Limit each item to work still due now under the current plan, '
                              'explicitly excluding completed and paused work in the opening.',
    'owner_schedule_cadence_mismatch': 'Nothing was saved. The proposed frequency does not match the request. '
                                       'For daily work set recurrence to daily and run_at to the first requested time. '
                                       'Omitting recurrence creates one run. Clarify unsupported or unclear timing.',
    'owner_reminder_minimum_delay': 'No change made. The full wait from receipt was not verified. '
                                    'Recalculate from wait_from_local, preserving the requested delay, '
                                    'and retry the authorized action if still useful. Do not restart the wait.',
    'owner_recovery_changed': 'The records changed during review. The host refused the operation before '
                              'changing anything. Prior observations were withdrawn. Recheck owner_schedules '
                              'with review_commitments=true. Report the refusal and the current evidence. '
                              'Do not assume which field changed or transfer consent to a new target.',
    'owner_reminder_change_scope': 'The proposed change was outside the verified scope. No change made. '
                                   'Use the current check state to tell the owner what remains scheduled. '
                                   'Do not create a substitute. Clarify an unresolved target or time if needed.',
    'owner_cancel_new_input': 'No cancellation made. A newer message is pending. Give a brief spoken '
                              'update saying which cancellation you held and why. In a run of corrections '
                              'say only what is new, using the short name of the check. Avoid repeating '
                              'the explanation. Still answer any independent question in this request. '
                              'No predictions, recap, retry, redirect or questions back to the owner.',
    'owner_cancel_provider_accepted': 'Cancellation came too late. Telegram accepted this exact reminder. '
                                      'Device receipt is unknown. Tell the owner directly to disregard this alert '
                                      'if it arrives. No list lookup, retry or replacement is needed.',
    'owner_cancel_dispatch_unconfirmed': 'Cancellation came too late. Dispatch of this exact reminder began, '
                                          'but Telegram acceptance and device receipt are unconfirmed. '
                                          'Tell the owner directly to disregard this alert if it arrives. '
                                          'No list lookup, retry or replacement is needed.',
    'owner_reminder_dispatch_started': 'The change was refused because this reminder already entered dispatch. '
                                       'It may arrive. Do not retry cancellation, claim receipt or create a replacement. '
                                       'Explain the uncertainty and suggest checking the chat.',
    'owner_schedule_reconcile': 'No change made. Use current verified checks or consult owner_schedules for missing evidence. '
                                'Reconcile retries without creating another task. Check the requested cadence, '
                                'time and scope, or ask about a genuine ambiguity.',
    'owner_schedule_request_invalid': 'The scheduled action did not match the current request. '
                                      'Check the requested action and quote the current request exactly.',
    'owner_defer_invalid': 'The work was not parked. Keep the authorized condition and requested check time. '
                           'Use a condition of 1 to 240 characters and a future ISO datetime with an explicit offset. '
                           'If the window has passed, explain that and choose a later time only if the owner already authorized it.',
    'owner_timer_invalid': 'No timer change. Check the phase durations, repeat count, operation and current state.',
    'owner_timer_unavailable': 'No timer change. Timers need the private Desktop owner worker.',
    'owner_timer_target': 'No timer change. There is no unique matching current timer or saved preset. Clarify the exact title or use Desktop controls.',
    'owner_timer_preset_exists': 'A preset already has that title. The original is unchanged. Choose a different name.',
    'owner_timer_scope': 'No timer change. The owner request did not verify this exact action. Respect corrections and distinguish planning from starting.',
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


def recovery_key(reason: str, subject: str, scope: str) -> str:
    # A different reason for refusing an answer does not buy another retry on the same evidence.
    if reason in ANSWER_REFUSALS:
        reason = ANSWER_NOT_VERIFIED
    return hashlib.sha256(json.dumps([reason, subject, scope]).encode('utf-8')).hexdigest()


def recovery_subject(decision: dict, reason: str) -> str | None:
    kind = decision.get('kind')
    if reason == DECISION_FORMAT_INVALID and kind not in ('tool', 'answer', 'question'):
        return 'model decision'
    if reason in ANSWER_REFUSALS and kind == 'answer':
        return 'proposed answer'
    if reason == PARSE_REPAIR_EFFECT_WITHHELD and kind == 'tool':
        return 'proposed tool'
    if reason in (*FEEDBACK, *READ_DISPATCH_REFUSALS, DUPLICATE_PROPOSAL_WITHHELD) and kind == 'tool':
        return decision.get('tool_id')
    return None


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
