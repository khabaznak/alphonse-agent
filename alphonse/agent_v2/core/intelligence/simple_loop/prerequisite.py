"""Host-declared prerequisites that are known to have made no effect."""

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


REJECTION_FEEDBACK = {
    'owner_reminder_request_invalid': 'The reminder proposal could not be matched to the exact current request. '
                                      'Check the quoted request and the proposed reminder text.',
    'owner_reminder_time_invalid': 'The proposed reminder time is invalid for the owner clock and timezone. '
                                   'Recompute it or ask about an unresolved time.',
    'owner_reminder_scope_unconfirmed': 'The proposed reminder could not be verified against the owner request. '
                                         'Recheck whether the content, due time, and one-time scope are clear.',
    'owner_reminder_time_expired': 'The reminder became due before it could be saved. '
                                   'Check what time the owner wanted and ask if a different time is needed.',
    'owner_schedule_request_invalid': 'The scheduled action did not match the current request. '
                                      'Check the requested action and quote the current request exactly.',
}


class ActionRejected(Exception):
    """A trusted host refusal before dispatch or a persistent effect."""

    def __init__(self, code):
        if code not in REJECTION_FEEDBACK:
            raise ValueError('unknown_action_rejection')
        self.code = code
        super().__init__(code)


def proposal_key(decision: dict) -> str:
    """Identify an action independently of model usage and activity labels."""
    encoded = json.dumps([decision['tool_id'], decision['arguments']], sort_keys=True, allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()
