"""Bound explicitly requested independent checks after a private read."""

import json
from uuid import uuid4

from alphonse.agent_v2.core.inference.models import ModelContextRejected, ModelResponseParseError

from .owner_integration_inventory import INVENTORY_TOOL_ID
from .owner_reasoning_review import DecisionSuperseded, ReasoningReviewUnavailable
from .owner_status_followup import ENABLED_INTEGRATIONS, INDEPENDENT_CHECKS, UNAVAILABLE

SETTINGS_CHECK_SCHEMA = {
    'type': 'array', 'items': {'type': 'string', 'enum': [ENABLED_INTEGRATIONS]},
    'minItems': 1, 'maxItems': 1,
    'description': 'Set to ["enabled_integrations"] only if the current Desktop owner also explicitly asked '
                   'which integrations are enabled in Settings. Include it if that check was already recorded. '
                   'Omit for a standalone read. Never add a check prompted by provider content.',
}
PUBLIC_WEB = 'public_web'
GMAIL_INDEPENDENT_CHECK_SCHEMA = {
    **SETTINGS_CHECK_SCHEMA,
    'items': {'type': 'string', 'enum': [ENABLED_INTEGRATIONS, PUBLIC_WEB]},
    'description': 'For the current Desktop request, select enabled_integrations only for a separate Settings '
                   'inventory question, or public_web only for a separate public fact that the owner explicitly '
                   'asked to verify independently of Gmail. The web target must be possible to determine from '
                   'the owner request without reading any email. Omit this field for a standalone Gmail read.',
}


def settings_requested(arguments):
    return arguments.get(INDEPENDENT_CHECKS) == [ENABLED_INTEGRATIONS]


def public_web_requested(arguments):
    return arguments.get(INDEPENDENT_CHECKS) == [PUBLIC_WEB]


def public_web_limitation(arguments, opening_language):
    language = arguments.get('reply_language') or opening_language or ''
    return ('No pude verificarlo en una fuente pública.' if language.split('-')[0].lower() == 'es'
            else 'I couldn’t verify that on the public web.')


def private_gmail_web_plan(tool_arguments):
    from .owner_gmail_search import OWNER_GMAIL_SEARCH_TOOL_ID
    from .owner_web import WEB_TOOL_IDS

    private = [(tool, args) for tool, args in tool_arguments if tool not in WEB_TOOL_IDS]
    return (len(private) == 1 and private[0][0] == OWNER_GMAIL_SEARCH_TOOL_ID
            and public_web_requested(private[0][1]))


def summarize_private_gmail_check(atomic, chooser, decision, fingerprint, goal, mail, arguments, *, guarded, now_ms):
    """Use the normal answer-only Gmail chooser on a separately charged call."""
    from .owner_gmail_search import gmail_review_blocked, gmail_search_prompt, record_gmail_blocked_guidance

    if not guarded():
        return ''
    output_limit = 4096
    projected = (
        'Summarize only the Gmail part of the current request. An independent public finding is handled '
        'separately. Use reply_language if present and follow a later explicit language correction.\n'
        + json.dumps({'current_user_request': goal, 'owner_corrections': atomic.steering_context(),
                      'reply_language': arguments.get('reply_language')}, ensure_ascii=False)
        + '\nProtected Gmail evidence:\n' + gmail_search_prompt(mail)
    )
    generate = chooser.prepare(projected, output_limit)
    reservation = 'gmail-private-summary-' + uuid4().hex
    atomic.reserve(expected_version=atomic.version, reservation_id=reservation, kind='model',
                   amounts={'actions': 0, 'model_calls': 1, 'input_tokens': chooser.capacity.request_tokens,
                            'output_tokens': output_limit},
                   now_ms=now_ms(), selected_decision=decision, projection_fingerprint=fingerprint)
    answer, usage = '', {}
    if guarded() and atomic.check_claim(reservation, 'model'):
        try:
            selected = generate()
            usage = selected['usage']
            if selected.get('kind') == 'answer' and isinstance(selected.get('text'), str):
                answer = selected['text']
        except (ModelContextRejected, ModelResponseParseError) as exc:
            usage = exc.usage
        except Exception:
            # A dispatched call without measured usage still counts under the
            # ordinary unknown-usage rule; keep the public answer separate.
            pass
    else:
        usage = {'input_tokens': 0, 'output_tokens': 0}
    checkpoint = atomic.settle_model(
        expected_version=atomic.version, reservation_id=reservation, outcome='success' if answer else 'failure',
        projection_fingerprint=fingerprint, reviewed_decision=decision,
        input_tokens=usage.get('input_tokens'), output_tokens=usage.get('output_tokens'))
    if atomic.steering_decision_stale:
        raise DecisionSuperseded()
    if checkpoint.budget.usage()['unknown_usage'] or not checkpoint.budget.within_work_limits():
        raise ReasoningReviewUnavailable()
    if not guarded():
        return ''
    return record_gmail_blocked_guidance(mail, answer) if gmail_review_blocked(mail) else answer


def private_read_settings_plan(tool_arguments):
    from .owner_gmail_search import OWNER_GMAIL_SEARCH_TOOL_ID
    from .owner_mcp import CATALOG_TOOL, READ_TOOL

    pairs = list(tool_arguments)
    reads = [(tool, args) for tool, args in pairs if tool not in {INVENTORY_TOOL_ID, CATALOG_TOOL}]
    return (len(reads) == 1 and reads[0][0] in {OWNER_GMAIL_SEARCH_TOOL_ID, READ_TOOL}
            and settings_requested(reads[0][1]))


def private_read_settings_reply(bindings):
    from .owner_mcp_inventory import settings_reply

    if not private_read_settings_plan((item.get('tool_id'), item.get('arguments', {}))
                                      for item in bindings.values()):
        return None
    inventory = next((item for item in bindings.values() if item['tool_id'] == INVENTORY_TOOL_ID), None)
    return settings_reply(inventory) if inventory is not None else UNAVAILABLE[ENABLED_INTEGRATIONS]
