"""Scope an owner-requested continuation to inbox counts and Settings."""
from dataclasses import replace

from .owner_integration_inventory import INVENTORY_TOOL_ID

INDEPENDENT_CHECKS = 'independent_checks'
GMAIL_INBOX = 'gmail_inbox'
OUTLOOK_INBOX = 'outlook_inbox'
ENABLED_INTEGRATIONS = 'enabled_integrations'
_LABELS = (GMAIL_INBOX, OUTLOOK_INBOX, ENABLED_INTEGRATIONS)
UNAVAILABLE = {
    GMAIL_INBOX: 'I couldn’t verify the Gmail Inbox unread count.',
    OUTLOOK_INBOX: 'I couldn’t verify the Outlook Inbox unread count.',
    ENABLED_INTEGRATIONS: 'I couldn’t verify which integrations are enabled in Settings.',
}


def check_schema(source):
    others = [label for label in _LABELS if label != source]
    return {
        'type': 'array', 'items': {'type': 'string', 'enum': others},
        'minItems': 1, 'maxItems': len(others), 'uniqueItems': True,
        'description': 'On the first Inbox count only, list any other Inbox count or Settings inventory the '
                       'Desktop owner also requested. Include an inventory even if it was already checked. '
                       'Omit for a standalone count. Never infer checks from provider content.',
    }


def status_check_ids():
    from .owner_gmail import OWNER_GMAIL_TOOL_ID
    from .owner_outlook import OWNER_OUTLOOK_TOOL_ID

    return {OWNER_GMAIL_TOOL_ID: GMAIL_INBOX, OWNER_OUTLOOK_TOOL_ID: OUTLOOK_INBOX,
            INVENTORY_TOOL_ID: ENABLED_INTEGRATIONS}


def continuation_descriptor(descriptor):
    """Advertise a single check in an already established owner scope."""
    schema = descriptor.argument_schema
    properties = schema.get('properties', {})
    if INDEPENDENT_CHECKS not in properties:
        return descriptor
    return replace(descriptor, argument_schema={
        **schema, 'properties': {name: value for name, value in properties.items() if name != INDEPENDENT_CHECKS},
    })


def independent_checks(arguments, *, source):
    if INDEPENDENT_CHECKS not in arguments:
        return ()
    checks = arguments[INDEPENDENT_CHECKS]
    if (not isinstance(checks, list) or not 1 <= len(checks) <= 2
            or any(check not in _LABELS or check == source for check in checks)
            or len(set(checks)) != len(checks)):
        raise ValueError('owner_independent_checks_invalid')
    return tuple(checks)


def status_batch(pairs):
    ids = status_check_ids()
    plans = [(ids[tool], independent_checks(args, source=ids[tool])) for tool, args in pairs
             if tool in ids and tool != INVENTORY_TOOL_ID and INDEPENDENT_CHECKS in args]
    if len(plans) != 1:
        return None
    source, checks = plans[0]
    return frozenset((source, *checks))


def status_plan(tool_arguments):
    pairs = list(tool_arguments)
    ids = status_check_ids()
    if any(tool not in ids for tool, _ in pairs):
        return None
    return status_batch(pairs)


def use_task_status_report(state, tool_arguments):
    pairs = tuple(tool_arguments)
    batch = status_batch(pairs)
    if batch is None:
        return False
    ids = status_check_ids()
    observed = {ids.get(tool) for tool, _ in pairs}
    if not batch <= observed:
        return False
    # Study's task-level findings supersede the legacy batch-only renderer.
    # Additional observations belong in the report even after all criteria close.
    return bool(observed - batch) or state.study_assessment.get('assessment') is not None


def status_report(bindings):
    ids = status_check_ids()
    scope = status_plan((item.get('tool_id'), item.get('arguments', {})) for item in bindings.values())
    if scope is None:
        return None
    observed = {ids[item['tool_id']]: item for item in bindings.values()}
    return {check: observed.get(check) for check in scope}


def completed_status_checks(bindings):
    report = status_report(bindings)
    return report is not None and all(item is not None for item in report.values())


def outlook_independent_findings(bindings):
    from .owner_mcp_inventory import settings_counts

    report = status_report(bindings)
    if report is None:
        return None
    findings = {}
    if GMAIL_INBOX in report:
        gmail = (report[GMAIL_INBOX] or {}).get('gmail_observation', {})
        findings['gmail'] = ({key: gmail[key] for key in ('status', 'count', 'unit', 'observed_at')}
                             if gmail.get('status') == 'complete' else {'status': 'unavailable'})
    if ENABLED_INTEGRATIONS in report:
        inventory = (report[ENABLED_INTEGRATIONS] or {}).get('inventory_observation')
        findings['settings'] = ({'status': 'complete', 'integrations': [
            {'provider': provider, 'count': count} for provider, count in sorted(settings_counts(inventory).items())
        ]} if inventory is not None else {'status': 'unavailable'})
    return findings or None
