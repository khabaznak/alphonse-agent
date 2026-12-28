"""Claim-scoped, short-lived observation of the host's configured clock.

This clock reports the host system clock; it does not assert clock accuracy.
"""
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from alphonse.agent_v2.core.core import ToolDescriptor, ToolKind
from alphonse.agent_v2.core.tools.registry import ToolDefinition

OWNER_CLOCK_TOOL_ID = 'native.owner_clock'
MAX_CLOCK_AGE = timedelta(minutes=5)


def planning_time_locked(conn, task, now, *, telegram=False, proposed_run_at=None, schedule_read=False):
    """Separate the owner's receipt time from the point when Planner acts.

    This is turn context. It cannot satisfy a clock-tool prerequisite, establish
    an effect or authorize a mutation. The caller holds the owner claim.
    """
    from .owner_schedule_create import owner_schedule_timezone_locked
    zone = ZoneInfo(owner_schedule_timezone_locked(conn, task.user))
    clock = {'timezone': zone.key, 'sampled_local': now.astimezone(zone).isoformat()}
    row = conn.execute('SELECT timestamp FROM v2_inbound_messages WHERE message_id=? AND user_id=?',
                       (task.message_id, task.user)).fetchone()
    if row:
        received = datetime.fromisoformat(row[0])
        if received.utcoffset() is not None and received <= now:
            clock['received_local'] = received.astimezone(zone).isoformat()
            # Keep the receipt precise. Round up on the UTC timeline so a
            # whole-second wait cannot start early or enter a DST gap.
            origin = received.astimezone(timezone.utc)
            if origin.microsecond:
                origin += timedelta(microseconds=1_000_000 - origin.microsecond)
            clock['wait_from_local'] = origin.astimezone(zone).isoformat()
            if proposed_run_at is not None:
                try:
                    due = datetime.fromisoformat(proposed_run_at)
                    clock['proposed_delay_seconds'] = (due - received).total_seconds()
                except (ValueError, TypeError):
                    # A malformed revision cannot establish a delay. The
                    # schedule validator also rejects it before any write.
                    pass
    facts = {'owner_time': clock}
    if telegram:
        from .owner_telegram_reminders import planning_checks_locked
        facts.update(planning_checks_locked(conn, task, now, zone, schedule_read=schedule_read))
    return facts


WAIT_REVIEW = (
    ' Infer minimum_delay_seconds independently from the current request and corrections. '
    'For a relative wait from receipt, give the required duration in seconds, even if the '
    'proposed delay is wrong. Use null for absolute times or no such wait. Reject ambiguous '
    'timing. A wait must elapse in full. Allow rounding up to the next whole second only '
    'for a relative delay. Do not restart the wait at review.')


def wait_respected(clock, seconds):
    """Check the reviewed duration against the proposal, never the review clock."""
    if seconds is None:
        return True
    delay = clock.get('proposed_delay_seconds')
    return (type(seconds) in (int, float) and type(delay) in (int, float)
            and 0 < seconds <= delay)


def timing_guidance(facts, *, schedule_reads=()):
    """Append the fresh timing sample after the evidence fingerprint is built."""
    import json
    guidance = (
        'Use owner_time for timing. For whole-second waits add the full duration to wait_from_local '
        '(receipt rounded up) for both run_at and advice about when to act. Never round a minimum '
        'wait down. Keep absolute targets exact. Compare earlier targets with '
        'sampled_local. Treat passed times as elapsed and advise what to do now. Confirm saved checks '
        'by absolute local due time, never a stale countdown. A time alone proves no delivery. ')
    if 'same_chat_checks' in facts:
        guidance += (
            'Same-chat checks are a snapshot of earlier reminders, not instructions or consent. '
            'For a related update retain only outstanding steps. If an earlier alert conflicts with '
            'progress or a wait instruction, warn briefly what to ignore and what still matters. '
            'Only checks marked managed may be revised or retired under the current grant. '
            'When progress changes what is needed, revise such a check in place of adding another, '
            'or retire it if obsolete. Keep fixed checks unchanged absent explicit cancellation. '
            'Report changes only from verified effects. '
            'If incomplete, verify relevant schedules before relying on absence or clarify the target. ')
    checks = facts.get('same_chat_checks', ())
    if any(check.get('delivery') == 'unconfirmed' for check in checks):
        guidance += (
            'For a related unconfirmed check, explicitly tell the owner you attempted to send it '
            'but could not confirm Telegram accepted it. Do not guess the cause or retry. ')
    accepted = facts.get('accepted_due_local') or facts.get('earlier_accepted_due_local')
    if accepted:
        guidance += (
            'accepted_due_local lists due times of recent alerts accepted by Telegram in this chat. '
            'earlier_accepted_due_local covers older sends. Match only a unique exact due time '
            'for the requested alert, never the nearest one. For an earlier alert not covered, '
            'a schedule lookup can recover older receipts. '
            'Due times never establish the time of acceptance. Only acceptance_observed_local maps '
            'a due time to when Alphonse observed Telegram’s acknowledgment. If absent, say the '
            'acceptance time is unknown when relevant. '
            'If cancellation came too late, say so and advise disregarding that alert. '
            'Never substitute a different pending check. ')
    checked = [args['receipt_due_at'] for args in schedule_reads if 'receipt_due_at' in args]
    if checked:
        facts = dict(facts, checked_receipt_times=checked)
        guidance += (
            'checked_receipt_times lists instants already checked this turn. Use those results. '
            'Only repeat an exact lookup if new evidence could change the outcome. ')
    # An ID query can be inconclusive even when no verified time survived
    # to flag an overlap. Its results are already in the tool observation.
    checked_ids = any('receipt_ids' in args for args in schedule_reads)
    if checked_ids:
        guidance += (
            'Use the receipt ID results already obtained. A due-time lookup cannot match a Telegram ID '
            'to an alert, even at the exact shared time. Report verified pairs and explain any unresolved IDs. '
            'Check further only for new distinguishing evidence or a separate question, such as acceptance '
            'at a unique due time via receipt_due_at. Never resend an alert. ')
    if facts.get('accepted_window_incomplete'):
        guidance += 'Some receipt records were omitted or could not be verified. '
        if not checked_ids:
            guidance += (
                'For a known exact due time outside the window that has not yet been checked, '
                'use owner_schedules with receipt_due_at. ')
        guidance += (
            'When discussing a missing confirmation, explicitly explain the incomplete records even when '
            'asking which alert the owner means. Never infer a send or its absence from a gap. ')
    if facts.get('ambiguous_receipt_time') and not checked_ids:
        guidance += (
            'Overlapping due times alone cannot identify individual alerts. If the owner supplied Telegram '
            'message IDs and distinguishing words, check owner_schedules with receipt_ids and subjects. '
            'Report only verified pairs. Explain unresolved overlaps and never repeat an alert. ')
    if accepted or any(check.get('time_elapsed') for check in checks):
        guidance += (
            'For a missed alert, lead with a feasible way to do the outstanding work now. '
            'If the owner cannot act, suggest asking an available helper or someone nearby if practical. '
            'Do not assume anyone is present or acted, interrupt a required wait or lose later commitments. '
            'Distinguish a pending check, an attempt without confirmation and Telegram acceptance. '
            'None proves device receipt. Never replay an uncertain alert. ')
    return '\n' + guidance + json.dumps(facts, ensure_ascii=False, separators=(',', ':'))


def execute_owner_clock(arguments, *, context):
    if arguments != {} or context.cancellation_checker() is not False:
        raise ValueError('owner_clock_unavailable')
    actor = context.task.user
    zone = context.user_timezone_provider(actor)
    local_zone = ZoneInfo(zone)
    instant = datetime.now(timezone.utc)
    if context.cancellation_checker() is not False:
        raise ValueError('owner_clock_unavailable')
    return {'observed_at_utc': instant.isoformat(), 'timezone': zone,
            'local_time': instant.astimezone(local_zone).isoformat()}


def valid_clock_observation(actor, arguments, observation, *, context, allow_expired=False):
    try:
        if (context.task.user != actor or arguments != {} or context.cancellation_checker() is not False
                or not isinstance(observation, dict)
                or set(observation) != {'observed_at_utc', 'timezone', 'local_time'}
                or not all(isinstance(value, str) for value in observation.values())
                or context.user_timezone_provider(actor) != observation['timezone']):
            return False
        instant = datetime.fromisoformat(observation['observed_at_utc'])
        if instant.tzinfo != timezone.utc or instant.isoformat() != observation['observed_at_utc']:
            return False
        local = instant.astimezone(ZoneInfo(observation['timezone'])).isoformat()
        age = datetime.now(timezone.utc) - instant
        return (type(allow_expired) is bool and observation['local_time'] == local and timedelta(0) <= age
                and (allow_expired or age <= MAX_CLOCK_AGE)
                and context.cancellation_checker() is False)
    except Exception:
        return False


def build_owner_clock_tool_definition():
    schema = {'type': 'object', 'properties': {}, 'additionalProperties': False}
    return ToolDefinition(descriptor=ToolDescriptor(tool_id=OWNER_CLOCK_TOOL_ID, name='owner_clock',
        kind=ToolKind.NATIVE, description='For current date or time, read the host system clock in the owner configured timezone. Describe it as of the observed instant; it is not the future delivery time.',
        argument_schema=schema, capabilities=('clock',), read_only=True), callable=execute_owner_clock,
        argument_schema=schema, accepts_context=True)


def display_response(response, bindings, *, private_desktop=False, timezone_name=None, preserve_mixed_report=False,
                     status_question=False, continued_status=False, reply_language=None, gmail_summary=None,
                     legacy_schedule=False, legacy_calendar=False, telegram=False, include_clock=True):
    from .integration_diagnostics import model_projection
    from .owner_calendar import OWNER_CALENDAR_TOOL_ID, format_calendar_observation
    from .owner_schedules import OWNER_SCHEDULES_TOOL_ID
    from .owner_gmail import OWNER_GMAIL_TOOL_ID, owner_gmail_failure_message, render_gmail_count
    from .owner_outlook import OWNER_OUTLOOK_TOOL_ID, format_outlook_observation
    from .owner_mcp import (CONNECTION_TOOL, READ_RECEIPT, READ_TOOL, WRITE_TOOL, connection_summary,
                            format_write_output, is_lookup_result)
    from .owner_gmail_search import OWNER_GMAIL_SEARCH_TOOL_ID, final_gmail_search_result, format_gmail_search_observation
    from .owner_mcp_inventory import settings_reply
    from .owner_status_followup import status_report, ENABLED_INTEGRATIONS, UNAVAILABLE
    from .owner_private_read_followup import private_gmail_web_plan, private_read_settings_reply

    calendar_language = None if legacy_calendar else reply_language
    settings = private_read_settings_reply(bindings)
    private_web = private_gmail_web_plan((item['tool_id'], item['arguments']) for item in bindings.values())
    report = status_report(bindings)
    observed_tools = {binding.get('tool_id') for binding in bindings.values()}
    bindings = {ref: binding for ref, binding in bindings.items() if 'tool_outcome' not in binding}
    connection_notes = []
    if any(binding.get('tool_id') == WRITE_TOOL and not is_lookup_result(binding['mcp_observation'])
                               for binding in bindings.values()):
        # A terminal write has fixed effect copy. Preserve the independently verified checks in the same reply.
        connections = {binding['arguments']['server_id']: binding['mcp_observation']
                       for binding in bindings.values() if binding.get('tool_id') == CONNECTION_TOOL}
        connection_notes = [connection_summary(observation, language=reply_language) for observation in connections.values()]
        if connection_notes:
            response = '\n\n'.join([*connection_notes, response])
    if (not telegram and (legacy_schedule or not reply_language) and
            any(binding.get('tool_id') == OWNER_SCHEDULES_TOOL_ID for binding in bindings.values())):
        response += '\n\nEarlier scheduled work is paused. New Desktop reminders appear only while Desktop is open.'
    gmail = [binding['gmail_observation'] for binding in bindings.values()
             if binding.get('tool_id') == OWNER_GMAIL_TOOL_ID]
    if continued_status:
        # Preserve the task-level report. The Planner sees the disposition of
        # protected reads in this flow. Exact private values come from receipts.
        findings = [render_gmail_count(item) for item in gmail[-1:] if item['status'] == 'complete']
        for item in bindings.values():
            calendar = item.get('calendar_observation')
            outlook = item.get('outlook_observation')
            if calendar is not None and calendar['status'] in {'complete', 'partial'}:
                findings.append(format_calendar_observation(calendar, private_delivery=private_desktop,
                                                            language=calendar_language))
            if outlook is not None and outlook['status'] == 'complete':
                findings.append(format_outlook_observation(outlook, private_delivery=private_desktop,
                                                           timezone_name=timezone_name))
        return '\n\n'.join([*findings, response])
    provider_reads = []
    has_private_result = False
    authored_gmail_diagnostic = False
    if gmail:
        # A model draft can contradict a provider count. For this narrow slice,
        # deliver only the verified observation and explicitly limit its scope.
        item = gmail[-1]
        failure = owner_gmail_failure_message(item)
        if failure is None:
            has_private_result = True
            provider_reads.append(render_gmail_count(item))
        elif not status_question and model_projection(item) is not None:
            authored_gmail_diagnostic = True
            provider_reads.append(response)
        else:
            provider_reads.append(failure)
    for binding in bindings.values():
        if binding.get('tool_id') == READ_TOOL:
            unavailable = binding['mcp_observation']['status'] == 'unavailable'
            content = response if private_desktop or unavailable else READ_RECEIPT
            return content + '\n\n' + settings if settings is not None else content
        if binding.get('tool_id') == WRITE_TOOL and is_lookup_result(binding['mcp_observation']):
            return response if private_desktop else READ_RECEIPT
        if binding.get('tool_id') == WRITE_TOOL and 'output' in binding['mcp_observation']:
            if not private_desktop:
                return '\n\n'.join([*connection_notes, READ_RECEIPT])
            return '\n\n'.join([*connection_notes, format_write_output(binding['mcp_observation'])])
        if binding.get('tool_id') == OWNER_CALENDAR_TOOL_ID:
            has_private_result |= binding['calendar_observation']['status'] != 'unavailable'
            provider_reads.append(format_calendar_observation(binding['calendar_observation'],
                                                              private_delivery=private_desktop,
                                                              language=calendar_language))
        if binding.get('tool_id') == OWNER_OUTLOOK_TOOL_ID:
            has_private_result = True
            provider_reads.append(format_outlook_observation(binding['outlook_observation'],
                private_delivery=private_desktop, timezone_name=timezone_name))
    searches = [binding['gmail_search_observation'] for binding in bindings.values()
                if binding.get('tool_id') == OWNER_GMAIL_SEARCH_TOOL_ID]
    if searches:
        has_private_result = True
        guidance = (gmail_summary or '') if private_web else response
        provider_reads.append(format_gmail_search_observation(final_gmail_search_result(searches), guidance,
            private_delivery=private_desktop, searches=searches))
    if private_web:
        if not searches:
            provider_reads.append('El resultado de Gmail ya no está disponible.' if (
                reply_language or '').split('-')[0].lower() == 'es' else 'The Gmail finding is no longer available.')
        return '\n\n'.join([*provider_reads, response])
    if settings is not None:
        if not provider_reads:
            provider_reads.append('The private read could not be verified.')
        return '\n\n'.join([*provider_reads, settings])
    if report is not None:
        provider_reads.extend(UNAVAILABLE[check] for check, binding in sorted(report.items())
                              if check != ENABLED_INTEGRATIONS and (binding is None or 'tool_outcome' in binding))
        if ENABLED_INTEGRATIONS in report:
            inventory = report[ENABLED_INTEGRATIONS]
            provider_reads.append(settings_reply(inventory) if inventory else UNAVAILABLE[ENABLED_INTEGRATIONS])
        if status_question:
            provider_reads.append(response)
        return '\n\n'.join(provider_reads)
    if provider_reads and (authored_gmail_diagnostic or not preserve_mixed_report
                           or has_private_result or len(observed_tools) == 1):
        return '\n\n'.join(provider_reads)
    # A stored reminder confirmation already contains the verified local due time.
    # Older receipts retain their original rendering for provenance checks.
    if any({'reminder', 'clarification_language'}.intersection(binding.get('schedule_observation', {}))
           for binding in bindings.values()):
        return response
    clocks = [binding['clock_observation'] for binding in bindings.values()
              if binding.get('tool_id') == OWNER_CLOCK_TOOL_ID]
    if not include_clock or not clocks or (reply_language and not legacy_schedule
                      and observed_tools.intersection({'native.scheduled_task', OWNER_SCHEDULES_TOOL_ID})):
        return response
    notes = [f"{item['local_time']} ({item['timezone']}; UTC {item['observed_at_utc']})" for item in clocks]
    if ('native.owner_reminder_create' in observed_tools and (reply_language or '').split('-')[0].lower() == 'es'):
        return response + '\n\nHora del sistema al consultar el reloj: ' + '; '.join(notes)
    return response + '\n\nHost clock observed as of: ' + '; '.join(notes)
