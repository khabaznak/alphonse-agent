"""Claim-scoped, short-lived observation of the host's configured clock.

This clock reports the host system clock; it does not assert clock accuracy.
"""
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from alphonse.agent_v2.core.core import ToolDescriptor, ToolKind
from alphonse.agent_v2.core.tools.registry import ToolDefinition

OWNER_CLOCK_TOOL_ID = 'native.owner_clock'
MAX_CLOCK_AGE = timedelta(minutes=5)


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
                     legacy_schedule=False, legacy_calendar=False):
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
    if ((legacy_schedule or not reply_language) and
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
    if not clocks or (reply_language and not legacy_schedule
                      and observed_tools.intersection({'native.scheduled_task', OWNER_SCHEDULES_TOOL_ID})):
        return response
    notes = [f"{item['local_time']} ({item['timezone']}; UTC {item['observed_at_utc']})" for item in clocks]
    if ('native.owner_reminder_create' in observed_tools and (reply_language or '').split('-')[0].lower() == 'es'):
        return response + '\n\nHora del sistema al consultar el reloj: ' + '; '.join(notes)
    return response + '\n\nHost clock observed as of: ' + '; '.join(notes)
