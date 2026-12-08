"""Re-render acknowledged provider snapshots for the authenticated owner Desktop."""
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime
import re

from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.tools.registry.native.memory import READ_MEMORY_SOURCE_TOOL_ID, SEARCH_MEMORY_TOOL_ID
from alphonse.agent_v2.interfaces.private_provider_a2ui import calendar_agenda_surface, gmail_summary_surface
from .owner_calendar import OWNER_CALENDAR_TOOL_ID, valid_calendar_card_history
from .owner_gmail import OWNER_GMAIL_TOOL_ID, render_gmail_count, valid_gmail_count_history
from . import owner_mcp
from .owner_integration_inventory import INVENTORY_TOOL_ID
from .owner_tool_outcome import owner_history_read_deleted
from .owner_gmail_search import (
    GMAIL_INBOX_SEARCH_RECEIPT, OWNER_GMAIL_SEARCH_TOOL_ID, final_gmail_search_result, gmail_source_title,
    gmail_review_blocked, gmail_summary_text, valid_gmail_card_history,
)


def render_private_card(message_id, response, observations, timezone_name):
    observations = {ref: item for ref, item in observations.items() if 'tool_outcome' not in item}
    searches = [item['gmail_search_observation'] for item in observations.values()
                if item.get('tool_id') == OWNER_GMAIL_SEARCH_TOOL_ID]
    mail = final_gmail_search_result(searches)
    if mail is not None and mail['status'] in {'complete', 'partial'}:
        guidance = response if gmail_review_blocked(mail) else gmail_summary_text(response)
        return 'gmail', gmail_summary_surface(message_id, mail, source=gmail_source_title(mail),
            summary=guidance, searches=searches, timezone_name=timezone_name)
    for item in observations.values():
        if item.get('tool_id') == OWNER_CALENDAR_TOOL_ID:
            calendar = item['calendar_observation']
            if calendar['status'] in {'complete', 'partial'}:
                return 'calendar', calendar_agenda_surface(message_id, calendar, timezone_name=timezone_name)
    return None


def finalized_owner_history_replacement(conn, owner, bindings, content, *, presented_at):
    from .owner_partial_report import _inventory_rows

    if any(owner_history_read_deleted(conn, owner, binding) for binding in bindings.values()):
        # Preserve only independent facts when arbitrary prose may include a withdrawn source.
        inventory = [row for binding in bindings.values() if binding.get('tool_id') == INVENTORY_TOOL_ID
                     for row in _inventory_rows(conn, owner, binding) if row['status'] == 'configured']
        providers = ', '.join(f"{row['provider']} ({row['count']})" for row in inventory)
        notice = 'The earlier Conversation source is unavailable.'
        return f'{notice}\n\nConfigured integrations: {providers}.' if providers else notice

    counts = [binding for binding in bindings.values() if binding.get('tool_id') == OWNER_GMAIL_TOOL_ID
              and 'gmail_observation' in binding]
    if not counts or counts[-1]['gmail_observation'].get('status') != 'complete':
        return None
    binding = counts[-1]
    payload = binding['gmail_observation']
    if valid_gmail_count_history(conn, owner, binding['arguments'], payload, presented_at=presented_at):
        return None
    # Only the typed count may be replaced independently of other rendered sources.
    rendered = render_gmail_count(payload)
    if content == rendered or content.startswith(rendered + '\n\n'):
        return 'The earlier Gmail Inbox count is unavailable.' + content[len(rendered):]
    return None


def redactions_for_desktop_history(queue, *, owner, events, connection=None):
    from .owner_atomic_checkpoint import _finalized_owner_reply

    if type(queue) is not SQLiteMessageQueue or not queue.experimental_claim_fencing:
        return {}
    eligible = [event for event in events if event.owner_user_id == owner and event.role == 'assistant'
                and event.source == 'desktop' and event.visibility == 'private'
                and re.fullmatch(r'outbound:owner:[0-9a-f]{32}', event.source_message_id)]
    if not eligible:
        return {}
    gmail_unavailable = 'The earlier Gmail Inbox count is unavailable.'
    history_unavailable = 'The earlier Conversation source is unavailable.'
    replacements = {}
    with (queue._connect() if connection is None else nullcontext(connection)) as conn:
        if connection is None:
            conn.execute('BEGIN')
        for event in eligible:
            message_id = event.source_message_id.removeprefix('outbound:owner:')
            row = conn.execute('''SELECT
                    instr(task_state_json, '"gmail_observation"')>0 AS gmail,
                    (instr(task_state_json, ?) > 0 OR instr(task_state_json, ?) > 0) AS conversation
                    FROM v2_task_checkpoints WHERE task_id=? AND owner_id=?''',
                    (f'"{READ_MEMORY_SOURCE_TOOL_ID}"', f'"{SEARCH_MEMORY_TOOL_ID}"', message_id, owner)).fetchone()
            if row is None or (not row['gmail'] and not row['conversation']):
                continue
            placeholder = history_unavailable if row['conversation'] else gmail_unavailable
            try:
                finalized = _finalized_owner_reply(conn, message_id, owner=owner)
                if finalized is None:
                    replacements[event.event_id] = placeholder
                    continue
                _, bindings = finalized
                replacement = finalized_owner_history_replacement(
                    conn, owner, bindings, event.content, presented_at=datetime.fromisoformat(event.created_at))
                if replacement is not None:
                    replacements[event.event_id] = replacement
            except (AttributeError, KeyError, OverflowError, TypeError, ValueError):
                replacements[event.event_id] = placeholder
    return replacements


def checked_owner_history_events(queue, *, owner, events, connection):
    redactions = redactions_for_desktop_history(queue, owner=owner, events=events, connection=connection)
    return [replace(event, content=redactions[event.event_id]) if event.event_id in redactions else event
            for event in events]


def private_cards_for_desktop_history(queue, *, owner, events, timezone_name):
    """Recheck the finalized reply and current exact grant in one read transaction."""
    from .owner_atomic_checkpoint import _finalized_owner_reply

    if type(queue) is not SQLiteMessageQueue or not queue.experimental_claim_fencing:
        return {}
    receipts = {
        GMAIL_INBOX_SEARCH_RECEIPT,
        'Gmail Inbox matches were displayed privately in Desktop.',
        'A Gmail label search result was displayed privately in Desktop.',
        'Google Calendar results were displayed privately in Desktop.',
        owner_mcp.SETUP_MESSAGE,
    }
    eligible = [event for event in events if event.owner_user_id == owner and event.role == 'assistant'
                and event.source == 'desktop' and event.visibility == 'private'
                and any(item in receipts for item in event.content.split('\n\n'))
                and re.fullmatch(r'outbound:owner:[0-9a-f]{32}', event.source_message_id)]
    if not eligible:
        return {}
    cards = {}
    with queue._connect() as conn:
        conn.execute('BEGIN')
        for event in eligible:
            try:
                message_id = event.source_message_id.removeprefix('outbound:owner:')
                row = conn.execute("""SELECT created_at FROM v2_conversation_events
                    WHERE event_id=? AND owner_user_id=? AND source_message_id=?
                      AND source='desktop' AND visibility='private' AND shared_with='[]'""",
                    (event.event_id, owner, event.source_message_id)).fetchone()
                if row is None:
                    continue
                finalized = _finalized_owner_reply(conn, message_id, owner=owner)
                if finalized is None:
                    continue
                state, observations = finalized
                if state.status != 'completed':
                    continue
                observations = {ref: item for ref, item in observations.items() if 'tool_outcome' not in item}
                presented_at = datetime.fromisoformat(row['created_at'])
                for binding in observations.values():
                    if binding.get('tool_id') == OWNER_GMAIL_SEARCH_TOOL_ID:
                        payload = binding['gmail_search_observation']
                        if payload['status'] in {'complete', 'partial'} and not valid_gmail_card_history(
                                conn, owner, binding['arguments'], payload, presented_at=presented_at):
                            break
                    elif binding.get('tool_id') == OWNER_CALENDAR_TOOL_ID:
                        payload = binding['calendar_observation']
                        if not valid_calendar_card_history(conn, owner, binding['arguments'], payload,
                                                           presented_at=presented_at):
                            break
                else:
                    if state.response == owner_mcp.SETUP_MESSAGE:
                        draft = next((binding['mcp_observation'] for binding in observations.values()
                                      if binding.get('tool_id') == owner_mcp.SETUP_TOOL), None)
                        if draft is not None:
                            cards[event.event_id] = {'provider': 'mcp_setup', 'draft': owner_mcp.setup_card(draft)}
                            continue
                    source_deleted = any(owner_history_read_deleted(conn, owner, binding)
                                         for binding in observations.values())
                    guidance = '' if source_deleted else state.response
                    rendered = render_private_card(message_id, guidance, observations, timezone_name)
                    if rendered is not None:
                        provider, envelopes = rendered
                        cards[event.event_id] = {'provider': provider, 'envelopes': envelopes}
            except (AttributeError, KeyError, OverflowError, TypeError, ValueError):
                # A pruned, invalid, or revoked snapshot leaves its original receipt.
                continue
    return cards
