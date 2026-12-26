"""Re-render acknowledged provider snapshots for the authenticated owner Desktop."""
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime
import hashlib
import json
import re
import sqlite3

from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.tools.registry.native.memory import READ_MEMORY_SOURCE_TOOL_ID, SEARCH_MEMORY_TOOL_ID
from alphonse.agent_v2.interfaces.private_provider_a2ui import calendar_agenda_surface, gmail_summary_surface
from .owner_calendar import CALENDAR_RECEIPTS, OWNER_CALENDAR_TOOL_ID, valid_calendar_card_history
from .owner_gmail import OWNER_GMAIL_TOOL_ID, render_gmail_count, render_gmail_count_fact, valid_gmail_count_history
from . import owner_mcp
from .owner_integration_inventory import INVENTORY_TOOL_ID
from .owner_tool_outcome import owner_history_read_deleted, owner_history_source_ids
from .owner_gmail_search import (
    GMAIL_INBOX_SEARCH_RECEIPT, OWNER_GMAIL_SEARCH_TOOL_ID, final_gmail_search_result, gmail_source_title,
    gmail_review_blocked, gmail_summary_text, valid_gmail_card_history,
)


def history_reply_languages(conn, owner, events):
    """Return only the language tag for each matching private owner answer."""
    from .candidate_decision_policy import reply_language_tag

    event_ids = {event.source_message_id.removeprefix('outbound:owner:'): event.event_id
                 for event in events if event.owner_user_id == owner and event.role == 'assistant'
                 and event.visibility == 'private'
                 and re.fullmatch(r'outbound:owner:[0-9a-f]{32}', event.source_message_id)}
    if not event_ids:
        return {}
    rows = conn.execute("""SELECT task_id,
        CASE WHEN json_valid(task_state_json)
             THEN json_extract(task_state_json, '$.metadata.owner_reply_language.tag') END
        FROM v2_task_checkpoints WHERE owner_id=? AND task_id IN (SELECT value FROM json_each(?))""",
        (owner, json.dumps(list(event_ids))))
    return {event_ids[mid]: tag for mid, value in rows if (tag := reply_language_tag(value))}


def render_private_card(message_id, response, observations, timezone_name, *, language=None):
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
                return 'calendar', calendar_agenda_surface(message_id, calendar, timezone_name=timezone_name,
                                                           language=language)
    return None


_GMAIL_COUNT_UNAVAILABLE = 'The earlier Gmail Inbox count is unavailable.'


def _gmail_count_binding(bindings):
    counts = [binding for binding in bindings.values() if binding.get('tool_id') == OWNER_GMAIL_TOOL_ID
              and 'gmail_observation' in binding]
    if counts and counts[-1]['gmail_observation'].get('status') == 'complete':
        return counts[-1]
    return None


def private_card_companion(bindings, *, report=None):
    from .owner_private_read_followup import private_read_settings_reply

    binding = _gmail_count_binding(bindings)
    if binding is not None:
        fact = render_gmail_count_fact(binding['gmail_observation'])
        return fact + '\n\n' + report if report else fact
    return report or private_read_settings_reply(bindings)


def _gmail_history_replacement(conn, owner, bindings, content, *, presented_at):
    binding = _gmail_count_binding(bindings)
    if binding is None:
        return None
    payload = binding['gmail_observation']
    if valid_gmail_count_history(conn, owner, binding['arguments'], payload, presented_at=presented_at):
        return None
    # Only the typed count may be replaced independently of other rendered sources.
    rendered = render_gmail_count(payload)
    if content == rendered or content.startswith(rendered + '\n\n'):
        return _GMAIL_COUNT_UNAVAILABLE + content[len(rendered):]
    return None


def _prior_owner_replies(conn, owner, event_ids):
    return conn.execute('''SELECT event_id, source_message_id, content, created_at
        FROM v2_conversation_events WHERE owner_user_id=? AND role='assistant'
          AND source IN ('desktop','scheduled') AND visibility='private' AND shared_with='[]'
          AND event_id IN (SELECT value FROM json_each(?))''', (owner, json.dumps(sorted(event_ids))))


def _scheduled_history_bindings(conn, owner, message_id, event_id, content):
    """A scheduled result has a publication receipt instead of a Desktop pickup."""
    from .owner_atomic_checkpoint import _decision_digest
    from .owner_clock import display_response
    from .single_loop_checkpoint import STATE_KEY
    from alphonse.agent_v2.core.memory.contracts import AccessScope

    row = conn.execute("""SELECT c.task_state_json,d.kind FROM v2_owner_scheduled_deliveries d
        JOIN v2_task_checkpoints c ON c.task_id=d.message_id AND c.owner_id=d.owner_id
        JOIN v2_owner_schedule_occurrences x ON x.message_id=d.message_id AND x.owner_id=d.owner_id
        WHERE d.message_id=? AND d.owner_id=? AND d.event_id=? AND x.state IN ('completed','failed')""",
        (message_id, owner, event_id)).fetchone()
    if row is None:
        raise ValueError('scheduled_history_unavailable')
    raw = json.loads(row['task_state_json'])
    metadata = raw['metadata']
    selected = metadata['owner_read_selected_draft']
    state = metadata[STATE_KEY]['state']
    bindings = metadata['owner_read_observations']
    if (raw['task_id'] != message_id or raw['message_id'] != message_id or raw['user'] != owner
            or metadata['owner_scheduled_result_recorded'] != message_id
            or state['actor'] != owner or state['task_id'] != message_id
            or state['status'] != ('completed' if row['kind'] == 'answer' else 'waiting_user')
            or selected['kind'] != row['kind'] or selected['evidence_refs'] != state['evidence_sources']
            or set(bindings) != set(state['evidence_sources'])
            or selected['evidence_bindings_sha256'] != _decision_digest(bindings)
            or selected['answer_sha256'] != hashlib.sha256(state['response'].encode()).hexdigest()
            or display_response(state['response'], bindings,
                                preserve_mixed_report=selected.get('preserve_mixed_report') is True) != content):
        raise ValueError('scheduled_history_unavailable')
    # A shared message can be withdrawn without an owner tombstone.
    sources = {event for binding in bindings.values() for event in owner_history_source_ids(owner, binding)}
    if sources:
        rows = conn.execute("""SELECT owner_user_id, visibility, shared_with FROM v2_conversation_events
            WHERE event_id IN (SELECT value FROM json_each(?))""", (json.dumps(sorted(sources)),)).fetchall()
        if len(rows) != len(sources) or not all(
                AccessScope.from_dict({**dict(item), 'shared_with': json.loads(item['shared_with'])}).allows(owner)
                for item in rows):
            raise ValueError('scheduled_history_unavailable')
    return bindings


def scheduled_history_replacement(conn, owner, message_id, event_id, content):
    """Recheck explicit reads in the same transaction as pending delivery or history reload."""
    try:
        bindings = _scheduled_history_bindings(conn, owner, message_id, event_id, content)
        if not owner_history_bindings_unavailable(conn, owner, bindings.values()):
            return None
    except (AttributeError, KeyError, OverflowError, TypeError, ValueError, sqlite3.Error):
        pass
    return 'The earlier Conversation source is unavailable.'


def _reply_bindings(conn, owner, event):
    from .owner_atomic_checkpoint import _finalized_owner_reply

    source = event['source_message_id']
    if source.startswith('outbound:scheduled:'):
        return _scheduled_history_bindings(conn, owner, source.removeprefix('outbound:scheduled:'),
                                           event['event_id'], event['content'])
    recorded = _finalized_owner_reply(conn, source.removeprefix('outbound:owner:'), owner=owner)
    return recorded[1] if recorded is not None else None


def _conversation_history_replacement(conn, owner, bindings):
    from .owner_partial_report import _inventory_rows

    # Preserve only independent facts when arbitrary prose may include a withdrawn source.
    inventory = [row for binding in bindings.values() if binding.get('tool_id') == INVENTORY_TOOL_ID
                 for row in _inventory_rows(conn, owner, binding) if row['status'] == 'configured']
    providers = ', '.join(f"{row['provider']} ({row['count']})" for row in inventory)
    notice = 'The earlier Conversation source is unavailable.'
    return f'{notice}\n\nConfigured integrations: {providers}.' if providers else notice


def _history_view(conn, owner, bindings, event):
    if owner_history_bindings_unavailable(conn, owner, bindings.values()):
        return 'conversation', _conversation_history_replacement(conn, owner, bindings)
    gmail = _gmail_history_replacement(conn, owner, bindings, event['content'],
                                      presented_at=datetime.fromisoformat(event['created_at']))
    return ('gmail', gmail) if gmail is not None else (None, None)


def checked_conversation_source_views(conn, owner, tool_id, observation):
    """Seal a safe projection only when its exact observed excerpt matches."""
    if tool_id == SEARCH_MEMORY_TOOL_ID:
        excerpts = {item['source_id'].removeprefix('conversation:'): (item['start_char'], item['excerpt'])
                    for item in observation['results']}
    else:
        excerpts = {item['source']['source_id'].removeprefix('conversation:'): (item['start_char'], item['content'])
                    for item in observation['items']}
        excerpts.update({item['source']['source_id'].removeprefix('conversation:'): (0, item['content'])
                         for item in observation['neighbors']})
    if not excerpts:
        return {}
    views = {}
    for event in _prior_owner_replies(conn, owner, excerpts):
        outgoing = event['source_message_id']
        if not re.fullmatch(r'outbound:(?:owner|scheduled):[0-9a-f]{32}', outgoing):
            continue
        try:
            bindings = _reply_bindings(conn, owner, event)
            if bindings is None:
                continue
            view, text = _history_view(conn, owner, bindings, event)
            offset, excerpt = excerpts[event['event_id']]
            if text is not None and excerpt and text[offset:offset + len(excerpt)] == excerpt:
                views[event['event_id']] = {'kind': view, 'sha256': hashlib.sha256(text.encode('utf-8')).hexdigest()}
        except (AttributeError, KeyError, OverflowError, TypeError, ValueError, sqlite3.Error):
            continue
    return views


def owner_history_bindings_unavailable(conn, owner, bindings):
    """Follow explicit, checked source IDs through prior owner replies."""
    remaining = list(bindings)
    checked = set()
    while remaining:
        binding = remaining.pop()
        event_ids = owner_history_source_ids(owner, binding)
        if not event_ids:
            continue
        if owner_history_read_deleted(conn, owner, binding):
            return True
        views = binding.get('conversation_source_views', {})
        for event in _prior_owner_replies(conn, owner, event_ids):
            outgoing = event['source_message_id']
            if not re.fullmatch(r'outbound:(?:owner|scheduled):[0-9a-f]{32}', outgoing):
                continue
            view = views.get(event['event_id'])
            key = (event['event_id'], view and view['kind'], view and view['sha256'])
            if key in checked:
                continue
            checked.add(key)
            try:
                inputs = _reply_bindings(conn, owner, event)
                if inputs is None:
                    return True
                if view is not None and view['kind'] == 'conversation':
                    replacement = _conversation_history_replacement(conn, owner, inputs)
                else:
                    replacement = _gmail_history_replacement(conn, owner, inputs, event['content'],
                        presented_at=datetime.fromisoformat(event['created_at']))
                if view is not None:
                    if replacement is None or hashlib.sha256(replacement.encode('utf-8')).hexdigest() != view['sha256']:
                        return True
                    continue
                if replacement is not None:
                    return True
            except (AttributeError, KeyError, OverflowError, TypeError, ValueError, sqlite3.Error):
                return True
            remaining.extend(inputs.values())
    return False


def finalized_owner_history_replacement(conn, owner, bindings, content, *, presented_at):
    if owner_history_bindings_unavailable(conn, owner, bindings.values()):
        return _conversation_history_replacement(conn, owner, bindings)
    return _gmail_history_replacement(conn, owner, bindings, content, presented_at=presented_at)


def _read_locators(conn, owner, reply, bindings, before):
    """Offer direct reads from a verified reply, never its saved search hits or message bodies."""
    reads = {}
    for binding in bindings.values():
        if binding.get('tool_id') != READ_MEMORY_SOURCE_TOOL_ID or not binding.get('conversation_window'):
            continue
        ids = owner_history_source_ids(owner, binding)
        if ids and not binding['conversation_window']['start']:
            reads[ids[0]] = binding['arguments']
    if not reads:
        return []
    # Check that the source is still the owner's private message in this
    # project. Later activity is a reason to verify, never evidence of its topic.
    rows = conn.execute("""SELECT s.event_id, EXISTS (
            SELECT 1 FROM v2_conversation_events n WHERE n.owner_user_id=s.owner_user_id
                AND n.project_id=s.project_id AND n.source=s.source AND n.role='user'
                AND n.visibility='private' AND n.shared_with='[]'
                AND n.sequence>previous.sequence AND n.sequence<current.sequence) AS changed
        FROM v2_conversation_events s
        JOIN v2_conversation_events previous ON previous.source_message_id=? AND previous.owner_user_id=s.owner_user_id
        JOIN v2_conversation_events current ON current.source_message_id=? AND current.owner_user_id=s.owner_user_id
        WHERE s.owner_user_id=? AND s.project_id=? AND s.role='user'
          AND s.visibility='private' AND s.shared_with='[]' AND s.sequence<previous.sequence
          AND s.event_id IN (SELECT value FROM json_each(?)) ORDER BY s.sequence DESC""",
        ('inbound:' + reply.source_message_id.removeprefix('outbound:owner:'), 'inbound:' + before,
         owner, reply.project_id, json.dumps(list(reads))))
    return [dict(source_id=reads[event_id]['source_id'], neighbors=reads[event_id].get('neighbors', 0),
                 **({'later_activity': True} if changed else {})) for event_id, changed in rows]


def redactions_for_desktop_history(queue, *, owner, events, connection=None, read_locators=None, before=None):
    from .owner_atomic_checkpoint import _finalized_owner_reply

    if type(queue) is not SQLiteMessageQueue or not queue.experimental_claim_fencing:
        return {}
    eligible = [event for event in events if event.owner_user_id == owner and event.role == 'assistant'
                and event.visibility == 'private'
                and ((event.source == 'desktop' and re.fullmatch(r'outbound:owner:[0-9a-f]{32}', event.source_message_id))
                     or (event.source == 'scheduled' and event.source_message_id.startswith('outbound:scheduled:')))]
    if not eligible:
        return {}
    history_unavailable = 'The earlier Conversation source is unavailable.'
    replacements = {}
    with (queue._connect() if connection is None else nullcontext(connection)) as conn:
        if connection is None:
            conn.execute('BEGIN')
        for event in eligible:
            if event.source == 'scheduled':
                replacement = scheduled_history_replacement(conn, owner,
                    event.source_message_id.removeprefix('outbound:scheduled:'), event.event_id, event.content)
                if replacement is not None:
                    replacements[event.event_id] = replacement
                continue
            message_id = event.source_message_id.removeprefix('outbound:owner:')
            row = conn.execute('''SELECT
                    instr(task_state_json, '"gmail_observation"')>0 AS gmail,
                    (instr(task_state_json, ?) > 0 OR instr(task_state_json, ?) > 0) AS conversation
                    FROM v2_task_checkpoints WHERE task_id=? AND owner_id=?''',
                    (f'"{READ_MEMORY_SOURCE_TOOL_ID}"', f'"{SEARCH_MEMORY_TOOL_ID}"', message_id, owner)).fetchone()
            if row is None or (not row['gmail'] and not row['conversation']):
                continue
            placeholder = history_unavailable if row['conversation'] else _GMAIL_COUNT_UNAVAILABLE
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
                elif read_locators is not None and before:
                    read_locators[event.event_id] = _read_locators(conn, owner, event, bindings, before)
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
        *CALENDAR_RECEIPTS.values(),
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
                finalized = _finalized_owner_reply(conn, message_id, owner=owner, include_selected=True)
                if finalized is None:
                    continue
                state, observations, selected, language = finalized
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
                    source_unavailable = owner_history_bindings_unavailable(conn, owner, observations.values())
                    count = _gmail_count_binding(observations)
                    count_withdrawn = count is not None and not valid_gmail_count_history(
                        conn, owner, count['arguments'], count['gmail_observation'], presented_at=presented_at)
                    guidance = '' if source_unavailable or count_withdrawn else selected.get(
                        'private_gmail_summary', state.response)
                    rendered = render_private_card(message_id, guidance, observations, timezone_name, language=language)
                    if rendered is not None:
                        provider, envelopes = rendered
                        if source_unavailable:
                            companion = _conversation_history_replacement(conn, owner, observations)
                        elif count_withdrawn:
                            companion = _GMAIL_COUNT_UNAVAILABLE
                        else:
                            # Older receipts have no task-level prose suffix.
                            report = state.response if event.content.endswith('\n\n' + state.response) else None
                            companion = private_card_companion(observations, report=report)
                        cards[event.event_id] = {'provider': provider, 'envelopes': envelopes}
                        if companion is not None:
                            cards[event.event_id]['companion'] = companion
            except (AttributeError, KeyError, OverflowError, TypeError, ValueError):
                # A pruned, invalid, or revoked snapshot leaves its original receipt.
                continue
    return cards
