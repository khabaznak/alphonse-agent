"""Conversation search locators and content-free coverage for the owner loop."""
from __future__ import annotations

import json

from .evidence_projection import observation_excerpt

from alphonse.agent_v2.core.tools.registry.native.memory import (
    READ_MEMORY_SOURCE_TOOL_ID,
    SEARCH_MEMORY_TOOL_ID,
    complete_conversation_read,
    complete_conversation_search,
)

_WINDOW_TOOLS = {SEARCH_MEMORY_TOOL_ID: 'search_matches', READ_MEMORY_SOURCE_TOOL_ID: 'message'}


def conversation_search_locators(results):
    """Describe where to read without presenting a clipped preview as evidence."""
    locators = []
    for item in results:
        if 'rank' not in item or 'source_id' not in item:
            continue  # Recent-context rows are independent of the search scope.
        locators.append({'rank': item['rank'], 'source_id': item['source_id'], 'event_time': item.get('event_time'),
                         'role': item.get('speaker') or item.get('role') or item.get('source', {}).get('role')})
    return locators


def compact_conversation_search(content, limit):
    """Keep continuation fields and the last locator ranks inside the envelope."""
    if len(content.encode('utf-8')) <= limit:
        return content
    document = json.loads(content)
    locators = sorted(document.get('locators') or conversation_search_locators(document.get('results', [])),
                      key=lambda locator: locator['rank'], reverse=True)
    summary = {key: document[key] for key in ('status', 'total_matches', 'checked_matches', 'next_offset')
               if key in document}
    summary['notice'] = ('Search previews were omitted to fit this context. Use a locator to read the '
                         'original message, or narrow the search for more specific results.')
    summary['locators'] = []
    summary['locators_omitted'] = len(locators)
    if 'scope' in document:
        summary['scope'] = document['scope']
        if len(json.dumps(summary, ensure_ascii=False).encode('utf-8')) > limit:
            summary.pop('scope')
            summary['scope_omitted'] = True
    for locator in locators:
        summary['locators'].append(locator)
        summary['locators_omitted'] -= 1
        if len(json.dumps(summary, ensure_ascii=False).encode('utf-8')) > limit:
            summary['locators'].pop()
            summary['locators_omitted'] += 1
            break
    return json.dumps(summary, ensure_ascii=False)


def compact_conversation_read(content, limit):
    if len(content.encode('utf-8')) <= limit:
        return content
    document = json.loads(content)
    if document.get('status') != 'message_range':
        return observation_excerpt(content, limit)
    excerpt = document['content']
    document.pop('notice')
    document.update(content='', excerpted=True)
    available = limit - len(json.dumps(document, ensure_ascii=False).encode('utf-8'))
    # JSON escapes can consume more bytes than the source excerpt itself.
    document['content'] = observation_excerpt(excerpt, max(0, available // 2))
    if len(json.dumps(document, ensure_ascii=False).encode('utf-8')) > limit:
        document['content'] = ''
    return json.dumps(document, ensure_ascii=False)


def conversation_window(actor, tool_id, arguments, observation):
    """Derive the historical range of a settled page from its validated result."""
    start = arguments.get('offset', 0)
    if tool_id == SEARCH_MEMORY_TOOL_ID and complete_conversation_search(
            actor, tool_id, arguments, observation, allow_excerpt_truncation=True, allow_search_pages=True):
        return {'scope': 'search_matches', 'start': start, 'end': start + len(observation['results']),
                'total': observation['total_matches']}
    if tool_id == READ_MEMORY_SOURCE_TOOL_ID and complete_conversation_read(
            actor, tool_id, arguments, observation, allow_chunks=True):
        item = observation['items'][0]
        return {'scope': 'message', 'start': start, 'end': item['end_char'], 'total': item['total_chars']}
    return None


def conversation_coverage_gaps(bindings, state):
    """Find gaps in the latest search and in exact-source reads on this turn.

    Only prior scoped read activity appears here. Queries, source IDs, omitted
    content, and any claims about current availability stay out of the report.
    """
    search = None
    reads = {}
    for ref in state.evidence_sources:
        binding = bindings.get(ref, {})
        tool = binding.get('tool_id')
        scope = _WINDOW_TOOLS.get(tool)
        window = binding.get('conversation_window')
        if scope is None or binding.get('actor') != state.actor or not isinstance(window, dict):
            continue
        args = binding['arguments']
        start, end, total = (window.get(key) for key in ('start', 'end', 'total'))
        if (set(window) != {'scope', 'start', 'end', 'total'} or window['scope'] != scope
                or any(type(value) is not int for value in (start, end, total))
                or start != args.get('offset', 0) or not 0 <= start <= end <= total):
            continue
        if tool == SEARCH_MEMORY_TOOL_ID:
            filters = {key: value for key, value in args.items() if key != 'offset'}
            if start == 0 or (search is not None and search[1]['end'] == start
                              and search[1]['total'] == total and search[0] == filters):
                search = (filters, window, ref)
        else:
            source_id = args['source_id']
            prior = reads.get(source_id)
            if start == 0 or (prior is not None and prior[0]['end'] == start and prior[0]['total'] == total):
                reads[source_id] = (window, ref)
    windows = list(reads.values())
    if search is not None:
        windows.append(search[1:])
    return {ref: {'source': 'conversation', 'status': 'incomplete', 'scope': window['scope'],
                  'checked': window['end'], 'total': window['total']}
            for window, ref in windows if window['end'] < window['total']}
