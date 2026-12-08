"""Conversation search locators and content-free coverage for the owner loop."""
from __future__ import annotations

import json

from alphonse.agent_v2.core.tools.registry.native.memory import (
    READ_MEMORY_SOURCE_TOOL_ID,
    SEARCH_MEMORY_TOOL_ID,
    complete_conversation_read,
    complete_conversation_search,
    conversation_search_scope,
)

MODEL_VIEW_KEY = 'owner_conversation_model_view'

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
    if 'range' not in document:
        return content
    start, end = document['range']
    text = document['content']
    document.pop('notice', None)
    source = document.pop('source', None)
    if source is not None:
        document['speaker'] = source.get('role')
    document['notice'] = ('Part of this message was omitted to fit the model input. '
                          'Read a smaller range using the same source ID and a character offset in the omitted range.')
    document.update(status='message_range', range=[start, start], omitted_range=[start, end], content='')
    overhead = len(json.dumps(document, ensure_ascii=False).encode('utf-8'))
    body = text.encode('utf-8')[:max(0, limit - overhead)].decode('utf-8', errors='ignore')
    # Account for quotes, control characters and digits introduced by the range.
    while body:
        document.update(range=[start, start + len(body)], omitted_range=[start + len(body), end], content=body)
        result = json.dumps(document, ensure_ascii=False)
        extra = len(result.encode('utf-8')) - limit
        if extra <= 0:
            return result
        body = body[:-extra]
    document.update(range=[start, start], omitted_range=[start, end], content='')
    return json.dumps(document, ensure_ascii=False)


def conversation_projection_gaps(projection, observations, sequences):
    """Compare fully acquired messages with exact ranges in the selected projection."""
    displayed = {}
    records = projection.manifest['records'] if projection is not None else ()
    for record in records:
        ref = record['source_id']
        if (ref not in observations or observations[ref][0] != READ_MEMORY_SOURCE_TOOL_ID
                or record['status'] != 'included'):
            continue
        bounds = record['input_range']
        text = projection.text[bounds['start_char']:bounds['end_char']].partition('\n')[2]
        document = json.loads(text)
        if 'range' in document:
            displayed.setdefault(document['source_id'], []).append(document['range'])
    omissions = {}
    for source, pages in sequences.items():
        ref, _, last = pages[-1]
        if last['next_offset'] is not None:
            continue  # The independently recorded forward cursor is still open.
        total = last['items'][0]['total_chars']
        omitted = []
        position = 0
        for start, end in sorted(displayed.get(source, ())):
            if start == end:
                continue
            if position < start:
                omitted.append([position, start])
            position = max(position, end)
        if position < total:
            omitted.append([position, total])
        if omitted:
            omissions[ref] = {'total': total, 'omitted_ranges': omitted}
    return omissions


def valid_projection_gaps(omissions, bindings, state):
    """Check numeric bounds and bind each omission to a completed read receipt."""
    if not isinstance(omissions, dict):
        return False
    for ref, gap in omissions.items():
        binding = bindings.get(ref, {})
        window = binding.get('conversation_window')
        if (ref not in state.evidence_sources or binding.get('actor') != state.actor
                or binding.get('tool_id') != READ_MEMORY_SOURCE_TOOL_ID
                or not isinstance(gap, dict) or set(gap) != {'total', 'omitted_ranges'}
                or type(gap['total']) is not int or gap['total'] <= 0
                or (window is not None and (not isinstance(window, dict) or window.get('scope') != 'message'
                                            or window.get('end') != gap['total']
                                            or window.get('total') != gap['total']))):
            return False
        ranges = gap['omitted_ranges']
        if not isinstance(ranges, list) or not ranges:
            return False
        previous_end = -1
        for interval in ranges:
            if (not isinstance(interval, list) or len(interval) != 2
                    or any(type(value) is not int for value in interval)
                    or not previous_end < interval[0] < interval[1] <= gap['total']):
                return False
            previous_end = interval[1]
    return True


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
    searches = {}
    latest_search = None
    reads = {}
    for ref in state.evidence_sources:
        binding = bindings.get(ref, {})
        tool = binding.get('tool_id')
        scope = _WINDOW_TOOLS.get(tool)
        if scope is None or binding.get('actor') != state.actor:
            continue
        args = binding['arguments']
        window = binding.get('conversation_window')
        if not isinstance(window, dict):
            if tool == SEARCH_MEMORY_TOOL_ID and 'tool_outcome' in binding:
                prior = searches.get(conversation_search_scope(args))
                if (prior is not None and prior[0]['end'] == args.get('offset', 0)
                        and prior[0]['end'] < prior[0]['total']):
                    latest_search = prior
            continue
        start, end, total = (window.get(key) for key in ('start', 'end', 'total'))
        if (set(window) != {'scope', 'start', 'end', 'total'} or window['scope'] != scope
                or any(type(value) is not int for value in (start, end, total))
                or start != args.get('offset', 0) or not 0 <= start <= end <= total):
            continue
        if tool == SEARCH_MEMORY_TOOL_ID:
            scope = conversation_search_scope(args)
            previous, _ = searches.get(scope, ({}, None))
            if start == 0 or (previous.get('end') == start and previous['total'] == total):
                latest_search = searches[scope] = (window, ref)
        else:
            source_id = args['source_id']
            prior = reads.get(source_id)
            if start == 0 or (prior is not None and prior[0]['end'] == start and prior[0]['total'] == total):
                reads[source_id] = (window, ref)
    windows = list(reads.values())
    if latest_search is not None:
        windows.append(latest_search)
    return {ref: {'source': 'conversation', 'status': 'incomplete', 'scope': window['scope'],
                  'checked': window['end'], 'total': window['total']}
            for window, ref in windows if window['end'] < window['total']}
