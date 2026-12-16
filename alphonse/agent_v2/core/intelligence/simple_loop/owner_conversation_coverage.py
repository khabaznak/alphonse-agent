"""Conversation search locators and content-free coverage for the owner loop."""
from __future__ import annotations

import json

from alphonse.agent_v2.core.tools.registry.native.bash import BASH_TOOL_ID
from alphonse.agent_v2.core.tools.registry.native.memory import (
    READ_MEMORY_SOURCE_TOOL_ID,
    SEARCH_MEMORY_TOOL_ID,
    complete_conversation_read,
    complete_conversation_search,
    conversation_search_scope,
)

from .owner_household_context import HOUSEHOLD_TOOL_ID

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


def current_conversation_searches(groups):
    """Return the newest run of each exact filter set in its original order."""
    return {conversation_search_scope(pages[0][1]): pages for pages in groups}


def _local_readback_refs(local):
    """Identify possible checks. The reviewer judges independence and target."""
    refs = []
    prior_command = False
    for ref, item in local.items():
        if item.get('truncated'):
            # An omitted operation may have changed an earlier observed state.
            refs.clear()
            continue
        result = item['process_result']
        if (prior_command and result['exit_code'] == 0 and not result.get('timed_out')
                and not result.get('cancelled') and not result.get('truncated')
                and result['stdout'].strip() and not result['stdout'].endswith('... [truncated]')):
            refs.append(ref)
        prior_command = True
    return refs


def conversation_scope_review_evidence(projection, current_searches, read_sequences, observations):
    """Pair each independent gap with model-visible evidence eligible for review."""
    if projection is None:
        return None
    complete_searches = {pages[-1][0] for pages in current_searches if pages[-1][2]['next_offset'] is None}
    complete_reads = {source for source, pages in read_sequences.items() if pages[-1][2]['next_offset'] is None}
    alternatives = {}
    local = {}
    for record in projection.manifest['records']:
        ref = record['source_id']
        if ref not in observations or record['status'] != 'included':
            continue
        tool, arguments, _ = observations[ref]
        if tool == BASH_TOOL_ID and record.get('truncated'):
            # A compacted excerpt may omit the target and is no longer JSON.
            local[ref] = {'truncated': True}
            continue
        if (tool not in {HOUSEHOLD_TOOL_ID, BASH_TOOL_ID} and ref not in complete_searches
                and (tool != READ_MEMORY_SOURCE_TOOL_ID or arguments['source_id'] not in complete_reads)):
            continue
        bounds = record['input_range']
        content = json.loads(projection.text[bounds['start_char']:bounds['end_char']].partition('\n')[2])
        if tool == BASH_TOOL_ID:
            local[ref] = content
            continue
        if tool == HOUSEHOLD_TOOL_ID:
            if content.get('status') == 'complete':
                alternatives[ref] = content
            continue
        if 'results' in content:
            # Recent context mixed into a search projection is not part of its completed scope.
            content['results'] = [result for result in content['results'] if result.get('origin') != 'recent_context'
                                  and (result.get('preview') or result.get('excerpt'))]
        # A locator or a context-clipped body without text cannot ground an answer.
        if content.get('results') or content.get('status') == 'empty' or content.get('content'):
            alternatives[ref] = content
    eligible = [*alternatives, *_local_readback_refs(local)]
    open_scopes = []
    for pages in current_searches:
        _, arguments, _ = pages[0]
        ref, _, last = pages[-1]
        if last['next_offset'] is None:
            continue
        if not eligible:
            return None
        open_scopes.append({'ref': ref, 'filters': {key: value for key, value in arguments.items() if key != 'offset'},
                            'checked_matches': last['next_offset'], 'total_matches': last['total_matches'],
                            'eligible_evidence_refs': eligible})
    evidence = {'open_searches': open_scopes, 'completed_alternatives': alternatives}
    if open_scopes and local:
        evidence['local_observations'] = local
    return evidence


def compact_conversation_search(content, limit):
    """Keep cursors and the most useful locators within the envelope."""
    if len(content.encode('utf-8')) <= limit:
        return content
    document = json.loads(content)
    # An open search already contains locators for the latest page alone.
    # Keep its highest-ranked hits. In a completed aggregate keep the end
    # of the search so useful discoveries on a later page remain reachable.
    locators = document.get('locators') or sorted(
        conversation_search_locators(document.get('results', [])),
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


def coalesce_conversation_reads(views, observations):
    """Show each visible original character once, retaining every receipt.

    The owner has already revalidated the pages and matched expansions to
    their exact source. Only compare ranges in this particular model view.
    A prior clipped page cannot stand in for the part it no longer shows.
    """
    groups = {}
    for ref, text in views.items():
        if ref not in observations or observations[ref][0] != READ_MEMORY_SOURCE_TOOL_ID:
            continue
        doc = json.loads(text)
        if doc.get('content') and 'range' in doc:
            groups.setdefault(doc['source_id'], []).append((ref, doc))

    changes = {}
    for group in groups.values():
        # In start order, the span reaching furthest right covers the
        # entire overlapping prefix. Keep the rest under its original ref.
        right = 0
        for ref, doc in sorted(group, key=lambda pair: pair[1]['range'][0]):
            start, end = doc['range']
            if start < right:
                split = min(right, end)
                doc['shown_elsewhere'] = [start, split]
                doc['range'] = [split, end]
                doc['content'] = doc['content'][split - start:]
                if not doc['content'] and 'omitted_range' not in doc:
                    doc.pop('notice', None)
                    doc['status'] = 'assembled_elsewhere'
                changes[ref] = json.dumps(doc, ensure_ascii=False)
            right = max(right, end)
    return changes


def _visible_read_span(document):
    """Study compares receipt coverage regardless of which copy carries the text."""
    start, end = document['range']
    if 'shown_elsewhere' in document:
        start = document['shown_elsewhere'][0]
    return start, end


def conversation_study_delta(projection, latest, observations):
    """Compare visible Conversation results. These counts never decide sufficiency."""
    bound = observations.get(latest)
    if bound is None or bound[0] not in _WINDOW_TOOLS:
        return '', False
    tool = bound[0]
    documents = {}
    for record in projection.manifest['records']:
        ref = record['source_id']
        if record['status'] != 'included' or ref not in observations or observations[ref][0] != tool:
            continue
        bounds = record['input_range']
        text = projection.text[bounds['start_char']:bounds['end_char']].partition('\n')[2]
        documents[ref] = json.loads(text)
    current = documents.pop(latest, {})
    if tool == SEARCH_MEMORY_TOOL_ID and ('locators' in current or 'results' in current):
        current_ids, current_previews = _search_visibility((current,))
        earlier_ids, earlier_previews = _search_visibility(documents.values())
        locators = len(current_ids - earlier_ids)
        previews = len(current_previews - earlier_previews)
        return (f'Latest Conversation search shows {len(current_ids)} visible locators ({locators} new) '
                f'and {previews} new complete previews compared with earlier results in this view.',
                bool(current_ids and locators == previews == 0))
    if 'range' in current and (current.get('content') or 'shown_elsewhere' in current):
        start, end = _visible_read_span(current)
        earlier_ranges = sorted(_visible_read_span(doc) for doc in documents.values()
                                if doc.get('source_id') == current['source_id'] and 'range' in doc)
        covered = 0
        position = start
        for lower, upper in earlier_ranges:
            lower, upper = max(lower, position), min(upper, end)
            if lower < upper:
                covered += upper - lower
                position = upper
        added = end - start - covered
        return (f'Latest Conversation read adds {added} visible original characters to this view.', added == 0)
    if 'acquired_range' in current:
        start, end = current['acquired_range']
        return f'Latest Conversation read acquired characters {start}–{end}. Its original text is not yet shown.', False
    return '', False


def _search_visibility(documents):
    ids, previews = set(), set()
    for document in documents:
        ids.update(item['source_id'] for item in document.get('locators', ()))
        for item in document.get('results', ()):
            if item.get('origin') == 'recent_context':
                continue
            source_id = item['source_id']
            ids.add(source_id)
            preview = item.get('preview') or item.get('excerpt')
            if preview and not item.get('truncated') and not item.get('preview_incomplete'):
                previews.add((source_id, preview))
    return ids, previews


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


def conversation_source_ids(tool_id, observation):
    """Read identities from a previously validated Conversation page."""
    if tool_id == SEARCH_MEMORY_TOOL_ID:
        return [item['source_id'] for item in observation['results']]
    return [item['source']['source_id'] for item in (*observation['items'], *observation['neighbors'])]


def conversation_coverage_gaps(bindings, state):
    """Find gaps in scoped searches and exact-source reads on this turn.

    Only prior scoped read activity appears here. Queries, source IDs, omitted
    content, and any claims about current availability stay out of the report.
    """
    searches = {}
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
                searches[scope] = (window, ref)
        else:
            source_id = args['source_id']
            prior = reads.get(source_id)
            # An expansion of the same verified message cannot undo a full read.
            # The separate model-view gaps still describe any omitted portions.
            if prior is not None and prior[0]['end'] == prior[0]['total'] == total:
                continue
            if start == 0 or (prior is not None and prior[0]['end'] == start and prior[0]['total'] == total):
                reads[source_id] = (window, ref)
    windows = [*reads.values(), *searches.values()]
    return {ref: {'source': 'conversation', 'status': 'incomplete', 'scope': window['scope'],
                  'checked': window['end'], 'total': window['total']}
            for window, ref in windows if window['end'] < window['total']}
