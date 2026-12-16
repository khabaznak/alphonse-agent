"""Overlapping authorized reads in a single model request."""
import json

import pytest

from alphonse.agent_v2.core.intelligence.context_projection import ContextBudgetExceeded
from alphonse.agent_v2.core.intelligence.simple_loop.evidence_projection import (
    EvidenceAccessError, EvidenceSource, project_evidence,
)
from alphonse.agent_v2.core.intelligence.simple_loop.owner_conversation_coverage import (
    coalesce_conversation_reads, compact_conversation_read, conversation_projection_gaps, conversation_study_delta,
)
from alphonse.agent_v2.core.tools.registry.native.memory import READ_MEMORY_SOURCE_TOOL_ID


def read(source, body, start=0, end=None):
    end = len(body) if end is None else end
    return json.dumps(dict(source_id=source, range=[start, end], total_chars=len(body), content=body[start:end],
                           status='message_range', historical_only=True, next_offset=None), ensure_ascii=False)


def project(views, *, compact=None, budget=100_000, authorize=lambda *_: True, share=True):
    observations = {ref: (READ_MEMORY_SOURCE_TOOL_ID, {}, {}) for ref in views}
    sources = [EvidenceSource('goal', 'goal'), *(EvidenceSource(ref, 'observation', required=True) for ref in views)]
    result = project_evidence(sources, actor='owner', budget=budget, authorize=authorize, compact=compact,
        load=lambda actor, ref: 'Find the correction.' if ref == 'goal' else views[ref],
        coalesce=(lambda docs: coalesce_conversation_reads(docs, observations)) if share else None)
    return result, observations


def documents(projection):
    for record in projection.manifest['records']:
        if record['source_type'] == 'observation':
            bounds = record['input_range']
            yield json.loads(projection.text[bounds['start_char']:bounds['end_char']].partition('\n')[2])


def test_duplicate_text_fits_only_once_and_preserves_all_authorization_checks():
    body = 'A' * 4000 + 'miércoles 🟢' + 'B' * 5000
    views = {'first': read('original', body), 'second': read('original', body, 2100, 7000),
             'third': read('original', body, 3000, 4900), 'update': read('correction', 'miércoles 🟢 cambiado')}
    with pytest.raises(ContextBudgetExceeded):
        project(views, budget=12000, share=False)
    projection, observations = project(views, budget=12000)
    assert projection.manifest['coverage']['complete']
    assert projection.manifest['source_ids'][-4:] == list(views)
    assert [doc['content'] for doc in documents(projection)] == [body, '', '', 'miércoles 🟢 cambiado']
    assert conversation_study_delta(projection, 'third', observations)[1] is True
    with pytest.raises(EvidenceAccessError):
        project(views, authorize=lambda actor, ref: ref != 'second')


@pytest.mark.parametrize('reverse', [False, True])
def test_compacted_views_keep_unicode_offsets_new_evidence_and_exact_gaps(reverse):
    body = '🌲' * 1800 + 'pickup at 7' + '🌳' * 2200
    views = {'original': read('plan', body)}
    expansions = [('left', read('plan', body, 1400, 1900)), ('right', read('plan', body, 1650, 2700))]
    views.update(reversed(expansions) if reverse else expansions)
    projection, observations = project(views, compact=lambda ref, text:
        compact_conversation_read(text, 1024) if ref == 'original' else text)
    docs = list(documents(projection))
    visible = sorted((doc['range'], doc['content']) for doc in docs)
    assert projection.text.count('pickup at 7') == 1
    assert visible[1:] == [([1400, 1900], body[1400:1900]), ([1900, 2700], body[1900:2700])]
    sequences = {'plan': [('original', {}, {'next_offset': None, 'items': [{'total_chars': len(body)}]})]}
    gap = conversation_projection_gaps(projection, observations, sequences)['original']
    assert gap['omitted_ranges'] == [[docs[0]['range'][1], 1400], [2700, len(body)]]
    delta, repeated = conversation_study_delta(projection, next(reversed(views)), observations)
    assert not repeated and f'adds {250 if reverse else 800} visible' in delta
    assert conversation_projection_gaps(project(views)[0], observations, sequences) == {}
