"""Exercise real Settings saves and owner IPC with explicit scripted choices."""

import json
import re

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.intelligence.simple_loop.study import REVISE_CHECKS_TOOL_ID
from alphonse.agent_v2.core.tools.registry.native.memory import SEARCH_MEMORY_TOOL_ID
from alphonse.agent_v2.evaluation.dojo_household_recall import run


@pytest.mark.parametrize('case,reads,answer', [
    ('greeting', [], '¡Buenos días, Solita!'),
    ('family', [{'section': 'people'}], 'Marisol, Bruno, Inés y Trufa.'),
    ('stalled', [{'section': 'people'}], 'Marisol, Bruno, Inés y Trufa.'),
    ('later', [{'section': 'notes'}, {'section': 'note', 'note_index': 0},
               {'section': 'note', 'note_index': 0, 'offset': 2000}], 'Gazebo 49.'),
])
def test_recall_fixture(case, reads, answer):
    actions = iter(reads)

    class Script:
        supports_image_input = False

        def generate_json(self, request):
            if 'This decision is Study.' in request.prompt:
                refs = re.findall(r'^\[(owner-read:[a-f0-9]+)\] Observation:', request.prompt, re.MULTILINE)
                assert len(refs) == 2 and '0 new complete previews' in request.prompt
                assert 'unless the user required that source' in request.prompt
                assessment = dict(status='stagnant', basis='unchanged', evidence_refs=refs, criteria=[],
                                  reason='These results repeat the same messages without naming anyone.')
                return InferenceResult(json_value=dict(kind='tool', tool_id=REVISE_CHECKS_TOOL_ID,
                                                       arguments=dict(assessment=assessment), text=None),
                                       usage={'input_tokens': 100, 'output_tokens': 10})
            args = next(actions, None)
            if case == 'stalled' and args:
                assert 'A stalled route leaves the original goal open' in request.prompt
                assert 'native.household_context' in request.prompt
            value = (dict(kind='tool', tool_id='native.household_context', arguments=args, text=None)
                     if args else dict(kind='answer', tool_id=None, arguments=None, text=answer))
            if 'reply_language' in request.output_schema['properties']:
                value['reply_language'] = 'es'
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                   usage={'input_tokens': 100, 'output_tokens': 10})

    router = InferenceRouter(provider=Script(), default_profile=ModelProfile('fixture', 'scripted', 'offline'))
    result = run(router, case=case, timeout=18)
    decisions = result['decisions']
    first = decisions[0]
    assert first['defaults_visible'] and first['visible'] == ['Solita']
    assert first['revisions'] == [1, 1]
    assert result['availability'] == ['unverified', 'verified']
    assert result['private_absent']
    assert result['delivery'].get('answer') == answer, result
    assert result['persisted'] and result['delivery']['acknowledgement'] == 'client_acknowledged'
    opening = [SEARCH_MEMORY_TOOL_ID] * 2 if case == 'stalled' else []
    assert result['checkpoint']['observations'] == opening + ['native.household_context'] * len(reads)
    if case == 'stalled':
        assert [row['origin'] for row in decisions] == ['forced history opening'] * 2 + ['router'] * 3
        assert decisions[2]['study'] and not decisions[3]['study']
    if case == 'family':
        assert {'Marisol', 'Bruno', 'Trufa'} <= set(decisions[-1]['visible'])
        assert 'Leandro' not in decisions[-1]['visible']
    if case == 'later':
        assert 'Mill gate' in decisions[-2]['visible']
        assert 'Gazebo 49' in decisions[-1]['visible']
        assert all('Gazebo 49' not in row['visible'] for row in decisions[:-1])
