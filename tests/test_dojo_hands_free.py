"""Offline transport checks. A scripted answer cannot establish judgment."""
from io import StringIO
import json

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.evaluation import dojo_hands_free as dojo


@pytest.mark.parametrize('case, language', [
    ('dinner', 'es-MX'), ('exhibition', 'en'), ('delayed', 'en'), ('checking', 'es-MX'),
    ('correction', 'es-MX'),
])
def test_handoff(case, language):
    class Provider:
        supports_image_input = False

        def generate_json(self, request):
            decision = dict(kind='answer', text='Synthetic answer.', tool_id=None, arguments=None)
            if 'reply_language' in request.output_schema['properties']:
                decision['reply_language'] = language
            return InferenceResult(json_value=decision, usage=dict(input_tokens=1, output_tokens=1))

    router = InferenceRouter(provider=Provider(), default_profile=ModelProfile('test', 'fixture', 'scripted'))
    journal = StringIO()
    dojo.run(router, journal, case=case, revision='scripted', timeout=10)
    rows = [json.loads(line) for line in journal.getvalue().splitlines()]
    if case == 'correction':
        changes = [r for r in rows if r['event'] == 'history_update']
        assert changes[0]['text'] == dojo.CORRECTION and len(changes) == 2
        assert all(r['phase'] == 'interruption' for r in changes)
        assert rows.index(changes[0]) > next(i for i, r in enumerate(rows) if r['event'] == 'ack')
        assert rows.index(changes[-1]) < next(i for i, r in enumerate(rows)
                                              if r['event'] == 'ingress' and r['phase'] == 'interruption')
    assert all(isinstance(r['inference_timing'], dict) for r in rows if r['event'] == 'inference')
    assert [r['status'] for r in rows if r['event'] == 'ack'] == ['client_acknowledged'] * 3
    for ack in (r for r in rows if r['event'] == 'ack'):
        timing = ack['timing']
        assert 0 < timing['router_seconds'] <= timing['response_seconds']
        assert timing['outside_router_seconds'] >= 0
    assert rows[-1]['stored_replies'] == 3 and rows[-1]['calls'] >= 3
    assert not any(r['plan_visible'] or r['progress_visible'] for r in rows if r['event'] == 'inference')
    assert not any(r['reminders'] or r['tasks'] for r in rows if r['event'] == 'effects')
    history = [r['replies'] for r in rows if r['event'] == 'history']
    assert [len(replies) for replies in history] == [1, 2, 3]
    assert all(reply['language'] == language.lower() for reply in history[-1])
