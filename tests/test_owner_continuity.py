"""Reopen only checked conversation locators via fresh, fenced native reads."""
import json
import os
import time

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult
from alphonse.agent_v2.core.intelligence.simple_loop.owner_atomic_checkpoint import OwnerDesktopSourcesWithheld
from test_owner_recent_conversation import _worker


def _send(queue, daemon, prompt):
    mid = queue.enqueue_trusted_local_owner(prompt=prompt, peer_uid=os.getuid())
    until = time.monotonic() + 8
    while time.monotonic() < until and daemon.owner_message_status(mid) in {'pending', 'processing'}:
        time.sleep(.01)
    assert daemon.owner_message_status(mid) == 'ready'
    return mid, daemon.take_owner_desktop_draft(mid)


@pytest.mark.parametrize('variant', ['correction', 'withdrawn', 'withdrawn-neighbor', 'cross-project',
                                      'unrelated-channel', 'unrelated-owner', 'search-only'])
def test_followup_reuses_checked_locator_without_copying_the_source(tmp_path, monkeypatch, variant):
    prompts = []
    reuse = variant in {'correction', 'unrelated-channel', 'unrelated-owner'}

    class Provider:
        supports_image_input = False

        def generate_json(self, request):
            prompts.append(request.prompt)
            decision = dict(kind='answer', text='Synthetic answer.', tool_id=None, arguments=None)
            if len(prompts) == 1 and variant == 'search-only':
                decision = dict(kind='tool', text=None, tool_id='native.search_memory',
                                arguments=dict(query='exhibition', source_types=['conversation']))
            elif len(prompts) == 1 or (len(prompts) == 3 and reuse):
                decision = dict(kind='tool', text=None, tool_id='native.read_memory_source',
                                arguments=dict(source_id=source_id, neighbors=5))
            return InferenceResult(json_value=decision, usage=dict(input_tokens=1, output_tokens=1))

    with _worker(tmp_path, monkeypatch, Provider()) as (owner, history, queue, daemon):
        def record(text, key, **attrs):
            return history.record(owner_user_id=attrs.pop('user', owner.user_id), role='user',
                                  source=attrs.pop('channel', 'telegram'), source_message_id=key,
                                  content=text, **attrs)
        plan = record('Open the exhibition at 18:00.', 'plan',
                      project_id='another' if variant == 'cross-project' else '')
        source_id = 'conversation:' + plan.event_id
        progress = record('The labels are ready.', 'progress')
        mid, draft = _send(queue, daemon, 'Find the exhibition plan.')
        assert plan.content in prompts[1]
        daemon.acknowledge_owner_desktop_draft(mid, draft['acknowledgement_token'])
        if variant in ('withdrawn', 'withdrawn-neighbor'):
            assert history.delete(event_id=(plan if variant == 'withdrawn' else progress).event_id,
                                  owner_user_id=owner.user_id)
        update = record('Ahora abrimos a las 19:30.', 'correction',
                        channel='voice' if variant == 'unrelated-channel' else 'telegram',
                        user='other' if variant == 'unrelated-owner' else owner.user_id)
        followup, answer = _send(queue, daemon, '¿Qué falta?')
        first = prompts[2]
        assert plan.content not in first and progress.content not in first and update.content not in first
        if not reuse:
            assert source_id not in first and 'prior_reads' not in first
            return
        payload, _ = json.JSONDecoder().raw_decode(first[first.index('{"recent_conversation":'):])
        locators = payload['recent_conversation'][-1]['prior_reads']
        expected = dict(source_id=source_id, neighbors=5)
        if variant == 'correction':
            expected['later_activity'] = True
        assert locators == [expected]
        assert plan.content in prompts[3] and progress.content in prompts[3]
        assert (update.content in prompts[3]) == (variant == 'correction')
        assert answer['private_history_read']
        assert history.delete(event_id=progress.event_id, owner_user_id=owner.user_id)
        with pytest.raises(OwnerDesktopSourcesWithheld):
            daemon.acknowledge_owner_desktop_draft(followup, answer['acknowledgement_token'])
