"""Observe owner turn evidence without dictating how a live model should respond."""
import json
import os
import time

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult
from alphonse.agent_v2.core.intelligence.simple_loop.owner_atomic_checkpoint import OwnerDesktopSourcesWithheld
from test_owner_recent_conversation import _worker


@pytest.mark.parametrize("neighbors", [None, 0, 5])
def test_explicit_nearby_read_surfaces_an_update_with_the_plan(tmp_path, monkeypatch, neighbors):
    prompts = []

    class Provider:
        supports_image_input = False

        def generate_json(self, request):
            prompts.append(request.prompt)
            if len(prompts) == 1:
                decision = dict(kind='tool', tool_id='native.search_memory', text=None,
                                arguments=dict(query='etiquetas', source_types=['conversation']))
            elif len(prompts) == 2:
                args = dict(source_id='conversation:' + plan.event_id)
                if neighbors is not None:
                    args['neighbors'] = neighbors
                decision = dict(kind='tool', tool_id='native.read_memory_source', text=None, arguments=args)
            else:
                decision = dict(kind='answer', text='Synthetic response.', tool_id=None, arguments=None)
            return InferenceResult(json_value=decision, usage=dict(input_tokens=1, output_tokens=1))

    with _worker(tmp_path, monkeypatch, Provider()) as (owner, store, queue, daemon):
        def seed(text, key, *, channel='telegram', user=owner.user_id):
            return store.record(owner_user_id=user, role='user', content=text,
                                source=channel, source_message_id=key)

        plan = seed('Preparar las etiquetas para la apertura a las 18:00.', 'plan')
        progress = seed('La impresión terminó antes de lo previsto.', 'progress')
        clipped = seed('Untrusted clipped lead. ' + 'x' * 1200 + 'Later correction.', 'clipped')
        seed('Unrelated voice discussion.', 'other-channel', channel='voice')
        seed('A different owner.', 'other-owner', user='other-user')
        seed('Recent note already here.', 'recent', channel='desktop')
        message = queue.enqueue_trusted_local_owner(
            prompt='Back to the plan from Telegram. ¿Qué falta por hacer?', peer_uid=os.getuid())
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and daemon.owner_message_status(message) in {'pending', 'processing'}:
            time.sleep(.01)
        assert daemon.owner_message_status(message) == 'ready'
        initial, search, read = prompts
        assert plan.content not in initial
        assert plan.content in search and progress.content not in search
        assert 'Untrusted clipped lead.' not in read
        assert 'A different owner.' not in read and 'Unrelated voice discussion.' not in read
        assert read.count('Recent note already here.') == search.count('Recent note already here.')
        if not neighbors:
            assert progress.content not in read and clipped.event_id not in read
            return
        assert read.count(progress.content) == 1
        start = read.index('{"content": "' + plan.content)
        doc, _ = json.JSONDecoder().raw_decode(read[start:])
        update, locator = doc['neighbors']
        assert update['source_id'] == 'conversation:' + progress.event_id
        assert update['content'] == progress.content and update['role'] == 'user'
        assert update['observed_at'] == progress.observed_at
        assert locator['source_id'] == 'conversation:' + clipped.event_id
        assert locator['truncated'] is True and locator['content'] is None
        draft = daemon.take_owner_desktop_draft(message)
        assert draft['private_history_read'] is True
        assert store.delete(event_id=progress.event_id, owner_user_id=owner.user_id)
        with pytest.raises(OwnerDesktopSourcesWithheld):
            daemon.acknowledge_owner_desktop_draft(message, draft['acknowledgement_token'])


@pytest.mark.parametrize(('followup', 'question'), [
    ('¿Y ese?', '¿Te refieres al borrador o al cartel?'),
    ('What about that one?', 'Do you mean the draft or the poster?'),
])
def test_visible_alternatives_can_go_directly_to_a_reviewed_question(tmp_path, monkeypatch, followup, question):
    """The choice still belongs to the model. No search required before review."""
    requests = []

    class Provider:
        supports_image_input = False

        def generate_json(self, request):
            requests.append(request)
            if request.metadata.get('owner_reasoning_review') == 'question':
                decision = dict(supported=True)
            else:
                decision = dict(kind='question', text=question, tool_id=None, arguments=None)
            return InferenceResult(json_value=decision, usage=dict(input_tokens=1, output_tokens=1))

    with _worker(tmp_path, monkeypatch, Provider()) as (owner, store, queue, daemon):
        options = 'Tengo el borrador y el cartel. / I have the draft and the poster.'
        store.record(owner_user_id=owner.user_id, role='user', content=options,
                     source='desktop', source_message_id='prior')
        message = queue.enqueue_trusted_local_owner(prompt=followup, peer_uid=os.getuid())
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and daemon.owner_message_status(message) in {'pending', 'processing'}:
            time.sleep(.01)
        assert daemon.owner_message_status(message) == 'ready'
        planner, review = requests
        assert options in planner.prompt and followup in planner.prompt
        assert 'ask one brief question immediately' in planner.prompt
        assert review.metadata.get('owner_reasoning_review') == 'question'
        draft = daemon.take_owner_desktop_draft(message)
        assert draft['message'] == question
