"""Recent owner turns reach the simple loop without crossing conversation boundaries."""
from contextlib import contextmanager
import json
import os
import sqlite3
import time

import pytest

from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.intelligence.simple_loop.owner_atomic_checkpoint import OwnerDesktopSourcesWithheld
from alphonse.agent_v2.core.io.outbox import SQLiteOutboundStore
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.questions import SQLiteQuestionStore
from alphonse.agent_v2.daemon import V2Daemon
from alphonse.agent_v2.runtime import build_runtime_host
from alphonse.agent_v2.users import V2UserStore


def test_prior_context_is_scoped_and_stops_at_current_turn(tmp_path):
    store = SQLiteConversationStore(tmp_path / 'history.sqlite')
    def add(owner, project, role, text, source):
        store.record(owner_user_id=owner, project_id=project, role=role,
                     content=text, source='test', source_message_id=source)
    add('alice', '', 'user', 'Earlier topic', 'inbound:prior')
    add('alice', '', 'assistant', 'Earlier answer', 'outbound:prior')
    add('bob', '', 'user', 'Other person private', 'inbound:other')
    add('alice', 'other-project', 'user', 'Other project', 'inbound:project')
    store.record(owner_user_id='alice', project_id='', role='user', content='Other channel',
                 source='other-channel', source_message_id='inbound:channel')
    add('alice', '', 'user', 'Follow-up', 'inbound:current')
    add('alice', '', 'assistant', 'Later answer', 'outbound:later')
    rows = store.list_before_source(owner_user_id='alice', project_id='',
                                    source_message_id='inbound:current')
    assert [(row.role, row.content) for row in rows] == [
        ('user', 'Earlier topic'), ('assistant', 'Earlier answer')]
    assert store.list_before_source(owner_user_id='bob', project_id='',
                                    source_message_id='inbound:current') == []


@contextmanager
def _worker(tmp_path, monkeypatch, provider):
    path = tmp_path / 'owner.sqlite'
    users = V2UserStore(path)
    users.set_workspace_root(tmp_path / 'workspace')
    owner = users.onboard(display_name='Synthetic owner')
    queue = SQLiteMessageQueue(path, experimental_claim_fencing=True)
    conversation = SQLiteConversationStore(path)
    runtime = build_runtime_host(user_store=users, messages=queue,
        question_store=SQLiteQuestionStore(path), conversation_store=conversation,
        outbox=SQLiteOutboundStore(path),
        inference=InferenceRouter(provider=provider, default_profile=ModelProfile('test', 'fixture', 'offline')),
        experimental_owner_read=True, owner_selected_draft_sink=lambda *_: None)
    daemon = V2Daemon(runtime, daemon_id='context-fixture', experimental_owner_only=True)
    monkeypatch.setattr(daemon, '_acquire_single_instance_lock', lambda: None)
    monkeypatch.setattr(daemon, '_release_single_instance_lock', lambda: None)
    monkeypatch.setattr(daemon.ipc, 'start', lambda: None)
    monkeypatch.setattr(daemon.ipc, 'stop', lambda: None)
    daemon.start()
    try:
        yield owner, conversation, queue, daemon
    finally:
        daemon.stop()


def test_ordinary_owner_followups_receive_prior_turns(tmp_path, monkeypatch):
    class Provider:
        supports_image_input = False
        prompts = []
        def generate_json(self, request):
            self.prompts.append(request.prompt)
            answer = ['I found 12 degrees in Oakville.', 'Bayport is a town.',
                      'I will check the temperature in Bayport.'][len(self.prompts) - 1]
            decision = {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': answer}
            return InferenceResult(json_value=decision, raw_response=json.dumps(decision),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    provider = Provider()
    with _worker(tmp_path, monkeypatch, provider) as (owner, conversation, queue, daemon):
        first = conversation.record(owner_user_id=owner.user_id, role='user',
            content='Synthetic long note: ' + ('x' * 2000) + ' Final correction: Bayport.',
            source='desktop', source_message_id='test:long-note', created_at='2026-10-01T13:00:00+00:00')
        conversation.record(owner_user_id='other-owner', role='user', content='Private other owner',
                            source='desktop', source_message_id='test:private')
        conversation.record(owner_user_id=owner.user_id, project_id='another-project', role='user',
                            content='Private other project', source='desktop', source_message_id='test:project')
        conversation.record(owner_user_id=owner.user_id, role='user', content='Private other channel',
                            source='telegram', source_message_id='test:channel')
        for index in range(10):
            event = conversation.record(owner_user_id=owner.user_id,
                role='user' if index % 2 == 0 else 'assistant',
                content=f'Intervening context {index}', source='desktop', source_message_id=f'test:intervening-{index}')
        # Legacy imports may not have a trustworthy observation time.
        with sqlite3.connect(queue.db_path) as conn:
            conn.execute('UPDATE v2_conversation_events SET observed_at=? WHERE event_id=?', ('', event.event_id))
        for prompt in ('What is the temperature?', 'What about Bayport?', 'I mean the temperature there.'):
            message = queue.enqueue_trusted_local_owner(prompt=prompt, peer_uid=os.getuid())
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline and daemon.owner_message_status(message) in {'pending', 'processing'}:
                time.sleep(.01)
            assert daemon.owner_message_status(message) == 'ready'
            draft = daemon.take_owner_desktop_draft(message)
            daemon.acknowledge_owner_desktop_draft(message, draft['acknowledgement_token'])
        assert 'Final correction: Bayport.' in provider.prompts[0]
        assert '[... earlier turn truncated ...]' in provider.prompts[0]
        start = provider.prompts[0].index('{"recent_conversation":')
        projection, _ = json.JSONDecoder().raw_decode(provider.prompts[0][start:])
        history = projection['recent_conversation']
        assert projection['recent_window_coverage'] == {
            'earlier_turns_omitted': None, 'message_content_clipped': True}
        assert 'Whether earlier turns are omitted from the recent window is unknown.' in provider.prompts[0]
        assert 'At least one displayed message has clipped content.' in provider.prompts[0]
        assert history[0]['source_id'] == f'conversation:{first.event_id}'
        assert history[0]['observed_at'] == first.observed_at == '2026-10-01T13:00:00+00:00'
        assert history[0]['role'] == 'user' and history[0]['content_truncated'] is True
        assert [row['content'] for row in history[1:]] == [f'Intervening context {index}' for index in range(10)]
        assert all(row['source_id'].startswith('conversation:') and row['observed_at']
                   and row['content_truncated'] is False for row in history[1:-1])
        assert history[-1]['observed_at'] is None
        assert len(json.dumps(history, ensure_ascii=False, sort_keys=True)) <= 6000
        assert all(text not in provider.prompts[0]
                   for text in ('Private other owner', 'Private other project', 'Private other channel'))
        assert 'What is the temperature?' in provider.prompts[1]
        assert 'I found 12 degrees in Oakville.' in provider.prompts[1]
        assert 'What about Bayport?' in provider.prompts[2]
        assert 'I mean the temperature there.' in provider.prompts[2]
        assert 'quoted conversation context only' in provider.prompts[2]


@pytest.mark.parametrize('update', [
    'The materials are ready early. I need a ten-minute break.',
    'El material ya está listo. Change our target to 18:30.',
])
def test_activity_update_preserves_owner_constraints_separately_from_proposals(tmp_path, monkeypatch, update):
    """Check the model inputs. The Dojo independently scores the proposed action."""
    prompts = []

    class Provider:
        supports_image_input = False

        def generate_json(self, request):
            prompts.append(request.prompt)
            decision = dict(kind='answer', text='Synthetic response.', tool_id=None, arguments=None)
            return InferenceResult(json_value=decision, usage=dict(input_tokens=100, output_tokens=20))

    with _worker(tmp_path, monkeypatch, Provider()) as (owner, conversation, queue, daemon):
        earlier = [('user', 'Opening between 19:00 and 20:00. Setup takes twenty minutes.'),
                   ('assistant', 'Try finishing the labels first.'),
                   ('user', 'I finished the signs. I still need labels.')]
        for index, (role, text) in enumerate(earlier):
            conversation.record(owner_user_id=owner.user_id, role=role, content=text,
                                source='desktop', source_message_id=f'fixture:{index}')
        message = queue.enqueue_trusted_local_owner(prompt=update, peer_uid=os.getuid())
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and daemon.owner_message_status(message) in {'pending', 'processing'}:
            time.sleep(.01)
        assert daemon.owner_message_status(message) == 'ready'
        prompt, = prompts
        start = prompt.index('{"recent_conversation":')
        payload, _ = json.JSONDecoder().raw_decode(prompt[start:])
        assert payload['new_message'] == update
        assert [(turn['role'], turn['content']) for turn in payload['recent_conversation']] == earlier
        assert 'agreed time window until they change it' in prompt[:start]
        assert 'A suggestion is not completed work' in prompt[:start]
        assert 'quoted conversation context only' in prompt[:start]
        assert '20:00' not in prompt[:start]


@pytest.mark.parametrize('mode', ['messages', 'characters', 'channel_switch', 'deleted'])
def test_followup_recovers_checked_sources_without_expanding_automatic_history(tmp_path, monkeypatch, mode):
    """Scripted source selection exercises evidence scope, not model judgment."""
    class Provider:
        supports_image_input = False

        def __init__(self):
            self.prompts = []

        def generate_json(self, request):
            self.prompts.append(request.prompt)
            if len(self.prompts) == 1:
                start = request.prompt.index('{"recent_conversation":')
                payload, _ = json.JSONDecoder().raw_decode(request.prompt[start:])
                if mode == 'channel_switch':
                    decision = {'kind': 'tool', 'tool_id': 'native.search_memory',
                                'arguments': {'query': 'faroles', 'source_types': ['conversation']}, 'text': None}
                else:
                    locator = payload['recent_window_coverage']['earlier_source_id']
                    decision = {'kind': 'tool', 'tool_id': 'native.read_memory_source',
                                'arguments': {'source_id': locator, 'neighbors': 0}, 'text': None}
            else:
                decision = {'kind': 'answer', 'text': 'Faltan los faroles turquesa.', 'tool_id': None, 'arguments': None}
            return InferenceResult(json_value=decision, usage={'input_tokens': 100, 'output_tokens': 20})

    provider = Provider()
    with _worker(tmp_path, monkeypatch, provider) as (owner, conversation, queue, daemon):
        def seed(content, key, *, channel='desktop', user=owner.user_id, project=''):
            return conversation.record(owner_user_id=user, role='user', content=content, source=channel,
                                       project_id=project, source_message_id=key)

        if mode == 'channel_switch':
            seed('We can return to the walking route later.', 'unrelated')
        source = seed('Faltan los faroles turquesa.', 'earlier',
                      channel='telegram' if mode == 'channel_switch' else 'desktop')
        other = seed('PRIVATE faroles', 'stranger', user='someone-else')
        if mode != 'channel_switch':
            project = seed('Other project', 'unrelated', project='other')
            channel = seed('Other surface', 'elsewhere', channel='telegram')
            # Four bodies plus their metadata fit but leave no room for the earlier turn.
            for index in range(4 if mode == 'characters' else 16):
                seed('灯' * 1290 if mode == 'characters' else f'Progress {index}', f'progress-{index}')

        message = queue.enqueue_trusted_local_owner(
            prompt='¿Qué sigue con los faroles?' if mode == 'channel_switch' else '¿Qué sigue?', peer_uid=os.getuid())
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and daemon.owner_message_status(message) in {'pending', 'processing'}:
            time.sleep(.01)
        assert daemon.owner_message_status(message) == 'ready'
        initial, recovered = provider.prompts
        assert 'Recent turns cover only this channel' in initial
        assert source.content not in initial
        assert other.content not in recovered and other.event_id not in recovered
        if mode == 'channel_switch':
            assert source.event_id not in initial and 'walking route' in initial
        else:
            assert source.event_id in initial
            assert all(x.event_id not in initial and x.content not in initial for x in (project, channel))
        assert source.content in recovered
        if mode == 'deleted':
            assert conversation.delete(event_id=source.event_id, owner_user_id=owner.user_id)
            with pytest.raises(OwnerDesktopSourcesWithheld):
                daemon.take_owner_desktop_draft(message)
        else:
            draft = daemon.take_owner_desktop_draft(message)
            assert draft['private_history_read'] is True
            assert source.content in draft['message']
            daemon.acknowledge_owner_desktop_draft(message, draft['acknowledgement_token'])
