"""Bounded Conversation evidence through the owner daemon and Desktop protocol."""
from dataclasses import replace
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult
from alphonse.agent_v2.core.intelligence.simple_loop.study import REVISE_CHECKS_TOOL_ID
from alphonse.agent_v2.core.tools.registry.native.memory import (
    READ_MEMORY_SOURCE_TOOL_ID,
    SEARCH_MEMORY_TOOL_ID,
)
from test_owner_calendar import calendar_worker, worker_status
from test_owner_gmail import f  # noqa: F401


ANSWER = 'The later correction moved the pickup to Thursday at 16:40.'
STALE = 'private census marker for an unrelated owner'
QUERY = {'query': 'pantry', 'source_types': ['conversation'], 'limit': 30}


def tool_action(tool_id, arguments):
    return {'kind': 'tool', 'tool_id': tool_id, 'arguments': arguments, 'text': None}


@pytest.fixture
def socket_root():
    with TemporaryDirectory(prefix='alphonse-317-', dir='/private/tmp') as directory:
        yield Path(directory)


@pytest.mark.parametrize('condition', ['continue', 'large_message', 'page_failed', 'source_deleted', 'read_failed'])
def test_conversation_coverage_at_owner_desktop_boundary(f, socket_root, condition):
    calls, observed = [], []
    correction = None
    store = None
    correction_text = ('Pantry ' + ('older discussion ' * 260) + ANSWER
                       + ' ' + ('intervening detail ' * 210))
    chunk_size, chunks = (10000, 4) if condition == 'large_message' else (4000, 3)
    if condition == 'large_message':
        correction_text = 'Pantry ' + ('older discussion ' * 1900) + ANSWER + (' trailing detail ' * 260)
    goal = 'What did I finally say about the pickup in our pantry conversation?'

    def configure(runtime):
        nonlocal store
        store = runtime.core.conversation_store
        for tool_id in (SEARCH_MEMORY_TOOL_ID, READ_MEMORY_SOURCE_TOOL_ID):
            registry = runtime.core.tools
            definition = registry.get_definition(tool_id)

            def invoke(arguments, *, context, original=definition):
                ident = original.descriptor.tool_id
                offset = arguments.get('offset', 0)
                calls.append((ident, offset))
                if (condition == 'page_failed' and (ident, offset) == (SEARCH_MEMORY_TOOL_ID, 90)
                        or condition == 'read_failed' and (ident, offset) == (READ_MEMORY_SOURCE_TOOL_ID, 4000)):
                    return {'status': 'unavailable', 'diagnostic': STALE}
                receipt = original.callable(arguments, context=context)
                if ident == SEARCH_MEMORY_TOOL_ID:
                    observed.extend((row['rank'], row['source_id']) for row in receipt['results'])
                return receipt

            registry.register(replace(definition, callable=invoke))

    class FixtureModel:
        supports_image_input = False

        def generate_json(self, request):
            prompt = request.prompt
            assert STALE not in prompt
            if 'This decision is Study.' in prompt:
                refs = re.findall(r'^\[(owner-read:[a-f0-9]+)\] Observation:', prompt, re.MULTILINE)
                action = tool_action(REVISE_CHECKS_TOOL_ID, {'assessment': {
                    'status': 'unknown', 'basis': 'unknown', 'reason': 'The exact original message is needed.',
                    'evidence_refs': refs, 'criteria': [],
                }})
            else:
                searches = [offset for tool, offset in calls if tool == SEARCH_MEMORY_TOOL_ID]
                reads = [offset for tool, offset in calls if tool == READ_MEMORY_SOURCE_TOOL_ID]
                if len(searches) < 4:
                    offset = 30 * len(searches)
                    if offset:
                        assert f'"next_offset": {offset}' in prompt
                        assert ANSWER not in prompt
                    if condition == 'source_deleted' and offset == 90:
                        assert store.delete(event_id=correction.event_id, owner_user_id='owner')
                    action = tool_action(SEARCH_MEMORY_TOOL_ID, {**QUERY, 'offset': offset})
                elif condition == 'page_failed' or condition == 'read_failed' and len(reads) == 2:
                    raise RuntimeError('disposable inference outage after failed page')
                elif len(reads) < chunks:
                    assert 'conversation:' + correction.event_id in prompt
                    assert ANSWER not in prompt
                    action = tool_action(READ_MEMORY_SOURCE_TOOL_ID, {'source_id': 'conversation:' + correction.event_id,
                        'max_chars': chunk_size, 'offset': chunk_size * len(reads), 'neighbors': 0})
                else:
                    assert ANSWER in prompt
                    action = {'kind': 'answer', 'text': ANSWER, 'tool_id': None, 'arguments': None}
            return InferenceResult(json_value=action, raw_response=json.dumps(action),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    provider = FixtureModel()
    with calendar_worker(f, socket_root, None, provider, socket=True, configure_runtime=configure) as (daemon, queue, conversation, client):
        for i in range(90):
            conversation.record(owner_user_id='owner', role='user', content=f'Pantry status note {i}.',
                                source='desktop', source_message_id=f'disposable-note-{i}')
        correction = conversation.record(owner_user_id='owner', role='user', content=correction_text,
                                         source='desktop', source_message_id='disposable-correction')
        for i in range(17):
            conversation.record(owner_user_id='owner', role='user', content=f'Unrelated recipe note {i}.',
                                source='desktop', source_message_id=f'disposable-new-{i}')
        conversation.record(owner_user_id='another-owner', role='user', content='Pantry ' + STALE,
                            source='desktop', source_message_id='disposable-private')
        message_id = client.request('experimental_owner_ingress', prompt=goal)['message_id']
        expected = 'ready' if condition in {'continue', 'large_message'} else 'failed'
        assert worker_status(lambda: daemon.owner_message_status(message_id), timeout=30) == expected
        status = client.request('experimental_owner_status', message_id=message_id)
        with queue._connect() as conn:
            raw, = conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?', (message_id,)).fetchone()
        bindings = json.loads(raw)['metadata']['owner_read_observations'].values()
        windows = [(row['tool_id'], row['conversation_window']) for row in bindings if 'conversation_window' in row]
        assert not any(ANSWER in json.dumps(window) for _, window in windows)
        search_windows = [window for tool, window in windows if tool == SEARCH_MEMORY_TOOL_ID]
        last_page_failed = condition in {'page_failed', 'source_deleted'}
        assert sorted(window['end'] for window in search_windows) == (
            [30, 60, 90] if last_page_failed else [30, 60, 90, 91])
        assert len({source for _, source in observed}) == len(observed)
        assert [rank for rank, _ in observed] == list(range(1, len(observed) + 1))
        if expected == 'ready':
            assert observed[-1] == (91, 'conversation:' + correction.event_id)
            assert [(tool, offset) for tool, offset in calls if tool == READ_MEMORY_SOURCE_TOOL_ID] == [
                (READ_MEMORY_SOURCE_TOOL_ID, chunk_size * page) for page in range(chunks)]
            draft = client.request('experimental_owner_take_draft', message_id=message_id)
            assert draft['message'] == ANSWER
            assert client.request('experimental_owner_ack_draft', message_id=message_id,
                                  acknowledgement_token=draft['acknowledgement_token'])['status'] == 'client_acknowledged'
        else:
            assert ANSWER not in json.dumps(status) and STALE not in json.dumps(status)
            if condition == 'read_failed':
                assert [offset for _, offset in calls] == [0, 30, 60, 90, 0, 4000]
                assert {'source': 'conversation', 'status': 'incomplete', 'scope': 'message',
                        'checked': 4000, 'total': len(correction.content)} in status['failure_recovery']['rows']
            else:
                assert [offset for _, offset in calls] == ([0, 30, 60, 90] if condition == 'page_failed' else [0, 30, 60])
                assert {'source': 'conversation', 'status': 'incomplete', 'scope': 'search_matches',
                        'checked': 90, 'total': 91} in status['failure_recovery']['rows']

    with calendar_worker(f, socket_root, None, provider, socket=True) as (_, _, _, client):
        history = client.request('desktop_conversation_history', user='owner', include_private_cards=True)['messages']
        if expected == 'ready':
            [reply] = [row for row in history if row['id'] == 'owner:' + message_id]
            assert reply['content'] == ANSWER
        else:
            [request] = [row for row in history if row['id'] == message_id]
            assert request['failure_recovery'] == status['failure_recovery']
            assert not any(row['id'] == 'owner:' + message_id for row in history)
