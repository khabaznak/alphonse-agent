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
            reads = [offset for tool, offset in calls if tool == READ_MEMORY_SOURCE_TOOL_ID]
            if condition == 'continue' and reads == [0, 4000]:
                assert '"acquired_range": [0, 4000]' in prompt
                assert '"acquired_range": [4000, 8000]' in prompt
                assert '"remaining_range": [8000,' in prompt
                assert 'repeats an unchanged outcome' not in prompt
            if 'This decision is Study.' in prompt:
                refs = re.findall(r'^\[(owner-read:[a-f0-9]+)\] Observation:', prompt, re.MULTILINE)
                action = tool_action(REVISE_CHECKS_TOOL_ID, {'assessment': {
                    'status': 'unknown', 'basis': 'unknown', 'reason': 'The exact original message is needed.',
                    'evidence_refs': refs, 'criteria': [],
                }})
            else:
                searches = [offset for tool, offset in calls if tool == SEARCH_MEMORY_TOOL_ID]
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


@pytest.mark.parametrize('mode', ['targeted-reexpansion', 'projection-gap-reload', 'input-rejected'])
def test_utf8_middle_omitted_after_successful_raw_read(f, socket_root, monkeypatch, mode):
    outage = mode != 'targeted-reexpansion'
    canary = 'The selected time for the pickup was Saturday at 06:58.'
    body = 'Canopy plan. ' + ('🟣' * 12990) + canary + ('🟣' * 13000)
    filters = {'query': 'canopy', 'source_types': ['conversation'], 'limit': 10}
    calls, raw_ranges = [], []
    source_id = None
    if mode == 'input-rejected':
        from alphonse.agent_v2.core.intelligence.simple_loop.router_candidate_chooser import RouterCandidateChooser

        original_prepare = RouterCandidateChooser.prepare

        def reject_envelope(self, projection, output_limit, **options):
            if len(raw_ranges) == 3:
                raise ValueError('candidate_router_input_exceeds_reservation')
            return original_prepare(self, projection, output_limit, **options)

        monkeypatch.setattr(RouterCandidateChooser, 'prepare', reject_envelope)

    def configure(runtime):
        # Make this fixture's 104,028-byte original exceed the scripted
        # model's window even when the installed Codex model can fit it.
        runtime.core.inference.default_profile.metadata['context_window'] = 81_920
        registry = runtime.core.tools
        definition = registry.get_definition(READ_MEMORY_SOURCE_TOOL_ID)

        def invoke(args, *, context):
            calls.append((args['offset'], args['max_chars']))
            result = definition.callable(args, context=context)
            item = result['items'][0]
            raw_ranges.append((item['start_char'], item['end_char'], canary in item['content']))
            return result

        registry.register(replace(definition, callable=invoke))

    class Model:
        supports_image_input = False
        searched = False

        def generate_json(self, request):
            prompt = request.prompt
            if canary in prompt:
                assert not outage and calls[-1] == (12500, 1024)
                visible = re.search(r'Latest Conversation read adds (\d+) visible original characters', prompt)
                assert visible and int(visible[1]) > 0
                action = {'kind': 'answer', 'text': canary, 'tool_id': None, 'arguments': None}
            elif 'This decision is Study.' in prompt:
                refs = re.findall(r'^\[(owner-read:[a-f0-9]+)\] Observation:', prompt, re.MULTILINE)
                action = tool_action(REVISE_CHECKS_TOOL_ID, {'assessment': {'status': 'unknown', 'basis': 'unknown',
                    'reason': 'The omitted middle could settle the pickup time.', 'evidence_refs': refs, 'criteria': []}})
            elif not self.searched:
                self.searched = True
                action = tool_action(SEARCH_MEMORY_TOOL_ID, filters)
                if mode == 'input-rejected':
                    action['reply_language'] = 'es-MX'
            elif len(calls) < 3:
                action = tool_action(READ_MEMORY_SOURCE_TOOL_ID, {'source_id': source_id, 'neighbors': 0,
                                                                 'offset': len(calls) * 10000, 'max_chars': 10000})
            elif outage:
                assert 'omitted_range' in prompt
                raise RuntimeError('Disposable inference outage after raw acquisition')
            else:
                assert len(calls) == 3 and 'omitted_range' in prompt
                action = tool_action(READ_MEMORY_SOURCE_TOOL_ID, {'source_id': source_id, 'neighbors': 0,
                                                                 'offset': 12500, 'max_chars': 1024})
            return InferenceResult(json_value=action, raw_response=json.dumps(action),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    provider = Model()
    with calendar_worker(f, socket_root, None, provider, socket=True, configure_runtime=configure) as (daemon, _, conversation, client):
        original = conversation.record(owner_user_id='owner', role='user', content=body,
                                       source='desktop', source_message_id='utf8-original')
        source_id = 'conversation:' + original.event_id
        for index in range(17):
            conversation.record(owner_user_id='owner', role='user', content=f'Disposable recipe {index}.',
                                source='desktop', source_message_id=f'utf8-recent-{index}')
        goal = ('¿Qué hora elegí para recoger la carpa?' if mode == 'input-rejected'
                else 'What time did we finally pick in my canopy plan?')
        message_id = client.request('experimental_owner_ingress', prompt=goal)['message_id']
        assert worker_status(lambda: daemon.owner_message_status(message_id), timeout=25) == ('failed' if outage else 'ready')
        assert len(body) == 26058 and len(body.encode('utf-8')) == 104028
        assert raw_ranges[:3] == [(0, 10000, False), (10000, 20000, True), (20000, len(body), False)]
        if not outage:
            assert raw_ranges[3:] == [(12500, 13524, True)]
            draft = client.request('experimental_owner_take_draft', message_id=message_id)
            assert draft['message'] == canary
            client.request('experimental_owner_ack_draft', message_id=message_id,
                           acknowledgement_token=draft['acknowledgement_token'])
        else:
            status = client.request('experimental_owner_status', message_id=message_id)
            assert status['failure_code'] == ('input_reservation_limit' if mode == 'input-rejected' else 'model_unavailable')
            [gap] = [row for row in status['failure_recovery']['rows'] if row['source'] == 'conversation']
            assert gap['scope'] == 'message_context' and gap['total'] == len(body)
            if mode == 'input-rejected':
                assert gap['omitted_ranges'] == [[0, len(body)]] and gap['checked'] == 0
                assert status['failure_recovery']['language'] == 'es'
                assert status['failure_recovery'].get('next_action') is None
            assert gap['checked'] + sum(end - start for start, end in gap['omitted_ranges']) == len(body)
            assert any(start <= body.index(canary) and body.index(canary) + len(canary) <= end
                       for start, end in gap['omitted_ranges'])
            assert canary not in json.dumps(status) and source_id not in json.dumps(status)
    with calendar_worker(f, socket_root, None, provider, socket=True) as (_, _, _, client):
        history = client.request('desktop_conversation_history', user='owner', include_private_cards=True)['messages']
        if outage:
            [request] = [row for row in history if row['id'] == message_id]
            assert request['failure_recovery'] == status['failure_recovery']
        else:
            [reply] = [row for row in history if row['id'] == 'owner:' + message_id]
            assert reply['content'] == canary


@pytest.mark.parametrize('mode', ['grounded-refinement', 'original-before-search',
                                  'unrelated', 'wrong-evidence', 'restart-same-filters'])
def test_conversation_search_scope_requires_grounded_resolution(f, socket_root, mode):
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_reasoning_review import _scope_review

    correction = 'The final orchard pickup is Sunday at 16:40.'
    unrelated = 'The beacon code is seven slow flashes.'
    false_claim = 'The final orchard pickup is Wednesday at 07:15.'
    success = mode in {'grounded-refinement', 'original-before-search', 'restart-same-filters'}
    answer = correction if success else f'{false_claim} {unrelated}'
    if mode == 'original-before-search':
        answer = 'In your rescheduling message, you put Sunday at 16:40.'
    broad = {'query': 'orchard', 'source_types': ['conversation'], 'limit': 2}
    target = {'query': 'rescheduled', 'source_types': ['conversation'], 'limit': 2}
    other = {'query': 'beacon', 'source_types': ['conversation'], 'limit': 2}
    actions = {'grounded-refinement': [broad, target], 'original-before-search': [target, 'original', broad],
               'unrelated': [broad, other], 'wrong-evidence': [broad, other],
               'restart-same-filters': [broad, broad, {**broad, 'offset': 2}, {**broad, 'offset': 4}]}
    proposals = iter(actions[mode])
    after_proposal = False
    source_id = None
    reviews = []

    class Model:
        supports_image_input = False

        def generate_json(self, request):
            nonlocal after_proposal
            if request.metadata.get('owner_reasoning_review') == 'conversation_scope':
                evidence = json.loads(request.prompt.rsplit('\n\n', 1)[1])
                reviews.append(evidence)
                [scope] = evidence['open_searches']
                alternatives = evidence['completed_alternatives']
                eligible = scope['eligible_evidence_refs']
                assert scope['filters'] == broad
                assert scope['checked_matches'] == 2 and scope['total_matches'] == 5
                assert evidence['proposed_reply'] == answer
                if success:
                    [supporting_ref] = [ref for ref in eligible if correction in json.dumps(alternatives[ref])
                                        and (mode != 'original-before-search' or alternatives[ref].get('source_id') == source_id)]
                    action = {'status': 'supported',
                              'resolutions': [{'scope_ref': scope['ref'], 'evidence_refs': [supporting_ref]}]}
                else:
                    [result] = [alternatives[ref] for ref in eligible]
                    assert correction not in json.dumps(result)
                    assert unrelated in json.dumps(result)
                    action = {'status': 'answer_conversation_fact_unverified', 'resolutions': []}
                    if mode == 'wrong-evidence':
                        action = {'status': 'supported', 'resolutions': [{'scope_ref': scope['ref'],
                                                                         'evidence_refs': [scope['ref']]}]}
                        assert _scope_review(action, evidence) is None
            elif 'This decision is Study.' in request.prompt:
                refs = re.findall(r'^\[(owner-read:[a-f0-9]+)\] Observation:', request.prompt, re.MULTILINE)
                action = tool_action(REVISE_CHECKS_TOOL_ID, {'assessment': {'status': 'unknown', 'basis': 'unknown',
                    'reason': 'The orchard correction is the required fact.', 'evidence_refs': refs, 'criteria': []}})
            else:
                search = next(proposals, None)
                if search == 'original':
                    assert source_id in request.prompt
                    action = tool_action(READ_MEMORY_SOURCE_TOOL_ID, {'source_id': source_id, 'neighbors': 0})
                elif search is not None:
                    action = tool_action(SEARCH_MEMORY_TOOL_ID, search)
                elif not after_proposal:
                    after_proposal = True
                    action = {'kind': 'answer', 'text': answer, 'tool_id': None, 'arguments': None}
                else:
                    raise RuntimeError('Fixture model went offline with the orchard scope open')
            return InferenceResult(json_value=action, raw_response=json.dumps(action),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    with calendar_worker(f, socket_root, None, Model(), socket=True) as (daemon, _, conversation, client):
        for index in range(4):
            conversation.record(owner_user_id='owner', role='user', content=f'Orchard reference {index}.',
                                source='desktop', source_message_id=f'orchard-{index}')
        event = conversation.record(owner_user_id='owner', role='user', content='Rescheduled reminder. ' + correction,
                                    source='desktop', source_message_id='orchard-correction')
        source_id = 'conversation:' + event.event_id
        conversation.record(owner_user_id='owner', role='user', content=unrelated,
                            source='desktop', source_message_id='beacon-code')
        for index in range(17):
            conversation.record(owner_user_id='owner', role='user', content=f'Unrelated recipe {index}.',
                                source='desktop', source_message_id=f'scope-recent-{index}')
        prompt = ('What pickup time did I put in my rescheduling message?' if mode == 'original-before-search'
                  else 'When is my final orchard pickup?')
        if not success:
            prompt += ' Also, what beacon code did I set?'
        message_id = client.request('experimental_owner_ingress', prompt=prompt)['message_id']
        expected = 'ready' if success else 'failed'
        assert worker_status(lambda: daemon.owner_message_status(message_id), timeout=25) == expected
        assert len(reviews) == (0 if mode == 'restart-same-filters' else 1)
        if success:
            draft = client.request('experimental_owner_take_draft', message_id=message_id)
            assert draft['message'] == answer
            client.request('experimental_owner_ack_draft', message_id=message_id,
                           acknowledgement_token=draft['acknowledgement_token'])
        else:
            status = client.request('experimental_owner_status', message_id=message_id)
            assert {'source': 'conversation', 'status': 'incomplete', 'scope': 'search_matches', 'checked': 2, 'total': 5} in status['failure_recovery']['rows']
            assert not any(text in json.dumps(status) for text in (correction, unrelated, false_claim))
    with calendar_worker(f, socket_root, None, Model(), socket=True) as (_, _, _, client):
        history = client.request('desktop_conversation_history', user='owner', include_private_cards=True)['messages']
        if success:
            [reply] = [row for row in history if row['id'] == 'owner:' + message_id]
            assert reply['content'] == answer
        else:
            [original] = [row for row in history if row['id'] == message_id]
            assert original['failure_recovery'] == status['failure_recovery']
            assert not any(row['id'] == 'owner:' + message_id for row in history)


@pytest.mark.parametrize('mode', ['clipped-source', 'newer-correction'])
def test_conversation_refusal_guides_planner_to_missing_evidence(f, socket_root, mode, record_property):
    clipped = mode == 'clipped-source'
    old_time = 'Thursday at 08:30'
    final_time = 'Monday at 15:40'
    original_draft = f'The orchard pickup is definitely {old_time}.'
    expected = (f'In your Fuchsia note, you put {final_time}.' if clipped
                else f'You last moved the pickup to {final_time}.')
    feedback = ('Verification had no usable original text' if clipped
                else 'The evidence did not establish the latest owner update')
    narrow = {'query': 'fuchsia', 'source_types': ['conversation'], 'limit': 10}
    broad = {'query': 'orchard pickup', 'source_types': ['conversation'], 'limit': 4}
    source_id = None
    reviews = []
    planner_saw_feedback = False
    remaining_pages = iter((4, 8)) if not clipped else iter(())
    selections = iter((tool_action(SEARCH_MEMORY_TOOL_ID, narrow), tool_action(SEARCH_MEMORY_TOOL_ID, broad),
                       {'kind': 'answer', 'text': original_draft, 'tool_id': None, 'arguments': None}))

    class Model:
        supports_image_input = False
        calls = 0

        def generate_json(self, request):
            nonlocal planner_saw_feedback
            self.calls += 1
            if request.metadata.get('owner_reasoning_review') == 'conversation_scope':
                evidence = json.loads(request.prompt.rsplit('\n\n', 1)[1])
                [scope] = evidence['open_searches']
                alternatives = evidence['completed_alternatives']
                original_refs = [ref for ref in scope['eligible_evidence_refs']
                                 if final_time in json.dumps(alternatives[ref])]
                if evidence['proposed_reply'] == original_draft:
                    assert not clipped and not original_refs
                    assert old_time in json.dumps(alternatives) and final_time not in json.dumps(alternatives)
                    action = {'status': 'answer_conversation_latest_unverified', 'resolutions': []}
                else:
                    [original_ref] = original_refs
                    assert evidence['proposed_reply'] == expected
                    action = {'status': 'supported',
                              'resolutions': [{'scope_ref': scope['ref'], 'evidence_refs': [original_ref]}]}
                reviews.append(action['status'])
            elif 'This decision is Study.' in request.prompt:
                action = tool_action(REVISE_CHECKS_TOOL_ID, {'assessment': {
                    'status': 'unknown', 'basis': 'unknown', 'reason': 'The final owner message matters.',
                    'evidence_refs': [], 'criteria': [],
                }})
            else:
                action = next(selections, None)
                if action is not None and action['kind'] == 'answer':
                    assert final_time not in request.prompt
                    if clipped:
                        assert source_id in request.prompt
                if action is None and not planner_saw_feedback:
                    assert feedback in request.prompt and original_draft not in request.prompt
                    planner_saw_feedback = True
                    if clipped:
                        action = tool_action(READ_MEMORY_SOURCE_TOOL_ID, {'source_id': source_id, 'neighbors': 0})
                    else:
                        offset = next(remaining_pages)
                        assert f'"next_offset": {offset}' in request.prompt
                        action = tool_action(SEARCH_MEMORY_TOOL_ID, {**broad, 'offset': offset})
                elif action is None:
                    assert feedback not in request.prompt
                    offset = next(remaining_pages, None)
                    if offset is not None:
                        assert f'"next_offset": {offset}' in request.prompt
                        action = tool_action(SEARCH_MEMORY_TOOL_ID, {**broad, 'offset': offset})
                    else:
                        assert final_time in request.prompt
                        action = {'kind': 'answer', 'text': expected, 'tool_id': None, 'arguments': None}
            return InferenceResult(json_value=action, raw_response=json.dumps(action),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    provider = Model()
    with calendar_worker(f, socket_root, None, provider, socket=True) as (daemon, _, conversation, client):
        for index in range(7):
            conversation.record(owner_user_id='owner', role='user', content=f'Orchard pickup logistics note {index}.',
                                source='desktop', source_message_id=f'feedback-filler-{index}')
        if not clipped:
            conversation.record(owner_user_id='owner', role='user', content=f'Fuchsia orchard plan. I picked {old_time}.',
                                source='desktop', source_message_id='feedback-earlier')
        detail = ('Fuchsia. ' + 'I left some other details here. ' * 28) if clipped else ''
        corrected = conversation.record(owner_user_id='owner', role='user',
                                        content=f'{detail}Orchard pickup update. I moved it to {final_time}.',
                                        source='desktop', source_message_id='feedback-final')
        source_id = 'conversation:' + corrected.event_id
        for index in range(17):
            conversation.record(owner_user_id='owner', role='user', content=f'Unrelated recipe {index}.',
                                source='desktop', source_message_id=f'feedback-recent-{index}')
        prompt = ('What pickup time did I put in my Fuchsia note?' if clipped
                  else 'What time did I finally choose for the orchard pickup?')
        message_id = client.request('experimental_owner_ingress', prompt=prompt)['message_id']
        assert worker_status(lambda: daemon.owner_message_status(message_id), timeout=25) == 'ready'
        assert planner_saw_feedback
        assert reviews == (['supported'] if clipped else ['answer_conversation_latest_unverified'])
        draft = client.request('experimental_owner_take_draft', message_id=message_id)
        assert draft['message'] == expected
        assert client.request('experimental_owner_ack_draft', message_id=message_id,
                              acknowledgement_token=draft['acknowledgement_token'])['status'] == 'client_acknowledged'
        history = client.request('desktop_conversation_history', user='owner')['messages']
        [reply] = [row for row in history if row['id'] == 'owner:' + message_id]
        assert reply['content'] == draft['message']
        assert not any(row['content'] == original_draft for row in history)
        record_property('model_calls', provider.calls)
        record_property('review_dispositions', ','.join(reviews))
        record_property('planner_received_specific_feedback', planner_saw_feedback)


def test_overlapping_recall_returns_to_planner_after_invalid_study(f, socket_root, record_property):
    """Overlapping results should suggest a targeted original even after invalid Study."""
    from alphonse.agent_v2.core.intelligence.simple_loop.task_budget import TaskBudget

    goal = 'What pickup time did I write in the pool log for the ceramics studio?'
    answer = 'In your pool log, you wrote 16:40.'
    searches = ('ceramics', 'studio', 'pool log')
    handoff = 'Before another lookup, identify the material gap it could resolve.'
    progress = 'visible locators (0 new) and 0 new complete previews'
    invalid = 'Study could not record a supported assessment for this evidence.'
    calls = []
    planner_prompts = []

    class Model:
        supports_image_input = False

        def generate_json(self, request):
            prompt = request.prompt
            calls.append(prompt)
            step = len(calls)
            if step in (1, 2, 4):
                if step == 4:
                    assert progress in prompt and invalid in prompt and handoff in prompt
                    assert 'Elapsed work:' in prompt and 'Model calls: 3.' in prompt
                    assert 'Charged tokens: 330 input, 90 output.' in prompt
                    assert 'Planner owns scope and the next action.' in prompt
                    planner_prompts.append(prompt)
                query = searches[{1: 0, 2: 1, 4: 2}[step]]
                action = tool_action(SEARCH_MEMORY_TOOL_ID, {'query': query, 'source_types': ['conversation']})
            elif step == 3:
                assert progress in prompt
                action = tool_action(REVISE_CHECKS_TOOL_ID, {'assessment': {
                    'status': 'advancing', 'basis': 'evidence',
                    'reason': 'The search settled the time.', 'evidence_refs': [], 'criteria': [],
                }})
            else:
                assert step == 5 and '16:40' in prompt and invalid not in prompt
                assert 'visible locators (1 new) and 1 new complete previews' in prompt
                action = {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': answer}
            return InferenceResult(json_value=action, raw_response=json.dumps(action),
                                   usage={'input_tokens': 110, 'output_tokens': 30})

    with calendar_worker(f, socket_root, None, Model(), socket=True) as (daemon, _, conversation, client):
        history = (
            'The ceramics studio pickup time is recorded in a separate pool log.',
            'The ceramics studio pickup uses the side entrance.',
            'Pool log entry: I wrote 16:40 for pickup.',
            *(f'Unrelated garden fixture {index}.' for index in range(17)),
        )
        for index, content in enumerate(history):
            conversation.record(owner_user_id='owner', role='user', content=content,
                                source='desktop', source_message_id=f'study-handoff-{index}')
        message = client.request('experimental_owner_ingress', prompt=goal)['message_id']
        assert worker_status(lambda: daemon.owner_message_status(message), timeout=25) == 'ready'
        assert len(planner_prompts) == 1
        draft = client.request('experimental_owner_take_draft', message_id=message)
        assert draft['message'] == answer
        assert client.request('experimental_owner_ack_draft', message_id=message,
                              acknowledgement_token=draft['acknowledgement_token'])['status'] == 'client_acknowledged'
        timeline = client.request('desktop_conversation_history', user='owner')['messages']
        [reply] = [item for item in timeline if item['id'] == 'owner:' + message]
        assert reply['content'] == answer
        checkpoint = daemon.runtime.question_store.load_task_checkpoint(message)
        budget = TaskBudget.from_dict(checkpoint.metadata['single_loop_checkpoint']['budget'])
        assert budget.usage()['charged'] == {'actions': 3, 'model_calls': 5, 'input_tokens': 550, 'output_tokens': 150}
        assert budget.limits.elapsed_ms is None
        record_property('model_calls', 5)
        record_property('invalid_study_handoff', True)
