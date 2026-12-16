"""Conversation recall after a real serialized input preflight failure."""

from dataclasses import replace
import json
import re
from threading import Event
from traceback import format_exc

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult
from alphonse.agent_v2.core.inference.openai_codex import _json_envelope
from alphonse.agent_v2.core.intelligence.simple_loop import owner_read_processor, router_candidate_chooser
from alphonse.agent_v2.core.intelligence.simple_loop.owner_household_context import HOUSEHOLD_TOOL_ID
from alphonse.agent_v2.core.intelligence.simple_loop.study import REVISE_CHECKS_TOOL_ID
from alphonse.agent_v2.core.intelligence.simple_loop.task_budget import TaskBudget
from alphonse.agent_v2.core.tools.registry.native.memory import (
    READ_MEMORY_SOURCE_TOOL_ID,
    SEARCH_MEMORY_TOOL_ID,
)
from test_dojo_conversation_coverage import socket_root, tool_action  # noqa: F401
from test_owner_calendar import calendar_worker, worker_status
from test_owner_gmail import f  # noqa: F401


CEILING = 65536
# The default Desktop registry also offers the owner's read-only Settings
# context during recall. Do not inflate that recovery catalog by mistake.
RECALL_TOOLS = {SEARCH_MEMORY_TOOL_ID, READ_MEMORY_SOURCE_TOOL_ID, HOUSEHOLD_TOOL_ID}
PREFIX = 'Alphonse has the following host tools available: '
ORIGINAL = 'The archive log records 192.0.2.41 for the workshop boiler.'
CORRECTION = 'I reassigned the boiler to 198.51.100.77 this week.'
ASSISTANT_RECAP = 'My guess for the boiler workshop address was 203.0.113.8.'
OTHER_OWNER = 'workshop boiler private fixture marker'


def _reply(payload):
    return InferenceResult(json_value=payload, raw_response=json.dumps(payload),
                           usage={'input_tokens': 130, 'output_tokens': 25})


def _read(source_id, **bounds):
    return tool_action(READ_MEMORY_SOURCE_TOOL_ID, {'source_id': source_id, 'neighbors': 0, **bounds})


def _search(query, *, limit=4, offset=0):
    return tool_action(SEARCH_MEMORY_TOOL_ID, {
        'query': query, 'source_types': ['conversation'], 'limit': limit, 'offset': offset,
    })


def _answer(text):
    return {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': text}


def _catalog(prompt):
    if PREFIX not in prompt:
        return set()
    entries, _ = json.JSONDecoder().raw_decode(prompt.split(PREFIX, 1)[1])
    return {entry['tool_id'] for entry in entries}


def _require_overflow(monkeypatch, enabled, *, block_recall=False, require_invalid_study=False,
                      force_compaction=None):
    """Inflate the fixture catalog, then let the real chooser check wire size."""
    measured = []
    phase = None
    chooser_type = router_candidate_chooser.RouterCandidateChooser
    original_prepare = chooser_type.prepare
    original_envelope = router_candidate_chooser._json_envelope

    def measure_envelope(request):
        envelope = original_envelope(request)
        if phase is not None:
            size = len(envelope.encode('utf-8'))
            assert size > CEILING
            measured.append((phase, size))
        return envelope

    def prepare(chooser, projection, output_limit, **options):
        nonlocal phase
        if not enabled():
            return original_prepare(chooser, projection, output_limit, **options)
        assert chooser.max_input_tokens == CEILING
        study_only = options.get('study_only', False)
        recall = chooser._tool_ids == RECALL_TOOLS and not study_only
        if recall and not (block_recall or force_compaction is not None and force_compaction(projection)):
            return original_prepare(chooser, projection, output_limit, **options)
        if not measured and require_invalid_study:
            assert 'Study could not record a supported assessment for this evidence.' in projection
        # Deterministic stress injection. Use ordinary serialization and the
        # real fixed preflight, never a mocked preflight exception.
        padding = 'Fixture installed catalog entry. ' * 2020
        catalog = chooser._catalog
        if study_only:
            projection += '\n' + padding
        else:
            first, *remaining = catalog
            chooser._catalog = [{**first, 'description': first['description'] + padding}, *remaining]
        phase = 'recall' if recall else 'normal'
        try:
            return original_prepare(chooser, projection, output_limit, **options)
        finally:
            chooser._catalog = catalog
            phase = None

    monkeypatch.setattr(chooser_type, 'prepare', prepare)
    monkeypatch.setattr(router_candidate_chooser, '_json_envelope', measure_envelope)
    return measured


def _record(conversation, text, name, *, role='user', owner='owner'):
    return conversation.record(owner_user_id=owner, role=role, content=text, source='desktop',
                               source_message_id='overflow-' + name)


def _assert_delivered(client, message, expected):
    draft = client.request('experimental_owner_take_draft', message_id=message)
    assert draft['message'] == expected
    assert client.request('experimental_owner_ack_draft', message_id=message,
                          acknowledgement_token=draft['acknowledgement_token'])['status'] == 'client_acknowledged'
    history = client.request('desktop_conversation_history', user='owner')['messages']
    [reply] = [row for row in history if row['id'] == 'owner:' + message]
    assert reply['content'] == expected


@pytest.mark.parametrize('mode', ['historical', 'historical-action-cap', 'latest', 'historical-baseline', 'latest-baseline',
                                  'revoked', 'cancelled', 'no-fit-es'])
def test_owner_recall_survives_oversized_preflight(f, socket_root, monkeypatch, caplog, record_property, mode):
    """A fixture provider follows the actual locators, receipts, and reply gate."""
    latest = mode.startswith('latest')
    baseline = mode.endswith('-baseline')
    action_cap = 3 if mode == 'historical-action-cap' else None
    expected = ('Your latest update puts the boiler at 198.51.100.77.'
                if latest else 'In your archive log, you wrote 192.0.2.41.')
    goal = ('What is the latest IP for the workshop boiler?' if latest
            else 'What IP did I write for the workshop boiler in my archive log?')
    if mode == 'no-fit-es':
        goal = '¿Recuerdas qué dirección IP anoté para el calentador del taller?'
    searches, reads, model_sizes, scope_reviews, fixture_failures = [], [], [], [], []
    study_rejected = False
    original_event = conversation = None
    original_id = correction_id = None
    deleted = False
    focused_entered, release_focus = Event(), Event()
    rejected_sizes = _require_overflow(monkeypatch, lambda: study_rejected, block_recall=mode == 'no-fit-es',
                                       require_invalid_study=True)
    caplog.set_level('INFO', logger='alphonse.agent_v2.core.intelligence.simple_loop')
    if baseline:
        run_candidate = owner_read_processor.run_candidate

        def run_without_recovery(state, host):
            return run_candidate(state, replace(host, prepare_recall_choice=None))

        monkeypatch.setattr(owner_read_processor, 'run_candidate', run_without_recovery)

    def configure(runtime):
        runtime.core.inference.default_profile.metadata["context_window"] = CEILING + 16_384
        registry = runtime.core.tools
        search_definition = registry.get_definition(SEARCH_MEMORY_TOOL_ID)
        read_definition = registry.get_definition(READ_MEMORY_SOURCE_TOOL_ID)

        def search(args, *, context):
            result = search_definition.callable(args, context=context)
            searches.append((args, result))
            return result

        def read(args, *, context):
            reads.append(args)
            return read_definition.callable(args, context=context)

        registry.register(replace(search_definition, callable=search))
        registry.register(replace(read_definition, callable=read))

    class FixtureModel:
        supports_image_input = False

        def generate_json(self, request):
            try:
                return self.choose(request)
            except Exception:
                fixture_failures.append(format_exc())
                raise

        def choose(self, request):
            nonlocal study_rejected, deleted
            prompt = request.prompt
            assert OTHER_OWNER not in prompt
            size = len(_json_envelope(request).encode('utf-8'))
            assert size <= CEILING
            catalog = _catalog(prompt)
            focused = catalog == RECALL_TOOLS
            model_sizes.append(('recall' if focused else 'normal', size))
            if request.metadata.get('owner_reasoning_review') == 'conversation_scope':
                evidence = json.loads(prompt.rsplit('\n\n', 1)[1])
                required = CORRECTION if latest else ORIGINAL
                alternatives = evidence['completed_alternatives']
                # A locator or an assistant guess cannot satisfy this gate.
                [ref] = [ref for ref, result in alternatives.items()
                         if required in result.get('content', '') and result['source']['role'] == 'user']
                assert evidence['proposed_reply'] == expected
                assert evidence['open_searches']
                scope_reviews.append(ref)
                return _reply({'status': 'supported', 'resolutions': [
                    {'scope_ref': scope['ref'], 'evidence_refs': [ref]} for scope in evidence['open_searches']
                ]})
            if focused:
                assert study_rejected and rejected_sizes
                assert 'This decision is Study.' not in prompt
                if action_cap is not None:
                    assert 'The owner set a maximum of 3 tool actions' in prompt
                    assert f'"actions": {1 if not reads else 0}' in prompt
                if deleted:
                    assert original_id not in prompt and ORIGINAL not in prompt
                    return _reply(_answer('I could not verify the address from the remaining Conversation evidence.'))
                assert '"next_offset": 4' in prompt
                if not reads:
                    assert 'Study could not record a supported assessment' in prompt
                    assert original_id in prompt
                    assert ORIGINAL not in prompt and CORRECTION not in prompt
                    if mode == 'cancelled':
                        focused_entered.set()
                        assert release_focus.wait(10)
                    if mode == 'revoked':
                        assert conversation.delete(event_id=original_event.event_id, owner_user_id='owner')
                        deleted = True
                    return _reply(_read(original_id, max_chars=4000))
                if not latest:
                    assert ORIGINAL in prompt
                    assert CORRECTION not in prompt
                    return _reply(_answer(expected))
                if any(args['source_id'] == correction_id for args in reads):
                    assert ORIGINAL in prompt and CORRECTION in prompt
                    return _reply(_answer(expected))
                if correction_id in prompt:
                    return _reply(_read(correction_id, max_chars=4000))
                next_offset = next(receipt['next_offset'] for args, receipt in reversed(searches)
                                   if args['query'] == 'boiler')
                assert next_offset is not None
                assert f'"next_offset": {next_offset}' in prompt
                return _reply(_search('boiler', offset=next_offset))
            assert not study_rejected
            if len(searches) == 2:
                assert REVISE_CHECKS_TOOL_ID in catalog or 'This decision is Study.' in prompt
                assert 'visible locators (0 new)' in prompt
                study_rejected = True
                return _reply(tool_action(REVISE_CHECKS_TOOL_ID, {'assessment': {
                    'status': 'advancing', 'basis': 'evidence',
                    'reason': 'The overlap alone proves a fact.', 'evidence_refs': [], 'criteria': [],
                }}))
            action = _search('boiler' if not searches else 'workshop')
            if not searches:
                assert 'reply_language' in request.output_schema['properties']
                action['reply_language'] = 'es' if mode == 'no-fit-es' else 'en'
            return _reply(action)

    with calendar_worker(f, socket_root, None, FixtureModel(), socket=True, default_registry=True,
                         configure_runtime=configure) as (daemon, _, conversation, client):
        original_event = _record(conversation, ('boiler workshop. ' * 70) + ORIGINAL, 'archive')
        original_id = 'conversation:' + original_event.event_id
        _record(conversation, ASSISTANT_RECAP, 'assistant', role='assistant')
        for index in range(7):
            _record(conversation, ('boiler workshop. ' * 10) + f'Maintenance context {index}.', f'match-{index}')
        correction_event = _record(conversation, 'Change notice from my new equipment log. ' + CORRECTION, 'correction')
        correction_id = 'conversation:' + correction_event.event_id
        for index in range(80):
            _record(conversation, f'Unrelated household planning fixture {index}.', f'filler-{index}')
        _record(conversation, OTHER_OWNER, 'different-owner', owner='other')
        effort_options = {'max_tool_actions': action_cap} if action_cap is not None else {}
        message = client.request('experimental_owner_ingress', prompt=goal, **effort_options)['message_id']
        if mode == 'cancelled':
            try:
                assert focused_entered.wait(10)
                assert client.request('experimental_owner_stop_conversation', message_id=message)['status'] == 'cancel_requested'
            finally:
                release_focus.set()
        success = mode in {'historical', 'historical-action-cap', 'latest'}
        observed = worker_status(lambda: daemon.owner_message_status(message), timeout=30)
        assert not fixture_failures, '\n'.join(fixture_failures)
        assert observed == ('ready' if success or mode == 'revoked' else 'failed')
        assert study_rejected and len(rejected_sizes) >= 1
        assert any(phase == 'normal' for phase, _ in rejected_sizes)
        assert all(size > CEILING for _, size in rejected_sizes)
        assert len(model_sizes) >= 3 and all(size <= CEILING for _, size in model_sizes)
        checkpoint = daemon.runtime.question_store.load_task_checkpoint(message)
        budget = TaskBudget.from_dict(checkpoint.metadata['single_loop_checkpoint']['budget'])
        assert budget.limits.elapsed_ms is None
        assert budget.usage()['charged']['model_calls'] == len(model_sizes)
        assert ('candidate_input_recovered phase=conversation_recovery' in caplog.text) == (mode != 'no-fit-es' and not baseline)
        breakdown = [tuple(map(int, columns)) for columns in re.findall(
            r'phase=choice envelope_bytes=(\d+) estimated_tokens=\d+ ceiling_tokens=65536 context_bytes=(\d+) '
            r'instructions_bytes=(\d+) catalog_bytes=(\d+) schema_bytes=(\d+)', caplog.text)]
        assert breakdown and all(envelope > CEILING and 0 < instructions < 30_000 and catalog > 60_000
                                 for envelope, _, instructions, catalog, _ in breakdown)
        assert not any(marker in caplog.text for marker in (ORIGINAL, CORRECTION, OTHER_OWNER))
        first_ids, second_ids = ({row['source_id'] for row in receipt['results']} for _, receipt in searches[:2])
        assert first_ids == second_ids and original_id in first_ids and correction_id not in first_ids
        if success:
            assert scope_reviews
            assert [args['source_id'] for args in reads] == ([original_id, correction_id] if latest else [original_id])
            offsets = [args['offset'] for args, _ in searches]
            assert offsets == ([0, 0, 4, 8] if latest else [0, 0])
            _assert_delivered(client, message, expected)
        else:
            assert not scope_reviews and not reads
            if mode == 'revoked':
                _assert_delivered(client, message, 'I could not verify the address from the remaining Conversation evidence.')
            else:
                history = client.request('desktop_conversation_history', user='owner', include_private_cards=True)['messages']
                assert not any(row['id'] == 'owner:' + message for row in history)
            if mode == 'no-fit-es' or baseline:
                status = client.request('experimental_owner_status', message_id=message)
                assert status['failure_code'] == 'input_reservation_limit'
                report = status['failure_recovery']
                assert report['kind'] == 'partial'
                assert report['language'] == ('es' if mode == 'no-fit-es' else 'en')
                assert any(phase == 'recall' for phase, _ in rejected_sizes) == (not baseline)
                assert all(phase == 'normal' for phase, _ in model_sizes)
                [original_turn] = [row for row in history if row['id'] == message]
                assert original_turn['failure_recovery'] == report
                assert not any(value in json.dumps(report) for value in (ORIGINAL, CORRECTION, OTHER_OWNER))
        record_property('rejected_envelope_sizes', json.dumps(rejected_sizes))
        record_property('dispatched_envelope_sizes', json.dumps(model_sizes))
        record_property('search_offsets', [args['offset'] for args, _ in searches])
        record_property('source_reads', len(reads))
        record_property('scope_reviews', len(scope_reviews))
        record_property('charged_usage', json.dumps(budget.usage()['charged']))
        record_property('first_overflow_wire_breakdown', json.dumps(dict(zip(
            ('envelope_bytes', 'context_bytes', 'instructions_bytes', 'catalog_bytes', 'schema_bytes'),
            breakdown[0],
        ))))


def test_focused_recall_rereads_clipped_utf8_source(f, socket_root, monkeypatch, record_property):
    """Raw retrieval can succeed before the original appears in a fitting view."""
    canary = 'The greenhouse access appointment was Sunday at 10:26.'
    source_text = 'Greenhouse plan. ' + ('🟣' * 12992) + canary + ('🟣' * 13000)
    wanted_start, wanted_length = 12500, 1024
    selections, provider_sizes, fixture_failures = [], [], []
    source_id = None
    rejected_sizes = _require_overflow(monkeypatch, lambda: len(selections) >= 3)

    def configure(runtime):
        runtime.core.inference.default_profile.metadata["context_window"] = CEILING + 16_384
        registry = runtime.core.tools
        definition = registry.get_definition(READ_MEMORY_SOURCE_TOOL_ID)

        def read(args, *, context):
            result = definition.callable(args, context=context)
            item = result['items'][0]
            selections.append((item['start_char'], item['end_char'], canary in item['content']))
            return result

        registry.register(replace(definition, callable=read))

    class FixtureProvider:
        supports_image_input = False
        searched = False

        def generate_json(self, request):
            try:
                return self.choose(request)
            except AssertionError:
                fixture_failures.append(format_exc())
                raise

        def choose(self, request):
            prompt = request.prompt
            size = len(_json_envelope(request).encode('utf-8'))
            assert size <= CEILING
            provider_sizes.append(size)
            if 'This decision is Study.' in prompt:
                refs = re.findall(r'^\[(owner-read:[a-f0-9]+)\] Observation:', prompt, re.MULTILINE)
                return _reply(tool_action(REVISE_CHECKS_TOOL_ID, {'assessment': {
                    'status': 'unknown', 'basis': 'unknown', 'reason': 'The original may hold the appointment.',
                    'evidence_refs': refs, 'criteria': [],
                }}))
            if not self.searched:
                self.searched = True
                return _reply(_search('greenhouse'))
            if len(selections) < 3:
                assert canary not in prompt
                offset = len(selections) * 10000
                if offset:
                    assert f'"next_offset": {offset}' in prompt
                return _reply(_read(source_id, offset=offset, max_chars=10000))
            assert _catalog(prompt) == RECALL_TOOLS and rejected_sizes
            if len(selections) == 3:
                assert canary not in prompt
                gaps = re.findall(r'"omitted_range": \[(\d+), (\d+)\]', prompt)
                assert any(int(start) <= wanted_start < wanted_start + wanted_length <= int(end)
                           for start, end in gaps)
                return _reply(_read(source_id, offset=wanted_start, max_chars=wanted_length))
            assert canary in prompt and len(selections) == 4
            return _reply(_answer(canary))

    with calendar_worker(f, socket_root, None, FixtureProvider(), socket=True, default_registry=True,
                         configure_runtime=configure) as (daemon, _, conversation, client):
        original = _record(conversation, source_text, 'large-original')
        source_id = 'conversation:' + original.event_id
        for index in range(17):
            _record(conversation, f'Unrelated fixture message {index}.', f'large-recent-{index}')
        message = client.request('experimental_owner_ingress', prompt='What time did I write in the greenhouse plan?')['message_id']
        observed = worker_status(lambda: daemon.owner_message_status(message), timeout=30)
        assert not fixture_failures, '\n'.join(fixture_failures)
        assert observed == 'ready'
        assert len(source_text.encode('utf-8')) > CEILING
        assert selections == [(0, 10000, False), (10000, 20000, True), (20000, len(source_text), False),
                              (wanted_start, wanted_start + wanted_length, True)]
        assert rejected_sizes and all(size > CEILING for _, size in rejected_sizes)
        _assert_delivered(client, message, canary)
        record_property('raw_and_targeted_ranges', json.dumps(selections))
        record_property('rejected_envelope_sizes', json.dumps(rejected_sizes))
        record_property('dispatched_envelope_sizes', json.dumps(provider_sizes))


def test_focused_recall_refuses_answer_from_completed_search_locators(f, socket_root, monkeypatch):
    """A complete retrieval does not establish text omitted from the focused model's view."""
    original = 'I put the Calendula seed exchange at 15:46.'
    guess = 'The seed exchange is at 14:15.'
    expected = 'In your Calendula note, you wrote 15:46.'
    searches, reads, fixture_failures = [], [], []
    proposed_guess = False
    original_id = None
    rejected = _require_overflow(monkeypatch, lambda: bool(searches),
                                 force_compaction=lambda prompt: not reads and original in prompt)

    def configure(runtime):
        runtime.core.inference.default_profile.metadata["context_window"] = CEILING + 16_384
        registry = runtime.core.tools
        search_definition = registry.get_definition(SEARCH_MEMORY_TOOL_ID)
        read_definition = registry.get_definition(READ_MEMORY_SOURCE_TOOL_ID)

        def search(args, *, context):
            result = search_definition.callable(args, context=context)
            searches.append(result)
            return result

        def read(args, *, context):
            reads.append(args)
            return read_definition.callable(args, context=context)

        registry.register(replace(search_definition, callable=search))
        registry.register(replace(read_definition, callable=read))

    class FixtureProvider:
        supports_image_input = False

        def generate_json(self, request):
            try:
                return self.choose(request)
            except Exception:
                fixture_failures.append(format_exc())
                raise

        def choose(self, request):
            nonlocal proposed_guess
            prompt = request.prompt
            assert len(_json_envelope(request).encode('utf-8')) <= CEILING
            if not searches:
                return _reply(_search('Calendula', limit=10))
            assert _catalog(prompt) == RECALL_TOOLS
            assert original_id in prompt
            if not proposed_guess:
                assert 'locators' in prompt and original not in prompt
                proposed_guess = True
                return _reply(_answer(guess))
            if not reads:
                assert 'Verification had no usable original text' in prompt
                assert guess not in prompt and original not in prompt
                return _reply(_read(original_id))
            assert original in prompt
            return _reply(_answer(expected))

    with calendar_worker(f, socket_root, None, FixtureProvider(), socket=True, default_registry=True,
                         configure_runtime=configure) as (daemon, _, conversation, client):
        event = _record(conversation, ('Calendula. ' * 40) + original, 'unseen-complete')
        original_id = 'conversation:' + event.event_id
        for index in range(6):
            _record(conversation, f'Calendula event logistics fixture {index}.', f'completed-match-{index}')
        for index in range(17):
            _record(conversation, f'Unrelated fixture message {index}.', f'completed-recent-{index}')
        message = client.request('experimental_owner_ingress', prompt='What time did I put in my Calendula note?')['message_id']
        observed = worker_status(lambda: daemon.owner_message_status(message), timeout=30)
        assert not fixture_failures, '\n'.join(fixture_failures)
        assert observed == 'ready'
        [completed] = searches
        assert completed['next_offset'] is None
        assert any(row['source_id'] == original_id and not row['truncated'] and original in row['excerpt']
                   for row in completed['results'])
        assert proposed_guess and [args['source_id'] for args in reads] == [original_id]
        assert any(phase == 'recall' for phase, _ in rejected)
        _assert_delivered(client, message, expected)
