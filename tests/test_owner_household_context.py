"""Real Desktop worker and IPC, disposable Settings and scripted model decisions."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult
from alphonse.agent_v2.core.intelligence.simple_loop.owner_household_context import (
    HOUSEHOLD_TOOL_ID, PAGE_CHARS, defaults_locked, household_arguments, read_locked,
)
from alphonse.agent_v2.core.intelligence.simple_loop.study import REVISE_CHECKS_TOOL_ID
from alphonse.agent_v2.household_context import (
    HouseholdContextError, HouseholdContextStore, HouseholdNote, HouseholdPerson, HouseholdProfile,
    HouseholdRelationship, MemberPreferences,
)
from alphonse.agent_v2.ipc import V2DaemonClient
from test_owner_mcp_conversation import FixtureService, owner_worker  # noqa: F401


def _tool(arguments, name=HOUSEHOLD_TOOL_ID):
    return {'kind': 'tool', 'tool_id': name, 'arguments': arguments, 'text': None}


class Model:
    supports_image_input = False

    def __init__(self, *actions):
        self.actions = iter(actions)
        self.prompts = []
        self.reviews = []

    def generate_json(self, request):
        if request.metadata.get('owner_reasoning_review') == 'conversation_scope':
            review = json.loads(request.prompt.rsplit('\n\n', 1)[1])
            self.reviews.append(review)
            scope, = review['open_searches']
            ref, = scope['eligible_evidence_refs']
            assert review['completed_alternatives'][ref]['section'] == 'roster'
            action = {'status': 'supported', 'resolutions': [{'scope_ref': scope['ref'], 'evidence_refs': [ref]}]}
        elif 'This decision is Study.' in request.prompt:
            refs = re.findall(r'^\[(owner-read:[a-f0-9]+)\] Observation:', request.prompt, re.MULTILINE)
            action = _tool({'assessment': {'status': 'unknown', 'basis': 'unknown', 'criteria': [],
                            'reason': 'Check the appropriate Settings section.', 'evidence_refs': refs}},
                           REVISE_CHECKS_TOOL_ID)
        else:
            self.prompts.append(request.prompt)
            action = next(self.actions)
            if isinstance(action, str):
                action = {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': action}
        return InferenceResult(json_value=action, raw_response=json.dumps(action),
                               usage={'input_tokens': 100, 'output_tokens': 20})


def _submit(daemon, queue, prompt):
    task = queue.enqueue_trusted_local_owner(prompt=prompt, peer_uid=os.getuid())
    end = time.monotonic() + 20
    while time.monotonic() < end:
        status = daemon.owner_message_status(task)
        if status not in ('pending', 'processing'):
            return task, status
        time.sleep(.01)
    pytest.fail('Desktop worker timed out')


def _turn(client, prompt):
    message = client.request('experimental_owner_ingress', prompt=prompt)['message_id']
    end = time.monotonic() + 20
    while time.monotonic() < end:
        status = client.request('experimental_owner_status', message_id=message)
        if status['status'] not in ('pending', 'processing'):
            break
        time.sleep(.01)
    assert status['status'] == 'ready', status
    draft = client.request('experimental_owner_take_draft', message_id=message)
    ack = client.request('experimental_owner_ack_draft', message_id=message,
                         acknowledgement_token=draft['acknowledgement_token'])
    assert ack['status'] == 'client_acknowledged'
    return message


def test_desktop_save_turn_read_and_receipt(owner_worker):
    model = Model('Buenos días, Pip.', _tool({'section': 'relationships'}), 'Ren es tu hermana.',
                  _tool({'section': 'note', 'note_index': 0}),
                  _tool({'section': 'note', 'note_index': 0, 'offset': PAGE_CHARS}), 'The key is blue.', 'Hola.')
    with TemporaryDirectory(dir='/tmp') as tmp:
        daemon, queue = owner_worker(model, lambda runtime: runtime.mcp_management, socket_path=Path(tmp) / 'ipc.sock')
        users = daemon.runtime.user_store
        owner = users.admin_user().user_id
        other = users.create_user(display_name='Registered Ren', user_id='private-member-id')
        HouseholdContextStore(users).save_preferences(actor_user_id=other.user_id, expected_revision=0,
            preferences=MemberPreferences(address_name='Foreign preference'))
        profile = HouseholdProfile('Keep replies short.',
            notes=(HouseholdNote('Key guide', 'X' * PAGE_CHARS + 'decisive blue'), HouseholdNote('Unrelated', 'SECRET')),
            people=(HouseholdPerson('me', 'Lee', user_id=owner), HouseholdPerson('sib', 'Ren', user_id=other.user_id),
                    HouseholdPerson('cat', 'Nori', kind='pet')),
            relationships=(HouseholdRelationship('rel', 'me', 'hermana', 'sib'),))
        client = V2DaemonClient(daemon.ipc.socket_path)
        try:
            saved = client.request('desktop_household_context', action='save_profile', user=owner,
                                   profile=asdict(profile), expected_revision=0)
            own = client.request('desktop_household_context', action='save_preferences', user=owner,
                                 preferences=asdict(MemberPreferences(address_name='Pip')), expected_revision=0)
            def availability():
                return client.request('desktop_household_context', action='availability',
                                      user=owner, revision=saved['revision'])['status']
            assert availability() == 'unverified'
            greeting = _turn(client, 'Buenos días')
            assert availability() == 'verified'
            assert len(model.prompts) == 1
            assert all(v in model.prompts[0] for v in ('Pip', 'Keep replies short.', HOUSEHOLD_TOOL_ID))
            assert all(v not in model.prompts[0] for v in ('Nori', 'Ren', 'hermana', 'Key guide'))
            _turn(client, '¿Quién es mi hermana?')
            assert '"speaker": true' in model.prompts[2] and '"name": "Ren"' in model.prompts[2]
            assert 'Nori' not in model.prompts[2]
            note = _turn(client, 'Check the first note for the key color.')
            assert 'decisive blue' not in model.prompts[4]
            assert 'decisive blue' in model.prompts[5]
            _turn(client, 'Hola')
            client.request('desktop_household_context', action='save_profile', user=owner,
                           profile={**asdict(profile), 'interaction_defaults': 'Use complete sentences.'},
                           expected_revision=saved['revision'])
            assert availability() == 'unavailable'
            assert 'decisive blue' not in model.prompts[-1] and 'X' * 30 not in model.prompts[-1]
            assert all(v not in str(model.prompts) for v in ('Foreign preference', other.user_id, 'SECRET'))
            with queue._connect() as conn:
                def metadata(task):
                    raw, = conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?', (task,)).fetchone()
                    return json.loads(raw)['metadata']
                receipt = metadata(greeting)['owner_household_view']
                assert receipt['household_revision'] == saved['revision']
                assert receipt['preference_revision'] == own['revision']
                bindings = metadata(note)['owner_read_observations']
                assert len(bindings) == 2 and 'decisive blue' not in str(bindings)
        finally:
            daemon.stop()


def test_missing_invalid_and_paged_sources(owner_worker):
    daemon, queue = owner_worker(Model(), FixtureService(False))
    users = daemon.runtime.user_store
    actor = users.admin_user().user_id
    other = users.create_user(display_name='Other', user_id='hidden-id')
    inactive = users.create_user(display_name='Inactive', is_active=False)
    for args in ({'section': 'note'}, {'section': 'notes', 'note_index': 0}, {'section': 'roster', 'actor': actor},
                 {'section': 'people', 'offset': True}, {'section': 'relationships', 'offset': -1}):
        assert not household_arguments(args)
    with queue._connect() as conn:
        assert read_locked(conn, actor, {'section': 'people'})['status'] == 'missing'
        with pytest.raises(HouseholdContextError):
            defaults_locked(conn, inactive.user_id)
        with pytest.raises(HouseholdContextError):
            read_locked(conn, other.user_id, {'section': 'roster'})
        roster = read_locked(conn, actor, {'section': 'roster'})
        assert roster['total'] == 2 and 'Inactive' not in str(roster) and 'hidden-id' not in str(roster)
    store = HouseholdContextStore(users)
    store.save_household(actor_user_id=actor, expected_revision=0, profile=HouseholdProfile(
        people=tuple(HouseholdPerson(str(i), f'Name {i}') for i in range(11))))
    with queue._connect() as conn:
        page = read_locked(conn, actor, {'section': 'people'})
        assert page['status'] == 'partial' and page['total'] == 11 and 'Name 10' not in str(page)
        last = read_locked(conn, actor, {'section': 'people', 'offset': page['next_offset']})
        assert last['next_offset'] is None and last['records'][0]['name'] == 'Name 10'
        conn.execute("UPDATE v2_household_context SET payload='{}'")
        assert read_locked(conn, actor, {'section': 'people'})['status'] == 'unavailable'
        assert defaults_locked(conn, actor)['household_revision'] is None


def test_registered_roster_can_resolve_open_history_scope(owner_worker):
    model = Model(_tool({'query': 'roster', 'source_types': ['conversation'], 'limit': 1}, 'native.search_memory'),
                  _tool({'section': 'roster'}), 'Registered accounts include River.')
    daemon, queue = owner_worker(model, FixtureService(False))
    users = daemon.runtime.user_store
    users.create_user(display_name='River')
    for i in range(3):
        daemon.runtime.conversation_store.record(owner_user_id=users.admin_user().user_id, role='user',
            content=f'old roster {i}', source='desktop', source_message_id=f'inbound:prior-{i}')
    task, status = _submit(daemon, queue, 'Who is registered in Settings now?')
    assert status == 'ready', daemon.owner_message_status_payload(task)
    assert len(model.reviews) == 1 and 'River' in str(model.reviews[0]['completed_alternatives'])
    assert 'River' in daemon.take_owner_desktop_draft(task)['message']


@pytest.mark.parametrize('case', ['preference_before_pickup', 'roster_before_pickup', 'roster_after_pickup'])
def test_changed_household_sources_block_publication_and_retain_audit(owner_worker, case):
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_read_recovery import OwnerRecoveryUnavailable
    from alphonse.agent_v2.core.intelligence.simple_loop.single_loop_checkpoint import CheckpointConflict

    model = Model(_tool({'section': 'roster'}), 'Account River is registered.')
    daemon, queue = owner_worker(model, FixtureService(False))
    users = daemon.runtime.user_store
    actor = users.admin_user().user_id
    member = users.create_user(display_name='River')
    store = HouseholdContextStore(users)
    task, status = _submit(daemon, queue, 'Who is registered now?')
    assert status == 'ready', daemon.owner_message_status_payload(task)
    if case == 'roster_after_pickup':
        draft = daemon.take_owner_desktop_draft(task)
    if case == 'preference_before_pickup':
        store.save_preferences(actor_user_id=actor, expected_revision=0,
                               preferences=MemberPreferences(address_name='New name'))
    else:
        users.update_user(member.user_id, is_active=False)
    with pytest.raises((CheckpointConflict, OwnerRecoveryUnavailable), match='household_context_changed|owner_recovery_unavailable'):
        if case == 'roster_after_pickup':
            daemon.acknowledge_owner_desktop_draft(task, draft['acknowledgement_token'])
        else:
            daemon.take_owner_desktop_draft(task)
    with queue._connect() as conn:
        raw, = conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?', (task,)).fetchone()
        binding, = json.loads(raw)['metadata']['owner_read_observations'].values()
        assert binding['tool_id'] == HOUSEHOLD_TOOL_ID and 'River' not in str(binding)
        assert conn.execute("SELECT 1 FROM v2_conversation_events WHERE source_message_id=?",
                            ('outbound:owner:' + task,)).fetchone() is None


def test_relationship_coverage_uses_distinct_profile_ids_on_this_page(owner_worker):
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_household_context import PAGE_RECORDS

    daemon, queue = owner_worker(Model(), FixtureService(False))
    users = daemon.runtime.user_store
    actor = users.admin_user().user_id
    store = HouseholdContextStore(users)
    people = (HouseholdPerson('a', 'Lee'), HouseholdPerson('b', 'Lee'),
              HouseholdPerson('c', 'Nori', kind='pet'))
    links = tuple(HouseholdRelationship(str(i), 'a', 'sibling', 'b') for i in range(PAGE_RECORDS))
    pet = HouseholdRelationship('p', 'a', 'pet', 'c')
    for revision, (relations, expected) in enumerate([
        ((), False), (links, False), (links + (pet,), False), ((links[0], pet), True),
    ]):
        store.save_household(actor_user_id=actor, expected_revision=revision,
                             profile=HouseholdProfile(people=people, relationships=relations))
        with queue._connect() as conn:
            result = read_locked(conn, actor, {'section': 'relationships'})
            assert result['includes_all_profile_people_and_pets'] is expected
            if not expected:
                assert 'Nori' not in str(result)
            if result['next_offset'] is not None:
                last = read_locked(conn, actor, {'section': 'relationships', 'offset': result['next_offset']})
                assert last['includes_all_profile_people_and_pets'] is False


def test_household_recall_keeps_large_mcp_catalog_out_of_planner_input(owner_worker):
    from alphonse.agent_v2.core.intelligence.simple_loop import owner_mcp

    class Catalog(FixtureService):
        def available_reads(self, actor):
            return self._tools(actor, True)

        def available_writes(self, actor):
            return self._tools(actor, False)

        def _tools(self, actor, read):
            assert actor == self.actor
            return [dict(server_id='sample', server_name='Sample', revision=1, read_only=read,
                         name=f'Sample{read}{i}', title='Sample tool', description='Remote detail. ' * 42,
                         input_schema={'type': 'object', 'properties': {'item': {'type': 'string'}}})
                    for i in range(12)]

    model = Model(_tool({'section': 'relationships'}), 'Robin is your sibling.')
    service = Catalog(True)
    daemon, queue = owner_worker(model, service)
    users = daemon.runtime.user_store
    actor = users.admin_user().user_id
    profile = HouseholdProfile('Keep replies short.',
        people=(HouseholdPerson('a', 'Jay', user_id=actor), HouseholdPerson('b', 'Robin')),
        relationships=(HouseholdRelationship('r', 'a', 'sibling', 'b'),))
    HouseholdContextStore(users).save_household(actor_user_id=actor, profile=profile, expected_revision=0)
    for index in range(16):
        daemon.runtime.conversation_store.record(owner_user_id=actor, role='user' if index % 2 else 'assistant',
            source='desktop', source_message_id=f'prior:{index}', content='Old conversation. ' * 22)
    task, status = _submit(daemon, queue, 'Who is my sibling?')
    assert status == 'ready'
    assert len(model.prompts) == 2
    assert all(tool in model.prompts[0] for tool in
               (HOUSEHOLD_TOOL_ID, owner_mcp.CATALOG_TOOL, owner_mcp.READ_TOOL, owner_mcp.WRITE_TOOL))
    assert 'Robin' not in model.prompts[0] and 'Robin' in model.prompts[1]
    assert all('Remote detail' not in prompt for prompt in model.prompts)
    assert service.calls == []
    draft = daemon.take_owner_desktop_draft(task)
    assert draft['message'] == 'Robin is your sibling.'
    daemon.acknowledge_owner_desktop_draft(task, draft['acknowledgement_token'])
