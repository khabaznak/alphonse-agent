"""Keep independent owner evidence when a provider grant is revoked before restore."""

from dataclasses import replace
from datetime import datetime, timezone
import json
import os

import pytest

from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.core import CoreLoopContext
from alphonse.agent_v2.core.inference.models import InferenceResult
from alphonse.agent_v2.core.intelligence.simple_loop.owner_atomic_checkpoint import OwnerAtomicCheckpoint
from alphonse.agent_v2.core.intelligence.simple_loop.owner_budget import owner_task_budget
from alphonse.agent_v2.core.intelligence.simple_loop.owner_calendar import (
    OWNER_CALENDAR_TOOL_ID, OwnerCalendarService, build_owner_calendar_tool_definition, execute_owner_calendar,
)
from alphonse.agent_v2.core.intelligence.simple_loop.owner_integration_inventory import (
    INVENTORY_TOOL_ID, build_inventory_tool, execute_inventory,
)
from alphonse.agent_v2.core.intelligence.simple_loop.owner_read_recovery import (
    OwnerRecoveryUnavailable, restore_owner_running_work,
)
from alphonse.agent_v2.core.intelligence.simple_loop.single_loop_candidate import CandidateState
from alphonse.agent_v2.core.intelligence.simple_loop.single_loop_checkpoint import ExperimentalCheckpointStore
from alphonse.agent_v2.core.intelligence.task_state import TaskState
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.questions import SQLiteQuestionStore
from alphonse.agent_v2.core.tools.registry import InMemoryToolRegistry
from test_owner_calendar import PAGE, TITLE, WINDOW, Wire, calendar_worker, connect_calendar, worker_status
from test_owner_gmail import f  # noqa: F401


@pytest.mark.parametrize('disposition', ['source_revoked', 'source_revoked_during_restore', 'owner_revoked', 'cancelled'])
def test_running_recovery_withdraws_only_the_revoked_source(f, monkeypatch, disposition):
    connect_calendar(f)
    path = f.accounts.users.db_path
    f.store.upsert(integration_id='fixture-status', provider_key='fixture-status', display_name='Status fixture',
                   config={}, secrets={}, enabled=True)
    conversation = SQLiteConversationStore(path)
    queue = SQLiteMessageQueue(path, experimental_claim_fencing=True)
    message_id = queue.enqueue_trusted_local_owner(prompt='Check my Calendar and list configured services.',
                                                   peer_uid=os.getuid())
    claimed = queue.claim_next()
    task = TaskState.from_message(claimed.message, message_id=message_id)
    task.task_id = message_id
    def clock():
        return datetime.now(timezone.utc)

    checkpoint = OwnerAtomicCheckpoint(queue, ExperimentalCheckpointStore(SQLiteQuestionStore(path)), task,
                                       claimed.claim_receipt, clock=clock)
    registry = InMemoryToolRegistry()
    registry.register(build_owner_calendar_tool_definition())
    registry.register(build_inventory_tool())
    wire = Wire(PAGE)
    context = CoreLoopContext(messages=queue, claim_receipt=claimed.claim_receipt,
        conversation_store=conversation, tools=registry, cancellation_checker=lambda: False,
        owner_calendar_service=OwnerCalendarService(f.accounts, lambda _: f.service, transport=wire),
        owner_integration_db_path=path)
    execution = context.tool_execution_context(task)
    now_ms = int(clock().timestamp() * 1000)
    saved = checkpoint.initialize(CandidateState(message_id, task.user, 'goal'), owner_task_budget(now_ms))
    source_ids = {}
    for index, (tool, args, execute) in enumerate((
        (INVENTORY_TOOL_ID, {}, execute_inventory), (OWNER_CALENDAR_TOOL_ID, WINDOW, execute_owner_calendar),
    )):
        decision = {'kind': 'tool', 'tool_id': tool, 'arguments': args}
        fingerprint = 'a' * 64
        inference_id = f'fixture-model-{index}'
        read_id = f'fixture-read-{index}'
        source_id = f'owner-read:{index:032x}'
        source_ids[tool] = source_id
        reserved = checkpoint.reserve(expected_version=saved.version, reservation_id=inference_id, kind='model',
            amounts={'actions': 0, 'model_calls': 1, 'input_tokens': 100, 'output_tokens': 20}, now_ms=now_ms)
        settled = checkpoint.settle_model(expected_version=reserved.version, reservation_id=inference_id,
            outcome='success', input_tokens=10, output_tokens=2, decision=decision, projection_fingerprint=fingerprint)
        reserved = checkpoint.reserve(expected_version=settled.version, reservation_id=read_id, kind='tool',
            amounts={'actions': 1, 'model_calls': 0, 'input_tokens': 0, 'output_tokens': 0}, now_ms=now_ms,
            tool_id=tool, arguments=args, selected_decision=decision, projection_fingerprint=fingerprint)
        observation = execute(args, context=execution)
        saved = checkpoint.settle_read(expected_version=reserved.version, reservation_id=read_id,
            tool_id=tool, arguments=args, evidence_ref=source_id, observation=observation, read_context=context)
    assert TITLE in json.dumps(observation)

    def revoke_calendar():
        f.accounts.revoke_grant(f.owner, grant_id='grant', expected_revision=1)

    if disposition == 'source_revoked_during_restore':
        from alphonse.agent_v2.core.intelligence.simple_loop import owner_read_recovery

        validate = owner_read_recovery.valid_owner_calendar
        revoked = False

        def validate_then_revoke(*args, **kwargs):
            nonlocal revoked
            valid = validate(*args, **kwargs)
            if not revoked:
                assert valid
                revoke_calendar()
                revoked = True
            return valid

        monkeypatch.setattr(owner_read_recovery, 'valid_owner_calendar', validate_then_revoke)
    else:
        revoke_calendar()
    restarted = OwnerAtomicCheckpoint(queue, checkpoint.store, task, claimed.claim_receipt, clock=clock)
    restarted.version = saved.version
    if disposition in {'owner_revoked', 'cancelled'}:
        if disposition == 'owner_revoked':
            f.accounts.users.update_user(task.user, is_active=False)
        else:
            context = replace(context, cancellation_checker=lambda: True)
        with pytest.raises(OwnerRecoveryUnavailable):
            restore_owner_running_work(restarted, context, expected_version=saved.version)
        assert restarted.version == saved.version
    else:
        restored, rows = restore_owner_running_work(restarted, context, expected_version=saved.version)
        assert restored.version > saved.version
        assert restored.budget.usage() == saved.budget.usage()
        assert restored.state.evidence_sources == saved.state.evidence_sources
        assert rows[source_ids[OWNER_CALENDAR_TOOL_ID]]['observation'] == {
            'status': 'withheld', 'reason': 'evidence_unavailable',
        }
        assert any(row['provider'] == 'fixture-status'
                   for row in rows[source_ids[INVENTORY_TOOL_ID]]['observation']['integrations'])
        assert TITLE not in json.dumps(rows)
    assert len(wire.calls) == 1


@pytest.mark.parametrize('revocation', ['before_pickup', 'during_pickup', 'after_pickup', 'after_restart',
                                        'owner_wide', 'stale_claim', 'invalid_seal'])
def test_revoked_calendar_source_retains_independent_report_at_desktop_boundary(f, tmp_path, monkeypatch, revocation):
    from alphonse.agent_v2.core.intelligence.simple_loop import owner_read_recovery

    connect_calendar(f)
    f.store.upsert(integration_id='fixture-status', provider_key='fixture-status', display_name='Status fixture',
                   config={}, secrets={}, enabled=True)
    wire = Wire(PAGE)
    model_text = 'MODEL_SELECTED_DRAFT_MARKER'
    decisions = [
        {'kind': 'tool', 'tool_id': INVENTORY_TOOL_ID, 'arguments': {}, 'text': None},
        {'kind': 'tool', 'tool_id': OWNER_CALENDAR_TOOL_ID, 'arguments': WINDOW, 'text': None},
        {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': model_text},
    ]

    class Provider:
        supports_image_input = False
        calls = 0

        def generate_json(self, request):
            assert TITLE not in request.prompt
            decision = decisions[self.calls]
            self.calls += 1
            return InferenceResult(json_value=decision, raw_response=json.dumps(decision),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    provider = Provider()

    def revoke_calendar():
        f.accounts.revoke_grant(f.owner, grant_id='grant', expected_revision=1)

    def saved_metadata(queue, task):
        with queue._connect() as conn:
            row = conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?', (task,)).fetchone()
            return json.loads(row[0])['metadata']

    def assert_report(client, task, *, ack_uncertain):
        status = client.request('experimental_owner_status', message_id=task)
        assert status['status'] == ('started_unconfirmed' if ack_uncertain else 'failed')
        assert status['failure_code'] == 'source_changed'
        report = status['failure_recovery']
        assert report['kind'] == 'partial' and report['open_checks'] >= 1
        assert {'source': 'evidence', 'status': 'withheld'} in report['rows']
        assert {'source': 'inventory', 'status': 'configured', 'provider': 'fixture-status', 'count': 1} in report['rows']
        assert TITLE not in repr(status) and model_text not in repr(status)
        history = client.request('desktop_conversation_history', user='owner', include_private_cards=True)
        [turn] = [item for item in history['messages'] if item['id'] == task]
        assert turn['role'] == 'user' and turn['failure_recovery'] == report
        assert not any(item['id'] == f'owner:{task}' for item in history['messages'])
        log = client.request('experimental_owner_work_log', message_id=task)
        assert TITLE not in repr((history, log)) and model_text not in repr((history, log))
        assert any(event['outcome'] == 'Earlier evidence is unavailable' for event in log['events'])

    def assert_pickup_withheld(client, task, *, specific=True):
        if not specific:
            with pytest.raises(RuntimeError, match='unavailable'):
                client.request('experimental_owner_take_draft', message_id=task)
            return
        reply = client.request('experimental_owner_take_draft', message_id=task)
        assert reply['status'] == 'failed' and reply['failure_code'] == 'source_changed'
        assert {'message', 'acknowledgement_token', 'private_a2ui'}.isdisjoint(reply)

    with calendar_worker(f, tmp_path, wire, provider, socket=True) as (_, queue, conversation, client):
        task = client.request('experimental_owner_ingress',
                              prompt='List my configured integrations and check my Google Calendar.')['message_id']
        assert worker_status(lambda: client.request('experimental_owner_status', message_id=task)['status']) == 'ready'
        before = saved_metadata(queue, task)
        assert before['single_loop_checkpoint']['state']['response'] == model_text
        assert TITLE in repr(before['owner_read_observations'])
        if revocation in {'owner_wide', 'stale_claim', 'invalid_seal'}:
            revoke_calendar()
            if revocation == 'owner_wide':
                f.accounts.users.update_user('owner', is_active=False)
            elif revocation == 'stale_claim':
                with queue._connect() as conn:
                    conn.execute("UPDATE v2_inbound_messages SET claim_generation=? WHERE message_id=?", ('a' * 32, task))
            else:
                with queue._connect() as conn:
                    raw = json.loads(conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?',
                                                  (task,)).fetchone()[0])
                    raw['metadata']['owner_read_ready_handoff']['selected_sha256'] = '0' * 64
                    conn.execute('UPDATE v2_task_checkpoints SET task_state_json=? WHERE task_id=?', (json.dumps(raw), task))
            assert_pickup_withheld(client, task, specific=False)
            assert 'failure_recovery' not in client.request('experimental_owner_status', message_id=task)
            assert 'owner_partial_report' not in saved_metadata(queue, task)
            return
        if revocation == 'during_pickup':
            restore = owner_read_recovery.restore_owner_read_observations

            def restore_then_revoke(*args, **kwargs):
                recovered = restore(*args, **kwargs)
                revoke_calendar()
                return recovered

            monkeypatch.setattr(owner_read_recovery, 'restore_owner_read_observations', restore_then_revoke)
        if revocation == 'before_pickup':
            revoke_calendar()
        if revocation == 'after_pickup':
            draft = client.request('experimental_owner_take_draft', message_id=task)
            assert TITLE in repr(draft) and draft['delivery_status'] == 'started_unconfirmed'
            revoke_calendar()
            with pytest.raises(RuntimeError, match='owner_desktop_ack_unavailable'):
                client.request('experimental_owner_ack_draft', message_id=task, acknowledgement_token='f' * 32)
            assert saved_metadata(queue, task)['owner_read_selected_draft'] == before['owner_read_selected_draft']
            rejected = client.request('experimental_owner_ack_draft', message_id=task,
                                      acknowledgement_token=draft['acknowledgement_token'])
            assert rejected['status'] == 'started_unconfirmed' and rejected['failure_code'] == 'source_changed'
            assert {'message', 'acknowledgement_token', 'private_a2ui'}.isdisjoint(rejected)
        elif revocation != 'after_restart':
            assert_pickup_withheld(client, task)

        if revocation != 'after_restart':
            assert_report(client, task, ack_uncertain=revocation == 'after_pickup')
            assert_pickup_withheld(client, task, specific=False)
        assert [(event.role, event.source_message_id) for event in conversation.list(owner_user_id='owner')] == [
            ('user', f'inbound:{task}'),
        ]

    with calendar_worker(f, tmp_path, wire, provider, socket=True) as (_, queue, _, client):
        if revocation == 'after_restart':
            revoke_calendar()
            assert client.request('experimental_owner_status', message_id=task)['status'] == 'ready'
            assert_pickup_withheld(client, task)
        assert_report(client, task, ack_uncertain=revocation == 'after_pickup')
        if revocation == 'after_pickup':
            with pytest.raises(RuntimeError, match='owner_desktop_ack_unavailable'):
                client.request('experimental_owner_ack_draft', message_id=task,
                               acknowledgement_token=draft['acknowledgement_token'])
        after = saved_metadata(queue, task)
        if revocation == 'before_pickup':
            f.store.set_enabled('fixture-status', False)
            status = client.request('experimental_owner_status', message_id=task)
            assert 'fixture-status' not in repr(status)
            assert {'source': 'inventory', 'status': 'withheld'} in status['failure_recovery']['rows']

    assert after['single_loop_checkpoint']['budget'] == before['single_loop_checkpoint']['budget']
    assert TITLE not in repr(after) and model_text not in repr(after)
    assert 'owner_read_selected_draft' not in after
    assert 'owner_read_ready_handoff' not in after
    assert (after.get('owner_read_desktop_pickup_started', {}).get('status') == 'started_unconfirmed') == (
        revocation == 'after_pickup')
    assert len(wire.calls) == 1 and provider.calls == 3
