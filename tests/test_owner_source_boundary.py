"""Keep independent owner evidence when a provider grant is revoked before restore."""

from dataclasses import replace
from datetime import datetime, timezone
import json
import os

import pytest

from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.core import CoreLoopContext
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
from test_owner_calendar import PAGE, TITLE, WINDOW, Wire, connect_calendar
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
