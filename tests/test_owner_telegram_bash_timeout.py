"""A remote owner's host operation must yield a result even without Mac input."""

from datetime import datetime, timezone

import pytest

from alphonse.agent_v2.core.core import CoreLoopContext
from alphonse.agent_v2.core.intelligence.simple_loop import owner_host_bash
from alphonse.agent_v2.core.intelligence.simple_loop.owner_atomic_checkpoint import OwnerAtomicCheckpoint
from alphonse.agent_v2.core.intelligence.simple_loop.owner_claim_continuity import OWNER_WORKER_LEASE
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_ingress import enqueue_telegram_owner
from alphonse.agent_v2.core.intelligence.simple_loop.single_loop_candidate import CandidateState
from alphonse.agent_v2.core.intelligence.simple_loop.single_loop_checkpoint import ExperimentalCheckpointStore
from alphonse.agent_v2.core.intelligence.task_state import TaskState
from alphonse.agent_v2.core.questions import SQLiteQuestionStore
from test_owner_atomic_checkpoint import make_budget, reserve_selected_tool
from test_owner_telegram_ingress import fixture, update


@pytest.mark.parametrize('explicit', [False, True])
def test_telegram_bash_preserves_output_and_authorized_arguments(fixture, tmp_path, monkeypatch, explicit):
    queue, owner = fixture
    mid = enqueue_telegram_owner(queue, integration_id='telegram-test', update=update())
    claim = queue.claim_next()
    task = TaskState.from_message(claim.message, message_id=mid)
    task.task_id = mid
    atomic = OwnerAtomicCheckpoint(queue, ExperimentalCheckpointStore(SQLiteQuestionStore(queue.db_path)),
                                   task, claim.claim_receipt, clock=lambda: datetime.now(timezone.utc))
    start = atomic.initialize(CandidateState(mid, owner.user_id, 'goal'), make_budget())
    args = {'cwd': str(tmp_path), 'command': 'printf partial; sleep 0.8; printf complete'}
    if explicit:
        args['timeout_seconds'] = 5
    original = dict(args)
    reserve_selected_tool(atomic, start, 'native.bash', args)
    context = CoreLoopContext(messages=queue, claim_receipt=claim.claim_receipt, cancellation_checker=lambda: False)

    def authorize(actor, task_id, proposed):
        return actor == owner.user_id and task_id == mid and proposed == original

    assert owner_host_bash.telegram_default_timeout_seconds() == OWNER_WORKER_LEASE.total_seconds()
    monkeypatch.setattr(owner_host_bash, 'telegram_default_timeout_seconds', lambda: 0.4)
    result = owner_host_bash.dispatch_owner_host_bash(atomic=atomic, context=context, arguments=args,
                                                     reservation_id='read-1', authorize=authorize)
    assert args == original
    assert result['effect_status'] == 'unverified'
    assert result['cancelled'] is False
    if explicit:
        assert result['exit_code'] == 0 and result['timed_out'] is False
        assert result['stdout'] == 'partialcomplete'
    else:
        assert result['exit_code'] == -1 and result['timed_out'] is True
        assert result['stdout'] == 'partial'
        assert 'timed out' in result['stderr'] and 'permission' not in result['stderr'].lower()
    settled = atomic.settle_host_bash_return(expected_version=atomic.version, reservation_id='read-1',
        arguments=args, evidence_ref='probe', authorize=authorize, cancellation_checker=lambda: False)
    saved, observations = atomic.load(expected_version=settled.version)
    assert not saved.state.inflight
    assert observations['probe']['arguments'] == original
    assert observations['probe']['host_bash_observation'] == result
