"""Owner-scoped scheduled results, distinct from human receipt."""
import hashlib
import json
import os
from types import SimpleNamespace
from uuid import uuid4

import pytest

from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.intelligence.simple_loop.owner_atomic_checkpoint import _decision_digest
from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_origin import ensure_schedule_origin_schema
from alphonse.agent_v2.core.intelligence.simple_loop.single_loop_candidate import CandidateState
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.questions import SQLiteQuestionStore
from alphonse.agent_v2.daemon import V2Daemon
from alphonse.agent_v2.ipc import PROTOCOL_VERSION, V2DaemonServer
from alphonse.agent_v2.owner_scheduled_delivery import OwnerScheduledDelivery, enqueue_locked
from alphonse.agent_v2.users import V2UserStore


def _publish(queue, owner, content, *, source=None):
    store = SQLiteConversationStore(queue.db_path)
    message_id = uuid4().hex
    bindings = {}
    if source is not None:
        bindings['owner-read:source'] = {
            'actor': owner, 'tool_id': 'native.read_memory_source',
            'arguments': {'source_id': 'conversation:' + source.event_id},
            'observation_sha256': 'a' * 64,
        }
    state = CandidateState(message_id, owner, 'goal', list(bindings), status='completed', response=content)
    raw = {'task_id': message_id, 'message_id': message_id, 'user': owner, 'metadata': {
        'single_loop_checkpoint': {'state': state.snapshot()},
        'owner_scheduled_result_recorded': message_id,
        'owner_read_selected_draft': {'kind': 'answer', 'evidence_refs': list(bindings),
            'evidence_bindings_sha256': _decision_digest(bindings),
            'answer_sha256': hashlib.sha256(content.encode()).hexdigest()},
        'owner_read_observations': bindings,
    }}
    with queue._connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        ensure_schedule_origin_schema(conn)
        conn.execute('''INSERT INTO v2_owner_schedule_occurrences
            (schedule_id,owner_id,message_id,due_at,payload_sha256,state) VALUES (?,?,?,?,?,'queued')''',
            ('schedule-' + message_id, owner, message_id, '2026-01-01T00:00:00+00:00', 'a' * 64))
        event = store.record(owner_user_id=owner, role='assistant', source='scheduled',
            content=content, source_message_id='outbound:scheduled:' + message_id,
            connection=conn)
        enqueue_locked(conn, owner_id=owner, message_id=message_id, event_id=event.event_id, kind='answer')
        conn.execute("""UPDATE v2_owner_schedule_occurrences SET state='completed' WHERE message_id=?""", (message_id,))
        conn.execute("""INSERT INTO v2_task_checkpoints
            (task_id, task_state_json, status, owner_id, created_at, updated_at) VALUES (?,?,'running',?,?,?)""",
            (message_id, json.dumps(raw), owner, event.created_at, event.created_at))
    return message_id


@pytest.fixture
def fixture(tmp_path):
    path = tmp_path / 'owner.sqlite'
    users = V2UserStore(path)
    owner = users.onboard(display_name='Synthetic owner', users_root=tmp_path / 'users')
    SQLiteQuestionStore(path)
    queue = SQLiteMessageQueue(path, experimental_claim_fencing=True)
    message_id = _publish(queue, owner.user_id, 'The pantry has four cans.')
    return users, owner.user_id, queue, message_id


@pytest.mark.parametrize('withdrawal', ['delete', 'lost_checkpoint', 'changed_evidence', 'lost_access'])
def test_scheduled_answer_rechecks_explicit_sources_on_delivery_and_reload(fixture, withdrawal):
    users, owner, queue, unaffected = fixture
    store = SQLiteConversationStore(users.db_path)
    note = store.record(owner_user_id=owner, role='user', source='desktop',
                        content='Private note', source_message_id='private-note')
    first = _publish(queue, owner, 'Sensitive first answer', source=note)
    event = store.event_for_source_message_id(owner_user_id=owner, source_message_id='outbound:scheduled:' + first)
    second = _publish(queue, owner, 'Sensitive derivative', source=event)
    deliveries = OwnerScheduledDelivery(users.db_path)
    assert 'Sensitive derivative' in repr(deliveries.list_pending(owner))
    assert deliveries.acknowledge(owner, second)['status'] == 'client_acknowledged'
    if withdrawal == 'delete':
        assert store.delete(event_id=note.event_id, owner_user_id=owner)
    else:
        with queue._connect() as conn:
            if withdrawal == 'lost_checkpoint':
                conn.execute('DELETE FROM v2_task_checkpoints WHERE task_id=?', (first,))
            elif withdrawal == 'lost_access':
                conn.execute("UPDATE v2_conversation_events SET owner_user_id='someone-else' WHERE event_id=?",
                             (note.event_id,))
            else:
                conn.execute("""UPDATE v2_task_checkpoints SET task_state_json=json_set(
                    task_state_json,'$.metadata.owner_read_observations',json('{}')) WHERE task_id=?""", (first,))
    pending = {item['id']: item['message'] for item in deliveries.list_pending(owner)}
    assert 'unavailable' in pending[first]
    assert pending[unaffected] == 'The pantry has four cans.'
    assert second not in pending
    daemon = V2Daemon.__new__(V2Daemon)
    daemon.experimental_owner_only = True
    daemon.runtime = SimpleNamespace(queue=queue, user_store=users, conversation_store=store)
    reloaded = daemon.desktop_conversation_history(user=owner)
    assert 'Sensitive' not in repr(reloaded)
    assert sum('unavailable' in row['content'] for row in reloaded) == 2
    assert 'Sensitive' not in repr(store.recall_items(owner, owner_queue=queue))


def test_pending_result_survives_repeated_reads_and_ack_is_owner_scoped(fixture):
    users, owner, _, message_id = fixture
    deliveries = OwnerScheduledDelivery(users.db_path)
    first = deliveries.list_pending(owner)
    assert len(first) == 1 and first[0]['id'] == message_id
    assert first[0]['message'] == 'The pantry has four cans.'
    assert deliveries.list_pending(owner) == first
    with pytest.raises(PermissionError):
        deliveries.list_pending('someone-else')
    with pytest.raises(PermissionError):
        deliveries.acknowledge('someone-else', message_id)
    assert deliveries.acknowledge(owner, message_id) == {'status': 'client_acknowledged'}
    assert deliveries.acknowledge(owner, message_id) == {'status': 'client_acknowledged'}
    assert deliveries.list_pending(owner) == []


def test_delivery_rolls_back_with_scheduled_result(fixture):
    users, owner, queue, _ = fixture
    second = uuid4().hex
    with pytest.raises(RuntimeError):
        with queue._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            conn.execute('''INSERT INTO v2_owner_schedule_occurrences
                (schedule_id,owner_id,message_id,due_at,payload_sha256,state) VALUES (?,?,?,?,?,'queued')''',
                ('other', owner, second, '2026-01-01T00:00:00+00:00', 'b' * 64))
            event = SQLiteConversationStore._record(conn, event_id=str(uuid4()), owner=owner, project='',
                session='', role='assistant', message='not committed', source='scheduled',
                source_id='outbound:scheduled:' + second, timestamp='2026-01-01T00:00:00+00:00')
            enqueue_locked(conn, owner_id=owner, message_id=second, event_id=event.event_id, kind='answer')
            raise RuntimeError('rollback')
    assert [item['id'] for item in OwnerScheduledDelivery(users.db_path).list_pending(owner)] != [second]


def test_ipc_rejects_forged_actor_and_uses_local_peer(fixture, monkeypatch):
    users, _, queue, message_id = fixture
    daemon = SimpleNamespace(experimental_owner_only=True, runtime=SimpleNamespace(user_store=users, queue=queue))
    server = V2DaemonServer(daemon, experimental_owner_ingress=True)
    req = {'version': PROTOCOL_VERSION, 'method': 'owner_scheduled_results_list', 'params': {}}
    monkeypatch.setattr(server, '_local_peer_uid', lambda _: (_ for _ in ()).throw(PermissionError('denied')))
    with pytest.raises(PermissionError):
        server._owner_scheduled_delivery(None, req)
    monkeypatch.setattr(server, '_local_peer_uid', lambda _: os.getuid())
    with pytest.raises(ValueError, match='payload_denied'):
        server._owner_scheduled_delivery(None, {**req, 'params': {'actor_user_id': 'forged'}})
    assert server._owner_scheduled_delivery(None, req)['results'][0]['id'] == message_id
    ack = {'version': PROTOCOL_VERSION, 'method': 'owner_scheduled_result_ack', 'params': {'id': message_id}}
    assert server._owner_scheduled_delivery(None, ack) == {'status': 'client_acknowledged'}
