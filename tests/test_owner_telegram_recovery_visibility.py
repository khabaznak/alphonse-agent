"""Only the current owner sees unresolved Telegram delivery states."""
from datetime import datetime
import json
import os
import socket
from types import SimpleNamespace
import pytest

from test_owner_telegram_handoff import ready
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_handoff import (
    stage_telegram_reply, dispatch_telegram_reply, finalize_telegram_reply,
)
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_ingress import enqueue_telegram_owner
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.daemon import V2Daemon
from alphonse.agent_v2.ipc import PROTOCOL_VERSION, V2DaemonServer
from alphonse.agent_v2.users import V2UserStore


def recovery_daemon(queue):
    daemon = V2Daemon.__new__(V2Daemon)
    daemon.runtime = SimpleNamespace(queue=queue)
    return daemon


def recovery_request(server, method, **params):
    envelope = {'version': PROTOCOL_VERSION, 'request_id': 'fixture', 'method': method, 'params': params}
    client, peer = socket.socketpair()
    with client, peer:
        client.sendall((json.dumps(envelope) + '\n').encode())
        server._handle(peer)
        with client.makefile('r') as response_stream:
            response = json.loads(response_stream.readline())
    assert response['request_id'] == 'fixture'
    if not response['ok']:
        raise RuntimeError(response['error'])
    return response['result']


@pytest.mark.parametrize('accepted', [False, True])
def test_direct_telegram_delivery_needs_owner_scoped_private_recovery(ready, accepted):
    queue, atomic, context = ready
    stage_telegram_reply(atomic, context)
    status = dispatch_telegram_reply(atomic, context, send=lambda **_: 'provider-id' if accepted else '')
    assert status == ('provider_accepted' if accepted else 'started_unconfirmed')
    daemon = recovery_daemon(queue)
    matches = [item for item in daemon.owner_recovery_list() if item['message_id'] == atomic.task.message_id]
    assert len(matches) == 1
    assert matches[0]['status'] == ('telegram_reconciliation_required' if accepted else 'telegram_delivery_unconfirmed')
    assert matches[0]['can_abandon'] is False
    assert matches[0]['prompt'] == 'Telegram response'
    assert 'Hello from Alphonse' not in str(matches[0])
    if accepted:
        finalize_telegram_reply(atomic, context)
        assert not any(item['message_id'] == atomic.task.message_id for item in daemon.owner_recovery_list())
    else:
        with queue._connect() as conn:
            conn.execute("UPDATE v2_owner_telegram_replies SET owner_id='other-user' WHERE message_id=?", (atomic.task.message_id,))
        assert not any(item['message_id'] == atomic.task.message_id for item in daemon.owner_recovery_list())


def test_expired_telegram_turn_without_a_reply_is_visible_for_recovery(ready):
    queue, atomic, _ = ready
    with queue._connect() as conn:
        conn.execute("UPDATE v2_inbound_messages SET lease_expires_at='2000-01-01T00:00:00+00:00' WHERE message_id=?",
                     (atomic.task.message_id,))
    assert recovery_daemon(queue).owner_recovery_list() == [{
        'message_id': atomic.task.message_id, 'prompt': 'Telegram request',
        'status': 'telegram_reply_unavailable', 'can_abandon': False}]


def failed_telegram_request(queue, sequence):
    message_id = enqueue_telegram_owner(queue, integration_id='telegram-test', update={
        'update_id': 100 + sequence,
        'message': {'message_id': 20 + sequence, 'text': f'Request {sequence}',
                    'from': {'id': 123}, 'chat': {'id': 123, 'type': 'private'}},
    })
    with queue._connect() as conn:
        conn.execute("UPDATE v2_inbound_messages SET status='failed' WHERE message_id=?", (message_id,))
    return message_id


def test_owner_recovery_triage_ipc_restores_the_selected_records_after_restart(ready):
    queue, atomic, context = ready
    stage_telegram_reply(atomic, context)
    assert dispatch_telegram_reply(atomic, context, send=lambda **_: '') == 'started_unconfirmed'
    first = atomic.task.message_id
    second, third = (failed_telegram_request(queue, sequence) for sequence in (1, 2))
    desktop = queue.enqueue_trusted_local_owner(prompt='Still pending in Desktop', peer_uid=os.getuid())
    daemon = recovery_daemon(queue)
    daemon.owner_message_status = lambda _: 'pending'

    def source_snapshot():
        with queue._connect() as conn:
            tables = ('v2_inbound_messages', 'v2_task_checkpoints', 'v2_conversation_events', 'v2_owner_telegram_replies')
            return {table: [tuple(row) for row in conn.execute(f'SELECT * FROM {table} ORDER BY rowid')] for table in tables}

    def list_current(server):
        return {item['message_id']: item
                for item in recovery_request(server, 'experimental_owner_recovery_list', include_triage=True)['items']}

    def triage(server, message_ids, dismissed):
        params = {'message_ids': message_ids, 'dismissed': dismissed}
        if dismissed:
            params['expected_statuses'] = {id_: ('telegram_delivery_unconfirmed' if id_ == first else 'telegram_reply_unavailable')
                                           for id_ in message_ids}
        return recovery_request(server, 'experimental_owner_recovery_triage', **params)

    original = source_snapshot()
    server = V2DaemonServer(daemon, experimental_owner_ingress=True)
    original_items = list_current(server)
    assert set(original_items) == {first, second, third, desktop}
    assert [original_items[key]['prompt'] for key in (first, second, third)] == ['hello', 'Request 1', 'Request 2']
    assert [original_items[key]['channel'] for key in (first, second, third, desktop)] == ['telegram'] * 3 + ['desktop']
    assert all(datetime.fromisoformat(item['requested_at']).utcoffset() is not None for item in original_items.values())
    assert 'Hello from Alphonse' not in str(original_items)
    assert original_items[desktop]['can_dismiss'] is False

    with pytest.raises(RuntimeError, match='owner_recovery_triage_unavailable'):
        triage(server, [second, desktop], True)
    with pytest.raises(RuntimeError, match='owner_recovery_triage_payload_denied'):
        triage(server, [second, second], True)
    assert list_current(server) == original_items
    assert triage(server, [first], True) == {'message_ids': [first], 'dismissed': True}
    assert triage(server, [second, third], True) == {'message_ids': [second, third], 'dismissed': True}
    assert triage(server, [second, third], True) == {'message_ids': [second, third], 'dismissed': True}
    assert [item['message_id'] for item in recovery_request(server, 'experimental_owner_recovery_list')['items']] == [desktop]

    restarted = recovery_daemon(SQLiteMessageQueue(queue.db_path, experimental_claim_fencing=True))
    restarted.owner_message_status = lambda _: 'pending'
    restarted_server = V2DaemonServer(restarted, experimental_owner_ingress=True)
    assert {key for key, item in list_current(restarted_server).items() if item['dismissed']} == {first, second, third}
    assert triage(restarted_server, [second, third], False) == {'message_ids': [second, third], 'dismissed': False}
    assert triage(restarted_server, [second, third], False) == {'message_ids': [second, third], 'dismissed': False}
    assert {key for key, item in list_current(restarted_server).items() if item['dismissed']} == {first}
    assert triage(restarted_server, [first], False) == {'message_ids': [first], 'dismissed': False}
    assert list_current(restarted_server) == original_items
    assert source_snapshot() == original


def test_telegram_recovery_resurfaces_after_provider_acceptance(ready):
    queue, atomic, context = ready
    message_id = atomic.task.message_id
    server = V2DaemonServer(recovery_daemon(queue), experimental_owner_ingress=True)

    def current_notice():
        [notice] = recovery_request(server, 'experimental_owner_recovery_list', include_triage=True)['items']
        return notice['status'], notice['dismissed']

    def dismiss(status):
        return recovery_request(server, 'experimental_owner_recovery_triage',
                                message_ids=[message_id], dismissed=True, expected_statuses={message_id: status})

    stage_telegram_reply(atomic, context)
    send_calls = []

    def accept_after_dismissal(**message):
        send_calls.append(message)
        assert current_notice() == ('telegram_delivery_unconfirmed', False)
        assert dismiss('telegram_delivery_unconfirmed') == {'message_ids': [message_id], 'dismissed': True}
        assert current_notice() == ('telegram_delivery_unconfirmed', True)
        return 'test-accepted-id'

    assert dispatch_telegram_reply(atomic, context, send=accept_after_dismissal) == 'provider_accepted'
    assert current_notice() == ('telegram_reconciliation_required', False)
    with pytest.raises(RuntimeError, match='owner_recovery_triage_unavailable'):
        dismiss('telegram_delivery_unconfirmed')
    assert current_notice() == ('telegram_reconciliation_required', False)
    assert dismiss('telegram_reconciliation_required') == {'message_ids': [message_id], 'dismissed': True}
    assert current_notice() == ('telegram_reconciliation_required', True)
    finalize_telegram_reply(atomic, context)
    assert recovery_request(server, 'experimental_owner_recovery_list', include_triage=True)['items'] == []
    assert len(send_calls) == 1


def test_legacy_dismissal_without_a_status_is_visible_and_can_be_reviewed(ready):
    queue, atomic, context = ready
    message_id = atomic.task.message_id
    stage_telegram_reply(atomic, context)
    assert dispatch_telegram_reply(atomic, context, send=lambda **_: '') == 'started_unconfirmed'
    with queue._connect() as conn:
        conn.execute("""CREATE TABLE v2_owner_recovery_triage (
            owner_id TEXT NOT NULL REFERENCES v2_users(user_id) ON DELETE CASCADE,
            message_id TEXT NOT NULL,
            dismissed INTEGER NOT NULL CHECK (dismissed IN (0,1)),
            PRIMARY KEY (owner_id,message_id)
        ) STRICT""")
        conn.execute('INSERT INTO v2_owner_recovery_triage VALUES (?,?,1)', (atomic.task.user, message_id))

    daemon = recovery_daemon(queue)
    [notice] = daemon.owner_recovery_list(include_triage=True)
    assert notice['dismissed'] is False
    daemon.triage_owner_recovery([message_id], True, expected_statuses={message_id: 'telegram_delivery_unconfirmed'})
    [notice] = daemon.owner_recovery_list(include_triage=True)
    assert notice['dismissed'] is True


def test_restored_telegram_review_stays_visible_beyond_the_untouched_source_limit(ready):
    queue, atomic, _ = ready
    earlier = atomic.task.message_id
    with queue._connect() as conn:
        conn.execute("UPDATE v2_inbound_messages SET status='failed' WHERE message_id=?", (earlier,))
    daemon = recovery_daemon(queue)
    expected = {earlier: 'telegram_reply_unavailable'}
    daemon.triage_owner_recovery([earlier], True, expected_statuses=expected)
    newer = {failed_telegram_request(queue, sequence) for sequence in range(50)}

    items = {item['message_id']: item for item in daemon.owner_recovery_list(include_triage=True)}
    assert {key for key, item in items.items() if not item['dismissed']} == newer
    assert items[earlier]['dismissed'] is True

    # A different current owner cannot read or change the earlier owner's flags.
    other = V2UserStore(queue.db_path).create_user(display_name='Other owner', role='owner')
    with queue._connect() as conn:
        conn.execute("UPDATE v2_user_settings SET value=? WHERE key='admin_user_id'", (other.user_id,))
    assert daemon.owner_recovery_list(include_triage=True) == []
    with pytest.raises(ValueError, match='owner_recovery_triage_unavailable'):
        daemon.triage_owner_recovery([earlier], False)
    with pytest.raises(ValueError, match='owner_recovery_triage_unavailable'):
        daemon.triage_owner_recovery([earlier], True, expected_statuses=expected)
    with queue._connect() as conn:
        conn.execute("UPDATE v2_user_settings SET value=? WHERE key='admin_user_id'", (atomic.task.user,))

    daemon.triage_owner_recovery([earlier], False)
    items = {item['message_id']: item for item in daemon.owner_recovery_list(include_triage=True)}
    assert set(items) == newer | {earlier}
    assert not any(item['dismissed'] for item in items.values())
