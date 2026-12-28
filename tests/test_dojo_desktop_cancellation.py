"""S5b. Stop during inference, replace the daemon and send another request."""
import json
from threading import Thread

import pytest

from alphonse.agent_v2.evaluation.dojo_held_followups import PausedProvider
from test_dojo_conversation_delivery import ACK, TAKE, history_ids, ready
from test_owner_calendar import Wire, calendar_worker, f


@pytest.fixture
def interrupted(f, tmp_path, request):
    provider = PausedProvider()
    with calendar_worker(f, tmp_path, Wire(), provider, socket=True, daemon_id='before') as (daemon, _, _, client):
        if getattr(request, 'param', None) == 'older_ready':
            provider.release.set()
            first = client.request('experimental_owner_ingress', prompt='Make a shopping list.')['message_id']
            ready(client, first)
            provider.entered.clear()
            provider.release.clear()
        key = client.request('experimental_owner_ingress', prompt='What should I bake?')['message_id']
        try:
            assert provider.entered.wait(5)
            assert client.request('experimental_owner_status', message_id=key)['status'] == 'pending'
            stopping = Thread(target=daemon.stop)
            stopping.start()
            assert daemon._stop.wait(5)
        finally:
            provider.release.set()
        stopping.join(timeout=10)
        assert not stopping.is_alive()
    with calendar_worker(f, tmp_path, Wire(), provider, socket=True, daemon_id='after') as (_, queue, history, client):
        yield key, queue, history, client, provider


@pytest.mark.parametrize('expired', [False, True])
def test_s5b_cancelled_inference_and_fresh_request(interrupted, expired):
    key, queue, history, client, provider = interrupted
    def persisted():
        with queue._connect() as conn:
            return tuple(conn.execute("""SELECT q.status, q.attempt_count, q.claim_generation,
                q.lease_owner, c.version, c.task_state_json FROM v2_inbound_messages q
                JOIN v2_task_checkpoints c ON c.task_id=q.message_id WHERE q.message_id=?""", (key,)).fetchone())

    if expired:
        with queue._connect() as conn:
            conn.execute("""UPDATE v2_inbound_messages SET processing_at=datetime('now','-181 seconds') || '+00:00',
                lease_expires_at=datetime('now','-1 seconds') || '+00:00' WHERE message_id=?""", (key,))
    before = persisted()
    assert before[:2] == ('processing', 1)
    assert json.loads(before[-1])['metadata']['single_loop_checkpoint']['state']['status'] == 'cancelled'
    log = client.request('experimental_owner_work_log', message_id=key)
    status = client.request('experimental_owner_status', message_id=key)
    assert log['status'] == 'cancelled'
    assert status == {'status': 'failed', 'failure_code': 'cancelled'}
    request, = client.request('desktop_conversation_history', user='owner', include_private_cards=True)['messages']
    assert request['id'] == key and request['failure_code'] == 'cancelled'
    assert history_ids(history) == ['inbound:' + key]
    for options in ({}, {'include_triage': True}):
        assert client.request('experimental_owner_recovery_list', **options)['items'] == []
    assert persisted() == before
    fresh = client.request('experimental_owner_ingress', prompt='Make a list of picnic supplies.')['message_id']
    assert fresh != key
    ready(client, fresh)
    reply = client.request(TAKE, message_id=fresh)
    receipt = client.request(ACK, message_id=fresh, acknowledgement_token=reply['acknowledgement_token'])
    assert receipt['status'] == 'client_acknowledged'
    assert provider.calls == 2
    assert history_ids(history) == ['inbound:' + key, 'inbound:' + fresh, 'outbound:owner:' + fresh]
    assert client.request('experimental_owner_status', message_id=key) == status
    assert persisted() == before


@pytest.mark.parametrize('fault', ['running', 'actor', 'task_id', 'blocker', 'inflight', 'pickup',
                                   'ready', 'pending_action', 'bash', 'budget', 'history', 'authority',
                                   'outbound', 'unresolved_write'])
def test_s5b_missing_or_conflicting_evidence_keeps_uncertainty(interrupted, fault):
    key, queue, history, client, provider = interrupted
    if fault == 'outbound':
        history.record(owner_user_id='owner', role='assistant', source='desktop',
                       source_message_id='outbound:owner:' + key, content='Earlier answer')
    original_history = history_ids(history)
    with queue._connect() as conn:
        raw = json.loads(conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?',
                                      (key,)).fetchone()[0])
        metadata = raw['metadata']
        checkpoint = metadata['single_loop_checkpoint']
        state = checkpoint['state']
        if fault == 'running':
            state.update(status='running', blocker='')
        elif fault in ('actor', 'task_id', 'blocker', 'inflight'):
            state[fault] = 'different'
        elif fault == 'pickup':
            metadata['owner_read_desktop_pickup_started'] = {'status': 'started_unconfirmed'}
        elif fault == 'ready':
            metadata['owner_read_ready_handoff'] = {}
        elif fault == 'pending_action':
            metadata['owner_read_pending_action'] = {'kind': 'tool'}
        elif fault == 'bash':
            metadata['owner_bash_return_unreconciled'] = True
        elif fault == 'budget':
            checkpoint['budget'] = {}
        elif fault == 'unresolved_write':
            from alphonse.agent_v2.core.intelligence.simple_loop.owner_mcp_effect_fence import _install
            _install(conn)
            conn.execute('''INSERT INTO v2_owner_mcp_effect_fences
                (reservation_id, owner_id, server_id, endpoint_sha256, message_id, arguments_sha256)
                VALUES ('test', 'owner', 'fixture', 'test', ?, 'test')''', (key,))
        elif fault == 'history':
            conn.execute('UPDATE v2_trusted_owner_ingress SET history_event_id=? WHERE message_id=?', ('different', key))
        elif fault == 'authority':
            conn.execute("UPDATE v2_users SET is_active=0 WHERE user_id='owner'")
        conn.execute('UPDATE v2_task_checkpoints SET task_state_json=? WHERE task_id=?', (json.dumps(raw), key))
    assert client.request('experimental_owner_status', message_id=key) == {'status': 'unavailable'}
    if fault in ('actor', 'task_id', 'budget', 'history'):
        with pytest.raises(RuntimeError, match='owner_work_log_unavailable'):
            client.request('experimental_owner_work_log', message_id=key)
    if fault in ('blocker', 'inflight', 'pickup', 'ready', 'pending_action', 'bash', 'outbound', 'unresolved_write'):
        log = client.request('experimental_owner_work_log', message_id=key)
        assert log['status'] == 'interrupted'
    if fault != 'authority':
        messages = client.request('desktop_conversation_history', user='owner', include_private_cards=True)['messages']
        assert all(message.get('failure_code') != 'cancelled' for message in messages)
        item, = client.request('experimental_owner_recovery_list')['items']
        assert item['status'] == ('started_unconfirmed' if fault == 'pickup' else 'unavailable')
    assert provider.calls == 1
    assert history_ids(history) == original_history


@pytest.mark.parametrize('interrupted', ['older_ready'], indirect=True)
def test_cancelled_lease_does_not_use_an_older_answers_recovery_slot(interrupted, monkeypatch):
    from alphonse.agent_v2.core.intelligence.simple_loop import owner_recovery_triage

    key, _, history, client, provider = interrupted
    first, second = history_ids(history)
    assert second == 'inbound:' + key
    monkeypatch.setattr(owner_recovery_triage, '_UNREVIEWED_SOURCE_LIMIT', 1)
    item, = client.request('experimental_owner_recovery_list')['items']
    assert item['status'] == 'ready' and 'inbound:' + item['message_id'] == first
    assert provider.calls == 2
