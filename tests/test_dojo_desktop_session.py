"""Phase 4. Owner session observation on real IPC, disposable SQLite, scripted calendar and model."""
import json
from datetime import datetime, timedelta, timezone
from threading import Event
import time
from types import SimpleNamespace

import pytest

from alphonse.agent_v2 import reminder_watch
from alphonse.agent_v2.core.inference.models import InferenceResult
from alphonse.agent_v2.evaluation.dojo_held_followups import PausedProvider
from alphonse.agent_v2.ipc import V2DaemonServer
from test_desktop_owner_views import held, service
from test_dojo_conversation_delivery import ACK, TAKE, history_ids, ready, subscribed
from test_dojo_conversation_views import desktop
from test_dojo_desktop_views import notice, snapshot, watch
from test_dojo_reminder_watch import read, subscribe
from test_owner_calendar import GOAL, PAGE, TITLE, ScriptedProvider, Wire, calendar_worker, connect_calendar, f


def test_session_idle_wake_and_rollback(desktop, monkeypatch):
    projections = []
    original = reminder_watch.workspace_snapshot

    def observed(*args):
        projections.append(args[3])
        return original(*args)

    monkeypatch.setattr(reminder_watch, 'workspace_snapshot', observed)
    monkeypatch.setattr(reminder_watch, '_HEARTBEAT', .2)
    with watch(desktop, 'session', {}) as reader:
        first = notice(reader, 'ready')
        baseline = snapshot(desktop, first, 'session', {})
        assert baseline == dict(daemon_id='fixture', active_owner_waiting_message_id=None,
                                active_owner_readback_message_id=None, delivery_revision=0,
                                mascot=dict(task_id='', ready=False, appearance=None))
        desktop.daemon._desktop_delivery_changed('different')
        for _ in range(3):
            assert notice(reader, 'heartbeat')['revision'] == first['revision']
        assert projections == ['session', 'session']  # one initial comparison, one explicit read
        desktop.daemon._desktop_delivery_changed(desktop.owner)
        current = snapshot(desktop, notice(reader, 'changed'), 'session', {})
        assert current == dict(baseline, delivery_revision=1)
        monkeypatch.setenv('ALPHONSE_V2_SESSION_WATCH', '0')
        assert json.loads(reader.readline()) == {'kind': 'denied'}
        with pytest.raises(RuntimeError):
            snapshot(desktop, first, 'session', {})
    assert desktop.client.request('ping', watch='session') == desktop.client.ping()
    assert desktop.client.request('ping', watch='activity')['view_watch'] == 1


def test_session_authorization_and_restart(desktop):
    for scope, user in [({}, 'different'), ({'message_id': desktop.active}, desktop.owner)]:
        with watch(desktop, 'session', scope, user) as reader:
            assert json.loads(reader.readline()) == {'kind': 'denied'}
    with watch(desktop, 'session', {}) as reader:
        first = notice(reader, 'ready')
        desktop.server.stop()
        assert reader.readline() == b''
    assert desktop.server.wait_quiescent(3)
    daemon = service(desktop.daemon.runtime.queue)
    daemon.daemon_id = 'replacement'
    server = V2DaemonServer(daemon, desktop.client.socket_path, experimental_owner_ingress=True)
    server.start()
    try:
        with watch(desktop, 'session', {}) as reader:
            fresh = notice(reader, 'ready')
            assert fresh['generation'] != first['generation']
            with pytest.raises(RuntimeError):
                snapshot(desktop, first, 'session', {})
            assert snapshot(desktop, fresh, 'session', {})['daemon_id'] == 'replacement'
            with daemon.runtime.queue._connect() as conn:
                conn.execute('UPDATE v2_users SET is_active=0 WHERE user_id=?', (desktop.owner,))
            assert json.loads(reader.readline()) == {'kind': 'denied'}
            with pytest.raises(RuntimeError):
                snapshot(desktop, fresh, 'session', {})
        server.experimental_owner_ingress = False
        assert desktop.client.request('ping', watch='session') == desktop.client.ping()
    finally:
        server.stop()
        assert server.wait_quiescent(3)


def test_session_wait_and_ready_do_not_collect_delivery(f, tmp_path, monkeypatch):
    connect_calendar(f)
    entered, release = Event(), Event()
    wire = Wire(PAGE)

    def hold():
        entered.set()
        assert release.wait(10)

    wire.after = hold
    with calendar_worker(f, tmp_path, wire, ScriptedProvider(), socket=True) as (daemon, queue, history, client):
        with monkeypatch.context() as patch, subscribed(client, 'session') as (initial, changed):
            forbidden = []
            for method in ('poll_desktop', 'owner_message_status', 'take_owner_desktop_draft',
                           'acknowledge_owner_desktop_draft', '_restore_owner_ready'):
                patch.setattr(daemon, method, lambda *args, name=method, **kwargs: forbidden.append(name))
            try:
                key = client.request('experimental_owner_ingress', prompt=GOAL)['message_id']
                assert entered.wait(5)
                waiting = changed()
                assert waiting['active_owner_waiting_message_id'] == key
                assert waiting['mascot']['task_id'] == key
                assert waiting['delivery_revision'] > initial['delivery_revision']
            finally:
                release.set()
            start = time.monotonic()
            for _ in range(10):
                done = changed()
                if not done['mascot']['task_id'] and daemon._owner_statuses[key] == 'ready':
                    break
            elapsed = time.monotonic() - start
            assert elapsed < 5
            assert not done['mascot']['task_id'] and done['active_owner_waiting_message_id'] is None
            assert TITLE not in str(done)
            assert not forbidden
            assert daemon._owner_statuses[key] == 'ready'
            assert history_ids(history) == ['inbound:' + key]
            print(f'calendar release to observed completion {elapsed * 1000:.1f} ms')
        reply = client.request(TAKE, message_id=key)
        assert TITLE in reply['message']
        result = client.request(ACK, message_id=key, acknowledgement_token=reply['acknowledgement_token'])
        assert result['status'] == 'client_acknowledged'
        assert history_ids(history) == ['inbound:' + key, 'outbound:owner:' + key]
        assert len(wire.calls) == 1


def test_session_failure_wakes_only_tracked_commands(f, tmp_path):
    provider = PausedProvider(fail=True)
    with calendar_worker(f, tmp_path, Wire(), provider, socket=True) as (_, _, history, client):
        with subscribed(client, 'session') as (initial, changed):
            try:
                key = client.request('experimental_owner_ingress', prompt='Plan a simple shopping list.')['message_id']
                assert provider.entered.wait(5)
                running = changed()
                assert running['mascot']['task_id'] == key
                assert running['delivery_revision'] > initial['delivery_revision']
            finally:
                provider.release.set()
            for _ in range(10):
                stopped = changed()
                if stopped['delivery_revision'] > running['delivery_revision']:
                    break
            assert stopped['delivery_revision'] > running['delivery_revision']
            assert stopped['mascot'] == initial['mascot']
            assert key not in str(stopped) and 'failure' not in str(stopped)
            assert client.request('experimental_owner_status', message_id=key)['status'] == 'failed'
            assert history_ids(history) == ['inbound:' + key]


@pytest.mark.parametrize('expire_claim', [False, True])
def test_s5b_restart_with_work_reminder_and_unanswered_question(f, tmp_path, expire_claim):
    class Shopping(PausedProvider):
        def generate_json(self, request):
            if not self.calls and not request.metadata.get('owner_reasoning_review'):
                self.calls += 1
                choice = dict(kind='question', tool_id=None, arguments=None, text='Which apples?')
                return InferenceResult(json_value=choice, raw_response=json.dumps(choice),
                                       usage={'input_tokens': 100, 'output_tokens': 20})
            return super().generate_json(request)

    def present(client, key):
        draft = client.request(TAKE, message_id=key)
        receipt = client.request(ACK, message_id=key, acknowledgement_token=draft['acknowledgement_token'])
        assert receipt['status'] == 'client_acknowledged'

    def reconnect(client, daemon_id, active):
        home = SimpleNamespace(client=client, owner='owner', path=str(client.socket_path) + '.watch')
        with watch(home, 'session', {}) as session, watch(home, 'questions', {}) as questions, subscribe(home) as reminders:
            frame = notice(session, 'ready')
            state = snapshot(home, frame, 'session', {})
            assert state['daemon_id'] == daemon_id and state['mascot']['task_id'] == active
            question, = snapshot(home, notice(questions, 'ready'), 'questions', {})['questions']
            assert question['message_id'] == apples and question['waiting_for_reply']
            item, = read(home, notice(reminders, 'ready'))['items']
            assert item['id'] == reminder
            return frame['generation']

    def claim(queue):
        with queue._connect() as conn:
            return tuple(conn.execute('''SELECT claim_generation,lease_owner,lease_expires_at FROM v2_inbound_messages
                WHERE message_id=?''', (shopping,)).fetchone())

    provider = Shopping()
    with calendar_worker(f, tmp_path, Wire(), provider, socket=True, daemon_id='before') as (daemon, queue, _, client):
        reminder = client.request('owner_reminder_create', message='Pack lunch', request_id='b' * 32,
                                  due_at=(datetime.now(timezone.utc) + timedelta(hours=1)).isoformat())['id']
        apples = client.request('experimental_owner_ingress', prompt='Help me choose apples.')['message_id']
        ready(client, apples)
        present(client, apples)
        shopping = client.request('experimental_owner_ingress', prompt='Plan a simple shopping list.')['message_id']
        try:
            assert provider.entered.wait(5)
            first = reconnect(client, 'before', shopping)
            daemon.ipc.stop()
            assert daemon.ipc.wait_quiescent(3)
            daemon.ipc.start()
            resumed = reconnect(client, 'before', shopping)
            assert resumed != first
        finally:
            provider.release.set()
        ready(client, shopping)
        original = claim(queue)
    # Stop with an uncollected answer. Advance only the daemon's claim clock
    # so a status command would have to rebind the old worker's expired lease.
    with calendar_worker(f, tmp_path, Wire(), provider, socket=True, daemon_id='after') as (daemon, queue, history, client):
        if expire_claim:
            expired = datetime.fromisoformat(original[2]) + timedelta(seconds=1)
            daemon._owner_claim_clock = lambda: expired
        assert reconnect(client, 'after', '') not in (first, resumed)
        assert claim(queue) == original and not daemon._owner_checkpoints
        ready(client, shopping)
        current = claim(queue)
        if expire_claim:
            assert current[0] != original[0] and current[1] == 'after'
        else:
            assert current == original
        present(client, shopping)
        assert provider.calls == 2
        assert history_ids(history) == ['inbound:' + apples, 'outbound:owner:' + apples,
                                        'inbound:' + shopping, 'outbound:owner:' + shopping]
        assert queue.size() == 0
