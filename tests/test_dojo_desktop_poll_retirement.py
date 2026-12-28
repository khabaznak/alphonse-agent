"""S5b. Real local IPC and disposable SQLite, with no model or provider."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from threading import Barrier, Event
import time

import pytest

from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.intelligence.task_state import TaskState
from alphonse.agent_v2.core.io import outbox
from alphonse.agent_v2.core.io.channels import ChannelAddress
from alphonse.agent_v2.core.questions import SQLiteQuestionStore
from alphonse.agent_v2.daemon import V2Daemon
from alphonse.agent_v2.ipc import V2DaemonClient, V2DaemonServer, _read_line
from alphonse.agent_v2.runtime import build_runtime_host
from alphonse.agent_v2.users import V2UserStore
from test_dojo_conversation_views import desktop as owner_desktop
from test_dojo_desktop_views import notice, snapshot, watch
from test_owner_followups import held


@pytest.fixture
def home(tmp_path):
    db = tmp_path / 'household.sqlite'
    owner = V2UserStore(db).onboard(display_name='Jo', users_root=tmp_path / 'users').user_id
    with TemporaryDirectory(dir='/tmp') as folder:
        yield db, owner, Path(folder) / 'ipc'


@contextmanager
def generic(home, generation):
    db, owner, path = home
    runtime = build_runtime_host(
        user=owner, user_store=V2UserStore(db), outbox=outbox.SQLiteOutboundStore(db),
        conversation_store=SQLiteConversationStore(db), question_store=SQLiteQuestionStore(db),
    )
    server = V2DaemonServer(V2Daemon(runtime, daemon_id=generation), path)
    server.start()
    try:
        client = V2DaemonClient(path)
        assert client.request('ping', watch='session') == client.ping()
        yield server, client
    finally:
        server.stop()
        assert server.wait_quiescent(3)


def enqueue(store, owner):
    address = ChannelAddress('desktop', 'desktop', owner, alphonse_user_id=owner)
    return store.enqueue(address=address, message='The folding chairs are ready.').outbox_message_id


def poll(client, owner, client_id='desk', **params):
    return client.request('desktop_poll', user=owner, client_id=client_id,
                          client_capabilities={'deferredWidgetContext': True}, **params)


def ack(client, key, attempt, client_id='desk'):
    return client.request('desktop_ack_delivery', client_id=client_id,
                          outbox_message_id=key, attempt_count=attempt)['acknowledged']


def interrupt_ack(monkeypatch, server, client, key, after_commit):
    dropped = []

    def drop_request(connection):
        with connection:
            dropped.append(json.loads(_read_line(connection))['method'])

    send = socket.socket.sendall

    def drop_response(connection, data, *args):
        if connection.getsockname() == str(client.socket_path):
            dropped.append(json.loads(data)['result'])
            return
        send(connection, data, *args)

    with monkeypatch.context() as patch:
        if after_commit:
            patch.setattr(socket.socket, 'sendall', drop_response)
        else:
            patch.setattr(server, '_handle', drop_request)
        with pytest.raises(json.JSONDecodeError) as lost:
            ack(client, key, 1)
        assert lost.value.doc == ''
    assert dropped == ([{'acknowledged': True}] if after_commit else ['desktop_ack_delivery'])


@pytest.mark.parametrize('after_commit', [False, True], ids=['request-lost', 'reply-lost'])
def test_s5b_generic_delivery_reconnect(home, monkeypatch, after_commit):
    db, owner, _ = home
    store = outbox.SQLiteOutboundStore(db)
    key = enqueue(store, owner)
    effects = []
    delivered = V2Daemon._on_outbox_delivered

    def observe(daemon, item):
        delivered(daemon, item)
        effects.append((item.outbox_message_id, item.attempt_count))

    monkeypatch.setattr(V2Daemon, '_on_outbox_delivered', observe)
    with generic(home, 'first') as (server, client):
        first, = poll(client, owner)['deliveries']
        assert (first['outbox_message_id'], first['attempt_count']) == (key, 1)
        assert not poll(client, owner, 'other')['deliveries']
        interrupt_ack(monkeypatch, server, client, key, after_commit)

    assert store.get(key).status == ('delivered' if after_commit else 'claimed')
    with generic(home, 'second') as (_, client):
        recovered = poll(client, owner, daemon_id='first')
        assert recovered['daemon_changed'] and recovered['deliveries'] == []
        # Advance only the outbox clock past the actual lease, including on the committed path.
        expired = datetime.fromisoformat(first['lease_expires_at']) + timedelta(seconds=1)
        monkeypatch.setattr(outbox, '_now', lambda: expired)
        retry = poll(client, owner)['deliveries']
        if after_commit:
            assert retry == []
        else:
            second, = retry
            assert (second['outbox_message_id'], second['attempt_count']) == (key, 2)
            assert not ack(client, key, 1)
            assert not ack(client, key, 2, 'other')
            assert effects == [] and store.get(key).status == 'claimed'
            assert ack(client, key, 2)
        attempt = 1 if after_commit else 2
        assert not ack(client, key, attempt)
        assert not poll(client, owner, 'other')['deliveries']
        assert effects == [(key, attempt)]
        assert store.get(key).status == 'delivered'


def test_s5b_owner_session_and_fallback_never_lease_generic_delivery(owner_desktop, monkeypatch):
    store = owner_desktop.daemon.runtime.outbox
    key = enqueue(store, owner_desktop.owner)
    with watch(owner_desktop, 'session', {}) as reader:
        current = snapshot(owner_desktop, notice(reader, 'ready'), 'session', {})
        assert 'deliveries' not in current and key not in str(current)
        assert store.get(key).attempt_count == 0
    monkeypatch.setenv('ALPHONSE_V2_SESSION_WATCH', '0')
    assert owner_desktop.client.request('ping', watch='session') == owner_desktop.client.ping()
    assert not poll(owner_desktop.client, owner_desktop.owner, include_owner_readback=True,
                    include_owner_waiting=True)['deliveries']
    with pytest.raises(RuntimeError, match='owner_only_operation_unavailable'):
        ack(owner_desktop.client, key, 1)
    item = store.get(key)
    assert (item.status, item.attempt_count) == ('pending', 0)


def test_s5b_cancel_while_widget_requests_stalled(home, monkeypatch):
    db, owner, _ = home
    store = SQLiteQuestionStore(db)
    question = store.create_question(
        task=TaskState(task_id='party', user=owner, goal='Arrange seating'),
        question='Do we need more chairs?')
    with generic(home, 'busy') as (server, client):
        pending, = poll(client, owner)['questions']
        assert pending['question_id'] == question.question_id
        widgets = server.daemon.desktop_widget_context
        entered, release = Barrier(5, timeout=5), Event()

        def stalled(*args):
            entered.wait()
            assert release.wait(5)
            return widgets(*args)

        monkeypatch.setattr(server.daemon, 'desktop_widget_context', stalled)
        with ThreadPoolExecutor(max_workers=4) as workers:
            calls = [workers.submit(client.request, 'desktop_widget_context', user=owner, widget_ids=[])
                     for _ in range(4)]
            try:
                entered.wait()
                start = time.monotonic()
                assert client.cancel_question(question.question_id, user=owner) == {'cancelled': True}
                print(f'S5b cancellation with four stalled reads: {(time.monotonic()-start)*1000:.1f} ms')
                assert store.get_question(question.question_id).status == 'cancelled'
                assert not any(call.done() for call in calls)
            finally:
                release.set()
            assert all('widget_context' in call.result() for call in calls)
        assert not poll(client, owner)['questions']
        assert server.daemon.runtime.queue.size() == 0
