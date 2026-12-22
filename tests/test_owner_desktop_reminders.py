"""New owner Desktop reminders use disposable databases and a real local IPC socket."""
import os
import socket
import tempfile
import threading
from datetime import datetime, timedelta, timezone

import pytest

from alphonse.agent_v2.owner_desktop_reminders import OwnerDesktopReminders
from alphonse.agent_v2.users import V2UserStore


def _fixture(tmp_path):
    path = str(tmp_path / 'fixture.sqlite')
    users = V2UserStore(path)
    owner = users.onboard(display_name='Fixture owner', users_root=tmp_path / 'users')
    return path, owner.user_id, OwnerDesktopReminders(path)


def test_reminder_atomic_offer_ack_and_restart_uncertainty(tmp_path):
    path, owner, reminders = _fixture(tmp_path)
    now = datetime.now(timezone.utc)
    due = now + timedelta(minutes=1)
    created = reminders.create(owner, 'Fixture reminder', due.isoformat(), 'a' * 32, now=now)
    assert reminders.create(owner, 'Fixture reminder', due.isoformat(), 'a' * 32, now=due) == created
    with pytest.raises(ValueError, match='conflict'):
        reminders.create(owner, 'Changed reminder', due.isoformat(), 'a' * 32, now=now)
    assert reminders.take_due(owner, now=now) == {'reminder': None}
    results = []
    threads = [threading.Thread(target=lambda: results.append(reminders.take_due(owner, now=due))) for _ in range(2)]
    for thread in threads: thread.start()
    for thread in threads: thread.join()
    offered = [item['reminder'] for item in results if item['reminder'] is not None]
    assert len(offered) == 1
    reminder = offered[0]
    restored = OwnerDesktopReminders(path)
    assert restored.take_due(owner, now=due) == {'reminder': None}
    assert restored.list_open(owner)[0]['state'] == 'offered'
    with pytest.raises(ValueError): restored.acknowledge(owner, reminder['id'], '0' * 64)
    with pytest.raises(ValueError): restored.cancel(owner, reminder['id'])
    assert restored.acknowledge(owner, reminder['id'], reminder['acknowledgement_token']) == {'status': 'client_acknowledged'}
    assert restored.acknowledge(owner, reminder['id'], reminder['acknowledgement_token']) == {'status': 'client_acknowledged'}
    assert restored.list_open(owner) == []


def test_reminder_owner_and_cancellation_are_enforced(tmp_path):
    _, owner, reminders = _fixture(tmp_path)
    now = datetime.now(timezone.utc)
    due = (now + timedelta(minutes=1)).isoformat()
    with pytest.raises(PermissionError): reminders.create('other', 'private', due, 'a' * 32, now=now)
    record = reminders.create(owner, 'Fixture', due, 'b' * 32, now=now)
    with pytest.raises(PermissionError): reminders.take_due('other', now=now + timedelta(minutes=2))
    with pytest.raises(PermissionError): reminders.cancel('other', record['id'])
    assert reminders.cancel(owner, record['id']) == {'status': 'cancelled'}
    assert reminders.create(owner, 'Fixture', due, 'b' * 32, now=now + timedelta(minutes=2))['state'] == 'cancelled'
    assert reminders.take_due(owner, now=now + timedelta(minutes=2)) == {'reminder': None}
    with pytest.raises(ValueError): reminders.create(owner, 'past', now.isoformat(), 'c' * 32, now=now)
    recovery = reminders.create(owner, 'Recover fixture', due, 'e' * 32, now=now)
    assert reminders.take_due(owner, now=now + timedelta(minutes=2))['reminder']['id'] == recovery['id']
    with pytest.raises(PermissionError): reminders.resolve_unconfirmed('other', recovery['id'])
    assert reminders.list_open(owner)[0]['state'] == 'offered'
    assert reminders.resolve_unconfirmed(owner, recovery['id']) == {'status': 'owner_resolved'}
    assert reminders.take_due(owner, now=now + timedelta(minutes=2)) == {'reminder': None}
    assert reminders.list_open(owner) == []


def test_page_after_restart_keeps_all_ids_with_equal_due_times(tmp_path):
    path, owner, store = _fixture(tmp_path)
    now = datetime.now(timezone.utc)
    due = (now + timedelta(minutes=1)).isoformat()
    ids = sorted(store.create(owner, f'Example {i}', due, f'{i:032x}', now=now)['id'] for i in range(101))
    restored = OwnerDesktopReminders(path)
    assert [r['id'] for r in restored.list_open(owner)] == ids
    page = restored.list_page(owner)
    assert [r['id'] for r in page['reminders']] == ids[:100]
    assert page['next_cursor'] == {'due_at': due, 'id': ids[99]}
    with pytest.raises(PermissionError):
        restored.list_page('other', page['next_cursor'])
    # Removing the previous page boundary cannot shift an unseen item off the next page.
    restored.cancel(owner, ids[99])
    tail = restored.list_page(owner, page['next_cursor'])
    assert tail['next_cursor'] is None
    assert [r['id'] for r in tail['reminders']] == ids[100:]
    restored.cancel(owner, tail['reminders'][0]['id'])
    assert [r['id'] for r in restored.list_open(owner)] == ids[:99]


def test_legacy_reminder_migration_preserves_offers_and_allows_distinct_receipts(tmp_path):
    import hashlib
    import sqlite3
    from alphonse.agent_v2.owner_desktop_reminders import _CREATE_REMINDERS

    path = tmp_path / 'legacy.sqlite'
    owner = V2UserStore(path).onboard(display_name='Synthetic owner', users_root=tmp_path / 'users').user_id
    now = datetime.now(timezone.utc)
    request = 'a' * 32
    token = 'b' * 64
    with sqlite3.connect(path) as conn:
        conn.execute(_CREATE_REMINDERS.replace('UNIQUE(owner_id, request_id, message, due_at)',
                                               'UNIQUE(owner_id, request_id)'))
        conn.execute('''INSERT INTO owner_desktop_reminders
            (id,owner_id,request_id,message,due_at,state,token_hash,created_at,offered_at)
            VALUES (?,?,?,?,?,'offered',?,?,?)''', ('existing', owner, request, 'Earlier reminder',
            now.isoformat(), hashlib.sha256(token.encode()).hexdigest(), now.isoformat(), now.isoformat()))

    store = OwnerDesktopReminders(path)
    assert store.acknowledge(owner, 'existing', token) == {'status': 'client_acknowledged'}
    due = (now + timedelta(hours=1)).isoformat()
    with sqlite3.connect(path) as conn:
        conn.execute('BEGIN IMMEDIATE')
        first = store.create_locked(conn, owner, 'Second reminder', due, request, now=now, multiple=True)
        repeat = store.create_locked(conn, owner, 'Second reminder', due, request, now=now, multiple=True)
        third = store.create_locked(conn, owner, 'Separate reminder at the same time', due, request,
                                    now=now, multiple=True)
    assert repeat == first and first['id'] != third['id']
    assert {row['id'] for row in store.list_open(owner)} == {first['id'], third['id']}
    with pytest.raises(ValueError, match='multiple_effects'):
        store.lookup(owner, request)


def test_socket_authenticates_owner_and_rejects_forged_actor(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
    from alphonse.agent_v2.ipc import V2DaemonServer

    path, owner, reminders = _fixture(tmp_path)
    users = V2UserStore(path)
    # Older single-user installations may retain the owner role while still
    # identifying the same canonical administrator in user settings.
    users.update_user(owner, role='owner')
    users.create_user(display_name='Other owner-like role', user_id='other-owner', role='owner')
    with pytest.raises(PermissionError):
        reminders.create('other-owner', 'Private', (datetime.now(timezone.utc) + timedelta(minutes=1)).isoformat(), '9' * 32)
    queue = SQLiteMessageQueue(path, experimental_claim_fencing=True)
    daemon = SimpleNamespace(experimental_owner_only=True, runtime=SimpleNamespace(user_store=users, queue=queue))
    socket_dir = tempfile.TemporaryDirectory(prefix='owner-reminder-', dir='/tmp')
    server = V2DaemonServer(daemon, os.path.join(socket_dir.name, 's'), experimental_owner_ingress=True)
    server.start()
    def request(method, params):
        with socket.socket(socket.AF_UNIX) as sock:
            sock.connect(str(server.socket_path))
            sock.sendall((json.dumps({'version': 1, 'request_id': 'fixture', 'method': method, 'params': params}) + '\n').encode())
            data = b''
            while b'\n' not in data:
                data += sock.recv(65536)
            return json.loads(data.split(b'\n')[0])
    try:
        due = (datetime.now(timezone.utc) + timedelta(minutes=1)).isoformat()
        payload = {'message': 'Socket fixture', 'due_at': due, 'request_id': 'd' * 32}
        assert request('owner_reminder_create', {**payload, 'user': 'other'})['ok'] is False
        assert request('owner_reminder_create', payload)['ok'] is True
        assert request('owner_reminder_lookup', {'request_id': payload['request_id'], 'user': 'other'})['ok'] is False
        lookup = request('owner_reminder_lookup', {'request_id': payload['request_id']})
        assert lookup['ok'] is True and lookup['result']['reminder']['message'] == payload['message']
        listed = request('owner_reminder_list', {})
        assert listed['ok'] is True and len(listed['result']['reminders']) == 1
        cursor = {'due_at': due, 'id': listed['result']['reminders'][0]['id']}
        assert request('owner_reminder_list', {'cursor': cursor})['result'] == {'reminders': [], 'next_cursor': None}
        for invalid in ({'cursor': {**cursor, 'owner': 'forged'}}, {'cursor': cursor, 'owner': 'forged'},
                        {'cursor': {'due_at': due}}, {'cursor': {**cursor, 'id': 1}}, {'cursor': True}):
            assert request('owner_reminder_list', invalid)['ok'] is False
        assert request('owner_reminder_cancel', {'id': listed['result']['reminders'][0]['id']})['ok'] is True
        historical_now = datetime.now(timezone.utc) - timedelta(minutes=2)
        due = historical_now + timedelta(minutes=1)
        due_row = reminders.create(owner, 'Due fixture', due.isoformat(), 'f' * 32, now=historical_now)
        offered = request('owner_reminder_take', {})
        assert offered['ok'] and offered['result']['reminder']['id'] == due_row['id']
        # A lost response or restarted UI sees an uncertain offer and never
        # receives it again automatically; explicit owner review clears it.
        assert request('owner_reminder_take', {})['result']['reminder'] is None
        assert request('owner_reminder_list', {})['result']['reminders'][0]['state'] == 'offered'
        assert request('owner_reminder_resolve', {'id': due_row['id'], 'user': 'other'})['ok'] is False
        assert request('owner_reminder_resolve', {'id': due_row['id']})['result']['status'] == 'owner_resolved'
        assert request('owner_reminder_list', {})['result']['reminders'] == []
        data = dict(message='Wake up', local_time='07:00', weekdays=[0, 2, 4], request_id='1' * 32)
        assert not request('owner_reminder_series_create', {**data, 'user': 'forged'})['ok']
        series = request('owner_reminder_series_create', data)['result']
        assert request('owner_reminder_series_create', data)['result'] == series
        [row] = request('owner_reminder_list', {})['result']['reminders']
        assert row['series_id'] == series['series_id'] and row['weekdays'] == [0, 2, 4]
        pause = dict(id=row['id'], action='pause', values={}, request_id='2' * 32)
        assert not request('owner_reminder_control', {**pause, 'owner': 'forged'})['ok']
        assert request('owner_reminder_control', pause)['result']['status'] == 'updated'
        assert request('owner_reminder_list', {})['result']['reminders'][0]['paused']
        monthly = dict(local_time='09:30', month_day=31)
        preview = request('owner_reminder_monthly_preview', {**monthly, 'id': None})['result']
        params = {**monthly, 'message': 'Statement', 'weekdays': [], 'request_id': '3' * 32}
        assert not request('owner_reminder_series_create', params)['ok']
        assert not request('owner_reminder_series_create', {**params, 'preview': {}, 'channel': 'telegram'})['ok']
        saved = request('owner_reminder_series_create', {**params, 'preview': preview})['result']
        assert saved['due_at'] == preview['due_at']
        new = dict(local_time='10:30', month_day=-1)
        preview = request('owner_reminder_monthly_preview', {**new, 'id': saved['id']})['result']
        edit = dict(id=saved['id'], action='edit_series', request_id='4' * 32,
                    values={**new, 'message': 'Statement', 'weekdays': [], 'preview': preview})
        assert request('owner_reminder_control', edit)['ok']
        [row] = [r for r in request('owner_reminder_list', {})['result']['reminders'] if not r['paused']]
        assert row['due_at'] == preview['due_at'] and row['month_day'] == -1
    finally:
        server.stop()
        socket_dir.cleanup()
