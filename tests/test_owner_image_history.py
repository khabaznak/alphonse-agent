"""Disposable owner images survive inbox completion only with their private event."""
import base64
import json
import time

import pytest

from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_ingress import _allowed, enqueue_telegram_owner
from alphonse.agent_v2 import owner_image_history as history
from alphonse.agent_v2.integrations.credentials import CredentialVault, CredentialError
from alphonse.agent_v2.owner_image_history import image_descriptors, image_permissions, read_image
from test_owner_media import attachment, enqueue
from test_owner_telegram_media import JPEG, OGG, media_update
from test_owner_telegram_poller import setup


@pytest.fixture(autouse=True)
def fake_vault(monkeypatch):
    class MemoryBackend:
        def __init__(self):
            self.values = {}

        def put(self, ref, value):
            self.values[ref] = value

        def get(self, ref):
            return self.values[ref]

        def delete(self, ref):
            self.values.pop(ref, None)

    backend = MemoryBackend()
    monkeypatch.setattr(history, 'configured_backend', lambda: backend)
    monkeypatch.setattr(history, 'CredentialVault', lambda: CredentialVault(backend))
    return backend


def consent(queue, owner, enabled=True):
    token = image_permissions(queue.db_path, owner)['chats'][0]['address_id']
    return image_permissions(queue.db_path, owner, address_id=token, enabled=enabled)


def images(queue):
    with queue._connect() as conn:
        binding = dict(_allowed(conn, 'telegram-test', '123', '123'))
    consent(queue, binding['user_id'])
    photo = attachment('sample.jpg', JPEG, 'image/jpeg')
    enqueue(queue, [attachment(), photo, attachment('clip.ogg', OGG, 'audio/ogg')])
    update = media_update(photo=[{'file_id': 'media'}], caption='Synthetic')
    update['message']['date'] = int(time.time()) + 1
    mid = enqueue_telegram_owner(queue, integration_id='telegram-test', update=update,
                                 expected_owner=binding, attachment=photo)
    assert mid == enqueue_telegram_owner(queue, integration_id='telegram-test', update=update,
                                          expected_owner=binding, attachment=photo)
    with queue._connect() as conn:
        conn.execute('DELETE FROM v2_inbound_messages')
        assert not conn.execute('SELECT 1 FROM v2_owner_media').fetchone()
        rows = conn.execute('SELECT event_id FROM v2_conversation_events ORDER BY sequence').fetchall()
        assert conn.execute('SELECT count(*) FROM v2_owner_history_images').fetchone()[0] == 2
    return binding['user_id'], rows[0][0], rows[1][0]


def test_images_survive_queue_until_event_deletion(tmp_path):
    queue = setup(tmp_path)
    owner, local, telegram = images(queue)
    with queue._connect() as conn:
        result = image_descriptors(conn, owner, [local, telegram])
        assert result == {eid: [{'position': pos, 'name': 'sample.jpg', 'mime_type': 'image/jpeg',
                                 'available': True}] for eid, pos in ((local, 1), (telegram, 0))}
        assert not image_descriptors(conn, 'other', [local, telegram])
        # Exercise the public deletion path after reconciling the queue copies.
        conn.execute('CREATE TABLE IF NOT EXISTS v2_task_checkpoints(task_id TEXT,owner_id TEXT,task_state_json TEXT)')
    for eid, pos in [(local, 1), (telegram, 0)]:
        assert read_image(queue.db_path, owner, eid, pos) == {
            'mime_type': 'image/jpeg', 'data_base64': base64.b64encode(JPEG).decode()}
        for wrong_owner, wrong_pos in [(owner, False), ('other', pos), (owner, 1 - pos)]:
            with pytest.raises(PermissionError):
                read_image(queue.db_path, wrong_owner, eid, wrong_pos)
        store = SQLiteConversationStore(queue.db_path)
        assert store.delete(event_id=eid, owner_user_id=owner)
        with queue._connect() as conn:
            assert not conn.execute('SELECT 1 FROM v2_owner_history_images WHERE event_id=?', (eid,)).fetchone()
        with pytest.raises(PermissionError):
            read_image(queue.db_path, owner, eid, pos)


@pytest.mark.parametrize('sql', [
    'UPDATE v2_user_addresses SET is_active=0',
    "UPDATE v2_integrations SET config_json='{\"allowed_chat_ids\":[45]}'",
    'UPDATE v2_integrations SET enabled=0',
    'UPDATE v2_integrations SET credential_generation=2',
    "UPDATE v2_owner_telegram_ingress SET history_event_id='other'",
    "UPDATE v2_conversation_events SET visibility='shared' WHERE source='telegram'",
])
def test_revocation_is_rechecked_for_every_view(tmp_path, sql):
    queue = setup(tmp_path)
    owner, local, telegram = images(queue)
    assert read_image(queue.db_path, owner, telegram, 0)
    with queue._connect() as conn:
        conn.execute(sql)
        assert list(image_descriptors(conn, owner, [local, telegram])) == [local]
    with pytest.raises(PermissionError):
        read_image(queue.db_path, owner, telegram, 0)


def test_old_manifest_without_bytes_and_corrupt_bytes(tmp_path):
    queue = setup(tmp_path)
    owner, local, telegram = images(queue)
    with queue._connect() as conn:
        conn.execute("UPDATE v2_owner_history_images SET content=x'12' WHERE event_id=?", (telegram,))
        source = conn.execute('SELECT message_id FROM v2_owner_history_images WHERE event_id=?', (local,)).fetchone()[0]
        conn.execute('DELETE FROM v2_owner_history_images WHERE event_id=?', (local,))
        conn.execute('CREATE TABLE v2_task_checkpoints(task_id TEXT,owner_id TEXT,task_state_json TEXT)')
        manifest = {'metadata': {'owner_media': [{'name': 'old.jpg', 'mime_type': 'image/jpeg'}]}}
        conn.execute('INSERT INTO v2_task_checkpoints VALUES(?,?,?)', (source,owner,json.dumps(manifest)))
        assert image_descriptors(conn, owner, [local])[local][0]['available'] is False
    for eid, pos in [(local, 0), (telegram, 0)]:
        with pytest.raises(PermissionError):
            read_image(queue.db_path, owner, eid, pos)


@pytest.mark.parametrize('change', [
    'DELETE FROM v2_user_addresses',
    "UPDATE v2_user_addresses SET channel_target='999'",
    'UPDATE v2_user_addresses SET is_active=0',
    'DELETE FROM v2_integrations',
    'UPDATE v2_integrations SET enabled=0',
    'UPDATE v2_integrations SET revocation_pending=1',
    'UPDATE v2_integrations SET credential_generation=credential_generation+1',
    """UPDATE v2_integrations SET config_json='{"allowed_chat_ids":[321]}'""",
])
def test_telegram_unlink_purges_history_bytes_but_preserves_other_events(tmp_path, change):
    queue = setup(tmp_path)
    owner, local, telegram = images(queue)
    with queue._connect() as conn:
        conn.execute("""UPDATE v2_integrations SET config_json='{"allowed_chat_ids":[123]}', updated_at='r2'""")
        assert set(image_descriptors(conn, owner, [local, telegram])) == {local, telegram}
        conn.execute(change)
        assert [r[0] for r in conn.execute('SELECT event_id FROM v2_owner_history_images')] == [local]
        assert conn.execute('SELECT count(*) FROM v2_conversation_events').fetchone()[0] == 2


def test_private_desktop_history_and_media_ipc(tmp_path, monkeypatch):
    import threading
    from alphonse.agent_v2 import owner_media
    from alphonse.agent_v2.ipc import V2DaemonServer
    from alphonse.agent_v2.users import V2UserStore
    from test_owner_telegram_recovery_visibility import recovery_daemon, recovery_request

    queue = setup(tmp_path)
    owner, local, telegram = images(queue)
    daemon = recovery_daemon(queue)
    daemon.experimental_owner_only = True
    daemon._owner_status_lock = threading.Lock()
    daemon._owner_statuses = {}
    daemon.runtime.user_store = V2UserStore(queue.db_path)
    daemon.runtime.conversation_store = SQLiteConversationStore(queue.db_path)
    server = V2DaemonServer(daemon, experimental_owner_ingress=True)

    def call(method, **params):
        return recovery_request(server, method, **params)

    history = call('desktop_conversation_history', user=owner, include_private_cards=True)
    assert history['private_cards_checked']
    assert {row['image_event_id'] for row in history['messages']} == {local, telegram}
    assert 'data_base64' not in str(history)
    assert 'image_event_id' not in str(call('desktop_conversation_history', user=owner))
    params = dict(user=owner, event_id=telegram, position=0)
    assert base64.b64decode(call('owner_conversation_image', **params)['data_base64']) == JPEG
    for invalid in [dict(user='wrong'), dict(position=True), dict(position=8), dict(path='photo.jpg')]:
        with pytest.raises(RuntimeError):
            call('owner_conversation_image', **(params | invalid))
    access = call('owner_image_permissions', user=owner)
    chat, = access['chats']
    assert chat['enabled']
    with pytest.raises(RuntimeError):
        call('owner_image_permissions', user='wrong')
    with pytest.raises(RuntimeError):
        call('owner_image_permissions', user=owner, address_id=chat['address_id'], enabled=1)
    result = call('owner_image_permissions', user=owner, address_id=chat['address_id'], enabled=False)
    assert not result['chats'][0]['enabled']
    with queue._connect() as conn:
        assert not conn.execute("SELECT 1 FROM v2_owner_history_images WHERE source='telegram'").fetchone()
        conn.execute('UPDATE v2_user_addresses SET is_active=0')
    with pytest.raises(RuntimeError):
        call('owner_conversation_image', **params)
    assert call('owner_conversation_image', user=owner, event_id=local, position=1)['mime_type'] == 'image/jpeg'
    monkeypatch.setattr(owner_media, 'preview_voice', lambda lang, voice: dict(selected=[lang, voice]))
    assert call('preview_owner_voice', lang='es', voice='')['selected'] == ['es', '']
    with pytest.raises(RuntimeError):
        call('preview_owner_voice', lang='es', voice='', text='not a fixed sample')


def send_photo(queue, uid, chat='123', sent_at=None, **provenance):
    with queue._connect() as conn:
        binding = dict(_allowed(conn, 'telegram-test', chat, chat))
    update = media_update(photo=[{'file_id': 'sample'}])
    update['update_id'] = uid
    msg = update['message']
    msg.update(provenance)
    msg['message_id'] = uid
    msg['date'] = int(time.time()) + 1 if sent_at is None else sent_at
    msg['from']['id'] = msg['chat']['id'] = int(chat)
    mid = enqueue_telegram_owner(queue, integration_id='telegram-test', update=update,
        expected_owner=binding, attachment=attachment('sample.jpg', JPEG, 'image/jpeg'))
    with queue._connect() as conn:
        assert conn.execute('SELECT content FROM v2_owner_media WHERE message_id=?', (mid,)).fetchone()[0] == JPEG
        conn.execute('DELETE FROM v2_inbound_messages WHERE message_id=?', (mid,))
        return conn.execute('SELECT history_event_id FROM v2_owner_telegram_ingress WHERE message_id=?',
                            (mid,)).fetchone()[0]


def test_only_new_direct_images_in_the_consented_chat_are_encrypted(tmp_path, fake_vault):
    from alphonse.agent_v2.users import V2UserStore
    queue = setup(tmp_path)
    with queue._connect() as conn:
        owner = _allowed(conn, 'telegram-test', '123', '123')['user_id']
    V2UserStore(queue.db_path).bind_address(user_id=owner, integration_id='telegram-test',
                                           provider_key='telegram', provider_user_id='456')
    off = image_permissions(queue.db_path, owner)
    assert len(off['chats']) == 2 and not any(c['enabled'] for c in off['chats'])
    assert not fake_vault.values
    old = send_photo(queue, 1)
    token = off['chats'][0]['address_id']
    assert token != '123'
    image_permissions(queue.db_path, owner, address_id=token, enabled=True)
    with pytest.raises(PermissionError):
        image_permissions(queue.db_path, owner, address_id=token, enabled=False)
    delayed = send_photo(queue, 2, sent_at=1001)
    other = send_photo(queue, 3, chat='456')
    one = send_photo(queue, 4)
    two = send_photo(queue, 5)
    with queue._connect() as conn:
        assert set(image_descriptors(conn, owner, [old, delayed, other, one, two])) == {one, two}
        rows = conn.execute("SELECT content FROM v2_owner_history_images").fetchall()
        assert len(rows) == 2
        assert rows[0][0] != rows[1][0] and all(JPEG not in row[0] for row in rows)
        conn.execute("UPDATE v2_owner_history_images SET content=? WHERE event_id=?", (rows[1][0], one))
    for eid in [old, delayed, other, one]:
        with pytest.raises(PermissionError):
            read_image(queue.db_path, owner, eid, 0)
    assert base64.b64decode(read_image(queue.db_path, owner, two, 0)['data_base64']) == JPEG


def test_key_loss_denies_copy_and_read_but_permits_revocation(tmp_path, fake_vault, monkeypatch):
    queue = setup(tmp_path)
    owner, local, telegram = images(queue)
    fake_vault.values.clear()
    def unavailable():
        raise CredentialError("backend_unavailable")
    monkeypatch.setattr(history, 'configured_backend', unavailable)
    unavailable_copy = send_photo(queue, 8)
    for eid in (telegram, unavailable_copy):
        with pytest.raises(PermissionError):
            read_image(queue.db_path, owner, eid, 0)
    with queue._connect() as conn:
        assert not conn.execute('SELECT 1 FROM v2_owner_history_images WHERE event_id=?', (unavailable_copy,)).fetchone()
    revoked = consent(queue, owner, False)
    assert not revoked['available'] and not revoked['chats'][0]['enabled']
    with queue._connect() as conn:
        assert [r[0] for r in conn.execute('SELECT event_id FROM v2_owner_history_images')] == [local]
    with pytest.raises(PermissionError):
        consent(queue, owner)


def test_chat_consent_replay_and_retired_key_cleanup(tmp_path, fake_vault):
    queue = setup(tmp_path)
    with queue._connect() as conn:
        owner = _allowed(conn, 'telegram-test', '123', '123')['user_id']
    original = image_permissions(queue.db_path, owner)['chats'][0]['address_id']
    consent(queue, owner)
    assert len(fake_vault.values) == 1
    consent(queue, owner, False)
    assert not fake_vault.values
    with pytest.raises(PermissionError):
        image_permissions(queue.db_path, owner, address_id=original, enabled=True)
    consent(queue, owner)
    with queue._connect() as conn:
        conn.execute('DELETE FROM v2_user_addresses')
    assert not image_permissions(queue.db_path, owner)['chats']
    assert not fake_vault.values


def test_pre_consent_history_migration_discards_telegram_only(tmp_path):
    queue = setup(tmp_path)
    with queue._connect() as conn:
        owner = _allowed(conn, 'telegram-test', '123', '123')['user_id']
        conn.execute('''CREATE TABLE v2_owner_history_images(
            event_id TEXT PRIMARY KEY,source TEXT,content BLOB)''')
        conn.executemany('INSERT INTO v2_owner_history_images VALUES(?,?,?)',
                         [('a', 'telegram', JPEG), ('b', 'desktop', JPEG)])
        history.purge_unconsented_images(conn)
        assert [r[0] for r in conn.execute('SELECT event_id FROM v2_owner_history_images')] == ['b']
    assert not image_permissions(queue.db_path, owner)['chats'][0]['enabled']


@pytest.mark.parametrize('marker', ['forward_origin', 'forward_from', 'forward_date', 'via_bot',
                                    'is_automatic_forward', 'sender_chat', 'sender_business_bot'])
def test_relayed_photo_never_enters_retained_history(tmp_path, marker):
    queue = setup(tmp_path)
    with queue._connect() as conn:
        owner = _allowed(conn, 'telegram-test', '123', '123')['user_id']
    consent(queue, owner, True)
    event = send_photo(queue, 11, **{marker: True})
    with queue._connect() as conn:
        assert not conn.execute('SELECT 1 FROM v2_owner_history_images WHERE event_id=?', (event,)).fetchone()
    with pytest.raises(PermissionError):
        read_image(queue.db_path, owner, event, 0)
