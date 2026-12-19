"""Private Telegram media through real ingress and dispatch, without Telegram credentials."""
import base64
from datetime import datetime, timezone
from email import policy
from email.parser import BytesParser
import hashlib
from io import BytesIO
import json
from urllib.parse import parse_qs

import pytest

from alphonse.agent_v2 import owner_media
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_handoff import (
    dispatch_telegram_reply, finalize_telegram_reply, stage_telegram_reply, verify_finalized_telegram_reply,
)
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_ingress import verified_telegram_origin_locked
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_listener import TelegramOwnerListener
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_poller import TelegramOwnerPoller
from alphonse.agent_v2.integrations.telegram.runtime import TelegramHttpClient
from test_owner_telegram_handoff import ready
from test_owner_telegram_listener import Store
from test_owner_telegram_poller import setup, update


# Synthetic silent Opus clip and solid blue 16x16 JPEG.
OGG = base64.b64decode(
    'T2dnUwACAAAAAAAAAADi75+QAAAAAGLBns0BE09wdXNIZWFkAQE4AYA+AAAAAABPZ2dTAAAAAAAAAAAAAOLvn5AB'
    'AAAAikvTOgE9T3B1c1RhZ3MMAAAATGF2ZjYyLjMuMTAwAQAAAB0AAABlbmNvZGVyPUxhdmM2Mi4xMS4xMDAgbG'
    'lib3B1c09nZ1MABNgGAAAAAAAA4u+fkAIAAAB9xx7gAgMDuP/+uP/+')
JPEG = base64.b64decode(
    '/9j/4AAQSkZJRgABAgAAAQABAAD//gAQTGF2YzYyLjExLjEwMAD/2wBDAAgEBAQEBAUFBQUFBQYGBgYGBgYGBgYGBgYH'
    'BwcICAgHBwcGBgcHCAgICAkJCQgICAgJCQoKCgwMCwsODg4RERT/xABMAAEBAAAAAAAAAAAAAAAAAAAABwEBAQAAAAAAA'
    'AAAAAAAAAAABQcQAQAAAAAAAAAAAAAAAAAAAAARAQAAAAAAAAAAAAAAAAAAAAD/wAARCAAQABADASIAAhEAAxEA/9oADAMB'
    'AAIRAxEAPwCOAL+Kf//Z')


def media_update(**media):
    item = update(1, 1001)
    del item['message']['text']
    item['message'].update(media)
    return item


class Wire(TelegramHttpClient):
    def __init__(self, updates, data, hook=lambda _: None):
        super().__init__(bot_token='fixture', urlopen=self.open, require_private_receipt=True)
        self.updates, self.data, self.hook = updates, data, hook
        self.requests, self.feedback = [], []

    def get_updates(self, **kwargs):
        return self.updates

    def open(self, req, timeout):
        url = req if isinstance(req, str) else req.full_url
        self.requests.append(url.rsplit('/', 1)[-1])
        self.hook(self.requests[-1])
        if url.endswith('/getFile'):
            return BytesIO(b'{"ok":true,"result":{"file_id":"media","file_path":"media/test"}}')
        if url.endswith('/sendMessage'):
            self.feedback.append(parse_qs(req.data.decode()))
            return BytesIO(b'{"ok":true,"result":{"message_id":42,"chat":{"id":123,"type":"private"}}}')
        return BytesIO(self.data)


def poller(queue, client):
    return TelegramOwnerPoller(queue, 'telegram-test', client, activated_at=datetime.fromtimestamp(1000, timezone.utc))


@pytest.fixture
def settings(monkeypatch):
    flags = {'telegram_media': True, 'telegram_voice': True}
    monkeypatch.setattr(owner_media, 'media_settings', lambda _: flags)
    return flags


@pytest.mark.parametrize('item,data,kind', [
    (media_update(voice={'file_id': 'media'}), OGG, 'voice'),
    (media_update(voice={'file_id': 'media'}, forward_origin={'type': 'user'}), OGG, 'file'),
    (media_update(voice={'file_id': 'media'}, via_bot={'id': 456}), OGG, 'file'),
    (media_update(audio={'file_id': 'media', 'mime_type': 'audio/ogg'}, caption='Please transcribe'), OGG, 'file'),
    (media_update(photo=[{'file_id': 'small'}, {'file_id': 'media'}], caption='¿Qué color es?'), JPEG, 'file'),
    (media_update(document={'file_id': 'media', 'file_name': 'train.txt'}, caption='When?'), b'At 11:30', 'file'),
])
def test_media_is_bound_to_the_private_origin_once(tmp_path, settings, item, data, kind):
    queue = setup(tmp_path)
    client = Wire([item], data)
    worker = poller(queue, client)
    assert worker.poll_once() == {'held': 0, 'queued': 1, 'next_offset': 2}
    with queue._connect() as conn:
        row = conn.execute('SELECT message_id,prompt,metadata_json FROM v2_inbound_messages').fetchone()
        assert item['message'].get('caption', '') in row['prompt']
        manifest, = json.loads(row['metadata_json'])['owner_media']
        assert manifest['kind'] == kind and manifest['sha256'] == hashlib.sha256(data).hexdigest()
        assert verified_telegram_origin_locked(conn, row['message_id'])
        conn.execute('UPDATE v2_owner_telegram_poll_state SET next_offset=NULL')
    worker.poll_once()
    assert client.requests == ['getFile', 'test']
    with queue._connect() as conn:
        assert conn.execute('SELECT count(*) FROM v2_inbound_messages').fetchone()[0] == 1
        conn.execute("UPDATE v2_inbound_messages SET metadata_json='{}'")
        assert not verified_telegram_origin_locked(conn, row['message_id'])


@pytest.mark.parametrize('case', ['old', 'group', 'bot', 'unknown', 'getFile', 'test'])
def test_denied_media_does_not_queue_or_receive_feedback(tmp_path, settings, case):
    queue = setup(tmp_path)
    item = media_update(voice={'file_id': 'media'})
    msg = item['message']
    if case == 'old': msg['date'] = 999
    if case == 'group': msg['chat']['type'] = 'group'
    if case == 'bot': msg['from']['is_bot'] = True
    if case == 'unknown': msg['from']['id'] = 99

    def revoke(step):
        if step == case:
            with queue._connect() as conn:
                conn.execute('UPDATE v2_user_addresses SET is_active=0')

    client = Wire([item], OGG, revoke)
    assert poller(queue, client).poll_once()['held'] == 1
    assert client.requests == {'getFile': ['getFile'], 'test': ['getFile', 'test']}.get(case, [])
    with queue._connect() as conn:
        assert not conn.execute('SELECT 1 FROM v2_inbound_messages').fetchone()
        assert conn.execute('SELECT update_json FROM v2_owner_telegram_held_updates').fetchone()[0] == '{}'


@pytest.mark.parametrize('case', ['disabled', 'too_big', 'unsupported', 'invalid', 'download'])
def test_media_failure_is_private_and_not_replayed(tmp_path, settings, case):
    queue = setup(tmp_path)
    item = media_update(voice={'file_id': 'media'}, caption='Make this a reminder')
    if case == 'disabled': settings['telegram_media'] = False
    if case == 'too_big': item['message']['voice']['file_size'] = owner_media.MAX_MEDIA_BYTES + 1
    if case == 'unsupported': item = media_update(video={'file_id': 'media'})

    def fail(step):
        if case == 'download' and step == 'test':
            raise TimeoutError('private provider error')

    client = Wire([item], b'bad' if case == 'invalid' else OGG, fail)
    worker = poller(queue, client)
    assert worker.poll_once()['held'] == 1
    with queue._connect() as conn:
        conn.execute('UPDATE v2_owner_telegram_poll_state SET next_offset=NULL')
        assert not conn.execute('SELECT 1 FROM v2_inbound_messages').fetchone()
    settings['telegram_media'] = True
    client.data = OGG
    assert worker.poll_once()['held'] == 1
    feedback, = client.feedback
    assert feedback['chat_id'] == ['123'] and 'private provider' not in feedback['text'][0]
    if case == 'disabled':
        assert 'Desktop' in feedback['text'][0]
    if case in {'disabled', 'unsupported', 'too_big'}:
        assert client.requests == ['sendMessage']


@pytest.mark.parametrize('case', ['success', 'wrong_chat', 'wrong_caption', 'duplicate_field', 'timeout',
                                   'no_voice', 'render_failure', 'preference_changed', 'revocation'])
def test_one_voice_with_exact_caption_or_text_only_before_dispatch(ready, settings, monkeypatch, case):
    queue, checkpoint, context = ready
    stage_telegram_reply(checkpoint, context)
    requests = []
    text = 'Hello from Alphonse'

    def post(req, timeout):
        requests.append(req)
        if case == 'timeout':
            raise TimeoutError()
        body = {'chat': {'id': 124 if case == 'wrong_chat' else 123, 'type': 'private'}, 'message_id': 12,
                'caption': 'changed' if case == 'wrong_caption' else text, 'voice': {'file_id': 'ok'}}
        if case == 'no_voice':
            del body['voice']
        data = json.dumps({'ok': True, 'result': body})
        if case == 'duplicate_field':
            data = data.replace('"id": 123', '"id": 124, "id": 123')
        return BytesIO(data.encode())

    def render(answer):
        assert answer == text
        if case == 'revocation':
            with queue._connect() as conn:
                conn.execute('UPDATE v2_user_addresses SET is_active=0')
        if case == 'preference_changed':
            settings['telegram_voice'] = False
        if case == 'render_failure':
            raise RuntimeError()
        return b'synthetic audio'

    monkeypatch.setattr(owner_media, 'render_voice', render)
    client = TelegramHttpClient(bot_token='fixture', urlopen=post, require_private_receipt=True)
    listener = TelegramOwnerListener(queue, Store(queue.db_path), 'telegram-test')
    listener._revision = listener._record_revision(listener._current())
    listener._poller = poller(queue, client)

    def dispatch():
        return dispatch_telegram_reply(checkpoint, context, send=listener.send_reply, prepare_send=listener.prepare_reply)

    if case == 'revocation':
        with pytest.raises(Exception):
            dispatch()
        assert not requests
        return
    if case in {'success', 'render_failure', 'preference_changed'}:
        assert dispatch() == 'provider_accepted'
        finalize_telegram_reply(checkpoint, context)
        assert verify_finalized_telegram_reply(queue, checkpoint.task.message_id)
    else:
        assert dispatch() == dispatch() == 'started_unconfirmed'
    request, = requests
    if case in {'render_failure', 'preference_changed'}:
        assert request.full_url.endswith('/sendMessage')
        assert parse_qs(request.data.decode()) == {'chat_id': ['123'], 'text': [text]}
    else:
        assert request.full_url.endswith('/sendVoice')
        parts = BytesParser(policy=policy.default).parsebytes(
            f"Content-Type: {request.get_header('Content-type')}\r\n\r\n".encode() + request.data)
        chat, caption, audio = parts.iter_parts()
        assert (chat.get_payload(), caption.get_payload()) == ('123', text)
        assert audio.get_content_type() == 'audio/mp4'
        assert audio.get_payload(decode=True) == b'synthetic audio'
