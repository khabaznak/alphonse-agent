"""Synthetic Telegram polling through the actual owner worker and reply handoff."""
from datetime import datetime, timedelta, timezone
from email import policy
from email.parser import BytesParser
from io import BytesIO
import json
import threading
import time
from urllib.parse import parse_qs

import pytest

from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.io.outbox import SQLiteOutboundStore
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.questions import SQLiteQuestionStore
from alphonse.agent_v2.core.tools.registry import InMemoryToolRegistry
from alphonse.agent_v2.core.tools.registry.native.memory import build_read_memory_source_tool_definition, build_search_memory_tool_definition
from alphonse.agent_v2.core.tools.registry.native.bash import build_bash_tool_definition
from alphonse.agent_v2.daemon import V2Daemon
from alphonse.agent_v2.integrations.store import SQLiteIntegrationStore
from alphonse.agent_v2.integrations.telegram.runtime import TelegramHttpClient
from alphonse.agent_v2.runtime import build_runtime_host
from alphonse.agent_v2.users import V2UserStore


def decode_document(req):
    assert req.full_url.endswith('/sendDocument')
    message = BytesParser(policy=policy.default).parsebytes(
        f"Content-Type: {req.get_header('Content-type')}\r\n\r\n".encode() + req.data)
    chat, caption, document = message.iter_parts()
    assert [p.get_param('name', header='content-disposition') for p in (chat, caption, document)] == [
        'chat_id', 'caption', 'document']
    assert document.get_filename() == 'Alphonse.txt'
    assert document.get_content_type() == 'text/plain'
    return tuple(p.get_payload(decode=True).decode() for p in (chat, caption, document))


@pytest.mark.parametrize('size', [4095, 4096, 4097, 6566])
def test_telegram_message_boundary(size):
    requests = []

    def post(req, timeout):
        requests.append(req)
        return BytesIO(b'{"ok":true,"result":{"message_id":27,"chat":{"id":123,"type":"private"}}}')

    client = TelegramHttpClient(bot_token='synthetic', urlopen=post, require_private_receipt=True)
    text = '🌍' * size
    assert client.send_message(chat_id='123', text=text) == '27'
    req, = requests
    if size <= 4096:
        assert req.full_url.endswith('/sendMessage')
        assert parse_qs(req.data.decode()) == {'chat_id': ['123'], 'text': [text]}
    else:
        assert decode_document(req) == ('123', text[:1023] + '…', text)


@pytest.mark.parametrize('uncertain,bash_enabled,crash,long_answer,voice', [
    (False, False, False, False, False), (True, False, False, False, False), (False, True, False, False, False),
    (True, True, False, False, False), (False, False, True, False, False),
    (False, True, False, True, False), (True, True, False, True, False),
    (False, False, False, False, True),
])
def test_telegram_update_through_real_owner_worker_is_delivered_at_most_once(
        tmp_path, monkeypatch, uncertain, bash_enabled, crash, long_answer, voice):
    preview = 'Revisión del proyecto 🟡 75/100'
    reply = ((preview + '\n\n' + 'Hallazgo número uno. ' * 400)[:6558] + '\n\nCierre'
             if long_answer else 'Synthetic reply')
    path = tmp_path / 'owner.sqlite'
    users = V2UserStore(path)
    users.set_workspace_root(tmp_path / 'workspace')
    owner = users.onboard(display_name='Synthetic owner', users_root=tmp_path / 'users')
    users.bind_address(user_id=owner.user_id, integration_id='telegram-test',
                       provider_key='telegram', provider_user_id='123')
    store = SQLiteIntegrationStore(path)
    store.upsert(integration_id='telegram-test', provider_key='telegram', display_name='Telegram',
                 enabled=True, config={'allowed_chat_ids': ['123']})
    monkeypatch.setattr(store, 'resolve_credentials', lambda _: {'bot_token': 'synthetic'})
    queue = SQLiteMessageQueue(path, experimental_claim_fencing=True)
    if voice:
        from alphonse.agent_v2 import owner_media
        from test_owner_telegram_media import OGG
        owner_media.media_settings(path, values={'telegram_media': True, 'telegram_voice': True})
        monkeypatch.setattr(owner_media, 'render_voice', lambda answer: b'rendered ' + answer.encode())
    conversation = SQLiteConversationStore(path)
    tools = InMemoryToolRegistry()
    tools.register(build_search_memory_tool_definition())
    tools.register(build_read_memory_source_tool_definition())
    tools.register(build_bash_tool_definition())

    # Accelerate one lease in a real daemon turn without changing work budget.
    slow = not crash and not uncertain and not bash_enabled and not voice
    if slow:
        from alphonse.agent_v2.core.intelligence.simple_loop import owner_claim_continuity
        monkeypatch.setattr(owner_claim_continuity, 'OWNER_WORKER_LEASE', timedelta(seconds=2))
        monkeypatch.setattr(owner_claim_continuity, '_RENEW_WHEN_REMAINING', timedelta(seconds=1))
        monkeypatch.setattr(owner_claim_continuity, 'OWNER_WORKER_HEARTBEAT_SECONDS', .03)

    class Provider:
        supports_image_input = False
        calls = 0
        def generate_json(self, request):
            self.calls += 1
            if slow:
                with queue._connect() as conn:
                    prior = conn.execute('SELECT lease_expires_at FROM v2_inbound_messages').fetchone()[0]
                time.sleep(2.1)
                with queue._connect() as conn:
                    renewed = conn.execute('SELECT lease_expires_at FROM v2_inbound_messages').fetchone()[0]
                assert datetime.fromisoformat(prior) < datetime.now(timezone.utc) < datetime.fromisoformat(renewed)
            assert 'Synthetic incoming message' in request.prompt
            if voice:
                files, stop = owner_media.current_media()
                assert files == (('audio/ogg', OGG),) and not stop()
            assert ('native.bash' in request.prompt) is bash_enabled
            if self.calls == 1 and bash_enabled:
                value = {'kind': 'tool', 'tool_id': 'native.bash', 'arguments': {'command': 'printf synthetic-check'}, 'text': None}
            else:
                if bash_enabled:
                    assert 'synthetic-check' in request.prompt
                value = {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': reply}
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    class Client(TelegramHttpClient):
        def __init__(self):
            self.sent = []
            self.reactions = []
            super().__init__(bot_token='synthetic', urlopen=self.post, require_private_receipt=True)
        def get_updates(self, *, offset, timeout):
            # Repeated provider responses test deduplication and offset handling.
            def update(update_id, date, text):
                return {'update_id': update_id, 'message': {'date': date, 'message_id': update_id,
                    'text': text, 'from': {'id': 123}, 'chat': {'id': 123, 'type': 'private'}}}
            incoming = update(41, 1001, 'Synthetic incoming message')
            if voice:
                msg = incoming['message']
                msg.update(caption=msg.pop('text'), voice={'file_id': 'note'})
            return [update(40, 999, 'Old message must be held'), incoming]
        def send_chat_action(self, **kwargs):
            pass
        def post(self, req, timeout):
            if voice:
                if isinstance(req, str) and req.endswith('/media/note'):
                    return BytesIO(OGG)
                if req.full_url.endswith('/getFile'):
                    return BytesIO(b'{"ok":true,"result":{"file_id":"note","file_path":"media/note"}}')
                assert req.full_url.endswith('/sendVoice')
                request = BytesParser(policy=policy.default).parsebytes(
                    f"Content-Type: {req.get_header('Content-type')}\r\n\r\n".encode() + req.data)
                chat, caption, audio = request.iter_parts()
                assert audio.get_payload(decode=True) == b'rendered ' + reply.encode()
                self.sent.append((chat.get_payload(), caption.get_payload()))
                return BytesIO(json.dumps({'ok': True, 'result': {'message_id': 42,
                    'chat': {'id': 123, 'type': 'private'}, 'caption': reply,
                    'voice': {'file_id': 'reply'}}}).encode())
            if long_answer:
                chat_id, caption, text = decode_document(req)
                assert caption == preview + '…'
                assert len(text) == 6566
            else:
                assert req.full_url.endswith('/sendMessage')
                data = parse_qs(req.data.decode())
                chat_id, text = data['chat_id'][0], data['text'][0]
            self.sent.append((chat_id, text))
            if uncertain: raise TimeoutError('synthetic timeout')
            return BytesIO(b'{"ok":true,"result":{"message_id":42,"chat":{"id":123,"type":"private"}}}')
        def set_message_reaction(self, **kwargs):
            self.reactions.append(kwargs)

    from alphonse.agent_v2.core.intelligence.simple_loop import owner_telegram_listener as module
    real_listener = module.TelegramOwnerListener
    receipt_gate = threading.Event()
    class DelayedReceiptListener(real_listener):
        def _receipt_loop(self, stopped, receipts, client):
            receipt_gate.wait(10)
            super()._receipt_loop(stopped, receipts, client)
    fake_client = Client()
    monkeypatch.setattr(module, 'TelegramOwnerListener', lambda q, s, i: DelayedReceiptListener(
        q, s, i, client_factory=lambda **_: fake_client,
        clock=lambda: datetime.fromtimestamp(1000, timezone.utc), poll_interval=.1))
    provider = Provider()
    runtime = build_runtime_host(user_store=users, messages=queue, integration_store=store,
        question_store=SQLiteQuestionStore(path), conversation_store=conversation,
        outbox=SQLiteOutboundStore(path), tools=tools,
        inference=InferenceRouter(provider=provider, default_profile=ModelProfile('test', 'fixture', 'offline')),
        coding_skill_service=object(), experimental_owner_read=True, owner_selected_draft_sink=lambda *_: None)
    if bash_enabled:
        runtime.processor.owner_read_candidate.enable_owner_host_bash(trusted_local_development=True)
    daemon = V2Daemon(runtime, daemon_id='synthetic-telegram', experimental_owner_only=True,
                      owner_telegram_enabled=True)
    monkeypatch.setattr(daemon, '_acquire_single_instance_lock', lambda: None)
    monkeypatch.setattr(daemon, '_release_single_instance_lock', lambda: None)
    monkeypatch.setattr(daemon.ipc, 'start', lambda: None)
    monkeypatch.setattr(daemon.ipc, 'stop', lambda: None)
    if crash:
        def interrupted(*args):
            raise RuntimeError('Synthetic failure before first checkpoint')
        monkeypatch.setattr(runtime.processor.owner_read_candidate, 'process', interrupted)
    daemon.start()
    try:
        expected = 'started_unconfirmed' if uncertain else 'finalized'
        deadline = time.monotonic() + 8
        reply_status = None
        while time.monotonic() < deadline:
            with queue._connect() as conn:
                row = conn.execute('SELECT status FROM v2_owner_telegram_replies').fetchone()
                reply_status = row['status'] if row else None
            if reply_status == expected: break
            time.sleep(.03)
        assert reply_status == expected
        if not uncertain:
            with queue._connect() as conn:
                message_id = conn.execute('SELECT message_id FROM v2_owner_telegram_ingress').fetchone()[0]
            assert daemon._owner_telegram_listener.begin_activity(message_id) is None
            if voice:
                from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_handoff import verify_finalized_telegram_reply
                assert verify_finalized_telegram_reply(queue, message_id)
                with queue._connect() as conn:
                    assert conn.execute('SELECT count(*) FROM v2_owner_media').fetchone()[0] == 0
        receipt_gate.set()
        if not crash:
            deadline = time.monotonic() + 3
            while not fake_client.reactions and time.monotonic() < deadline: time.sleep(.01)
            assert fake_client.reactions == [{'chat_id': '123', 'message_id': '41', 'emoji': '👀'}]
        time.sleep(.3)
        if crash:
            assert fake_client.sent == [('123', 'I couldn’t finish this request or confirm the outcome.')]
            assert provider.calls == 0
            assert not fake_client.reactions  # No delayed receipt after a failed handoff.
        else:
            assert fake_client.sent == [('123', reply)]
            assert provider.calls == (2 if bash_enabled else 1)
        with queue._connect() as conn:
            if long_answer:
                delivery = conn.execute('SELECT text,reply_provider_message_id FROM v2_owner_telegram_replies').fetchone()
                assert tuple(delivery) == (reply, '' if uncertain else '42')
                history = conn.execute("SELECT content FROM v2_conversation_events WHERE role='assistant'").fetchall()
                assert [row[0] for row in history] == ([] if uncertain else [reply])
            assert conn.execute('SELECT count(*) FROM v2_owner_telegram_ingress').fetchone()[0] == 1
            assert conn.execute('SELECT count(*) FROM v2_owner_telegram_held_updates').fetchone()[0] == 1
            assert conn.execute('SELECT count(*) FROM v2_owner_telegram_replies').fetchone()[0] == 1
            assert not conn.execute("SELECT 1 FROM sqlite_master WHERE name='v2_trusted_owner_ingress'").fetchone()
    finally:
        receipt_gate.set()
        daemon.stop()
