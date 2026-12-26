"""One-time owner reminder through real polling and HTTP on loopback only."""
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
from threading import Event, Thread
from types import SimpleNamespace
from urllib.parse import parse_qs
from urllib.request import ProxyHandler, Request, build_opener

import pytest

from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.intelligence.simple_loop import owner_telegram_listener, owner_telegram_reminders
from alphonse.agent_v2.core.io.outbox import SQLiteOutboundStore
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.projects import ProjectStore
from alphonse.agent_v2.core.questions import SQLiteQuestionStore
from alphonse.agent_v2.core.scheduled_tasks import ScheduledTaskStore
from alphonse.agent_v2.daemon import V2Daemon
from alphonse.agent_v2.integrations.store import SQLiteIntegrationStore
from alphonse.agent_v2.integrations.telegram import runtime as telegram_runtime
from alphonse.agent_v2.integrations.telegram.runtime import TelegramHttpClient
from alphonse.agent_v2.runtime import build_runtime_host
from alphonse.agent_v2.users import V2UserStore
from test_owner_telegram_reminders import agenda_item, wait_for


@pytest.mark.parametrize('target,chat', [
    ('123', {'id': 123, 'type': 'private'}),
    ('-777', {'id': -777, 'type': 'group'}),
    ('-100444', {'id': -100444, 'type': 'supergroup'}),
    ('@HouseNews', {'id': -100555, 'type': 'channel', 'username': 'housenews'}),
])
def test_shared_client_still_supports_existing_destinations(target, chat):
    wire = json.dumps({'ok': True, 'result': {'message_id': 15, 'chat': chat}}).encode()
    client = TelegramHttpClient(bot_token='synthetic', urlopen=lambda *a, **kw: BytesIO(wire))
    assert client.send_message(chat_id=target, text='Water plants') == '15'


@pytest.mark.parametrize('result', [
    {'message_id': True, 'chat': {'id': 123, 'type': 'private'}},
    {'message_id': -2, 'chat': {'id': 123, 'type': 'private'}},
    {'message_id': 0, 'chat': {'id': 123, 'type': 'private'}},
    {'message_id': '321', 'chat': {'id': 123, 'type': 'private'}},
    {'message_id': 321},
    {'message_id': 321, 'chat': {'id': 123, 'type': 'group'}},
    {'message_id': 321, 'chat': {'id': '123', 'type': 'private'}},
    {'message_id': 321, 'chat': {'id': 999, 'type': 'private'}},
])
def test_malformed_receipt_is_never_proof_of_a_send(result):
    wire = json.dumps({'ok': True, 'result': result}).encode()
    client = TelegramHttpClient(bot_token='synthetic', urlopen=lambda *a, **kw: BytesIO(wire),
                                require_private_receipt=True)
    with pytest.raises(RuntimeError, match='telegram_owner_reply_unconfirmed'):
        client.send_message(chat_id='123', text='Water plants')


PROMPT = 'Recuérdame en cinco minutos que riegue las plantas.'
REMINDER = 'Riega las plantas.'

VALID = b'{"ok":true,"result":{"message_id":201,"chat":{"type":"private","id":123}}}'
BAD_WIRE = {
    'invalid_utf8': VALID.replace(b'123', b'1\xff23'),
    'duplicate_ok': VALID.replace(b'"ok"', b'"ok":false,"ok"'),
    'duplicate_chat_id': VALID.replace(b'"id"', b'"id":999,"\\u0069d"'),
    'duplicate_result': VALID.replace(b'"result"', b'"result":null,"result"'),
    'invalid_constant': VALID.replace(b'"ok"', b'"extra":NaN,"ok"'),
    'overflow': VALID.replace(b'"ok"', b'"extra":1e1000,"ok"'),
    'unpaired_surrogate': VALID.replace(b'"ok"', b'"extra":"\\ud800","ok"'),
}


@pytest.mark.parametrize('mode', BAD_WIRE)
@pytest.mark.parametrize('size', [4096, 4097])
def test_ambiguous_owner_receipt_bytes(mode, size):
    wire = BAD_WIRE[mode]
    client = TelegramHttpClient(bot_token='synthetic', urlopen=lambda *a, **kw: BytesIO(wire),
                                require_private_receipt=True)
    with pytest.raises(RuntimeError, match='telegram_owner_reply_unconfirmed'):
        client.send_message(chat_id='123', text='a' * size)


@pytest.fixture
def loopback(monkeypatch):
    """Retain actual HTTP request bytes and change only the transport destination."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            params = parse_qs(self.rfile.read(int(self.headers['Content-Length'])).decode())
            if self.path == '/botsynthetic/getUpdates':
                offset = int(params.get('offset', [0])[0])
                updates = [{'update_id': i, 'message': {'date': 1000 + i, 'message_id': i,
                            'from': {'id': 123}, 'chat': {'id': 123, 'type': 'private'}, 'text': text}}
                           for i, text in enumerate(self.server.inbox, 1) if i >= offset]
                if offset == 0:
                    updates.insert(0, {'update_id': 0, 'message': {'date': 1001, 'message_id': 10,
                        'from': {'id': 123}, 'chat': {'id': -777, 'type': 'group'}, 'text': PROMPT}})
                reply = {'ok': True, 'result': updates}
            elif self.path == '/botsynthetic/sendMessage':
                text, chat = params['text'][0], params['chat_id'][0]
                message = {'message_id': 200 + len(self.server.sent), 'chat': {'id': int(chat), 'type': 'private'}}
                reply = {'ok': True, 'result': message}
                self.server.sent.append((chat, text))
                if text == REMINDER:
                    if self.server.mode == 'lost':
                        return  # Provider saw the POST but the connection closed before a reply.
                    if self.server.mode == 'denied':
                        reply = {'ok': False, 'error_code': 403}
                    if self.server.mode == 'wrong_chat':
                        message['chat']['id'] = 999
                    if self.server.mode == 'invalid_id':
                        message['message_id'] = True
                    if self.server.mode == 'invalid_ok':
                        reply['ok'] = 'false'
                    if self.server.mode in BAD_WIRE:
                        reply = BAD_WIRE[self.server.mode]
                        self.server.due_response = {'bytes_hex': reply.hex()}
                    else:
                        self.server.due_response = reply
            elif self.path in ('/botsynthetic/setMessageReaction', '/botsynthetic/sendChatAction'):
                reply = {'ok': True, 'result': True}
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(reply if isinstance(reply, bytes) else json.dumps(reply).encode())

    with HTTPServer(('127.0.0.1', 0), Handler) as server:
        server.inbox, server.sent, server.due_response = [PROMPT], [], None
        opener = build_opener(ProxyHandler({}))

        def local(req, timeout):
            assert req.full_url.startswith('https://api.telegram.org/botsynthetic/')
            return opener.open(Request(f'http://127.0.0.1:{server.server_port}{req.selector}',
                                       data=req.data, headers=req.headers, method='POST'), timeout=timeout)
        # Exercise the listener's default client factory with a local-only opener.
        monkeypatch.setattr(telegram_runtime, 'request', SimpleNamespace(Request=Request, urlopen=local))
        worker = Thread(target=server.serve_forever, args=(.03,))
        worker.start()
        try:
            yield server
        finally:
            server.shutdown()
            worker.join()


@pytest.mark.parametrize('mode', ['accepted', 'lost', 'denied', 'revoked', 'wrong_chat', 'invalid_id',
                                  'invalid_ok', *BAD_WIRE])
def test_owner_reminder_provider_boundary(tmp_path, monkeypatch, loopback, mode):
    loopback.mode = mode
    due = (datetime.now(timezone.utc) + timedelta(minutes=5)).replace(microsecond=0)
    clock = due - timedelta(microseconds=1)
    blocked, release = Event(), Event()
    path = tmp_path / 'owner.sqlite'
    users = V2UserStore(path)
    users.set_workspace_root(tmp_path / 'workspace')
    owner = users.onboard(display_name='Synthetic owner', users_root=tmp_path / 'users')
    users.set_timezone('America/Mexico_City', owner.user_id)
    users.bind_address(user_id=owner.user_id, integration_id='telegram-test', provider_key='telegram',
                       provider_user_id='123')
    store = SQLiteIntegrationStore(path)
    store.upsert(integration_id='telegram-test', provider_key='telegram', display_name='Test Telegram',
                 enabled=True, config={'allowed_chat_ids': ['123']})
    monkeypatch.setattr(store, 'resolve_credentials', lambda _: {'bot_token': 'synthetic'})
    queue = SQLiteMessageQueue(path, experimental_claim_fencing=True)
    queue._owner_schedule_clock = lambda: clock
    conversation = SQLiteConversationStore(path)
    listener = owner_telegram_listener.TelegramOwnerListener
    monkeypatch.setattr(owner_telegram_listener, 'TelegramOwnerListener', lambda q, s, i: listener(
        q, s, i, clock=lambda: datetime.fromtimestamp(1000, timezone.utc), poll_interval=.1))

    class Provider:
        supports_image_input = False
        calls = 0
        scope_checks = 0

        def generate_json(self, request):
            if request.metadata.get('owner_reasoning_review') == 'schedule_scope':
                self.scope_checks += 1
                assert PROMPT in request.prompt
                review = {'supported': True, 'requested_cadence': 'once',
                          'wording_ok': True, 'minimum_delay_seconds': None}
                return InferenceResult(json_value=review, raw_response=json.dumps(review),
                                       usage={'input_tokens': 100, 'output_tokens': 20})
            self.calls += 1
            if self.calls == 1:
                action = {'kind': 'tool', 'tool_id': 'native.scheduled_task', 'text': None,
                          'arguments': {'request_quote': PROMPT, 'run_at': due.isoformat(),
                                        'reminder': {'message': REMINDER}}}
            elif self.calls == 2:
                action = dict(kind='answer', tool_id=None, arguments=None, text='Guardé tu recordatorio.')
            else:
                blocked.set()
                assert release.wait(10)
                raise RuntimeError('Simulated provider outage')
            return InferenceResult(json_value=action, raw_response=json.dumps(action),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    provider = Provider()
    runtime = build_runtime_host(user_store=users, messages=queue, integration_store=store,
        project_store=ProjectStore(path), schedule_store=ScheduledTaskStore(path),
        question_store=SQLiteQuestionStore(path), conversation_store=conversation, outbox=SQLiteOutboundStore(path),
        inference=InferenceRouter(provider=provider, default_profile=ModelProfile('test', 'fixture', 'offline')),
        experimental_owner_read=True, owner_selected_draft_sink=lambda *_: None)

    def start():
        daemon = V2Daemon(runtime, daemon_id='telegram-http', experimental_owner_only=True, owner_telegram_enabled=True)
        monkeypatch.setattr(daemon, '_acquire_single_instance_lock', lambda: None)
        monkeypatch.setattr(daemon, '_release_single_instance_lock', lambda: None)
        monkeypatch.setattr(daemon.ipc, 'start', lambda: None)
        monkeypatch.setattr(daemon.ipc, 'stop', lambda: None)
        daemon.start()
        return daemon

    def receipt():
        with queue._connect() as conn:
            row = conn.execute('SELECT status,reply_provider_message_id FROM v2_owner_telegram_replies '
                               'WHERE message_id=?', (sid,)).fetchone()
            return tuple(row) if row else None

    daemon = start()
    try:
        def confirmed():
            with queue._connect() as conn:
                return conn.execute("SELECT 1 FROM v2_owner_telegram_replies WHERE status='finalized'").fetchone()
        wait_for(confirmed)
        with queue._connect() as conn:
            held, = conn.execute('SELECT reason,update_json FROM v2_owner_telegram_held_updates')
            assert tuple(held) == ('unsupported_or_unauthorized', '{}')
        saved, = runtime.owner_schedule_store.list_tasks(owner_user_id=owner.user_id)
        sid = saved.scheduled_task_id
        assert saved.payload == {'message': REMINDER} and saved.next_run_at == due.isoformat()
        assert loopback.sent == [('123', 'Guardé tu recordatorio.')]
        assert receipt() is None
        if mode == 'accepted':
            loopback.inbox.append('¿Cuánto tiempo necesito para regar el jardín?')
            assert blocked.wait(5)
        if mode == 'revoked':
            with queue._connect() as conn:
                conn.execute('UPDATE v2_user_addresses SET is_active=0')
        clock = due
        if mode == 'accepted':
            wait_for(lambda: runtime.owner_schedule_store.get_task(sid).status == 'completed')
            assert receipt() == ('provider_accepted', '201')
            assert provider.calls == 3 and not release.is_set()
        elif mode != 'revoked':
            wait_for(lambda: len(loopback.sent) == 2)
            daemon.stop()
            daemon = start()
        # Run another real scan, including after restart and after losing authority.
        owner_telegram_reminders.deliver_due_reminders(queue, conversation, integration_id='telegram-test',
            send=daemon._owner_telegram_listener.send_reply, stopping=lambda: False)
        status = agenda_item(daemon, owner.user_id, sid, due)['execution_status']
        history = conversation.event_for_source_message_id(owner_user_id=owner.user_id,
            source_message_id=f'outbound:scheduled:{sid}')
        if mode == 'accepted':
            assert status == 'delivered' and history.content == REMINDER
        elif mode == 'revoked':
            assert receipt() is None and status is None and history is None
        else:
            assert receipt() == ('started_unconfirmed', '')
            assert status == 'unconfirmed' and history is None
            assert any(item['message_id'] == sid and item['status'] == 'telegram_delivery_unconfirmed'
                       for item in daemon.owner_recovery_list())
        assert loopback.sent[1:] == ([] if mode == 'revoked' else [('123', REMINDER)])
        assert provider.calls == (3 if mode == 'accepted' else 2)
        assert provider.scope_checks == 1
        print(json.dumps(dict(case=mode, sends=loopback.sent, due=due.isoformat(), receipt=receipt(),
                              due_response=loopback.due_response, agenda=status, held_group=list(held),
                              scheduled_history=history.content if history else None,
                              model_calls=provider.calls + provider.scope_checks, blocked=blocked.is_set()), ensure_ascii=False))
    finally:
        release.set()
        daemon.stop()
