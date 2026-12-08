"""Verify claim continuity and unpicked reply recovery with disposable data."""
import json
import multiprocessing
import os
import shutil
import tempfile
import time
from pathlib import Path

import pytest

from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.io.outbox import SQLiteOutboundStore
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.questions import SQLiteQuestionStore
from alphonse.agent_v2.core.tools.registry import InMemoryToolRegistry
from alphonse.agent_v2.core.tools.registry.native.memory import (
    build_read_memory_source_tool_definition, build_search_memory_tool_definition,
)
from alphonse.agent_v2.daemon import V2Daemon
from alphonse.agent_v2.ipc import V2DaemonClient, V2DaemonServer
from alphonse.agent_v2.runtime import build_runtime_host
from alphonse.agent_v2.users import V2UserStore


def _crash_fixture_daemon(root: str, socket_dir: str, signal, hold_model=False, hold_after_read=False):
    """A standalone daemon that can be killed after durable handoff."""
    from alphonse.agent_v2 import daemon as module
    module.default_socket_path = lambda: Path(socket_dir) / 'daemon.sock'
    class Provider:
        supports_image_input = False
        def generate_json(self, request):
            signal.put('model_call')
            if hold_model:
                while True:
                    time.sleep(1)
            value = ({'kind': 'tool', 'tool_id': 'native.search_memory',
                      'arguments': {'query': 'apples', 'source_types': ['conversation']}, 'text': None}
                     if hold_after_read else {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': 'Synthetic answer.'})
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                   usage={'input_tokens': 100, 'output_tokens': 20})
    db = Path(root) / 'fixture.sqlite'
    users = V2UserStore(db)
    owner = users.onboard(display_name='Synthetic owner', users_root=Path(root) / 'users')
    queue = SQLiteMessageQueue(db, experimental_claim_fencing=True)
    conversation = SQLiteConversationStore(db)
    if hold_after_read:
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_atomic_checkpoint import OwnerAtomicCheckpoint

        conversation.record(owner_user_id=owner.user_id, role='user', content='Synthetic apples are blue.',
                            source='test', source_message_id='crash-apple')
        settle_read = OwnerAtomicCheckpoint.settle_read

        def stop_after_settlement(self, **arguments):
            settle_read(self, **arguments)
            signal.put('settled_read')
            while True:
                time.sleep(1)

        OwnerAtomicCheckpoint.settle_read = stop_after_settlement
    registry = InMemoryToolRegistry()
    registry.register(build_search_memory_tool_definition())
    registry.register(build_read_memory_source_tool_definition())
    router = InferenceRouter(provider=Provider(), default_profile=ModelProfile('test', 'fixture', 'offline'))
    runtime = build_runtime_host(user_store=users, messages=queue, question_store=SQLiteQuestionStore(db),
        conversation_store=conversation, outbox=SQLiteOutboundStore(db), tools=registry,
        inference=router, coding_skill_service=object(), experimental_owner_read=True,
        owner_selected_draft_sink=lambda *_: None)
    daemon = V2Daemon(runtime, daemon_id='crashed', experimental_owner_only=True)
    daemon.ipc = V2DaemonServer(daemon, str(Path(socket_dir) / 'one.sock'))
    daemon.start()
    signal.put('started')
    while True:
        time.sleep(1)


@pytest.mark.parametrize('stage', ['ready', 'ready_expired', 'pickup', 'pickup_expired', 'acknowledged'])
def test_ready_answer_survives_real_daemon_process_death(tmp_path, monkeypatch, stage):
    from alphonse.agent_v2 import daemon as module
    socket_dir = Path(tempfile.mkdtemp(prefix='owner-crash-', dir='/private/tmp'))
    monkeypatch.setattr(module, 'default_socket_path', lambda: socket_dir / 'daemon.sock')
    ctx = multiprocessing.get_context('spawn')
    signal = ctx.Queue()
    process = ctx.Process(target=_crash_fixture_daemon, args=(str(tmp_path), str(socket_dir), signal))
    process.start()
    replacement = None
    try:
        assert signal.get(timeout=20) == 'started'
        client = V2DaemonClient(str(socket_dir / 'one.sock'))
        message_id = client.request('experimental_owner_ingress', prompt='Say hello.')['message_id']
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            status = client.request('experimental_owner_status', message_id=message_id)['status']
            if status != 'pending':
                break
            time.sleep(.02)
        assert status == 'ready'
        assert signal.get(timeout=2) == 'model_call'
        draft_before_crash = None
        if stage not in {'ready', 'ready_expired'}:
            draft_before_crash = client.request('experimental_owner_take_draft', message_id=message_id)
            assert draft_before_crash['delivery_status'] == 'started_unconfirmed'
            if stage == 'acknowledged':
                assert client.request('experimental_owner_ack_draft', message_id=message_id,
                    acknowledgement_token=draft_before_crash['acknowledgement_token'])['status'] == 'client_acknowledged'
        process.kill()
        process.join(timeout=10)
        assert not process.is_alive()

        db = tmp_path / 'fixture.sqlite'
        users = V2UserStore(db)
        queue = SQLiteMessageQueue(db, experimental_claim_fencing=True)
        conversation = SQLiteConversationStore(db)
        owner = users.admin_user()
        expected_history = [('user', 'Say hello.')]
        if stage == 'acknowledged':
            expected_history.append(('assistant', 'Synthetic answer.'))
        assert [(row.role, row.content) for row in conversation.list(owner_user_id=owner.user_id)] == expected_history
        registry = InMemoryToolRegistry()
        registry.register(build_search_memory_tool_definition())
        registry.register(build_read_memory_source_tool_definition())
        calls = []
        class NeverProvider:
            supports_image_input = False
            def generate_json(self, request):
                calls.append(True)
                raise AssertionError('a recovered answer must not repeat inference')
        runtime = build_runtime_host(user_store=users, messages=queue, question_store=SQLiteQuestionStore(db),
            conversation_store=conversation, outbox=SQLiteOutboundStore(db), tools=registry,
            inference=InferenceRouter(provider=NeverProvider(), default_profile=ModelProfile('test', 'fixture', 'offline')),
            coding_skill_service=object(), experimental_owner_read=True, owner_selected_draft_sink=lambda *_: None)
        replacement = V2Daemon(runtime, daemon_id='replacement', experimental_owner_only=True)
        replacement.ipc = V2DaemonServer(replacement, str(socket_dir / 'two.sock'))
        if stage.endswith('_expired'):
            from datetime import datetime, timedelta

            with queue._connect() as conn:
                old_claim = conn.execute('SELECT lease_expires_at,claim_generation FROM v2_inbound_messages WHERE message_id=?',
                                         (message_id,)).fetchone()
            replacement._owner_claim_clock = lambda: datetime.fromisoformat(old_claim['lease_expires_at']) + timedelta(seconds=1)
        replacement.start()
        resumed = V2DaemonClient(replacement.ipc.socket_path)
        if stage in {'ready', 'ready_expired'}:
            assert resumed.request('experimental_owner_status', message_id=message_id)['status'] == 'ready'
            if stage == 'ready_expired':
                with queue._connect() as conn:
                    claim = conn.execute('SELECT lease_owner,claim_generation FROM v2_inbound_messages WHERE message_id=?',
                                         (message_id,)).fetchone()
                assert claim['lease_owner'] == 'replacement'
                assert claim['claim_generation'] != old_claim['claim_generation']
            draft = resumed.request('experimental_owner_take_draft', message_id=message_id)
            assert draft['message'] == 'Synthetic answer.'
            assert resumed.request('experimental_owner_ack_draft', message_id=message_id,
                acknowledgement_token=draft['acknowledgement_token'])['status'] == 'client_acknowledged'
            expected_history.append(('assistant', 'Synthetic answer.'))
        else:
            assert resumed.request('experimental_owner_status', message_id=message_id)['status'] == 'unavailable'
            with pytest.raises(RuntimeError, match='owner_desktop_pickup_unavailable'):
                resumed.request('experimental_owner_take_draft', message_id=message_id)
            if stage in {'pickup', 'pickup_expired'}:
                items = resumed.request('experimental_owner_recovery_list')['items']
                assert len(items) == 1 and items[0]['message_id'] == message_id
                assert items[0]['status'] == 'started_unconfirmed'
                with pytest.raises(RuntimeError, match='owner_desktop_ack_unavailable'):
                    resumed.request('experimental_owner_ack_draft', message_id=message_id,
                        acknowledgement_token=draft_before_crash['acknowledgement_token'])
            else:
                assert resumed.request('experimental_owner_recovery_list')['items'] == []
                assert resumed.request('experimental_owner_ack_draft', message_id=message_id,
                    acknowledgement_token=draft_before_crash['acknowledgement_token'])['status'] == 'client_acknowledged'
        owner = users.admin_user()
        assert [(row.role, row.content) for row in conversation.list(owner_user_id=owner.user_id)] == expected_history
        assert calls == []
    finally:
        if process.is_alive():
            process.kill()
            process.join(timeout=10)
        if replacement is not None:
            replacement.stop()
        signal.close()
        shutil.rmtree(socket_dir)


def test_crash_during_model_call_preserves_request_without_replay(tmp_path, monkeypatch):
    from alphonse.agent_v2 import daemon as module
    socket_dir = Path(tempfile.mkdtemp(prefix='owner-inflight-', dir='/private/tmp'))
    monkeypatch.setattr(module, 'default_socket_path', lambda: socket_dir / 'daemon.sock')
    ctx = multiprocessing.get_context('spawn')
    signal = ctx.Queue()
    process = ctx.Process(target=_crash_fixture_daemon,
                          args=(str(tmp_path), str(socket_dir), signal, True))
    process.start()
    replacement = None
    try:
        assert signal.get(timeout=20) == 'started'
        client = V2DaemonClient(str(socket_dir / 'one.sock'))
        message_id = client.request('experimental_owner_ingress', prompt='Synthetic pending request.')['message_id']
        # The provider is entered only after its reservation was committed.
        assert signal.get(timeout=10) == 'model_call'
        process.kill()
        process.join(timeout=10)
        assert not process.is_alive()

        db = tmp_path / 'fixture.sqlite'
        users = V2UserStore(db)
        owner = users.admin_user()
        queue = SQLiteMessageQueue(db, experimental_claim_fencing=True)
        conversation = SQLiteConversationStore(db)
        assert [(row.role, row.content) for row in conversation.list(owner_user_id=owner.user_id)] == [
            ('user', 'Synthetic pending request.')]
        with queue._connect() as conn:
            before = conn.execute('SELECT status, claim_generation FROM v2_inbound_messages WHERE message_id=?',
                                  (message_id,)).fetchone()
            checkpoint = conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?',
                                      (message_id,)).fetchone()
        assert before['status'] == 'processing' and before['claim_generation']
        saved = json.loads(checkpoint['task_state_json'])['metadata']
        assert saved['owner_read_pending_action']['kind'] == 'model'
        assert 'owner_read_ready_handoff' not in saved

        registry = InMemoryToolRegistry()
        registry.register(build_search_memory_tool_definition())
        registry.register(build_read_memory_source_tool_definition())
        calls = []
        class NeverProvider:
            supports_image_input = False
            def generate_json(self, request):
                calls.append(True)
                raise AssertionError('uncertain model call was repeated')
        runtime = build_runtime_host(user_store=users, messages=queue, question_store=SQLiteQuestionStore(db),
            conversation_store=conversation, outbox=SQLiteOutboundStore(db), tools=registry,
            inference=InferenceRouter(provider=NeverProvider(), default_profile=ModelProfile('test', 'fixture', 'offline')),
            coding_skill_service=object(), experimental_owner_read=True, owner_selected_draft_sink=lambda *_: None)
        replacement = V2Daemon(runtime, daemon_id='replacement', experimental_owner_only=True)
        replacement.ipc = V2DaemonServer(replacement, str(socket_dir / 'two.sock'))
        replacement.start()
        resumed = V2DaemonClient(replacement.ipc.socket_path)
        assert resumed.request('experimental_owner_status', message_id=message_id)['status'] == 'unavailable'
        with pytest.raises(RuntimeError, match='owner_desktop_pickup_unavailable'):
            resumed.request('experimental_owner_take_draft', message_id=message_id)
        # The worker has an opportunity to poll while the original uncertain
        # processing claim remains preserved rather than being retried.
        time.sleep(.2)
        with queue._connect() as conn:
            after = conn.execute('SELECT status, claim_generation FROM v2_inbound_messages WHERE message_id=?',
                                 (message_id,)).fetchone()
        assert tuple(after) == tuple(before)
        assert calls == []
        assert [(row.role, row.content) for row in conversation.list(owner_user_id=owner.user_id)] == [
            ('user', 'Synthetic pending request.')]
    finally:
        if process.is_alive():
            process.kill()
            process.join(timeout=10)
        if replacement is not None:
            replacement.stop()
        signal.close()
        shutil.rmtree(socket_dir)


@pytest.mark.parametrize('mode', ['ready', 'no_handoff', 'picked_up', 'expired', 'cancelled', 'source_changed', 'replaced', 'owner_revoked', 'unknown_effect', 'outbox_effect', 'mismatched_goal', 'mismatched_metadata'])
def test_exclusive_restart_restores_only_confirmed_unpicked_draft(tmp_path, monkeypatch, mode):
    from alphonse.agent_v2 import daemon as module
    socket_dir = Path(tempfile.mkdtemp(prefix='owner-restart-', dir='/private/tmp'))
    monkeypatch.setattr(module, 'default_socket_path', lambda: socket_dir / 'daemon.sock')
    holder = {}
    class Provider:
        supports_image_input = False
        calls = 0
        def generate_json(self, request):
            self.calls += 1
            if mode == 'source_changed' and self.calls <= 2:
                value = ({'kind': 'tool', 'tool_id': 'native.search_memory',
                          'arguments': {'query': 'apples', 'source_types': ['conversation']}, 'text': None}
                         if self.calls == 1 else {'kind': 'tool', 'tool_id': 'native.read_memory_source',
                          'arguments': {'source_id': holder['source_id'], 'neighbors': 0}, 'text': None})
                return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                       usage={'input_tokens': 100, 'output_tokens': 20})
            if mode == 'cancelled':
                holder['daemon'].trigger_killswitch(actor_user_id=holder['owner'])
            value = {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': 'Synthetic answer.'}
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    db = tmp_path / 'fixture.sqlite'
    users = V2UserStore(db)
    owner = users.onboard(display_name='Synthetic owner', users_root=tmp_path / 'users')
    holder['owner'] = owner.user_id
    queue = SQLiteMessageQueue(db, experimental_claim_fencing=True)
    conversation = SQLiteConversationStore(db)
    if mode == 'source_changed':
        source = conversation.record(owner_user_id=owner.user_id, role='user', content='Synthetic apples.',
                                     source='test', source_message_id='source-fixture')
        holder['source_id'] = 'conversation:' + source.event_id
    registry = InMemoryToolRegistry()
    registry.register(build_search_memory_tool_definition())
    registry.register(build_read_memory_source_tool_definition())
    provider = Provider()
    router = InferenceRouter(provider=provider, default_profile=ModelProfile('test', 'fixture', 'offline'))
    runtime = build_runtime_host(user_store=users, messages=queue, question_store=SQLiteQuestionStore(db),
        conversation_store=conversation, outbox=SQLiteOutboundStore(db), tools=registry, inference=router,
        coding_skill_service=object(), experimental_owner_read=True, owner_selected_draft_sink=lambda *_: None)
    first = V2Daemon(runtime, daemon_id='old', experimental_owner_only=True)
    holder['daemon'] = first
    first.ipc = V2DaemonServer(first, str(socket_dir / 'one.sock'))
    first.start()
    second = None
    try:
        client = V2DaemonClient(first.ipc.socket_path)
        message_id = client.request('experimental_owner_ingress', prompt='Say hello.')['message_id']
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            status = client.request('experimental_owner_status', message_id=message_id)['status']
            if status != 'pending':
                break
            time.sleep(.02)
        assert status == ('failed' if mode == 'cancelled' else 'ready')
        expected_calls = 3 if mode == 'source_changed' else 1
        assert provider.calls == expected_calls

        # The real flock must reject another owner daemon while this one lives.
        second = V2Daemon(runtime, daemon_id='new', experimental_owner_only=True)
        second.ipc = V2DaemonServer(second, str(socket_dir / 'two.sock'))
        if mode == 'ready':
            # Different configured socket locks must still contend on the DB.
            monkeypatch.setattr(module, 'default_socket_path', lambda: socket_dir / 'other-daemon.sock')
        with pytest.raises(RuntimeError, match='daemon_lock_held|daemon_already_running|database_lock_held'):
            second.start()

        if mode == 'picked_up':
            client.request('experimental_owner_take_draft', message_id=message_id)
        if mode == 'source_changed':
            assert conversation.delete(event_id=source.event_id, owner_user_id=owner.user_id)
        if mode == 'owner_revoked':
            users.update_user(owner.user_id, is_active=False)
        if mode in {'no_handoff', 'expired', 'replaced', 'unknown_effect', 'outbox_effect', 'mismatched_goal', 'mismatched_metadata'}:
            with queue._connect() as conn:
                if mode == 'expired':
                    conn.execute("UPDATE v2_inbound_messages SET lease_expires_at='2000-01-01T00:00:00+00:00' WHERE message_id=?", (message_id,))
                elif mode == 'replaced':
                    # Simulate an unsafe old writer replacing the generation.
                    conn.execute("UPDATE v2_inbound_messages SET claim_generation=? WHERE message_id=?", ('a' * 32, message_id))
                elif mode == 'outbox_effect':
                    conn.execute("""INSERT INTO v2_outbox(outbox_message_id,integration_id,provider_key,
                        channel_target,message,kind,task_id,created_at,updated_at)
                        VALUES ('effect','desktop','desktop','fixture','fixture','response',?,'now','now')""", (message_id,))
                else:
                    row = conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?', (message_id,)).fetchone()
                    saved = json.loads(row['task_state_json'])
                    if mode == 'unknown_effect':
                        saved['metadata']['unknown_external_effect'] = {'status': 'uncertain'}
                    elif mode == 'mismatched_goal':
                        saved['goal'] = 'Different request.'
                    elif mode == 'mismatched_metadata':
                        saved['metadata']['intelligence_schema_version'] = True
                    else:
                        assert saved['metadata'].pop('owner_read_ready_handoff')
                    conn.execute('UPDATE v2_task_checkpoints SET task_state_json=?,version=version+1 WHERE task_id=?',
                                 (json.dumps(saved), message_id))
        first.stop()
        second.start()
        replacement = V2DaemonClient(second.ipc.socket_path)
        status = replacement.request('experimental_owner_status', message_id=message_id)['status']
        if mode == 'source_changed':
            assert status == 'ready'
            report = replacement.request('experimental_owner_take_draft', message_id=message_id)
            assert report['status'] == 'failed' and report['failure_code'] == 'source_changed'
            assert {'source': 'conversation', 'status': 'withheld'} in report['failure_recovery']['rows']
            history = replacement.request('desktop_conversation_history', user=owner.user_id, include_private_cards=True)
            assert 'Synthetic apples.' not in str(history) and 'Synthetic answer.' not in str(history)
            assert provider.calls == expected_calls
            return
        if mode != 'ready':
            assert status == 'unavailable'
            with pytest.raises(RuntimeError, match='owner_desktop_pickup_unavailable'):
                replacement.request('experimental_owner_take_draft', message_id=message_id)
            assert provider.calls == expected_calls
            return
        assert status == 'ready'
        draft = replacement.request('experimental_owner_take_draft', message_id=message_id)
        assert draft['message'] == 'Synthetic answer.'
        assert replacement.request('experimental_owner_ack_draft', message_id=message_id,
            acknowledgement_token=draft['acknowledgement_token'])['status'] == 'client_acknowledged'
        assert [(event.role, event.content) for event in conversation.list(owner_user_id=owner.user_id)] == [
            ('user', 'Say hello.'), ('assistant', 'Synthetic answer.')]
        assert provider.calls == 1
    finally:
        first.stop()
        if second is not None:
            second.stop()
        shutil.rmtree(socket_dir)


@pytest.mark.parametrize('interruption', [None, 'superseded', 'stop'])
def test_owner_claim_heartbeat_preserves_evidence_across_lease_window(tmp_path, monkeypatch, interruption):
    from datetime import datetime, timedelta, timezone
    from threading import Event

    from alphonse.agent_v2 import daemon as daemon_module
    from alphonse.agent_v2.core.intelligence.simple_loop import owner_claim_continuity, owner_read_processor
    from alphonse.agent_v2.core.messages import sqlite_queue

    start_time = datetime.now(timezone.utc)
    lease_time = start_time

    class ClaimClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return lease_time.replace(tzinfo=None) if tz is None else lease_time.astimezone(tz)

    monkeypatch.setattr(owner_claim_continuity, 'OWNER_WORKER_HEARTBEAT_SECONDS', .02)
    monkeypatch.setattr(sqlite_queue, '_now', lambda: lease_time)
    monkeypatch.setattr(owner_read_processor, 'datetime', ClaimClock)
    socket_dir = Path(tempfile.mkdtemp(prefix='owner-claim-', dir='/private/tmp'))
    monkeypatch.setattr(daemon_module, 'default_socket_path', lambda: socket_dir / 'daemon.sock')

    db = tmp_path / 'fixture.sqlite'
    users = V2UserStore(db)
    owner = users.onboard(display_name='Synthetic owner', users_root=tmp_path / 'users')
    queue = SQLiteMessageQueue(db, experimental_claim_fencing=True)
    conversation = SQLiteConversationStore(db)
    source = conversation.record(owner_user_id=owner.user_id, role='user', content='Synthetic apples are blue.',
                                 source='test', source_message_id='verified-apple')
    registry = InMemoryToolRegistry()
    registry.register(build_search_memory_tool_definition())
    registry.register(build_read_memory_source_tool_definition())
    waiting, release = Event(), Event()
    prompts = []

    class Provider:
        supports_image_input = False

        def generate_json(self, request):
            prompts.append(request.prompt)
            if len(prompts) == 1:
                value = {'kind': 'tool', 'tool_id': 'native.search_memory',
                         'arguments': {'query': 'apples', 'source_types': ['conversation']}, 'text': None}
            elif len(prompts) == 2:
                waiting.set()
                assert release.wait(timeout=10)
                value = {'kind': 'tool', 'tool_id': 'native.read_memory_source',
                         'arguments': {'source_id': 'conversation:' + source.event_id, 'neighbors': 0}, 'text': None}
            else:
                value = {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': 'The apples are blue.'}
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    runtime = build_runtime_host(user_store=users, messages=queue, question_store=SQLiteQuestionStore(db),
        conversation_store=conversation, outbox=SQLiteOutboundStore(db), tools=registry,
        inference=InferenceRouter(provider=Provider(), default_profile=ModelProfile('test', 'fixture', 'offline')),
        coding_skill_service=object(), experimental_owner_read=True, owner_selected_draft_sink=lambda *_: None)
    daemon = V2Daemon(runtime, daemon_id='fake-clock', experimental_owner_only=True)
    daemon._owner_claim_clock = lambda: lease_time
    daemon.ipc = V2DaemonServer(daemon, str(socket_dir / 'lease.sock'))

    def lease_and_saved_state():
        with queue._connect() as conn:
            row = conn.execute("""SELECT q.claim_generation,q.lease_expires_at,c.version,c.task_state_json
                FROM v2_inbound_messages q JOIN v2_task_checkpoints c ON c.task_id=q.message_id
                WHERE q.message_id=?""", (message_id,)).fetchone()
        return row['claim_generation'], datetime.fromisoformat(row['lease_expires_at']), row['version'], row['task_state_json']

    try:
        daemon.start()
        client = V2DaemonClient(daemon.ipc.socket_path)
        message_id = client.request('experimental_owner_ingress', prompt='What color did the earlier note specify?')['message_id']
        assert waiting.wait(timeout=5)
        original_generation, original_expiry, original_version, original_state = lease_and_saved_state()
        assert json.loads(original_state)['metadata']['owner_read_observations']
        assert original_expiry == start_time + timedelta(seconds=180)
        for elapsed in (100, 201):
            lease_time = start_time + timedelta(seconds=elapsed)
            until = time.monotonic() + 3
            while time.monotonic() < until:
                generation, expiry, version, state = lease_and_saved_state()
                if expiry > lease_time + timedelta(seconds=90):
                    break
                time.sleep(.01)
            assert expiry == lease_time + timedelta(seconds=180)
            assert (generation, version, state) == (original_generation, original_version, original_state)
        assert lease_time > original_expiry
        assert client.request('experimental_owner_status', message_id=message_id)['status'] == 'pending'

        if interruption == 'superseded':
            with queue._connect() as conn:
                conn.execute('UPDATE v2_inbound_messages SET claim_generation=? WHERE message_id=?',
                             ('a' * 32, message_id))
        elif interruption == 'stop':
            assert client.trigger_killswitch(actor_user_id=owner.user_id)['status'] == 'cancel_requested'
        release.set()
        until = time.monotonic() + 5
        while time.monotonic() < until:
            status = client.request('experimental_owner_status', message_id=message_id)['status']
            if status != 'pending':
                break
            time.sleep(.01)

        if interruption is not None:
            assert status == 'failed'
            assert len(prompts) == 2
            assert lease_and_saved_state()[2:] == (original_version, original_state)
            with pytest.raises(RuntimeError, match='owner_desktop_pickup_unavailable'):
                client.request('experimental_owner_take_draft', message_id=message_id)
            assert not any(row.role == 'assistant' for row in conversation.list(owner_user_id=owner.user_id))
        else:
            assert status == 'ready'
            assert len(prompts) == 3
            assert 'Synthetic apples are blue.' in prompts[-1]
            draft = client.request('experimental_owner_take_draft', message_id=message_id)
            assert draft['message'] == 'The apples are blue.'
            assert client.request('experimental_owner_ack_draft', message_id=message_id,
                                  acknowledgement_token=draft['acknowledgement_token'])['status'] == 'client_acknowledged'
            assert [row.content for row in conversation.list(owner_user_id=owner.user_id) if row.role == 'assistant'] == [
                'The apples are blue.']
    finally:
        release.set()
        daemon.stop()
        shutil.rmtree(socket_dir)


def test_expired_quiescent_checkpoint_resumes_saved_read_after_process_death(tmp_path, monkeypatch):
    from datetime import datetime, timedelta

    from alphonse.agent_v2 import daemon as module

    socket_dir = Path(tempfile.mkdtemp(prefix='owner-claim-crash-', dir='/private/tmp'))
    monkeypatch.setattr(module, 'default_socket_path', lambda: socket_dir / 'daemon.sock')
    ctx = multiprocessing.get_context('spawn')
    signal = ctx.Queue()
    process = ctx.Process(target=_crash_fixture_daemon, args=(str(tmp_path), str(socket_dir), signal, False, True))
    process.start()
    replacement = None
    try:
        assert signal.get(timeout=20) == 'started'
        client = V2DaemonClient(str(socket_dir / 'one.sock'))
        message_id = client.request('experimental_owner_ingress', prompt='What color did the note specify?')['message_id']
        assert signal.get(timeout=5) == 'model_call'
        assert signal.get(timeout=5) == 'settled_read'
        process.kill()
        process.join(timeout=10)
        assert not process.is_alive()

        db = tmp_path / 'fixture.sqlite'
        users = V2UserStore(db)
        owner = users.admin_user()
        queue = SQLiteMessageQueue(db, experimental_claim_fencing=True)
        conversation = SQLiteConversationStore(db)
        with queue._connect() as conn:
            old = conn.execute("""SELECT q.lease_expires_at,q.claim_generation,c.task_state_json
                FROM v2_inbound_messages q JOIN v2_task_checkpoints c ON c.task_id=q.message_id
                WHERE q.message_id=?""", (message_id,)).fetchone()
        saved = json.loads(old['task_state_json'])['metadata']
        assert 'owner_read_pending_action' not in saved and 'owner_read_pending_decision' not in saved
        assert len(saved['owner_read_observations']) == 1
        source = next(row for row in conversation.list(owner_user_id=owner.user_id)
                      if row.content == 'Synthetic apples are blue.')

        registry = InMemoryToolRegistry()
        registry.register(build_search_memory_tool_definition())
        registry.register(build_read_memory_source_tool_definition())
        prompts = []

        class Provider:
            supports_image_input = False

            def generate_json(self, request):
                prompts.append(request.prompt)
                if len(prompts) == 1:
                    value = {'kind': 'tool', 'tool_id': 'native.read_memory_source',
                             'arguments': {'source_id': 'conversation:' + source.event_id, 'neighbors': 0}, 'text': None}
                else:
                    value = {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': 'The apples are blue.'}
                return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                       usage={'input_tokens': 100, 'output_tokens': 20})

        runtime = build_runtime_host(user_store=users, messages=queue, question_store=SQLiteQuestionStore(db),
            conversation_store=conversation, outbox=SQLiteOutboundStore(db), tools=registry,
            inference=InferenceRouter(provider=Provider(), default_profile=ModelProfile('test', 'fixture', 'offline')),
            coding_skill_service=object(), experimental_owner_read=True, owner_selected_draft_sink=lambda *_: None)
        replacement = V2Daemon(runtime, daemon_id='replacement', experimental_owner_only=True)
        replacement._owner_claim_clock = lambda: datetime.fromisoformat(old['lease_expires_at']) + timedelta(seconds=1)
        replacement.ipc = V2DaemonServer(replacement, str(socket_dir / 'two.sock'))
        replacement.start()
        resumed = V2DaemonClient(replacement.ipc.socket_path)
        until = time.monotonic() + 5
        while time.monotonic() < until:
            status = resumed.request('experimental_owner_status', message_id=message_id)['status']
            if status in {'ready', 'failed'}:
                break
            time.sleep(.01)
        assert status == 'ready'
        with queue._connect() as conn:
            claim = conn.execute('SELECT lease_owner,claim_generation FROM v2_inbound_messages WHERE message_id=?',
                                 (message_id,)).fetchone()
        assert claim['lease_owner'] == 'replacement' and claim['claim_generation'] != old['claim_generation']
        assert any(ref in prompts[0] for ref in saved['owner_read_observations'])
        assert len(prompts) == 2 and 'Synthetic apples are blue.' in prompts[-1]
        draft = resumed.request('experimental_owner_take_draft', message_id=message_id)
        assert draft['message'] == 'The apples are blue.'
        assert resumed.request('experimental_owner_ack_draft', message_id=message_id,
                               acknowledgement_token=draft['acknowledgement_token'])['status'] == 'client_acknowledged'
        assert [row.content for row in conversation.list(owner_user_id=owner.user_id) if row.role == 'assistant'] == [
            'The apples are blue.']
    finally:
        if process.is_alive():
            process.kill()
            process.join(timeout=10)
        if replacement is not None:
            replacement.stop()
        signal.close()
        shutil.rmtree(socket_dir)
