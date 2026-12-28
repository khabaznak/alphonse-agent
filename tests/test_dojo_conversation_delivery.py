"""S4. Lose real local IPC replies after commit in a disposable owner daemon."""
from __future__ import annotations

import json
import socket
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from uuid import uuid4
from zoneinfo import ZoneInfo

import pytest

from alphonse.agent_v2.core import questions
from alphonse.agent_v2.core.inference.models import InferenceResult
from alphonse.agent_v2.core.intelligence.task_state import TaskState
from alphonse.agent_v2.evaluation.dojo_held_followups import PausedProvider
from alphonse.agent_v2.ipc import V2DaemonClient, V2DaemonServer
from test_desktop_questions import desktop, poll
from test_dojo_desktop_views import notice, snapshot, watch
from test_owner_calendar import (
    CALENDAR_ID, GOAL, PAGE, TITLE, ScriptedProvider, Wire, calendar_worker, connect_calendar, f,
)

TAKE = 'experimental_owner_take_draft'
ACK = 'experimental_owner_ack_draft'
ADD = 'experimental_owner_followup_add'


def lose_reply(monkeypatch, server, client, method, **params):
    """Run the authenticated handler, then close only its outgoing socket."""
    attribute = {TAKE: '_owner_take_draft', ACK: '_owner_ack_draft', ADD: '_owner_followups'}[method]
    original = getattr(server, attribute)
    commits = []

    def interrupted(connection, request):
        result = original(connection, request)
        if request['method'] == method:
            commits.append(result.get('delivery_status', result.get('status')))
            connection.shutdown(socket.SHUT_WR)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(server, attribute, interrupted)
        with pytest.raises(json.JSONDecodeError) as caught:
            client.request(method, **params)
        assert caught.value.doc == ''
    assert commits == [{TAKE: 'started_unconfirmed', ACK: 'client_acknowledged', ADD: 'queued'}[method]]


def ready(client, message_id):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        state = client.request('experimental_owner_status', message_id=message_id)['status']
        if state not in {'pending', 'unavailable'}:
            assert state == 'ready'
            return
        time.sleep(.025)
    pytest.fail('Owner request did not reach ready')


def history_ids(history):
    return [row.source_message_id for row in history.list(owner_user_id='owner')]


@contextmanager
def subscribed(client, name, **scope):
    """Require a live notice and an independently authorized read before rendering."""
    home = SimpleNamespace(client=client, path=str(client.socket_path) + '.watch', owner='owner')
    with watch(home, name, scope) as stream:
        initial = notice(stream, 'ready')
        before = snapshot(home, initial, name, scope)

        last = initial['revision']

        def changed():
            nonlocal last
            # A healthy stream can cross a heartbeat while the worker is
            # running. Require a real change within the same read budget.
            deadline = time.monotonic() + 5
            while True:
                frame = json.loads(stream.readline())
                assert time.monotonic() < deadline, 'no change within five seconds'
                assert frame['generation'] == initial['generation']
                if frame['kind'] == 'heartbeat':
                    assert frame['revision'] == last
                    continue
                assert frame['kind'] == 'changed' and frame['revision'] > last
                last = frame['revision']
                return snapshot(home, frame, name, scope)

        yield before, changed


@pytest.mark.parametrize('lost', [ADD, TAKE, ACK])
def test_s4_one_followup_across_interruption(f, tmp_path, monkeypatch, lost):
    provider = PausedProvider()
    with calendar_worker(f, tmp_path, Wire(), provider, socket=True) as (daemon, queue, history, client):
        first = client.request('experimental_owner_ingress', prompt='Plan a simple shopping list.')['message_id']
        followup, saved = uuid4().hex, uuid4().hex
        text = 'Include the pears too.'
        assert provider.entered.wait(5)
        try:
            for key, draft in ((followup, text), (saved, 'Keep the bananas as an idea.')):
                assert client.request('experimental_owner_composer_save', active_message_id=first,
                                      id=key, prompt=draft)['status'] == 'saved'
            submission = dict(active_message_id=first, request_id=followup, prompt=text)
            with subscribed(client, 'owner_work') as (prior, changed):
                assert not prior['followups']
                assert [row['resolution'] for row in prior['drafts']] == ['unresolved', 'unresolved']
                if lost == ADD:
                    lose_reply(monkeypatch, daemon.ipc, client, ADD, **submission)
                else:
                    assert client.request(ADD, **submission)['status'] == 'queued'
                current = changed()
                assert [(row['id'], row['status']) for row in current['followups']] == [(followup, 'queued')]
                assert [(row['id'], row['resolution']) for row in current['drafts']] == [
                    (followup, 'submitted'), (saved, 'unresolved')]
                # The read may recognize the receipt, but cannot persist it.
                with queue._connect() as conn:
                    assert conn.execute('SELECT resolution FROM v2_owner_composer_drafts WHERE id=?',
                                        (followup,)).fetchone()[0] == 'unresolved'
            client = V2DaemonClient(daemon.ipc.socket_path)
            drafts = client.request('experimental_owner_composer_list')['items']
            assert {row['id']: row['resolution'] for row in drafts} == {followup: 'submitted', saved: 'unresolved'}
            assert client.request('experimental_owner_composer_reconcile', id=saved)['resolution'] == 'not_submitted'
            with pytest.raises(RuntimeError, match='owner_followup_invalid'):
                client.request(ADD, **dict(submission, prompt='An unrelated change.'))
            with queue._connect() as conn:
                assert [row[0] for row in conn.execute('SELECT message_id FROM v2_inbound_messages')] == [first]
                assert [tuple(row) for row in conn.execute('SELECT id, status FROM v2_owner_held_followups')] == [
                    (followup, 'queued')]
        finally:
            provider.release.set()

        ready(client, first)
        if lost == TAKE:
            with subscribed(client, 'owner_work') as (prior, changed):
                assert prior['followups'][0]['status'] == 'queued'
                lose_reply(monkeypatch, daemon.ipc, client, TAKE, message_id=first)
                assert changed()['followups'][0]['status'] == 'needs_attention'
            # Status and recovery reads are the only safe automatic steps after an uncertain pickup.
            for _ in range(2):
                assert client.request('experimental_owner_status', message_id=first)['status'] == 'started_unconfirmed'
                items = client.request('experimental_owner_recovery_list')['items']
                assert [(i['message_id'], i['status']) for i in items] == [(first, 'started_unconfirmed')]
                held = client.request('experimental_owner_followup_list')['items']
                assert [item['id'] for item in held] == [followup]
            assert history_ids(history) == ['inbound:' + first]
            with queue._connect() as conn:
                checkpoint = conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?',
                                          (first,)).fetchone()[0]
                assert json.loads(checkpoint)['metadata']['owner_read_desktop_pickup_started']['status'] == 'started_unconfirmed'
                assert [row[0] for row in conn.execute('SELECT message_id FROM v2_inbound_messages')] == [first]
            assert provider.calls == 1
            return

        pickup = client.request(TAKE, message_id=first)
        token = pickup['acknowledgement_token']
        assert pickup['delivery_status'] == 'started_unconfirmed'
        receipt = dict(message_id=first, acknowledgement_token=token)
        if lost == ACK:
            lose_reply(monkeypatch, daemon.ipc, client, ACK, **receipt)
            client = V2DaemonClient(daemon.ipc.socket_path)
            wrong = ('a' if token[0] != 'a' else 'b') + token[1:]
            with pytest.raises(RuntimeError, match='owner_desktop_ack_unavailable'):
                client.request(ACK, message_id=first, acknowledgement_token=wrong)
        assert client.request(ACK, **receipt)['status'] == 'client_acknowledged'
        ready(client, followup)
        second = client.request(TAKE, message_id=followup)
        assert client.request(ACK, message_id=followup,
                              acknowledgement_token=second['acknowledgement_token'])['status'] == 'client_acknowledged'
        assert history_ids(history) == ['inbound:' + first, 'outbound:owner:' + first,
                                        'inbound:' + followup, 'outbound:owner:' + followup]
        with queue._connect() as conn:
            assert conn.execute('SELECT count(*) FROM v2_inbound_messages').fetchone()[0] == 0
            assert [tuple(row) for row in conn.execute('SELECT id,status FROM v2_owner_held_followups')] == [
                (followup, 'released')]
            assert {row[0] for row in conn.execute('SELECT message_id FROM v2_trusted_owner_ingress')} == {first, followup}
        assert provider.calls == 2


@pytest.mark.parametrize('withdrawal', ['before_pickup', 'before_ack', 'after_lost_ack'])
def test_s4_withdraw_calendar_source(f, tmp_path, monkeypatch, withdrawal):
    connect_calendar(f)
    wire = Wire(PAGE)
    model = ScriptedProvider()
    with calendar_worker(f, tmp_path, wire, model, socket=True) as (daemon, _, history, client):
        key = client.request('experimental_owner_ingress', prompt=GOAL)['message_id']
        ready(client, key)
        if withdrawal != 'before_pickup':
            pickup = client.request(TAKE, message_id=key)
            assert TITLE in pickup['message'] and pickup['private_calendar']
            receipt = dict(message_id=key, acknowledgement_token=pickup['acknowledgement_token'])
            if withdrawal == 'after_lost_ack':
                lose_reply(monkeypatch, daemon.ipc, client, ACK, **receipt)
                assert TITLE in str(client.request('desktop_conversation_history', user='owner', include_private_cards=True))
        event = history.list(owner_user_id='owner')[-1]
        zone = ZoneInfo(f.accounts.users.timezone('owner'))
        day = datetime.fromisoformat(event.created_at).astimezone(zone).date().isoformat()
        with subscribed(client, 'conversation', local_date=day) as (prior, changed):
            assert prior['private_cards_checked'] is True
            assert (TITLE in str(prior)) == (withdrawal == 'after_lost_ack')
            f.accounts.revoke_grant(f.owner, grant_id='grant', expected_revision=1)
            if withdrawal == 'after_lost_ack':
                assert TITLE not in str(changed())
        if withdrawal != 'after_lost_ack':
            result = client.request(TAKE, message_id=key) if withdrawal == 'before_pickup' else client.request(ACK, **receipt)
            assert result['status'] == ('failed' if withdrawal == 'before_pickup' else 'started_unconfirmed')
            assert result['failure_code'] == 'source_changed' and TITLE not in str(result)
        else:
            assert client.request('experimental_owner_status', message_id=key)['status'] == 'client_acknowledged'
        assert TITLE not in str(client.request('desktop_conversation_history', user='owner', include_private_cards=True))
        assert TITLE not in str(client.request('experimental_owner_recovery_list'))
        assert all(TITLE not in row.content for row in history.list(owner_user_id='owner'))
        assert all(TITLE not in request.prompt for request in model.requests)
        assert len(wire.calls) == 1


def test_s4_private_history_deadline_after_lost_ack(f, tmp_path, monkeypatch):
    from alphonse.agent_v2 import desktop_views, reminder_watch
    from alphonse.agent_v2.core.intelligence.simple_loop import owner_calendar

    connect_calendar(f, grant=False)
    expiry = datetime.now(timezone.utc) + timedelta(days=1)
    f.accounts.save_grant(f.owner, grant_id='grant', connection_id='one', expected_revision=0,
                          beneficiary_user_id='owner', operations=['calendar_read'], resources=[CALENDAR_ID],
                          recipient_user_ids=['owner'], expires_at=expiry.isoformat())
    wire = Wire(PAGE)
    with calendar_worker(f, tmp_path, wire, ScriptedProvider(), socket=True) as (daemon, _, history, client):
        key = client.request('experimental_owner_ingress', prompt=GOAL)['message_id']
        ready(client, key)
        pickup = client.request(TAKE, message_id=key)
        lose_reply(monkeypatch, daemon.ipc, client, ACK, message_id=key,
                   acknowledgement_token=pickup['acknowledgement_token'])
        event = history.list(owner_user_id='owner')[-1]
        zone = ZoneInfo(f.accounts.users.timezone('owner'))
        scope = {'local_date': datetime.fromisoformat(event.created_at).astimezone(zone).date().isoformat()}
        # Advance only the permission and monitor clocks. No write or sweep
        # tells the subscription that its permission is about to expire.
        due = time.monotonic() + 1

        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return (expiry + timedelta(seconds=time.monotonic() - due)).astimezone(tz)

        for module in (owner_calendar, desktop_views, reminder_watch):
            monkeypatch.setattr(module, 'datetime', Clock)
        home = SimpleNamespace(client=client, path=str(client.socket_path) + '.watch', owner='owner')
        with watch(home, 'conversation', scope) as stream:
            start = notice(stream, 'ready')
            params = dict(view='conversation', user='owner', scope=scope, generation=start['generation'])
            before = client.request('desktop_view_snapshot', **params)
            assert TITLE in str(before['data']) and before['expires_at'] == expiry.isoformat()
            legacy = client.request('desktop_conversation_history', user='owner', include_private_cards=True, **scope)
            assert TITLE in str(legacy) and legacy['expires_at'] == expiry.isoformat()
            changed = notice(stream, 'changed')
            after = client.request('desktop_view_snapshot', **params)
            assert after['revision'] == changed['revision'] > before['revision']
            assert TITLE not in str(after) and 'expires_at' not in after
            assert 0 <= time.monotonic() - due < 1
        assert len(wire.calls) == 1


def test_s4_expired_clarification_at_reconnect(desktop, monkeypatch):
    # Legacy task questions carry a TTL. Owner questions instead use explicit
    # pending checks, verified separately below.
    daemon, store, owner, _, _ = desktop
    record = store.create_question(task=TaskState(task_id='shopping', user=owner, goal='Choose a grocery pickup time'),
                                   question='Would the morning pickup slot work?', expires_in_seconds=60)
    with TemporaryDirectory(dir='/tmp') as directory:
        server = V2DaemonServer(daemon, Path(directory) / 's')
        server.start()
        try:
            client = V2DaemonClient(server.socket_path)
            assert [q['question_id'] for q in poll(client.request, owner)['questions']] == [record.question_id]
            deadline = datetime.fromisoformat(record.expires_at)
            monkeypatch.setattr(questions, '_now', lambda: deadline + timedelta(seconds=1))
            resumed = V2DaemonClient(server.socket_path)
            assert poll(resumed.request, owner, client='reconnected')['questions'] == []
            assert not resumed.request('answer_question', question_id=record.question_id, user=owner,
                                       payload={'text': 'Yes'})['handled']
            assert store.get_question(record.question_id).status == 'expired'
            assert daemon.runtime.queue.size() == 0
        finally:
            server.stop()
            assert server.wait_quiescent(3)


def test_s4_obsolete_owner_question_after_lost_ack(f, tmp_path, monkeypatch):
    class Clarify(PausedProvider):
        def generate_json(self, request):
            if request.metadata.get('owner_reasoning_review'):
                return super().generate_json(request)
            self.calls += 1
            choice = dict(kind='question', tool_id=None, arguments=None, text='Which apples?')
            return InferenceResult(json_value=choice, raw_response=json.dumps(choice),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    provider = Clarify()
    with calendar_worker(f, tmp_path, Wire(), provider, socket=True) as (daemon, queue, history, client):
        key = client.request('experimental_owner_ingress', prompt='Help me choose apples.')['message_id']
        ready(client, key)
        draft = client.request(TAKE, message_id=key)
        assert client.request('experimental_owner_questions')['questions'] == []
        with subscribed(client, 'questions') as (prior, changed):
            assert prior['questions'] == []
            lose_reply(monkeypatch, daemon.ipc, client, ACK, message_id=key,
                       acknowledgement_token=draft['acknowledgement_token'])
            question, = changed()['questions']
            assert question['message_id'] == key and question['waiting_for_reply']
            assert client.request('experimental_owner_questions')['questions'] == [question]
            client.request('experimental_owner_dismiss_question', message_id=key)
            assert changed()['questions'] == []
        resumed = V2DaemonClient(daemon.ipc.socket_path)
        assert resumed.request('experimental_owner_questions')['questions'] == []
        with pytest.raises(RuntimeError, match='owner_question_context_unavailable'):
            resumed.request('experimental_owner_ingress', prompt='Green apples.', reply_to_message_id=key,
                            require_pending_question=True, pending_question_text=question['question'])
        assert history_ids(history) == ['inbound:' + key, 'outbound:owner:' + key]
        assert queue.size() == 0 and provider.calls == 1
