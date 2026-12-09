"""Disposable daemon and OAuth controls for automatic Inbox renewal."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from oauthlib.oauth2 import InvalidGrantError, TemporarilyUnavailableError
from requests.exceptions import ReadTimeout

from alphonse.agent_v2.accounts import GMAIL_CONTENT_OPERATION, GMAIL_READ_SCOPE
from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail import OwnerGmailService
from alphonse.agent_v2.integrations.oauth import OAuthError
from test_gmail_adapter import Wire
from test_oauth_lifecycle import connect, expire
from test_owner_calendar import calendar_worker, worker_status
from test_owner_gmail import f  # noqa: F401
from test_owner_integration_diagnostic_replies import DiagnosticScript, answer, check_inbox, pickup_and_ack, review
from test_owner_self_diagnosis import card, fixture_runtime, scope_values


@pytest.mark.parametrize('operation', ['mail_read', GMAIL_CONTENT_OPERATION])
@pytest.mark.parametrize('complete', [True, False])
def test_one_request_renews_and_checks_the_same_inbox(f, tmp_path, operation, complete):
    connect(f)
    f.accounts.save_grant(f.owner, **scope_values(operation))
    expire(f)
    before = f.store.get('one')
    wire = Wire({'id': 'INBOX', **({'messagesUnread': 0} if complete else {})})
    reply = 'Gmail access was renewed. Gmail responded without a count, so the Inbox count remains unverified.'
    model = DiagnosticScript([check_inbox, lambda _: answer(reply), *([] if complete else [review(reply)])])
    with calendar_worker(f, tmp_path, None, model, socket=True,
                         configure_runtime=fixture_runtime(f, wire)) as (_, _, _, client):
        task, delivered = pickup_and_ack(client, 'Check my Gmail Inbox unread count.')
        diagnostic = card(client, task)
        assert diagnostic['maintenance']['disposition'] == 'maintenance_confirmed'
        assert diagnostic['maintenance']['phase'] == 'credential'
        assert diagnostic['maintenance']['receipt_id'] != diagnostic['receipt_id']
        assert 'count' not in diagnostic['maintenance'] and 'action' not in diagnostic
        assert diagnostic['contact'] == 'yes'
        assert len(wire.calls) == 1 and f.service.clients['google'].refresh_count == 1
        if complete:
            assert diagnostic['disposition'] == 'verified' and diagnostic['count'] == 0
            assert 'unread messages: 0' in delivered.lower()
        else:
            assert diagnostic['disposition'] == 'incomplete' and 'count' not in diagnostic
            assert delivered == reply
    after = f.store.get('one')
    assert after.connection['revision'] == before.connection['revision']
    assert after.credential_generation == before.credential_generation + 1


@pytest.mark.parametrize('failure, disposition, action, healthy', [
    (TemporarilyUnavailableError, 'transport_failed', None, True),
    (InvalidGrantError, 'reconnect_required', 'reconnect', False),
    (ReadTimeout, 'unknown', None, True),
])
def test_refresh_failure_returns_the_supported_outcome(f, tmp_path, failure, disposition, action, healthy):
    connect(f)
    f.accounts.save_grant(f.owner, **scope_values('mail_read'))
    expire(f)
    wire = Wire()
    def stop():
        raise failure()
    f.service.clients['google'].on_refresh = stop
    reply = 'The Inbox count remains unverified.'
    model = DiagnosticScript([check_inbox, lambda _: answer(reply), review(reply)])
    with calendar_worker(f, tmp_path, None, model, socket=True,
                         configure_runtime=fixture_runtime(f, wire)) as (_, _, _, client):
        task, delivered = pickup_and_ack(client, 'Check my Gmail Inbox unread count.')
        assert delivered == reply
        diagnostic = card(client, task)
        assert diagnostic['disposition'] == disposition and diagnostic['contact'] == 'no'
        assert diagnostic.get('action', {}).get('kind') == action
        assert 'maintenance' not in diagnostic and 'count' not in diagnostic
    assert not wire.calls and f.service.clients['google'].refresh_count == 1
    assert (f.store.get('one').connection['status'] == 'connected') == healthy
    if failure is ReadTimeout:
        binding = OwnerGmailService(f.accounts, lambda _: f.service).binding('owner')
        with pytest.raises(OAuthError, match='oauth_operation_in_progress'):
            f.service.renew_gmail_inbox(f.owner, binding, guard=lambda: None)
        assert f.service.clients['google'].refresh_count == 1


def test_two_requests_share_one_refresh(f):
    connect(f)
    f.accounts.save_grant(f.owner, **scope_values('mail_read'))
    expire(f)
    binding = OwnerGmailService(f.accounts, lambda _: f.service).binding('owner')
    entered, release, joined = Event(), Event(), Event()

    def refresh():
        entered.set()
        assert release.wait(4)

    follower_checks = 0

    def follower_guard():
        nonlocal follower_checks
        follower_checks += 1
        # The second check happens while waiting on the shared exchange.
        if follower_checks == 2:
            joined.set()

    f.service.clients['google'].on_refresh = refresh
    with ThreadPoolExecutor(2) as pool:
        leader = pool.submit(f.service.renew_gmail_inbox, f.owner, binding, guard=lambda: None)
        try:
            assert entered.wait(4)
            follower = pool.submit(f.service.renew_gmail_inbox, f.owner, binding, guard=follower_guard)
            assert joined.wait(4)
        finally:
            release.set()
        assert leader.result(4) == follower.result(4) == binding['credential_generation'] + 1
    assert f.service.clients['google'].refresh_count == 1


def test_revoked_grant_prevents_refresh_persistence(f):
    connect(f)
    f.accounts.save_grant(f.owner, **scope_values('mail_read'))
    expire(f)
    binding = OwnerGmailService(f.accounts, lambda _: f.service).binding('owner')
    f.service.clients['google'].on_refresh = lambda: f.accounts.revoke_grant(
        f.owner, grant_id=binding['grant_id'], expected_revision=binding['grant_revision'])
    with pytest.raises(OAuthError, match='oauth_inbox_refresh_unconfirmed'):
        f.service.renew_gmail_inbox(f.owner, binding, guard=lambda: None)
    assert f.store.get('one').credential_generation == binding['credential_generation']


def test_cancel_during_refresh_prevents_inbox_read(f, tmp_path):
    connect(f)
    f.accounts.save_grant(f.owner, **scope_values(GMAIL_CONTENT_OPERATION))
    expire(f)
    wire = Wire()
    entered, release = Event(), Event()

    def refresh():
        entered.set()
        assert release.wait(5)

    f.service.clients['google'].on_refresh = refresh
    model = DiagnosticScript([check_inbox])
    with calendar_worker(f, tmp_path, None, model, socket=True,
                         configure_runtime=fixture_runtime(f, wire)) as (_, _, _, client):
        task = client.request('experimental_owner_ingress', prompt='Check the Gmail Inbox unread count.')['message_id']
        try:
            assert entered.wait(5)
            assert client.request('experimental_owner_stop_conversation', message_id=task)['status'] == 'cancel_requested'
        finally:
            release.set()
        assert worker_status(lambda: client.request('experimental_owner_status', message_id=task)['status']) == 'failed'
        assert not wire.calls
    assert f.service.clients['google'].refresh_count == 1
