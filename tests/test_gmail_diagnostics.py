"""Exercise Gmail diagnostic evidence with disposable grants and provider responses."""
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone

import pytest

from alphonse.agent_v2.accounts import GMAIL_CONTENT_OPERATION
from alphonse.agent_v2.core.intelligence.simple_loop.integration_diagnostics import model_projection
from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail import (
    OwnerGmailService, probe_owner_gmail, valid_gmail_diagnostic_locked,
)
from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail_search import OwnerGmailSearchService
from alphonse.agent_v2.integrations.gmail import GmailHTTPError
from alphonse.agent_v2.services.project_check_worker import CheckStopped
from test_gmail_adapter import Wire
from test_oauth_lifecycle import connect
from test_owner_gmail import f


def grant_inbox(f, operation):
    f.accounts.save_grant(
        f.owner, grant_id='private-grant', connection_id='private-account', expected_revision=0,
        beneficiary_user_id='owner', operations=[operation], resources=['INBOX'],
        recipient_user_ids=['owner'], expires_at=(datetime.now(timezone.utc) + timedelta(days=1)).isoformat(),
    )


def probe(f, response, *, guard=lambda: None, expected_connection_id=None):
    wire = Wire(response)
    direct = OwnerGmailService(f.accounts, lambda _: f.service, transport=wire)
    content = OwnerGmailSearchService(f.accounts, lambda _: f.service, transport=wire)
    if expected_connection_id is not None:
        return probe_owner_gmail(direct, content, 'owner', guard=guard,
                                 expected_connection_id=expected_connection_id), wire
    return probe_owner_gmail(direct, content, 'owner', guard=guard), wire


@pytest.mark.parametrize('operation', ['mail_read', GMAIL_CONTENT_OPERATION], ids=['count', 'content'])
@pytest.mark.parametrize('response,disposition,phase,contact,action', [
    ({'id': 'INBOX', 'messagesUnread': 0, 'extra': 'private-mail'},
     'verified', 'verification', 'yes', None),
    ({'id': 'INBOX', 'extra': 'private-mail'}, 'incomplete', 'verification', 'yes', None),
    (GmailHTTPError(403), 'denied', 'provider', 'yes', None),
    (GmailHTTPError(429), 'rate_limited', 'provider', 'yes', None),
    (GmailHTTPError(401), 'reconnect_required', 'provider', 'yes', 'reconnect'),
    (GmailHTTPError(503), 'transport_failed', 'provider', 'yes', None),
    (TimeoutError('private-failure-text'), 'transport_failed', 'provider', 'unknown', None),
    (GmailHTTPError(404), 'unknown', 'provider', 'yes', None),
])
def test_exact_label_read_reports_capability_and_contact(f, operation, response, disposition, phase, contact, action):
    connect(f, connection='private-account')
    grant_inbox(f, operation)
    before = f.store.get('private-account')
    payload, wire = probe(f, response)
    diagnostic = payload['diagnostic']
    assert diagnostic['configured'] == 'yes'
    assert (diagnostic['disposition'], diagnostic['phase'], diagnostic['contact']) == (disposition, phase, contact)
    assert diagnostic.get('action') == action
    assert diagnostic.get('count') == (0 if disposition == 'verified' else None)
    assert [path for path, _ in wire.calls] == ['labels/INBOX']
    assert f.store.get('private-account').credential_generation == before.credential_generation
    assert f.service.clients['google'].refresh_count == 0
    model = repr(model_projection(payload))
    assert not any(value in model for value in ('private-account', 'private-grant', 'private-mail',
                                                'private-failure-text', 'disposable-access'))
    with f.store._connect() as conn:
        assert valid_gmail_diagnostic_locked(conn, 'owner', payload)
        assert not valid_gmail_diagnostic_locked(conn, 'other', payload)
    f.accounts.revoke_grant(f.owner, grant_id='private-grant', expected_revision=1)
    with f.store._connect() as conn:
        assert not valid_gmail_diagnostic_locked(conn, 'owner', payload)


@pytest.mark.parametrize('operation', ['mail_read', GMAIL_CONTENT_OPERATION], ids=['count', 'content'])
@pytest.mark.parametrize('cause,disposition,credential,action', [
    ('expired', 'renewal_required', 'expired', 'renew_access'),
    ('busy', 'credential_busy', 'busy', None),
])
def test_credential_preflight_never_calls_provider_or_mutates(f, operation, cause, disposition, credential, action):
    connect(f, connection='private-account')
    grant_inbox(f, operation)
    if cause == 'expired':
        record = f.store.get('private-account')
        token = f.store.resolve_credentials(record)
        token['expires_at'] = '1'
        f.store.install_credentials('private-account', token, expected_generation=record.credential_generation)
    before = f.store.get('private-account')
    with f.service._lease('private-account') if cause == 'busy' else nullcontext():
        payload, wire = probe(f, {'id': 'INBOX', 'messagesUnread': 1})
    diagnostic = payload['diagnostic']
    assert (diagnostic['disposition'], diagnostic['phase'], diagnostic['contact']) == (disposition, 'credential', 'no')
    assert diagnostic['authorization'] == 'granted' and diagnostic['credential'] == credential
    assert diagnostic.get('action') == action
    assert not wire.calls
    assert f.store.get('private-account').credential_generation == before.credential_generation
    assert f.service.clients['google'].refresh_count == 0


def test_missing_grant_requires_one_exact_target_and_no_provider_contact(f):
    connect(f, connection='private-account')
    payload, wire = probe(f, {'id': 'INBOX', 'messagesUnread': 1})
    diagnostic = payload['diagnostic']
    assert (diagnostic['phase'], diagnostic['contact'], diagnostic['authorization']) == ('preflight', 'no', 'missing')
    assert diagnostic['disposition'] == 'missing_grant' and diagnostic['action'] == 'grant_access'
    assert payload['diagnostic_binding']['connection_id'] == 'private-account'
    assert 'grant_id' not in payload['diagnostic_binding']
    assert not wire.calls
    with f.store._connect() as conn:
        assert valid_gmail_diagnostic_locked(conn, 'owner', payload)
    grant_inbox(f, GMAIL_CONTENT_OPERATION)
    with f.store._connect() as conn:
        assert not valid_gmail_diagnostic_locked(conn, 'owner', payload)


@pytest.mark.parametrize('operation', ['mail_read', GMAIL_CONTENT_OPERATION], ids=['count', 'content'])
def test_explicit_recheck_cannot_read_another_account(f, operation):
    connect(f, connection='private-account')
    grant_inbox(f, operation)
    payload, wire = probe(f, {'id': 'INBOX', 'messagesUnread': 1}, expected_connection_id='different-account')
    assert payload['diagnostic']['disposition'] == 'unknown'
    assert payload['diagnostic']['contact'] == 'no'
    assert not wire.calls


def test_probe_cancellation_withholds_count(f):
    connect(f, connection='private-account')
    grant_inbox(f, GMAIL_CONTENT_OPERATION)
    wire = Wire({'id': 'INBOX', 'messagesUnread': 1})
    cancelled = False

    def cancel():
        nonlocal cancelled
        cancelled = True

    def guard():
        if cancelled:
            raise CheckStopped('cancelled', 'task_cancelled')

    wire.after = cancel
    direct = OwnerGmailService(f.accounts, lambda _: f.service, transport=wire)
    content = OwnerGmailSearchService(f.accounts, lambda _: f.service, transport=wire)
    with pytest.raises(CheckStopped, match='task_cancelled'):
        probe_owner_gmail(direct, content, 'owner', guard=guard)
    assert [path for path, _ in wire.calls] == ['labels/INBOX']


@pytest.mark.parametrize('operation', ['mail_read', GMAIL_CONTENT_OPERATION], ids=['count', 'content'])
def test_confirmed_renewal_and_incomplete_label_response_are_separate(f, operation):
    connect(f, connection='private-account')
    grant_inbox(f, operation)
    connected = f.store.get('private-account')
    expired = f.store.resolve_credentials(connected)
    expired['expires_at'] = '1'
    f.store.install_credentials('private-account', expired, expected_generation=connected.credential_generation)
    before = f.store.get('private-account')

    initial, wire = probe(f, {'id': 'INBOX'})
    assert initial['diagnostic']['action'] == 'renew_access' and not wire.calls
    maintenance = f.service.refresh_gmail_access(f.owner, connection_id='private-account',
        expected_revision=before.connection['revision'], grant_id='private-grant', grant_revision=1)
    after = f.store.get('private-account')
    assert maintenance['access_token_status'] == 'current'
    assert after.credential_generation > before.credential_generation
    assert f.service.clients['google'].refresh_count == 1
    assert 'count' not in maintenance

    follow_up, wire = probe(f, {'id': 'INBOX'}, expected_connection_id='private-account')
    assert follow_up['diagnostic']['disposition'] == 'incomplete'
    assert follow_up['diagnostic']['contact'] == 'yes'
    assert 'action' not in follow_up['diagnostic'] and 'count' not in follow_up
    assert [path for path, _ in wire.calls] == ['labels/INBOX']
    assert f.store.get('private-account').credential_generation == after.credential_generation
    assert f.service.clients['google'].refresh_count == 1
    with f.store._connect() as conn:
        assert not valid_gmail_diagnostic_locked(conn, 'owner', initial)
        assert valid_gmail_diagnostic_locked(conn, 'owner', follow_up)


@pytest.mark.parametrize('scenario,disposition,contact', [
    ('connection', 'transport_failed', 'unknown'),
    ('throttle', 'rate_limited', 'yes'),
    ('missing', 'unknown', 'yes'),
    ('incomplete', 'incomplete', 'yes'),
])
def test_remote_mcp_transport_distinguishes_responses_from_unknown_contact(f, monkeypatch, scenario, disposition, contact):
    import requests

    from test_google_mcp import Response, ScriptedSession, envelope

    connect(f, connection='private-account')
    grant_inbox(f, 'mail_read')
    response = {
        'connection': requests.ConnectionError('private-failure-text'),
        'throttle': Response(b'{}', status=429),
        'missing': Response(envelope({'isError': True, 'content': [{'text': 'Requested entity was not found.'}]})),
        'incomplete': Response(envelope({'structuredContent': {'labels': [{'labelId': 'INBOX'}]}})),
    }[scenario]
    session = ScriptedSession(response)
    monkeypatch.setattr(requests, 'Session', lambda: session)
    service = OwnerGmailService(f.accounts, lambda _: f.service)
    result = probe_owner_gmail(service, None, 'owner', guard=lambda: None)
    assert (result['diagnostic']['disposition'], result['diagnostic']['contact']) == (disposition, contact)
    [(_, request)] = session.calls
    assert request['json']['params']['name'] == 'list_labels'
    assert request['json']['params']['arguments'] == {}
    assert 'private-failure-text' not in repr(result)


def test_historical_diagnosis_preserves_authorized_fact_without_reviving_action(f):
    connect(f, connection='private-account')
    grant_inbox(f, 'mail_read')
    payload, _ = probe(f, GmailHTTPError(401))
    later = datetime.fromisoformat(payload['diagnostic']['expires_at']) + timedelta(seconds=1)
    with f.store._connect() as conn:
        assert not valid_gmail_diagnostic_locked(conn, 'owner', payload, now=later)
        assert valid_gmail_diagnostic_locked(conn, 'owner', payload, now=later, allow_historical=True)
        assert not valid_gmail_diagnostic_locked(conn, 'other', payload, now=later, allow_historical=True)
    f.accounts.revoke_grant(f.owner, grant_id='private-grant', expected_revision=1)
    with f.store._connect() as conn:
        assert not valid_gmail_diagnostic_locked(conn, 'owner', payload, now=later, allow_historical=True)
