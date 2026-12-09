"""Self-diagnose controls through the daemon's authenticated Desktop socket."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from threading import Event

import pytest

from alphonse.agent_v2.accounts import GMAIL_CONTENT_OPERATION
from alphonse.agent_v2.core.intelligence.simple_loop import integration_diagnostics as receipts
from alphonse.agent_v2.core.intelligence.simple_loop import owner_diagnostic_history as history
from alphonse.agent_v2.ipc import V2DaemonClient
from test_gmail_adapter import Wire
from test_oauth_lifecycle import connect, expire
from test_owner_calendar import calendar_worker
from test_owner_gmail import f  # noqa: F401
from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail_search import OwnerGmailSearchService
from test_owner_integration_diagnostic_replies import (
    DiagnosticScript, answer, check_inbox, fixture_runtime as count_runtime, pickup_and_ack, review,
)


ES_BLOCKED = 'El recuento sigue sin verificarse. Renueva el acceso de Gmail en Ajustes.'
EN_BLOCKED = 'I could not verify the count. Grant Gmail Inbox access in Settings.'


def fixture_runtime(fixture, wire):
    def configure(runtime):
        count_runtime(fixture, wire)(runtime)
        runtime.owner_gmail_search_service = OwnerGmailSearchService(fixture.accounts,
                                                                    lambda _: fixture.service, transport=wire)
    return configure


def card(client, task):
    response = client.request('desktop_conversation_history', user='owner', include_private_cards=True)
    messages = [item for item in response['messages'] if item['id'] == f'owner:{task}']
    assert len(messages) == 1
    return messages[0].get('integration_diagnostic')


def scope_values(operation):
    expires = datetime.now(timezone.utc) + timedelta(hours=1)
    return dict(grant_id='dojo-grant', connection_id='one', expected_revision=0,
                resources=['INBOX'], operations=[operation], beneficiary_user_id='owner',
                recipient_user_ids=['owner'], expires_at=None if operation == GMAIL_CONTENT_OPERATION else expires.isoformat())


def start_recovery(client, task, action, *, target='one'):
    diagnostic = card(client, task)
    assert diagnostic['phase'] in {'preflight', 'credential'}
    assert diagnostic['contact'] == 'no'
    assert diagnostic['action']['kind'] == action
    assert not {'authority', 'diagnostic_binding', 'connection_id', 'grant_id'} & diagnostic.keys()
    assert client.request('desktop_integration_diagnostic_action', user='owner',
                          action_id=diagnostic['action']['id']) == {'status': 'settings', 'connection_id': target}
    return diagnostic['action']['id']


def complete_grant(client, task, action_id, operation='mail_read'):
    values = dict(scope_values(operation), diagnostic_action_id=action_id)
    assert client.request('optional_management', action='save_grant', values=values)['revision'] == 1
    diagnostic = card(client, task)
    assert diagnostic['maintenance']['change'] == 'grant'
    assert 'count' not in diagnostic['maintenance']
    assert diagnostic['maintenance']['receipt_id'] != action_id
    return diagnostic['action']['id']


@pytest.mark.parametrize('operation', ['mail_read', GMAIL_CONTENT_OPERATION])
def test_missing_grant_uses_one_action_and_verifies_zero_on_original_turn_after_restart(f, tmp_path, operation):
    connect(f)
    wire = Wire({'id': 'INBOX', 'messagesUnread': 0})
    model = DiagnosticScript([check_inbox, lambda _: answer(EN_BLOCKED), review(EN_BLOCKED)])
    configure = fixture_runtime(f, wire)
    with calendar_worker(f, tmp_path, None, model, socket=True, configure_runtime=configure) as (_, _, _, client):
        task, reply = pickup_and_ack(client, 'Check the Gmail Inbox unread count.')
        assert reply == EN_BLOCKED and not wire.calls
        action_id = start_recovery(client, task, 'grant_access')
        with pytest.raises(RuntimeError, match='integration_diagnostic_action_unavailable'):
            client.request('desktop_integration_diagnostic_action', user='other', action_id=action_id)
        with pytest.raises(RuntimeError, match='integration_diagnostic_action_unavailable'):
            client.request('desktop_integration_diagnostic_action', user='owner', action_id='f' * 32)
        with pytest.raises(RuntimeError, match='integration_diagnostic_action_unavailable'):
            client.request('optional_management', action='save_grant',
                           values=dict(scope_values(operation), connection_id='other', diagnostic_action_id=action_id))
        recheck_id = complete_grant(client, task, action_id, operation)
        assert not wire.calls
    with calendar_worker(f, tmp_path, None, model, socket=True, configure_runtime=configure,
                         daemon_id='self-diagnose-restarted') as (_, _, _, client):
        assert card(client, task)['action']['id'] == recheck_id
        for _ in range(2):
            assert client.request('desktop_integration_diagnostic_action', user='owner', action_id=recheck_id) == {
                'status': 'complete',
            }
        projection = card(client, task)
        assert projection['maintenance']['receipt_id'] == recheck_id
        assert projection['recheck']['receipt_id'] != recheck_id
        assert projection['recheck']['disposition'] == 'verified' and projection['recheck']['count'] == 0
        assert projection['recheck']['contact'] == 'yes' and 'action' not in projection
        unverified = client.request('desktop_conversation_history', user='owner')
        assert all('integration_diagnostic' not in row for row in unverified['messages'])
        client.request('optional_management', action='revoke_grant', values={'grant_id': 'dojo-grant', 'expected_revision': 1})
        withdrawn = card(client, task)
        assert withdrawn is None or {'action', 'recheck', 'maintenance'}.isdisjoint(withdrawn)
        with pytest.raises(RuntimeError, match='integration_diagnostic_action_unavailable'):
            client.request('desktop_integration_diagnostic_action', user='owner', action_id=recheck_id)
    assert [path for path, _ in wire.calls] == ['labels/INBOX']
    assert f.service.clients['google'].refresh_count == 0


def test_renewal_then_incomplete_probe_does_not_offer_settings_again(f, tmp_path, monkeypatch):
    # Historical manually offered renewal actions can still be completed
    # after an upgrade. Recheck remains a separate, read-only operation.
    from alphonse.agent_v2.core.intelligence.simple_loop import owner_gmail

    probe = owner_gmail.probe_owner_gmail
    monkeypatch.setattr(owner_gmail, 'probe_owner_gmail',
                        lambda *args, **kwargs: probe(*args, **{**kwargs, 'renew': False}))
    connect(f)
    f.accounts.save_grant(f.owner, **dict(scope_values(GMAIL_CONTENT_OPERATION), grant_id='other-grant'))
    f.accounts.save_grant(f.owner, **dict(scope_values('mail_read'), grant_id='grant'))
    expire(f)
    wire = Wire({'id': 'INBOX', 'response': 'sensitive-provider-marker'})
    model = DiagnosticScript([check_inbox, lambda _: answer(ES_BLOCKED), review(ES_BLOCKED)])
    with calendar_worker(f, tmp_path, None, model, socket=True,
                         configure_runtime=fixture_runtime(f, wire)) as (daemon, _, _, client):
        monkeypatch.setattr(daemon, 'optional_accounts', lambda _: f.service)
        task, reply = pickup_and_ack(client, 'Comprueba el recuento de mensajes no leídos de Gmail.')
        assert reply == ES_BLOCKED and not wire.calls
        before = f.store.get('one')
        action_id = start_recovery(client, task, 'renew_access')
        refreshed = client.request('optional_management', action='refresh_gmail_access', values=dict(
            connection_id='one', expected_revision=before.connection['revision'], grant_id='other-grant',
            grant_revision=1, diagnostic_action_id=action_id))
        assert refreshed['access_token_status'] == 'current'
        assert f.store.get('one').credential_generation > before.credential_generation
        assert not wire.calls
        maintenance = card(client, task)
        assert maintenance['maintenance']['change'] == 'credential'
        assert 'recheck' not in maintenance
        assert client.request('desktop_integration_diagnostic_action', user='owner',
                              action_id=maintenance['action']['id']) == {'status': 'complete'}
        result = card(client, task)
        assert result['recheck']['disposition'] == 'incomplete'
        assert result['recheck']['contact'] == 'yes'
        assert 'count' not in result['recheck'] and 'action' not in result
        assert 'sensitive-provider-marker' not in json.dumps(result)
        future = datetime.now(timezone.utc) + receipts.FRESHNESS + timedelta(seconds=1)
        monkeypatch.setattr(history, '_now', lambda: future)
        aged = card(client, task)
        assert aged['maintenance'] == result['maintenance'] and aged['recheck'] == result['recheck']
        assert 'action' not in aged
        with pytest.raises(RuntimeError, match='integration_diagnostic_action_unavailable'):
            client.request('desktop_integration_diagnostic_action', user='owner', action_id=maintenance['action']['id'])
    assert [path for path, _ in wire.calls] == ['labels/INBOX']
    assert f.service.clients['google'].refresh_count == 1


def test_cancel_fences_running_recheck_without_blocking_another_conversation(f, tmp_path):
    connect(f)
    entered, release = Event(), Event()
    wire = Wire({'id': 'INBOX', 'messagesUnread': 0})

    def pause():
        entered.set()
        assert release.wait(5)

    wire.after = pause

    model = DiagnosticScript([check_inbox, lambda _: answer(EN_BLOCKED), review(EN_BLOCKED),
                              lambda _: answer('An independent answer.')])
    with calendar_worker(f, tmp_path, None, model, socket=True,
                         configure_runtime=fixture_runtime(f, wire)) as (_, _, _, client):
        task, _ = pickup_and_ack(client, 'Check Gmail Inbox.')
        action_id = start_recovery(client, task, 'grant_access')
        recheck_id = complete_grant(client, task, action_id)
        probe_client = V2DaemonClient(client.socket_path, timeout_sec=10)
        with ThreadPoolExecutor() as executor:
            pending = executor.submit(probe_client.request, 'desktop_integration_diagnostic_action',
                                      user='owner', action_id=recheck_id)
            try:
                assert entered.wait(5)
                assert card(client, task)['recheck_status'] == 'checking'
                assert client.request('desktop_integration_diagnostic_action', user='owner',
                                      action_id=recheck_id) == {'status': 'checking'}
                _, independent = pickup_and_ack(client, 'Give me an unrelated brief response.')
                assert independent == 'An independent answer.'
                assert client.request('desktop_integration_diagnostic_cancel', user='owner',
                                      action_id=recheck_id) == {'status': 'cancelled'}
            finally:
                release.set()
            pending.result(timeout=6)
        result = card(client, task)
        assert result['recheck_status'] == 'cancelled' and 'recheck' not in result
        assert len(wire.calls) == 1


def test_stale_recovery_action_cannot_start_settings(f, tmp_path, monkeypatch):
    connect(f)
    wire = Wire({'id': 'INBOX', 'messagesUnread': 0})
    model = DiagnosticScript([check_inbox, lambda _: answer(EN_BLOCKED), review(EN_BLOCKED)])
    with calendar_worker(f, tmp_path, None, model, socket=True,
                         configure_runtime=fixture_runtime(f, wire)) as (_, _, _, client):
        task, _ = pickup_and_ack(client, 'Check Gmail Inbox.')
        action_id = start_recovery(client, task, 'grant_access')
        future = datetime.now(timezone.utc) + receipts.FRESHNESS + timedelta(seconds=1)
        monkeypatch.setattr(history, '_now', lambda: future)
        assert 'action' not in card(client, task)
        with pytest.raises(RuntimeError, match='integration_diagnostic_action_unavailable'):
            client.request('optional_management', action='save_grant',
                           values=dict(scope_values('mail_read'), diagnostic_action_id=action_id))
        assert not wire.calls


def test_receipt_contract_for_disposable_meter_rejects_unverified_counts_and_private_fields(monkeypatch):
    monkeypatch.setitem(receipts.CAPABILITIES, ('fixture_meter', 'reading'), {'samples'})
    flags = dict(provider='fixture_meter', capability='reading', unit='samples', phase='verification',
                 contact='yes', configured='yes', authorization='granted')
    no_data = receipts.receipt(**flags, disposition='incomplete')
    assert 'count' not in no_data
    with pytest.raises(ValueError, match='integration_diagnostic_invalid'):
        receipts.receipt(**flags, disposition='verified')
    verified = receipts.receipt(**flags, disposition='verified', count=0)
    assert receipts.model_projection({'diagnostic': verified, 'authority': {'id': 'sensitive'}}) == verified
    assert receipts.model_projection({'diagnostic': dict(verified, token='private')}) is None
    assert receipts.model_projection({'schema_version': 1, 'status': 'partial'}) is None
