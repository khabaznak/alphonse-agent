"""Restart an authorized managed Gmail acquisition only between accepted pages."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import sleep

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult
from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail_acquisition import OwnerGmailAcquisition
from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail_search import OwnerGmailSearchService
from alphonse.agent_v2.integrations.gmail import GmailTransport
from alphonse.agent_v2.integrations.google_mcp import GoogleMcpError
from test_gmail_adapter import McpWire
from test_owner_calendar import calendar_worker, worker_status
from test_owner_gmail import f
from test_owner_gmail_approval import approval
from test_owner_gmail_search_conversation import GOAL, ScriptedSummary, inbox_fixture, seed_mail

CURSOR = 'disposable-opaque-page-cursor'


@pytest.mark.parametrize('case', ['resume', 'grant_changed', 'provider_quota', 'owner_cancelled', 'deadline_expired',
     'approval_denied', 'provider_inflight', 'active_grant_changed'])
def test_managed_gmail_graceful_restart_preserves_exact_page_scope(f, monkeypatch, caplog, case):
    seed_mail(f)
    if case == 'deadline_expired':
        monkeypatch.setattr(
            'alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail_search.GMAIL_INTERACTIVE_REVIEW_SECONDS', 2)
    first = {key: value for key, value in inbox_fixture().responses[-1].items() if key != 'payload'}
    first['id'] = 'verified-first'
    second = dict(first, id='verified-second')
    summary = 'The first and second synthetic workshop messages were reviewed. [1] [2]'

    def preview(item, title):
        return dict(item, subject=title, snippet='Synthetic workshop finding.')

    def page(item, title, **extra):
        return {'threads': [{'messageCount': 1, 'messages': [preview(item, title)]}], **extra}

    daemon_ref = []
    page_saved = Event()
    dispatch_started = Event()
    release_dispatch = Event()

    class BoundaryWire(McpWire):
        def call(self, product, tool, arguments, **options):
            if case == 'approval_denied':
                choice = options['approval'](['ALLOW_ONCE', 'ALLOW_TOOL_ALWAYS', 'DENY_ONCE'])
                if choice == 'DENY_ONCE':
                    self.calls.append((tool, {'arguments': arguments}))
                    raise GoogleMcpError(403, 'approval_denied')
            result = super().call(product, tool, arguments, **options)
            if tool == 'search_threads' and arguments.get('pageToken') == CURSOR:
                if case == 'provider_inflight':
                    dispatch_started.set()
                    assert daemon_ref[0]._stop.wait(5)
                elif case == 'active_grant_changed':
                    dispatch_started.set()
                    assert release_dispatch.wait(5)
            return result

    first_page = page(first, 'First workshop record', nextPageToken=CURSOR)
    second_page = page(second, 'Second workshop record')
    original_pages = (first_page, second_page) if case in {'provider_inflight', 'active_grant_changed'} else (first_page,)
    original_wire = BoundaryWire(*original_pages)
    resumed_wire = BoundaryWire(*((
        GoogleMcpError(429, 'RESOURCE_EXHAUSTED'),
    ) if case == 'provider_quota' else (
        second_page, first, dict(first, subject='First workshop record',
            plaintextBody='First independently verified message.'), second,
        dict(second, subject='Second workshop record', plaintextBody='Second independently verified message.'),
    )))

    save_page = OwnerGmailAcquisition.save_page

    def stop_after_committed_page(journal, *args):
        save_page(journal, *args)
        if journal.checkpoint.receipt.lease_owner == 'gmail-before':
            page_saved.set()
            if case not in {'provider_inflight', 'active_grant_changed'}:
                assert daemon_ref[0]._stop.wait(5)

    monkeypatch.setattr(OwnerGmailAcquisition, 'save_page', stop_after_committed_page)

    class Planner(ScriptedSummary):
        def generate_json(self, request):
            assert CURSOR not in request.prompt
            return super().generate_json(request)

    class ReopenedPlanner(ScriptedSummary):
        def generate_json(self, request):
            assert CURSOR not in request.prompt
            assert 'First workshop record' in request.prompt
            self.prompts.append(request.prompt)
            if 'This is one batch in the same Gmail review.' in request.prompt:
                reply = {'sources': [1, 2] if case == 'resume' else [1]}
                return type_result('answer', json.dumps(reply))
            return type_result('answer', 'The first synthetic record was reviewed. [1]'
                               if case != 'resume' else summary)

    def type_result(kind, text):
        value = {'kind': kind, 'tool_id': None, 'arguments': None, 'text': text}
        return InferenceResult(json_value=value, raw_response=json.dumps(value),
                               usage={'input_tokens': 100, 'output_tokens': 45})

    def setup(wire):
        def configure(runtime):
            runtime.owner_gmail_search_service = OwnerGmailSearchService(
                f.accounts, lambda _: f.service, transport=GmailTransport(wire))
        return configure

    with TemporaryDirectory(prefix='g324-', dir='/private/tmp') as directory:
        root = Path(directory)
        with calendar_worker(f, root, original_wire, Planner(), socket=True, daemon_id='gmail-before',
                             configure_runtime=setup(original_wire)) as (daemon, queue, _, client):
            daemon_ref.append(daemon)
            mid = client.request('experimental_owner_ingress', prompt=GOAL, max_tool_actions=1)['message_id']
            old_approval = None
            if case == 'approval_denied':
                old_approval = approval(client, 'search')
                assert client.request('owner_gmail_approval_choose', approval_id=old_approval,
                                      choice='ALLOW_ONCE') == {'status': 'accepted'}
            assert page_saved.wait(5)
            if case in {'provider_inflight', 'active_grant_changed'}:
                assert dispatch_started.wait(5)
            if case == 'active_grant_changed':
                try:
                    f.accounts.revoke_grant(f.owner, grant_id='content', expected_revision=1)
                finally:
                    release_dispatch.set()
                assert worker_status(lambda: client.request('experimental_owner_status', message_id=mid)['status']) == 'failed'
                withdrawn = client.request('experimental_owner_status', message_id=mid)
                assert withdrawn['failure_code'] == 'gmail_review_access_changed'
                assert withdrawn['failure_recovery']['next_action'] == 'open_gmail_settings'
            if case == 'owner_cancelled':
                cancelled = client.request('experimental_owner_stop_conversation', message_id=mid)
                assert cancelled['status'] == 'cancel_requested'
                stopped = client.request('experimental_owner_status', message_id=mid)
                assert stopped['failure_code'] == 'gmail_review_stopped'
        assert [tool for tool, _ in original_wire.calls] == ['search_threads'] * (
            2 if case in {'provider_inflight', 'active_grant_changed'} else 1)
        with queue._connect() as conn:
            held = conn.execute('SELECT * FROM v2_owner_gmail_acquisitions WHERE message_id=?', (mid,)).fetchone()
            if case in {'owner_cancelled', 'active_grant_changed'}:
                assert held is None
            else:
                stage = 'active' if case == 'provider_inflight' else 'paused'
                assert held['stage'] == stage and CURSOR in held['envelope']
                original_scope = json.loads(held['envelope'])

        if case == 'resume':
            until = datetime.fromisoformat(original_scope['until'])
            outside = dict(second, id='after-original-window',
                           internalDate=str(int((until + timedelta(milliseconds=1)).timestamp() * 1000)))
            second_page['threads'].append({'messageCount': 1, 'messages': [preview(outside, 'Future record')]})

        if case == 'grant_changed':
            f.accounts.save_grant(f.owner, grant_id='content', connection_id='one', expected_revision=1,
                beneficiary_user_id='owner', operations=['mail_content_read'], resources=['INBOX'],
                recipient_user_ids=['owner'], expires_at=(datetime.now(timezone.utc) + timedelta(days=2)).isoformat())

        if case == 'deadline_expired':
            sleep(2.05)
        resumed_planner = ReopenedPlanner()
        with calendar_worker(f, root, resumed_wire, resumed_planner, socket=True, daemon_id='gmail-after',
                             configure_runtime=setup(resumed_wire)) as (_, queue, _, client):
            disposition = {
                'grant_changed': 'gmail_review_access_changed',
                'active_grant_changed': 'gmail_review_access_changed',
                'owner_cancelled': 'gmail_review_stopped',
                'provider_inflight': 'gmail_review_interrupted',
            }.get(case)
            expected = 'failed' if disposition else 'ready'

            if case == 'approval_denied':
                new_approval = approval(client, 'search')
                assert new_approval != old_approval
                with pytest.raises(RuntimeError, match='owner_gmail_approval_unavailable'):
                    client.request('owner_gmail_approval_choose', approval_id=old_approval, choice='ALLOW_ONCE')
                assert client.request('owner_gmail_approval_choose', approval_id=new_approval,
                                      choice='DENY_ONCE') == {'status': 'accepted'}

            def status():
                state = client.request('experimental_owner_status', message_id=mid)['status']
                return 'pending' if state == 'unavailable' else state

            assert worker_status(status) == expected
            if disposition:
                assert not resumed_wire.calls and not resumed_planner.prompts
                live = client.request('experimental_owner_status', message_id=mid)
                assert live['failure_code'] == disposition
                report = live['failure_recovery']
                assert report == {'kind': 'partial', 'interruption': disposition, 'scope_unverified': True,
                                  'rows': [], 'open_checks': 0, 'open_criteria': [], 'unresolved_action': False,
                                  'next_action': 'open_gmail_settings' if disposition == 'gmail_review_access_changed' else None}
                checked = client.request('desktop_conversation_history', user='owner', include_private_cards=True)
                [original] = [item for item in checked['messages'] if item['id'] == mid]
                assert original['failure_code'] == disposition and original['failure_recovery'] == report
                assert not any(item['role'] == 'assistant' for item in checked['messages'])
                assert all(value not in json.dumps(checked) + json.dumps(live) + caplog.text for value in (
                    CURSOR, 'First workshop record', 'Synthetic workshop finding.'))
                unverified = client.request('desktop_conversation_history', user='owner', include_private_cards=False)
                assert disposition not in json.dumps(unverified)
                with pytest.raises(RuntimeError, match='desktop_private_history_unavailable'):
                    client.request('desktop_conversation_history', user='other', include_private_cards=True)
                with queue._connect() as conn:
                    assert not conn.execute('SELECT 1 FROM v2_owner_gmail_acquisitions WHERE message_id=?', (mid,)).fetchone()
                    if case == 'grant_changed':
                        conn.execute("UPDATE v2_integrations SET enabled=0 WHERE integration_id='one'")
                if case == 'grant_changed':
                    without_settings = client.request('experimental_owner_status', message_id=mid)
                    assert without_settings['failure_recovery']['next_action'] is None
                if case == 'provider_inflight':
                    with queue._connect() as conn:
                        saved, = conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?',
                                              (mid,)).fetchone()
                        altered = json.loads(saved)
                        altered['metadata']['owner_gmail_review_disposition']['pending_sha256'] = '0' * 64
                        conn.execute('UPDATE v2_task_checkpoints SET task_state_json=? WHERE task_id=?',
                                     (json.dumps(altered), mid))
                    corrupted = client.request('desktop_conversation_history', user='owner', include_private_cards=True)
                    assert disposition not in json.dumps(corrupted)
                    assert CURSOR not in json.dumps(corrupted)
                    assert not resumed_wire.calls
                return
            draft = client.request('experimental_owner_take_draft', message_id=mid)
            page_count = '2 Gmail pages checked' if case == 'resume' else '1 Gmail page checked'
            assert page_count in draft['message']
            assert CURSOR not in json.dumps(draft)
            assert 'First workshop record' in json.dumps(draft['private_a2ui'])
            if case == 'resume':
                assert 'Second workshop record' in json.dumps(draft['private_a2ui'])
                assert 'Future record' not in json.dumps(draft)
            else:
                notice = {'provider_quota': 'Gmail reported a rate or quota limit.',
                          'approval_denied': 'Google approval was declined.',
                          'deadline_expired': 'The Gmail review reached its time limit.'}[case]
                assert notice in draft['message']
                assert 'Second workshop record' not in json.dumps(draft['private_a2ui'])
            if case == 'provider_quota':
                assert len(resumed_planner.prompts) == 1
                assert 'Synthetic workshop finding.' in resumed_planner.prompts[0]
                assert 'reviewed from previews' in draft['message']
            assert len(resumed_wire.calls) == {'resume': 5, 'provider_quota': 1, 'approval_denied': 1, 'deadline_expired': 0}[case]
            if resumed_wire.calls:
                original = original_wire.calls[0][1]['arguments']
                reopened = resumed_wire.calls[0][1]['arguments']
                assert resumed_wire.calls[0][0] == 'search_threads'
                assert reopened == {**original, 'pageToken': CURSOR}
            with queue._connect() as conn:
                assert not conn.execute('SELECT 1 FROM v2_owner_gmail_acquisitions WHERE message_id=?', (mid,)).fetchone()
                raw = json.loads(conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?',
                                             (mid,)).fetchone()[0])
                metadata = raw['metadata']
                reservations = metadata['single_loop_checkpoint']['budget']['reservations']
                assert sum(item['kind'] == 'tool' for item in reservations.values()) == 1
                observation, = [entry['gmail_search_observation'] for entry in metadata['owner_read_observations'].values()
                                if 'gmail_search_observation' in entry]
                assert observation['observed_at'] == original_scope['until']
                assert observation['window_start_at'] == original_scope['since']
            client.request('experimental_owner_ack_draft', message_id=mid,
                           acknowledgement_token=draft['acknowledgement_token'])
            checked = client.request('desktop_conversation_history', user='owner', include_private_cards=True)
            assert CURSOR not in json.dumps(checked)
            assert 'First workshop record' in json.dumps(checked)
            assert CURSOR not in caplog.text
