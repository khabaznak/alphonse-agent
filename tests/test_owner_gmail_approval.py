"""Desktop's owner IPC through the production Gmail client and a disposable Google wire."""
from dataclasses import dataclass, field
import json
import time

import pytest
import requests

from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail_search import OwnerGmailSearchService
from alphonse.agent_v2.integrations.gmail_approval import GmailApprovalBroker
from alphonse.agent_v2.services.project_check_worker import CheckStopped
from test_google_mcp import Response, Session, approval_result, envelope
from test_owner_calendar import worker_status
from test_owner_gmail import f
from test_owner_gmail_search_conversation import (
    BODY, GOAL, SUBJECT, ScriptedSummary, calendar_worker, inbox_fixture, seed_mail,
)


@dataclass
class GoogleMailbox:
    always: set = field(default_factory=set)
    grants: dict = field(default_factory=dict)
    challenges: list = field(default_factory=list)
    completed: list = field(default_factory=list)

    def post(self, url, **options):
        assert url == 'https://gmailmcp.googleapis.com/mcp/v1'
        wire = options['json']
        params = wire['params']
        assert params['_meta']['io.modelcontextprotocol/clientCapabilities'] == {'elicitation': {'form': {}}}
        tool, arguments = params['name'], params['arguments']
        if 'requestState' in params:
            assert self.grants.pop(params['requestState']) == (tool, arguments)
            choice = params['inputResponses']['approval_choice']['content']['approval_choice']
            if choice == 'DENY_ONCE':
                return Response(envelope({'resultType': 'complete', 'isError': True}, request_id=wire['id']))
            if choice == 'ALLOW_TOOL_ALWAYS':
                self.always.add(tool)
            else:
                assert choice == 'ALLOW_ONCE'
        elif tool not in self.always:
            challenge = approval_result()
            state = f'private-state-{len(self.challenges)}'
            challenge['requestState'] = state
            self.grants[state] = (tool, arguments)
            self.challenges.append(tool)
            return Response(envelope(challenge, request_id=wire['id']))

        self.completed.append(tool)
        mail = inbox_fixture().responses[-1]
        metadata = {key: value for key, value in mail.items() if key != 'payload'}
        if tool == 'search_threads':
            assert 'in:inbox' in arguments['query']
            payload = {'threads': [{'id': 'fixture-thread', 'messageCount': 1, 'messages': [metadata]}]}
        else:
            assert tool == 'get_message' and arguments['messageId'] == mail['id']
            payload = metadata
            if arguments['messageFormat'] == 'FULL_CONTENT':
                payload.update(subject=SUBJECT, plaintextBody=BODY)
        return Response(envelope({'resultType': 'complete', 'structuredContent': payload}, request_id=wire['id']))


def configure(fixture, google, monkeypatch):
    seed_mail(fixture)
    session = Session(None)
    session.post = google.post
    monkeypatch.setattr(requests, 'Session', lambda: session)

    def prepare(runtime):
        runtime.owner_gmail_search_service = OwnerGmailSearchService(fixture.accounts, lambda _: fixture.service)

    return prepare


def approval(client, tool):
    stop = time.monotonic() + 5
    while time.monotonic() < stop:
        response = client.request('owner_gmail_approval_list')
        if response['items']:
            row, = response['items']
            assert set(row) == {'approval_id', 'choices', 'tool'} and row['tool'] == tool
            assert set(row['choices']) == {'ALLOW_ONCE', 'ALLOW_TOOL_ALWAYS', 'DENY_ONCE'}
            assert not any(value in json.dumps(row) for value in ('private-state', SUBJECT, BODY))
            return row['approval_id']
        time.sleep(0.02)
    pytest.fail('No pending Gmail approval')


def test_google_remembers_search_and_read_for_second_desktop_run(f, tmp_path, monkeypatch):
    google, model = GoogleMailbox(), ScriptedSummary()
    prepare = configure(f, google, monkeypatch)
    with calendar_worker(f, tmp_path, None, model, socket=True, configure_runtime=prepare) as (_, _, _, client):
        def send():
            model.prompts.clear()
            return client.request('experimental_owner_ingress', prompt=GOAL)['message_id']

        def review(mid):
            assert worker_status(lambda: client.request('experimental_owner_status', message_id=mid)['status']) == 'ready'
            draft = client.request('experimental_owner_take_draft', message_id=mid)
            assert SUBJECT in draft['message'] and BODY in model.prompts[-1]
            client.request('experimental_owner_ack_draft', message_id=mid,
                           acknowledgement_token=draft['acknowledgement_token'])
            assert client.request('owner_gmail_approval_list') == {'items': []}

        first = send()
        for tool in ('search', 'read'):
            approval_id = approval(client, tool)
            with pytest.raises(RuntimeError, match='owner_gmail_approval_payload_denied'):
                client.request('owner_gmail_approval_choose', approval_id=approval_id,
                               choice='ALLOW_TOOL_ALWAYS', actor='fixture')
            assert client.request('owner_gmail_approval_choose', approval_id=approval_id,
                                  choice='ALLOW_TOOL_ALWAYS') == {'status': 'accepted'}
            with pytest.raises(RuntimeError, match='owner_gmail_approval_unavailable'):
                client.request('owner_gmail_approval_choose', approval_id=approval_id, choice='ALLOW_TOOL_ALWAYS')
        review(first)
        second = send()
        assert second != first
        review(second)

    assert google.challenges == ['search_threads', 'get_message']
    assert google.completed == ['search_threads', 'get_message', 'get_message'] * 2


def test_once_asks_again_and_denial_stops_search(f, tmp_path, monkeypatch):
    google, model = GoogleMailbox(), ScriptedSummary()
    prepare = configure(f, google, monkeypatch)
    with calendar_worker(f, tmp_path, None, model, socket=True, configure_runtime=prepare) as (daemon, _, _, client):
        first = client.request('experimental_owner_ingress', prompt=GOAL)['message_id']
        client.request('owner_gmail_approval_choose', approval_id=approval(client, 'search'), choice='ALLOW_ONCE')
        client.request('owner_gmail_approval_choose', approval_id=approval(client, 'read'), choice='DENY_ONCE')
        assert worker_status(lambda: daemon.owner_message_status(first)) == 'ready'
        assert 'declined' in daemon.take_owner_desktop_draft(first)['message']

        model.prompts.clear()
        second = client.request('experimental_owner_ingress', prompt=GOAL)['message_id']
        client.request('owner_gmail_approval_choose', approval_id=approval(client, 'search'), choice='DENY_ONCE')
        assert worker_status(lambda: daemon.owner_message_status(second)) == 'ready'
    assert google.challenges == ['search_threads', 'get_message', 'search_threads']
    assert google.completed == ['search_threads']


def test_revoking_gmail_grant_while_waiting_prevents_google_resume(f, tmp_path, monkeypatch):
    google = GoogleMailbox()
    prepare = configure(f, google, monkeypatch)
    with calendar_worker(f, tmp_path, None, ScriptedSummary(), socket=True, configure_runtime=prepare) as (_, _, _, client):
        client.request('experimental_owner_ingress', prompt=GOAL)
        approval(client, 'search')
        f.accounts.revoke_grant(f.owner, grant_id='content', expected_revision=1)
        for _ in range(100):
            if client.request('owner_gmail_approval_list') == {'items': []}:
                break
            time.sleep(0.02)
        else:
            pytest.fail('Revoked Gmail approval still visible')
    assert google.challenges == ['search_threads'] and google.completed == []


def test_expired_approval_is_removed():
    broker = GmailApprovalBroker()
    with pytest.raises(CheckStopped, match='gmail_provider_approval_expired'):
        broker.ask('owner', 'search', ('ALLOW_ONCE',), guard=lambda: None, wait_seconds=0.01)
    assert broker.list('owner') == []
