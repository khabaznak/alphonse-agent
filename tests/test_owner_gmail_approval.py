"""Desktop's owner IPC through the production Gmail client and a disposable Google wire."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import json
from threading import Event
import time

import pytest
import requests

from alphonse.agent_v2.core.inference.models import InferenceResult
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
            preview = dict(metadata, subject=SUBJECT, snippet='Pottery workshop update.')
            payload = {'threads': [{'id': 'fixture-thread', 'messageCount': 1, 'messages': [preview]}]}
        else:
            assert tool == 'get_message' and arguments['messageId'] == mail['id']
            payload = metadata
            if arguments['messageFormat'] == 'PLAIN_TEXT':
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


def test_stalled_widget_scan_preserves_desktop_and_gmail_ipc(f, tmp_path, monkeypatch):
    google = GoogleMailbox(always={'search_threads', 'get_message'})
    prepare_gmail = configure(f, google, monkeypatch)
    scan_started, allow_scan = Event(), Event()
    scans = []

    def stalled_scan():
        scans.append('entered')
        scan_started.set()
        assert allow_scan.wait(15)
        return []

    def prepare(runtime):
        prepare_gmail(runtime)
        runtime.skill_store.list_skills = stalled_scan

    with calendar_worker(f, tmp_path, None, ScriptedSummary(), socket=True, configure_runtime=prepare) as (daemon, _, _, client):
        optional = {'user': 'owner', 'widget_ids': ['care']}
        deferred = {'deferredWidgetContext': True, 'widgetIds': ['care']}
        initial = client.desktop_poll(client_id='desktop', user='owner')
        assert initial['widget_context']['widgets'] == [] and scans == []
        with ThreadPoolExecutor(max_workers=1) as pool:
            try:
                waiting = pool.submit(type(client)(client.socket_path, timeout_sec=15).request,
                                      'desktop_widget_context', **optional)
                assert scan_started.wait(5)
                for _ in range(35):
                    state = client.desktop_poll(client_id='desktop', user='owner', client_capabilities=deferred)
                    assert state['widget_context_deferred'] is True and 'widget_context' not in state
                legacy = client.desktop_poll(client_id='old-desktop', user='owner', client_capabilities={'widgetIds': ['care']})
                assert legacy['widget_context'] is None
                assert client.request('desktop_widget_context', **optional) == {
                    'daemon_id': daemon.daemon_id, 'widget_context': None}
                with pytest.raises(RuntimeError, match='question_respondent_required'):
                    client.request('desktop_widget_context', user='other', widget_ids=['care'])
                assert scans == ['entered'] and not waiting.done()
                assert client.ping()['status'] == 'ready'
                assert client.request('experimental_owner_status')['processing_ready'] is True

                mid = client.request('experimental_owner_ingress', prompt=GOAL)['message_id']
                assert worker_status(lambda: client.request('experimental_owner_status', message_id=mid)['status']) == 'ready'
                draft = client.request('experimental_owner_take_draft', message_id=mid)
                assert draft['kind'] == 'answer' and '1 message reviewed' in draft['message']
                client.request('experimental_owner_ack_draft', message_id=mid,
                               acknowledgement_token=draft['acknowledgement_token'])
                assert client.request('experimental_owner_status', message_id=mid)['status'] == 'client_acknowledged'
                assert not waiting.done()
            finally:
                allow_scan.set()
            assert waiting.result()['widget_context']['widgets'] == []
        assert client.request('desktop_widget_context', **optional)['widget_context']['member'] == 'owner'


@pytest.mark.parametrize('recovers', [True, False])
def test_initial_search_timeout_retries_same_scope_once_in_desktop(f, tmp_path, monkeypatch, caplog, recovers):
    searches = []

    class SlowFirstPage(GoogleMailbox):
        def post(self, url, **options):
            params = options['json']['params']
            if params['name'] == 'search_threads':
                assert 'requestState' not in params
                searches.append(params['arguments'])
                if len(searches) == 1 or not recovers:
                    raise requests.ReadTimeout('private transport diagnostic')
            return super().post(url, **options)

    google = SlowFirstPage(always={'search_threads', 'get_message'})
    prepare = configure(f, google, monkeypatch)
    model = ScriptedSummary(arguments={'query': '', 'lookback_days': 3})
    caplog.set_level('WARNING', logger=OwnerGmailSearchService.__module__)
    with calendar_worker(f, tmp_path, None, model, socket=True, configure_runtime=prepare) as (_, _, _, client):
        mid = client.request('experimental_owner_ingress', prompt='What needs my attention from Gmail in the last three days?')['message_id']
        assert worker_status(lambda: client.request('experimental_owner_status', message_id=mid)['status']) == 'ready'
        draft = client.request('experimental_owner_take_draft', message_id=mid)
        assert client.request('owner_gmail_approval_list') == {'items': []}
        assert len(searches) == 2 and searches[0] == searches[1] and 'in:inbox' in searches[0]['query']
        if recovers:
            assert SUBJECT in draft['message'] and '1 message reviewed · Past 3 days' in draft['message']
            assert google.completed == ['search_threads', 'get_message', 'get_message']
        else:
            assert draft['message'] == 'Gmail access was temporarily unavailable. Try again in a moment.'
            assert not google.completed
        client.request('experimental_owner_ack_draft', message_id=mid,
                       acknowledgement_token=draft['acknowledgement_token'])

    facts, = [record.args for record in caplog.records if record.msg == 'Gmail search diagnostics %s']
    assert facts['counts']['initial_search_retries'] == 1
    assert set(facts['timings_ms']) == {'initial_search', 'oauth_preflight'}
    assert BODY not in caplog.text and SUBJECT not in caplog.text and 'private transport diagnostic' not in caplog.text


def test_window_review_reaches_later_pages_after_an_oversized_body(f, tmp_path, monkeypatch):
    metadata = {key: value for key, value in inbox_fixture().responses[-1].items() if key != 'payload'}
    mailbox = {f'notice-{i}': dict(metadata, id=f'notice-{i}', subject=f'Disposable notice {i}',
                                   snippet='Confirm the workshop registration.' if i == 28 else 'Workshop update.')
               for i in range(1, 29)}
    calls = []

    class DisposableMailbox:
        def post(self, url, **options):
            assert url == 'https://gmailmcp.googleapis.com/mcp/v1'
            call = options['json']
            tool, arguments = call['params']['name'], call['params']['arguments']
            calls.append((tool, arguments))
            if tool == 'search_threads':
                assert arguments['view'] == 'THREAD_VIEW_MINIMAL' and 'in:inbox' in arguments['query']
                last_page = 'pageToken' in arguments
                members = list(mailbox.values())[20:] if last_page else list(mailbox.values())[:20]
                payload = {'threads': [{'id': f"thread-{member['id']}", 'messageCount': 1,
                                        'messages': [member]} for member in members]}
                if not last_page:
                    payload['nextPageToken'] = 'disposable-second-page'
            else:
                assert tool == 'get_message'
                member = mailbox[arguments['messageId']]
                payload = dict(member)
                if arguments['messageFormat'] == 'PLAIN_TEXT':
                    payload['plaintextBody'] = 'x' * (300 * 1024) if member['id'] == 'notice-1' else BODY
                else:
                    assert arguments['messageFormat'] in ('METADATA_ONLY', 'MINIMAL')
            return Response(envelope({'resultType': 'complete', 'structuredContent': payload}, request_id=call['id']))

    model = ScriptedSummary(
        arguments={'query': '', 'lookback_days': 1}, batch_sources=[28],
        summary=json.dumps({'title': 'Workshop mail', 'summary': 'Check the registration [1](#source-1).', 'actions': []}),
    )
    prepare = configure(f, DisposableMailbox(), monkeypatch)
    with calendar_worker(f, tmp_path, None, model, socket=True, configure_runtime=prepare) as (_, _, _, client):
        mid = client.request('experimental_owner_ingress', prompt='What needs my attention in today’s workshop mail?')['message_id']
        assert worker_status(lambda: client.request('experimental_owner_status', message_id=mid)['status']) == 'ready'
        draft = client.request('experimental_owner_take_draft', message_id=mid)
        by_id = {item['id']: item for item in draft['private_a2ui'][1]['updateComponents']['components']}
        assert by_id['scope']['text'].startswith('28 messages reviewed · Past 1 day · 2 Gmail pages checked')
        assert 'reviewed from previews' in by_id['scope']['text']
        assert 'gmail_coverage' not in by_id
        assert '[1] Disposable notice 28' == by_id['source_1_title']['text']
        assert 'Gmail preview' in by_id['source_1_meta']['text']
        assert 'Confirm the workshop registration.' in model.prompts[-1]
        assert 'disposable-second-page' not in draft['message']
        client.request('experimental_owner_ack_draft', message_id=mid,
                       acknowledgement_token=draft['acknowledgement_token'])

    assert [tool for tool, _ in calls[:2]] == ['search_threads', 'search_threads']
    assert calls[1][1] == {**calls[0][1], 'pageToken': 'disposable-second-page'}
    assert 1 < sum(args.get('messageFormat') == 'PLAIN_TEXT' for _, args in calls[2:]) <= 20


def test_desktop_announces_scope_and_continues_across_byte_and_page_batches(f, tmp_path, monkeypatch):
    metadata = {key: value for key, value in inbox_fixture().responses[-1].items() if key != 'payload'}
    members = [dict(metadata, id=f'notice-{i}', subject=f'Disposable notice {i}' + ('x' * 170 if i < 123 else ''),
                    snippet='Confirm registration by Friday.' if i == 123 else 'Workshop update. ' + 'x' * 180)
               for i in range(1, 124)]
    discovery_calls = []
    before_first, start_first, before_sixth, start_sixth = Event(), Event(), Event(), Event()

    class PagedMailbox:
        def post(self, url, **options):
            assert url == 'https://gmailmcp.googleapis.com/mcp/v1'
            call = options['json']
            params = call['params']
            assert 'requestState' not in params
            tool, arguments = params['name'], params['arguments']
            if tool == 'search_threads':
                index = len(discovery_calls)
                discovery_calls.append(arguments)
                if index == 0:
                    before_first.set()
                    assert start_first.wait(5)
                if index == 5:
                    before_sixth.set()
                    assert start_sixth.wait(5)
                payload = {'threads': [{'id': f"thread-{member['id']}", 'messageCount': 1, 'messages': [member]}
                                       for member in members[index * 20:(index + 1) * 20]],
                           'unused_fixture_field': 'x' * (360 * 1024)}
                if (index + 1) * 20 < len(members):
                    payload['nextPageToken'] = f'opaque-{index + 1}'
            else:
                assert tool == 'get_message' and len(discovery_calls) == 7
                payload = dict(members[int(arguments['messageId'].split('-')[-1]) - 1])
                if arguments['messageFormat'] == 'PLAIN_TEXT':
                    payload['plaintextBody'] = BODY
            return Response(envelope({'resultType': 'complete', 'structuredContent': payload}, request_id=call['id']))

    model = ScriptedSummary(
        arguments={'query': '', 'lookback_days': 30},
        batch_sources=[{'source': 123, 'quote': 'Confirm registration by Friday.'}],
        summary=json.dumps({'title': 'Workshop mail', 'summary': 'Confirm registration [1](#source-1).', 'actions': []}),
    )
    prepare = configure(f, PagedMailbox(), monkeypatch)
    with calendar_worker(f, tmp_path, None, model, socket=True, configure_runtime=prepare) as (_, _, history, client):
        mid = client.request('experimental_owner_ingress', prompt='What workshop mail needs my attention?')['message_id']
        try:
            assert before_first.wait(5)
            initial = client.request('experimental_owner_work_log', message_id=mid)['gmail_review']
            assert initial['lookback_days'] == 30
            assert datetime.fromisoformat(initial['end_at']) - datetime.fromisoformat(initial['start_at']) == timedelta(days=30)
            assert (initial['pages_checked'], initial['messages_reviewed']) == (0, 0)
            start_first.set()
            assert before_sixth.wait(5)
            progress = client.request('experimental_owner_work_log', message_id=mid)['gmail_review']
            assert progress == {**initial, 'pages_checked': 5, 'messages_reviewed': 100}
            assert client.request('owner_gmail_approval_list') == {'items': []}
        finally:
            start_first.set()
            start_sixth.set()
        assert worker_status(lambda: client.request('experimental_owner_status', message_id=mid)['status']) == 'ready'
        draft = client.request('experimental_owner_take_draft', message_id=mid)
        by_id = {item['id']: item for item in draft['private_a2ui'][1]['updateComponents']['components']}
        assert draft['kind'] == 'answer'
        assert by_id['scope']['text'] == '123 messages reviewed · Past 30 days · 7 Gmail pages checked · 103 reviewed from previews'
        assert 'gmail_coverage' not in by_id and by_id['source_1_title']['text'] == '[1] Disposable notice 123'
        assert 'Confirm registration by Friday.' in model.prompts[-1]
        assert any('This is one batch' in prompt and 'message_columns' in prompt for prompt in model.prompts)
        assert 'unused_fixture_field' not in model.prompts[-1] and 'opaque-' not in draft['message']
        client.request('experimental_owner_ack_draft', message_id=mid,
                       acknowledgement_token=draft['acknowledgement_token'])
        assert 'gmail_review' not in client.request('experimental_owner_work_log', message_id=mid)
        answer, = [event for event in history.list(owner_user_id='owner') if event.role == 'assistant']
        assert 'The selected Gmail review window ran from ' in answer.content
        assert 'The review finished within the selected window.' in answer.content
        assert 'Disposable notice' not in answer.content and 'Confirm registration' not in answer.content

    assert discovery_calls[1:] == [{**discovery_calls[0], 'pageToken': f'opaque-{i}'} for i in range(1, 7)]


@pytest.mark.parametrize('outcome', ['findings', 'nothing_relevant', 'analysis_failure'])
def test_desktop_finishes_same_window_beyond_30_pages_and_300_messages(f, tmp_path, monkeypatch, caplog, outcome):
    mail = inbox_fixture().responses[-1]
    metadata = {key: value for key, value in mail.items() if key != 'payload'}
    decisive_excerpt = 'Approve the kiln rental by Friday.'
    members = [dict(metadata, id=f'wide-{i}', subject=f'Fixture notice {i}',
                    snippet=decisive_excerpt if i == 311 else 'Workshop activity for the archive.')
               for i in range(1, 312)]
    searches = []
    waiting_for_last_page, resume_last_page = Event(), Event()

    class PagedMailbox:
        def post(self, url, **options):
            call = options['json']
            tool, args = call['params']['name'], call['params']['arguments']
            if tool == 'search_threads':
                index = len(searches)
                searches.append(args)
                if index == 31:
                    waiting_for_last_page.set()
                    assert resume_last_page.wait(5)
                payload = {'threads': [{'id': f"thread-{member['id']}", 'messageCount': 1, 'messages': [member]}
                                       for member in members[index * 10:(index + 1) * 10]]}
                if index < 31:
                    payload['nextPageToken'] = f'synthetic-next-{index + 1}'
            else:
                assert tool == 'get_message'
                payload = dict(members[int(args['messageId'].split('-')[-1]) - 1], plaintextBody=BODY)
            return Response(envelope({'resultType': 'complete', 'structuredContent': payload}, request_id=call['id']))

    class BatchModel(ScriptedSummary):
        def __init__(self):
            super().__init__(arguments={'query': 'workshop', 'lookback_days': 30})
            self.batches = []

        def generate_json(self, request):
            if not self.prompts:
                return super().generate_json(request)
            self.prompts.append(request.prompt)
            if 'This is one batch in the same Gmail review.' in request.prompt:
                self.batches.append(request.prompt)
                sources = [11] if outcome == 'findings' and decisive_excerpt in request.prompt else []
                if outcome == 'analysis_failure' and len(self.batches) == 3:
                    sources = [12]  # The final batch contains 11 rows. Reject the nonexistent citation.
                answer = {'sources': sources}
            else:
                answer = {'title': 'Workshop mail', 'actions': [], 'summary': (
                    'Approve the kiln rental [1](#source-1).' if outcome == 'findings'
                    else 'Nothing in the reviewed excerpts needs your attention.')}
            decision = {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': json.dumps(answer)}
            return InferenceResult(json_value=decision, raw_response=json.dumps(decision),
                                   usage={'input_tokens': 100, 'output_tokens': 45})

    model = BatchModel()
    prepare = configure(f, PagedMailbox(), monkeypatch)
    with calendar_worker(f, tmp_path, None, model, socket=True, configure_runtime=prepare) as (_, _, history, client):
        mid = client.request('experimental_owner_ingress', prompt='What workshop mail needs my attention?')['message_id']
        try:
            assert waiting_for_last_page.wait(5)
            progress = client.request('experimental_owner_work_log', message_id=mid)['gmail_review']
            assert (progress['lookback_days'], progress['pages_checked'], progress['messages_reviewed']) == (30, 31, 310)
            assert datetime.fromisoformat(progress['end_at']) - datetime.fromisoformat(progress['start_at']) == timedelta(days=30)
            assert client.request('owner_gmail_approval_list') == {'items': []}
        finally:
            resume_last_page.set()

        assert worker_status(lambda: client.request('experimental_owner_status', message_id=mid)['status']) == 'ready'
        draft = client.request('experimental_owner_take_draft', message_id=mid)
        by_id = {item['id']: item for item in draft['private_a2ui'][1]['updateComponents']['components']}
        assert draft['kind'] == 'answer'
        assert len(model.batches) == 3 and decisive_excerpt in model.batches[-1]
        if outcome == 'analysis_failure':
            assert by_id['scope']['text'] == '300 messages reviewed so far within the past 30 days · 32 Gmail pages checked · 280 reviewed from previews'
            assert 'Gmail returned 311 verified matches.' in by_id['gmail_coverage_1']['text']
            assert 'could assess' in by_id['gmail_coverage_2']['text']
        else:
            assert by_id['scope']['text'] == '311 messages reviewed · Past 30 days · 32 Gmail pages checked · 291 reviewed from previews'
            assert 'gmail_coverage' not in by_id
        if outcome == 'findings':
            assert decisive_excerpt in model.prompts[-1]
            assert by_id['source_1_title']['text'] == '[1] Fixture notice 311'
            assert by_id['sources']['label'] == 'Cited emails (1 of 311 reviewed)'
        else:
            assert 'empty' not in by_id and 'source_1' not in by_id
        client.request('experimental_owner_ack_draft', message_id=mid,
                       acknowledgement_token=draft['acknowledgement_token'])
        answer, = [event for event in history.list(owner_user_id='owner') if event.role == 'assistant']
        assert 'The selected Gmail review window ran from ' in answer.content
        assert 'Fixture notice' not in answer.content + caplog.text and decisive_excerpt not in answer.content + caplog.text

    assert searches[1:] == [{**searches[0], 'pageToken': f'synthetic-next-{i}'} for i in range(1, 32)]


def test_once_asks_again_and_denied_detail_keeps_search_preview(f, tmp_path, monkeypatch):
    google, model = GoogleMailbox(), ScriptedSummary(summary='There is a pottery workshop update. [1]', batch_sources=[1])
    prepare = configure(f, google, monkeypatch)
    with calendar_worker(f, tmp_path, None, model, socket=True, configure_runtime=prepare) as (daemon, _, _, client):
        first = client.request('experimental_owner_ingress', prompt=GOAL)['message_id']
        client.request('owner_gmail_approval_choose', approval_id=approval(client, 'search'), choice='ALLOW_ONCE')
        client.request('owner_gmail_approval_choose', approval_id=approval(client, 'read'), choice='DENY_ONCE')
        assert worker_status(lambda: daemon.owner_message_status(first)) == 'ready'
        assert '1 reviewed from previews' in daemon.take_owner_desktop_draft(first)['message']
        assert BODY not in model.prompts[-1]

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
