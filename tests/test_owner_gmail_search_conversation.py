"""Direct Desktop Gmail search with disposable Inbox messages and authorization."""
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult
from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail import OWNER_GMAIL_TOOL_ID, OwnerGmailService
from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail_search import (
    GMAIL_INBOX_SEARCH_RECEIPT, OWNER_GMAIL_SEARCH_TOOL_ID, OwnerGmailSearchService,
)
from alphonse.agent_v2.core.intelligence.simple_loop.owner_private_history import private_cards_for_desktop_history
from alphonse.agent_v2.core.intelligence.simple_loop.owner_read_recovery import OwnerRecoveryUnavailable
from alphonse.agent_v2.integrations.gmail import GmailTransport
from alphonse.agent_v2.integrations.google_mcp import GoogleMcpError
from test_gmail_adapter import McpWire, Wire, message
from test_gmail_unread import grant
from test_oauth_lifecycle import connect, expire
from test_owner_calendar import calendar_worker, worker_status
from test_owner_gmail import f
from test_owner_gmail_search import grant_content


GOAL = 'Find the last email about the pottery workshop and summarize it.'
BODY = 'The pottery workshop begins at 11:30. Bring a plain apron.'
SUBJECT = 'Synthetic pottery workshop update'
SUMMARY = 'The workshop starts at 11:30. Bring a plain apron.'


def seed_mail(f, *, content_grant=True):
    connect(f)
    if content_grant:
        f.accounts.save_grant(f.owner, grant_id='content', connection_id='one', expected_revision=0,
            beneficiary_user_id='owner', operations=['mail_content_read'], resources=['INBOX'],
            recipient_user_ids=['owner'], expires_at=(datetime.now(timezone.utc) + timedelta(days=1)).isoformat())
    else:
        f.accounts.save_grant(f.owner, grant_id='count', connection_id='one', expected_revision=0,
            beneficiary_user_id='owner', operations=['mail_read'], resources=['INBOX'],
            recipient_user_ids=['owner'], expires_at=(datetime.now(timezone.utc) + timedelta(days=1)).isoformat())


def inbox_fixture():
    item = message('fixture-workshop', labels=('INBOX',), text=BODY)
    item['internalDate'] = str(int((datetime.now(timezone.utc) - timedelta(hours=4)).timestamp() * 1000))
    item['payload']['headers'] = [{'name': 'Subject', 'value': SUBJECT},
                                  {'name': 'From', 'value': 'Workshop <workshop@example.invalid>'}]
    return Wire({'messages': [{'id': item['id']}]}, item)


class ScriptedSummary:
    supports_image_input = False

    def __init__(self, *, request_tool_after_mail=False, question_after_mail=False, summary=SUMMARY, arguments=None,
                 batch_sources=None):
        self.prompts = []
        self.request_tool_after_mail = request_tool_after_mail
        self.question_after_mail = question_after_mail
        self.summary = summary
        self.arguments = {'query': 'pottery workshop'} if arguments is None else arguments
        self.batch_sources = batch_sources

    def generate_json(self, request):
        self.prompts.append(request.prompt)
        if len(self.prompts) == 1:
            action = {'kind': 'tool', 'tool_id': OWNER_GMAIL_SEARCH_TOOL_ID,
                      'arguments': self.arguments, 'text': None}
        elif self.request_tool_after_mail:
            action = {'kind': 'tool', 'tool_id': 'native.owner_gmail_unread', 'arguments': {}, 'text': None}
        elif self.question_after_mail and len(self.prompts) == 2:
            action = {'kind': 'question', 'tool_id': None, 'arguments': None, 'text': 'Can you grant access?'}
        else:
            text = self.summary
            if self.batch_sources is not None and 'This is one batch in the same Gmail review.' in request.prompt:
                text = json.dumps({'sources': self.batch_sources})
            action = {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': text}
        return InferenceResult(json_value=action, raw_response=json.dumps(action),
                               usage={'input_tokens': 100, 'output_tokens': 45})


@pytest.mark.parametrize('case', ['refined_match', 'fourth_match', 'duplicate', 'ungranted', 'partial', 'all_empty', 'revoked', 'widen'])
def test_empty_search_refinement_is_scoped_and_summary_stays_tool_free(f, tmp_path, case):
    seed_mail(f)
    grant_content(f, grant_id='workshop-label', resource='Label_42', label_name='Family/Workshop')
    grant_content(f, grant_id='revoked-label', resource='Label_99', label_name='Hidden label')
    f.accounts.revoke_grant(f.owner, grant_id='revoked-label', expected_revision=1)

    match = case in {'refined_match', 'fourth_match', 'revoked'}
    responses = {'partial': [{'nextPageToken': 'hidden'}], 'all_empty': [{}, {}, {}]}
    if match:
        mail = inbox_fixture().responses[-1]
        mail['labelIds'] = ['Label_42']
        earlier_empty = 3 if case == 'fourth_match' else 1
        responses[case] = ([{} for _ in range(earlier_empty)]
                           + [{'messages': [{'id': mail['id']}]}, mail])
    wire = Wire(*responses.get(case, [{}]))

    class Model:
        supports_image_input = False

        def __init__(self):
            self.prompts = []

        def generate_json(self, request):
            call = len(self.prompts)
            self.prompts.append(request.prompt)
            followup = {'duplicate': {'query': ' pottery workshop ', 'label': 'Inbox', 'lookback_days': 90},
                        'ungranted': {'query': 'workshop', 'label': 'Hidden label'},
                        'widen': {'query': 'workshop', 'label': 'Family/Workshop', 'lookback_days': 90}}
            if call == 0:
                args = {'query': 'pottery workshop'}
                if case == 'widen':
                    args['lookback_days'] = 3
            elif call == 1 and case != 'partial':
                args = followup.get(case, {'query': 'workshop', 'label': 'Family/Workshop'})
            elif call == 2 and case in {'all_empty', 'fourth_match'}:
                args = {'query': 'pottery', 'label': 'Label_42'}
            elif call == 3 and case == 'fourth_match':
                args = {'query': 'ceramics class notice', 'label': 'Label_42'}
            else:
                args = None
            action = ({'kind': 'tool', 'tool_id': OWNER_GMAIL_SEARCH_TOOL_ID, 'arguments': args, 'text': None}
                      if args is not None else {'kind': 'answer', 'tool_id': None, 'arguments': None,
                                                'text': SUMMARY + ' [1]'})
            return InferenceResult(json_value=action, raw_response=json.dumps(action),
                                   usage={'input_tokens': 100, 'output_tokens': 45})

    provider = Model()
    with calendar_worker(f, tmp_path, wire, provider) as (daemon, queue, conversation, _):
        daemon.runtime.owner_gmail_search_service = OwnerGmailSearchService(f.accounts, lambda _: f.service, transport=wire)
        mid = queue.enqueue_trusted_local_owner(prompt=GOAL, peer_uid=os.getuid())
        assert worker_status(lambda: daemon.owner_message_status(mid)) == 'ready'
        list_calls = [attrs['params']['labelIds'] for path, attrs in wire.calls if path == 'messages']
        expected_scopes = ['INBOX']
        if match or case == 'all_empty':
            label_searches = {'fourth_match': 3, 'all_empty': 2}.get(case, 1)
            expected_scopes.extend(['Label_42'] * label_searches)
        assert list_calls == expected_scopes
        assert 'Family/Workshop' in provider.prompts[0]
        assert 'Hidden label' not in '\n'.join(provider.prompts)
        assert 'native.owner_gmail_unread' not in provider.prompts[1]
        assert (OWNER_GMAIL_SEARCH_TOOL_ID in provider.prompts[1]) == (case != 'partial')
        if case != 'partial':
            assert 'Family/Workshop' in provider.prompts[1]
            assert '"match_count": 0' in provider.prompts[1] and '"query": "pottery workshop"' in provider.prompts[1]
        assert (BODY in provider.prompts[-1]) == match
        assert all(BODY not in prompt for prompt in provider.prompts[:-1])
        if match or case == 'partial':
            assert OWNER_GMAIL_SEARCH_TOOL_ID not in provider.prompts[-1]
        if case == 'fourth_match':
            assert OWNER_GMAIL_SEARCH_TOOL_ID in provider.prompts[3]
            assert '"query": "pottery"' in provider.prompts[3]
        if case == 'revoked':
            f.accounts.revoke_grant(f.owner, grant_id='workshop-label', expected_revision=1)
            with pytest.raises((OwnerRecoveryUnavailable, ValueError, RuntimeError)):
                daemon.take_owner_desktop_draft(mid)
            return
        draft = daemon.take_owner_desktop_draft(mid)
        components = draft['private_a2ui'][1]['updateComponents']['components']
        assert (SUBJECT in draft['message']) == match
        assert any(item.get('text') == f'[1] {SUBJECT}' for item in components) == match
        if case == 'all_empty':
            assert len(provider.prompts) == 4
            assert any(item.get('text') == 'Also searched Gmail Inbox · Past 90 days.' for item in components)
        if case == 'partial':
            assert {'0 messages reviewed · Past 90 days', 'Coverage for this Gmail review couldn’t be verified.'} <= {
                item.get('text') for item in components}
        daemon.acknowledge_owner_desktop_draft(mid, draft['acknowledgement_token'])
        assert all(SUBJECT not in item.content and 'Family/Workshop' not in item.content
                   for item in conversation.list(owner_user_id='owner'))


@pytest.mark.parametrize('later_match', [True, False])
def test_mcp_reports_provider_omissions_and_checked_pages_in_private_gmail_draft(f, tmp_path, later_match):
    seed_mail(f)
    first = {'omittedContent': {'omittedReasonCounts': [
        {'reason': 'DATA_PROTECTION_POLICY', 'omittedCount': 8},
    ]}}
    responses = [first]
    if later_match:
        first['nextPageToken'] = 'disposable-page-token'
        metadata = {key: value for key, value in inbox_fixture().responses[-1].items() if key != 'payload'}
        preview = dict(metadata, subject=SUBJECT, snippet='Workshop update preview.')
        responses.extend([{'threads': [{'messageCount': 1, 'messages': [preview]}]}, metadata,
                          dict(metadata, subject=SUBJECT, sender='workshop@example.invalid', plaintextBody=BODY)])
    wire = McpWire(*responses)
    provider = ScriptedSummary(summary=SUMMARY + ' [1]')
    with calendar_worker(f, tmp_path, wire, provider) as (daemon, queue, conversation, _):
        daemon.runtime.owner_gmail_search_service = OwnerGmailSearchService(
            f.accounts, lambda _: f.service, transport=GmailTransport(wire))
        mid = queue.enqueue_trusted_local_owner(prompt=GOAL, peer_uid=os.getuid())
        assert worker_status(lambda: daemon.owner_message_status(mid)) == 'ready'
        draft = daemon.take_owner_desktop_draft(mid)
        components = draft['private_a2ui'][1]['updateComponents']['components']
        texts = {item.get('text') for item in components}
        scope = ('1 message reviewed so far within the past 90 days · 2 Gmail pages checked' if later_match else
                 '0 messages reviewed so far within the past 90 days · 1 Gmail page checked')
        omission = 'Google reported withholding 8 matching threads under a data protection policy.'
        assert {scope, omission} <= texts and all(text in draft['message'] for text in (scope, omission))
        assert 'Partial coverage' not in texts and 'No messages matched this search within the selected date range.' not in texts
        assert (f'[1] {SUBJECT}' in texts) is later_match
        assert 'disposable-page-token' not in draft['message']
        calls = [tool for tool, _ in wire.calls]
        assert calls == (['search_threads', 'search_threads', 'get_message', 'get_message'] if later_match else
                         ['search_threads'])
        if later_match:
            assert wire.calls[1][1]['arguments']['pageToken'] == first['nextPageToken']
        else:
            by_id = {item['id']: item for item in components}
            assert by_id['root']['children'] == [
                'source', 'result_head', 'gmail_answer', 'gmail_next_step', 'gmail_search_details']
            assert by_id['gmail_search_details']['children'] == ['scope', 'gmail_coverage']
            assert SUMMARY not in draft['message'] and 'Gmail' in by_id['gmail_next_step']['text']
        daemon.acknowledge_owner_desktop_draft(mid, draft['acknowledgement_token'])
        history = [row for row in conversation.list(owner_user_id='owner') if row.role == 'assistant']
        receipt = 'Gmail Inbox matches were displayed privately in Desktop.' if later_match else GMAIL_INBOX_SEARCH_RECEIPT
        assert len(history) == 1 and history[0].content.split('\n\n')[0] == receipt
        if not later_match:
            assert 'matching threads' in history[0].content and '8 matching' not in history[0].content
        restored = private_cards_for_desktop_history(queue, owner='owner', events=history, timezone_name='UTC')
        assert restored[history[0].event_id] == {'provider': 'gmail', 'envelopes': draft['private_a2ui']}


@pytest.mark.parametrize(('days', 'stop', 'notice'), [
    (3, None, None),
    (90, None, None),
    (90, GoogleMcpError(503, 'unavailable'), 'Gmail access was temporarily unavailable. Try again in a moment.'),
    (90, GoogleMcpError(504, 'deadline'),
     'The Gmail review reached its time limit. The remaining matches in this date range are unverified.'),
])
def test_review_reports_date_scope_and_verified_stops_in_desktop(f, tmp_path, days, stop, notice):
    connect(f)
    label = 'Family/Workshop'
    grant_content(f, grant_id='workshop', resource='Label_42', label_name=label)
    metadata = {key: value for key, value in inbox_fixture().responses[-1].items() if key != 'payload'}
    metadata['labelIds'] = ['Label_42']
    older = dict(metadata, id='outside-date-window', internalDate=str(int(
        (datetime.now(timezone.utc) - timedelta(days=days + 1)).timestamp() * 1000)))
    preview = dict(metadata, subject=SUBJECT, snippet=BODY)
    page = {'threads': [{'messageCount': 1, 'messages': [member]} for member in (preview, older)]}
    responses = [{'labels': [{'labelId': 'Label_42', 'name': label}]}, page]
    if stop:
        page['threads'].append({'messageCount': 1, 'messages': [dict(metadata, id='unavailable')]})
        responses.append(stop)
    responses.extend([metadata, dict(metadata, subject=SUBJECT, plaintextBody=BODY)])
    wire = McpWire(*responses)
    provider = ScriptedSummary(summary=SUMMARY + ' [1]', batch_sources=[1],
                               arguments={'query': '', 'label': label, 'lookback_days': days})

    def configure(runtime):
        runtime.owner_gmail_search_service = OwnerGmailSearchService(
            f.accounts, lambda _: f.service, transport=GmailTransport(wire))

    with calendar_worker(f, tmp_path, wire, provider, socket=True, configure_runtime=configure) as (_, queue, history, client):
        goal = f'What needs my attention in the workshop mail from the last {days} days?'
        mid = client.request('experimental_owner_ingress', prompt=goal)['message_id']
        assert worker_status(lambda: client.request('experimental_owner_status', message_id=mid)['status']) == 'ready'
        draft = client.request('experimental_owner_take_draft', message_id=mid)
        components = draft['private_a2ui'][1]['updateComponents']['components']
        by_id = {item['id']: item for item in components}
        scope = (f'1 message reviewed so far within the past {days} days' if stop else f'1 message reviewed · Past {days} days')
        assert by_id['scope']['text'].startswith(f'{scope} · 1 Gmail page checked')
        assert SUMMARY in draft['message'] and 'could not finish' not in draft['message']
        assert ('gmail_coverage' in by_id) is bool(notice)
        if notice:
            assert by_id['gmail_coverage_1']['text'] == notice and notice in draft['message']
        assert not any(tool == 'get_message' and attrs['arguments']['messageId'] == older['id']
                       for tool, attrs in wire.calls)
        assert 'outside-date-window' not in draft['message']
        client.request('experimental_owner_ack_draft', message_id=mid,
                       acknowledgement_token=draft['acknowledgement_token'])
        assistant, = [event for event in history.list(owner_user_id='owner') if event.role == 'assistant']
        assert all(value not in assistant.content for value in (BODY, SUBJECT, older['id']))
        cards = private_cards_for_desktop_history(queue, owner='owner', events=[assistant], timezone_name='UTC')
        assert cards[assistant.event_id]['envelopes'] == draft['private_a2ui']


def test_blocked_inbox_review_leads_with_guidance_and_followup_uses_verified_history(f, tmp_path):
    seed_mail(f)
    # Use more digits than any field in the retained ISO timestamps, including microseconds.
    omitted_count = 7_319_462
    wire = McpWire({'omittedContent': {'omittedReasonCounts': [
        {'reason': 'DATA_PROTECTION_POLICY', 'omittedCount': omitted_count},
    ]}})
    guidance = {
        'answer': 'No puedo decirte qué correos requieren tu atención hoy. Gmail no me permitió leerlos.',
        'next_step': 'Abre Gmail y revisa tu bandeja. Si me compartes los fragmentos que elijas, te ayudo a priorizarlos.',
    }
    clarification = ('Ese resultado no significa que tu bandeja esté vacía. '
                     'Gmail indicó que había conversaciones que no me permitió leer.')

    class BlockedInbox:
        supports_image_input = False

        def __init__(self):
            self.prompts = []

        def generate_json(self, request):
            self.prompts.append(request.prompt)
            if len(self.prompts) == 1:
                action = {'kind': 'tool', 'tool_id': OWNER_GMAIL_SEARCH_TOOL_ID,
                          'arguments': {'query': '', 'lookback_days': 1}, 'text': None}
            else:
                text = json.dumps(guidance, ensure_ascii=False) if len(self.prompts) == 2 else clarification
                action = {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': text}
            return InferenceResult(json_value=action, raw_response=json.dumps(action),
                                   usage={'input_tokens': 100, 'output_tokens': 45})

    provider = BlockedInbox()
    with calendar_worker(f, tmp_path, wire, provider) as (daemon, queue, conversation, _):
        daemon.runtime.owner_gmail_search_service = OwnerGmailSearchService(
            f.accounts, lambda _: f.service, transport=GmailTransport(wire))

        def send(prompt):
            mid = queue.enqueue_trusted_local_owner(prompt=prompt, peer_uid=os.getuid())
            assert worker_status(lambda: daemon.owner_message_status(mid)) == 'ready'
            draft = daemon.take_owner_desktop_draft(mid)
            daemon.acknowledge_owner_desktop_draft(mid, draft['acknowledgement_token'])
            return draft

        draft = send('¿Qué correo necesita mi atención hoy?')
        components = {item['id']: item for item in draft['private_a2ui'][1]['updateComponents']['components']}
        assert components['gmail_answer']['text'] == guidance['answer']
        assert components['gmail_next_step']['text'] == guidance['next_step']
        assert draft['message'].startswith(guidance['answer'])
        assert 'next_step' in provider.prompts[1]
        assert 'native.owner_gmail_search' not in provider.prompts[1]
        draft = send('¿Entonces no tengo correos en mi bandeja?')
        assert draft['message'] == clarification and not draft.get('private_a2ui')
        assert 'matching threads' in provider.prompts[2] and GMAIL_INBOX_SEARCH_RECEIPT in provider.prompts[2]
        assert [tool for tool, _ in wire.calls] == ['search_threads']
        history = [row.content for row in conversation.list(owner_user_id='owner') if row.role == 'assistant']
        assert GMAIL_INBOX_SEARCH_RECEIPT in history[0]
        for private_value in (str(omitted_count), guidance['answer'], guidance['next_step']):
            assert private_value not in history[0]
            assert private_value not in provider.prompts[2]


def test_failed_gmail_renewal_returns_reconnect_guidance_in_desktop(f, tmp_path):
    seed_mail(f)
    expire(f)
    wire = Wire()
    provider = ScriptedSummary(arguments={'query': '', 'label': 'Inbox'})
    service = OwnerGmailSearchService(f.accounts, lambda _: f.service, transport=wire)
    google = f.service.clients['google']

    def reject_refresh():
        raise ValueError('disposable OAuth renewal failure')

    google.on_refresh = reject_refresh

    def configure(runtime):
        runtime.owner_gmail_search_service = service

    with calendar_worker(f, tmp_path, wire, provider, socket=True, configure_runtime=configure) as (_, _, _, client):
        assert service.planner_labels('owner')['labels'] == ['Inbox']

        def status(message_id):
            return client.request('experimental_owner_status', message_id=message_id)

        # Both the failed renewal and a later request while reconnect is pending
        # should explain the account state without attempting to read any mail.
        for _ in range(2):
            mid = client.request('experimental_owner_ingress',
                                 prompt='What needs attention in my Gmail Inbox?')['message_id']
            assert worker_status(lambda: status(mid)['status']) == 'ready', status(mid)
            draft = client.request('experimental_owner_take_draft', message_id=mid)
            assert draft['kind'] == 'answer'
            assert 'reconnect your Gmail account' in draft['message']
            assert SUMMARY not in draft['message'] and 'authorize Inbox' not in draft['message']
            activity = client.request('experimental_owner_work_log', message_id=mid)['activity']
            assert activity['recorded_action_count'] == 1
            assert activity['latest']['outcome'] == 'source_failed' and not activity['pending_tool']
            client.request('experimental_owner_ack_draft', message_id=mid,
                           acknowledgement_token=draft['acknowledgement_token'])
            provider.prompts.clear()
        assert f.store.get('one').connection['status'] == 'reauth_required'
        assert service.planner_labels('owner')['labels'] == []
        assert google.refresh_count == 1 and not wire.calls


def test_desktop_delivers_gmail_review_after_renewal_withdraws_earlier_diagnostic(f, tmp_path):
    seed_mail(f)
    grant(f, 'one', 'count')
    email = inbox_fixture().responses[-1]
    metadata = {key: value for key, value in email.items() if key != 'payload'}
    preview = dict(metadata, subject=SUBJECT, snippet=BODY)
    wire = McpWire({'threads': [{'messageCount': 1, 'messages': [preview]}]}, metadata,
                   dict(metadata, subject=SUBJECT, plaintextBody=BODY))
    count_wire = Wire({'id': 'INBOX', 'messagesUnread': 4})

    class Planner(ScriptedSummary):
        counting = True

        def generate_json(self, request):
            if not self.counting:
                return super().generate_json(request)
            first = not self.prompts
            self.prompts.append(request.prompt)
            decision = ({'kind': 'tool', 'tool_id': OWNER_GMAIL_TOOL_ID, 'arguments': {}, 'text': None}
                        if first else {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': 'I checked the Inbox.'})
            return InferenceResult(json_value=decision, raw_response=json.dumps(decision),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    model = Planner(arguments={'query': '', 'lookback_days': 1}, batch_sources=[1], summary=f'{SUMMARY} [1]')

    def configure(runtime):
        runtime.owner_gmail_service = OwnerGmailService(f.accounts, lambda _: f.service, transport=count_wire)
        runtime.owner_gmail_search_service = OwnerGmailSearchService(f.accounts, lambda _: f.service,
                                                                    transport=GmailTransport(wire))

    with calendar_worker(f, tmp_path, wire, model, socket=True, configure_runtime=configure) as (_, queue, history, client):
        def submit(goal):
            return client.request('experimental_owner_ingress', prompt=goal)['message_id']

        def status(message_id):
            return client.request('experimental_owner_status', message_id=message_id)

        def acknowledge(message_id):
            assert worker_status(lambda: status(message_id)['status']) == 'ready', status(message_id)
            draft = client.request('experimental_owner_take_draft', message_id=message_id)
            client.request('experimental_owner_ack_draft', message_id=message_id,
                           acknowledgement_token=draft['acknowledgement_token'])
            return draft

        prior = acknowledge(submit('How many emails are unread in my inbox?'))
        assert 'unread messages: 4' in prior['message']
        original = f.store.get('one')
        # Expiry happens without changing the credential generation on disk.
        stored = json.loads(f.backend.get(original.credential_ref))
        stored['credentials']['expires_at'] = '1'
        f.backend.put(original.credential_ref, json.dumps(stored).encode())
        model.counting = False
        model.prompts.clear()
        message_id = submit("Check today's new email and tell me what needs my attention.")
        answer = acknowledge(message_id)

        assert 'recorded_integration_diagnostics' in model.prompts[0]
        assert 'recorded_integration_diagnostics' not in model.prompts[-1]
        assert answer['private_gmail'] and answer['private_a2ui']
        assert SUBJECT in answer['message'] and SUMMARY in answer['message']
        assert f.store.get('one').credential_generation == original.credential_generation + 1
        assert f.service.clients['google'].refresh_count == 1
        assert [tool for tool, _ in wire.calls] == ['search_threads', 'get_message', 'get_message']
        activity = client.request('experimental_owner_work_log', message_id=message_id)['activity']
        assert activity['recorded_action_count'] == 1 and not activity['pending_tool']
        with queue._connect() as conn:
            assert conn.execute('SELECT 1 FROM v2_owner_gmail_acquisitions WHERE message_id=?',
                                (message_id,)).fetchone() is None
        assert all(SUBJECT not in event.content and BODY not in event.content
                   for event in history.list(owner_user_id='owner'))


def test_desktop_records_gmail_execution_failure_without_a_mail_result(f, tmp_path):
    seed_mail(f)
    wire = McpWire(RuntimeError('private fixture error'))
    limitation = 'I could not check which emails need your attention.'
    model = ScriptedSummary(arguments={'query': '', 'lookback_days': 1}, summary=limitation)

    def configure(runtime):
        runtime.owner_gmail_search_service = OwnerGmailSearchService(f.accounts, lambda _: f.service,
                                                                    transport=GmailTransport(wire))

    with calendar_worker(f, tmp_path, wire, model, socket=True, configure_runtime=configure) as (_, _, _, client):
        message_id = client.request('experimental_owner_ingress', prompt=GOAL)['message_id']
        assert worker_status(lambda: client.request('experimental_owner_status', message_id=message_id)['status']) == 'ready'
        draft = client.request('experimental_owner_take_draft', message_id=message_id)
        assert draft['message'] == limitation and not draft.get('private_a2ui')
        activity = client.request('experimental_owner_work_log', message_id=message_id)['activity']
        assert activity['recorded_action_count'] == 1 and not activity['pending_tool']
        assert activity['latest']['outcome'] == 'source_failed'
        assert [tool for tool, _ in wire.calls] == ['search_threads']


@pytest.mark.parametrize('case', ['authorized', 'count_only', 'revoked', 'tool_after_mail', 'question_after_mail', 'bare_citation'])
def test_search_evidence_and_summary_stay_in_private_desktop_path(f, tmp_path, case):
    seed_mail(f, content_grant=case != 'count_only')
    wire = inbox_fixture()
    provider = ScriptedSummary(request_tool_after_mail=case == 'tool_after_mail',
                               question_after_mail=case in {'count_only', 'question_after_mail'},
                               summary=f'{SUMMARY} [1] [2]' if case == 'bare_citation' else SUMMARY)
    with calendar_worker(f, tmp_path, wire, provider) as (daemon, queue, conversation, _):
        daemon.runtime.owner_gmail_search_service = OwnerGmailSearchService(f.accounts, lambda _: f.service, transport=wire)
        mid = queue.enqueue_trusted_local_owner(prompt=GOAL, peer_uid=os.getuid())
        status = worker_status(lambda: daemon.owner_message_status(mid))
        assert SUBJECT not in provider.prompts[0]
        if case == 'tool_after_mail':
            assert status == 'failed'
        else:
            assert status == 'ready'
        if case == 'count_only':
            assert wire.calls == []
            draft = daemon.take_owner_desktop_draft(mid)
            assert not draft.get('private_gmail') and SUMMARY not in draft['message']
            return
        assert len(wire.calls) == 2 and wire.calls[0][1]['params']['labelIds'] == 'INBOX'
        assert BODY in provider.prompts[1]
        assert 'native.owner_gmail_unread' not in provider.prompts[1]
        if case == 'question_after_mail':
            assert len(provider.prompts) == 3
            assert 'invalid format' in provider.prompts[-1]
            assert 'Return kind="answer"' in provider.prompts[-1]
            assert 'tool action with tool_id' not in provider.prompts[-1]
            assert 'Can you grant access?' not in provider.prompts[-1]
        if case == 'revoked':
            f.accounts.revoke_grant(f.owner, grant_id='content', expected_revision=1)
        if case in {'revoked', 'tool_after_mail'}:
            with pytest.raises((OwnerRecoveryUnavailable, ValueError, RuntimeError)):
                daemon.take_owner_desktop_draft(mid)
            return
        draft = daemon.take_owner_desktop_draft(mid)
        assert draft['private_gmail'] is True and '11:30' in draft['message'] and SUBJECT in draft['message']
        create, update = draft['private_a2ui']
        assert create['createSurface']['surfaceId'] == f'private-gmail:{mid}'
        assert create['createSurface']['sendDataModel'] is False
        assert any(c.get('component') == 'Disclosure' for c in update['updateComponents']['components'])
        components = update['updateComponents']['components']
        excerpts = {item['id']: item['text'] for item in components if item.get('variant') == 'quote'}
        assert excerpts == ({'source_1_excerpt': BODY} if case == 'bare_citation' else {})
        daemon.acknowledge_owner_desktop_draft(mid, draft['acknowledgement_token'])
        assert all('11:30' not in item.content and SUBJECT not in item.content
                   for item in conversation.list(owner_user_id='owner'))
        assert all(marker not in repr(daemon.runtime.core.telemetry_events if hasattr(daemon.runtime.core, 'telemetry_events')
                                      else daemon.runtime.telemetry_events) for marker in (SUBJECT, BODY, SUMMARY))
        assert len(wire.calls) == 2


def test_acknowledged_mail_card_is_restored_only_in_authorized_desktop_history(f, monkeypatch):
    from alphonse.agent_v2.core.intelligence.simple_loop import owner_gmail_search

    seed_mail(f)
    wire, provider = inbox_fixture(), ScriptedSummary(summary=SUMMARY + ' [1]')
    with TemporaryDirectory(prefix='card-', dir='/tmp') as path, calendar_worker(
            f, Path(path), wire, provider, socket=True) as (daemon, queue, conversation, client):
        daemon.runtime.owner_gmail_search_service = OwnerGmailSearchService(f.accounts, lambda _: f.service, transport=wire)
        mid = queue.enqueue_trusted_local_owner(prompt=GOAL, peer_uid=os.getuid())
        assert worker_status(lambda: daemon.owner_message_status(mid)) == 'ready'

        def history(user='owner', **params):
            return client.request('desktop_conversation_history', user=user, **params)

        assert not any('private_card' in row for row in history(include_private_cards=True)['messages'])
        draft = daemon.take_owner_desktop_draft(mid)
        daemon.acknowledge_owner_desktop_draft(mid, draft['acknowledgement_token'])

        class Later(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime.now(tz) + timedelta(hours=1)

        monkeypatch.setattr(owner_gmail_search, 'datetime', Later)
        assert SUBJECT not in json.dumps(history())
        restored = history(include_private_cards=True)
        assert restored['private_cards_checked'] is True
        [reply] = [row for row in restored['messages'] if row['id'] == f'owner:{mid}']
        assert reply['private_card'] == {'provider': 'gmail', 'envelopes': draft['private_a2ui']}
        with pytest.raises(Exception, match='desktop_private_history_unavailable'):
            history(user='other', include_private_cards=True)
        f.accounts.revoke_grant(f.owner, grant_id='content', expected_revision=1)
        assert SUBJECT not in json.dumps(history(include_private_cards=True))
        assert all(SUBJECT not in item.content for item in conversation.list(owner_user_id='owner'))
        assert len(wire.calls) == 2 and len(provider.prompts) == 2


@pytest.mark.parametrize('revoked_before_pickup', [False, True])
def test_content_grant_covers_only_a_label_read_for_desktop_unread_count(f, tmp_path, revoked_before_pickup):
    seed_mail(f)
    wire = Wire({'id': 'INBOX', 'messagesUnread': 17})
    provider = ScriptedSummary()
    original_generate = provider.generate_json

    def count_decision(request):
        if not provider.prompts:
            provider.prompts.append(request.prompt)
            action = {'kind': 'tool', 'tool_id': 'native.owner_gmail_unread', 'arguments': {}, 'text': None}
            return InferenceResult(json_value=action, raw_response=json.dumps(action),
                                   usage={'input_tokens': 100, 'output_tokens': 45})
        return original_generate(request)

    provider.generate_json = count_decision
    with calendar_worker(f, tmp_path, wire, provider) as (daemon, queue, _, _):
        daemon.runtime.owner_gmail_search_service = OwnerGmailSearchService(f.accounts, lambda _: f.service, transport=wire)
        mid = queue.enqueue_trusted_local_owner(prompt='How many unread emails are in my Inbox?', peer_uid=os.getuid())
        assert worker_status(lambda: daemon.owner_message_status(mid)) == 'ready'
        assert [path for path, _ in wire.calls] == ['labels/INBOX']
        if revoked_before_pickup:
            f.accounts.revoke_grant(f.owner, grant_id='content', expected_revision=1)
            with pytest.raises((OwnerRecoveryUnavailable, ValueError, RuntimeError)):
                daemon.take_owner_desktop_draft(mid)
        else:
            draft = daemon.take_owner_desktop_draft(mid)
            assert 'Gmail INBOX unread messages: 17' in draft['message']
            daemon.acknowledge_owner_desktop_draft(mid, draft['acknowledgement_token'])
            assert daemon.owner_message_status(mid) == 'client_acknowledged'
