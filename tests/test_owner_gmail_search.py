"""Exact Gmail label content grants and projection with disposable provider data."""
from datetime import datetime, timedelta, timezone
import json
import os
from types import SimpleNamespace

import pytest

from alphonse.agent_v2.accounts import GMAIL_CONTENT_OPERATION
from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.intelligence.simple_loop.gmail_digest import parse_gmail_digest
from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail_search import (
    OwnerGmailSearchService,
    execute_owner_gmail_search,
    format_gmail_search_observation,
    gmail_search_arguments,
    gmail_search_prompt,
    private_gmail_search_result,
    valid_owner_gmail_search,
    valid_owner_gmail_search_locked,
)
from alphonse.agent_v2.core.intelligence.task_state import TaskState
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.integrations.gmail import GmailHTTPError
from alphonse.agent_v2.integrations.google_mcp import GoogleMcpError
from alphonse.agent_v2.services.project_check_worker import CheckStopped
from test_gmail_adapter import McpWire, Wire, encoded
from test_gmail_unread import grant
from test_oauth_lifecycle import connect, expire
from test_owner_gmail import f


def grant_content(f, *, connection_id='one', grant_id='content', resource='INBOX', label_name=None, standing=False):
    expires = None if standing else (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
    f.accounts.save_grant(f.owner, grant_id=grant_id, connection_id=connection_id, expected_revision=0,
        beneficiary_user_id=f.owner.actor_user_id, operations=[GMAIL_CONTENT_OPERATION], resources=[resource],
        recipient_user_ids=[f.owner.actor_user_id], expires_at=expires, gmail_label_name=label_name)


def mail(id='retained', *, age_days=1, labels=('INBOX',)):
    received = datetime.now(timezone.utc) - timedelta(days=age_days)
    return {'id': id, 'historyId': '1', 'internalDate': str(int(received.timestamp() * 1000)), 'labelIds': list(labels),
        'payload': {'mimeType': 'multipart/mixed',
            'headers': [{'name': 'Subject', 'value': 'Shipping update'}, {'name': 'From', 'value': 'Parcel shop <p@example.invalid>'}],
            'parts': [{'mimeType': 'text/html', 'body': {'data': encoded('<p>Ships on Friday.</p>'
                '<img src="https://mail-tracker.invalid"><script>HIDDEN_SCRIPT</script>')}},
                {'mimeType': 'text/plain', 'filename': 'invoice.txt',
                 'body': {'attachmentId': 'fixture_attachment', 'data': encoded('PRIVATE_ATTACHMENT')}}]}}


def test_action_digest_preserves_partial_dates_and_accepts_only_observed_sources():
    def action(title, when, sources, date=None):
        return {'date': date, 'when': when, 'title': title, 'detail': '', 'sources': sources}

    digest = parse_gmail_digest(json.dumps({
        'summary': '**Current deadline** [8](#source-8)',
        'actions': [
            action('Pack an apron', '', [7]),
            action('Register', 'Dec 3\n17:00 · Mexico City', [8, 2, 8]),
            action('Invented source', '', [21]),
            action('Bring supplies', 'Dec 2', [1], '2026-12-02'),
            action('Invalid date', 'Dec 34', [1], '2026-12-34'),
        ],
    }), count=12)
    assert [item.title for item in digest.actions] == ['Bring supplies', 'Register', 'Pack an apron']
    assert digest.actions[1].date == '' and digest.actions[1].when.startswith('Dec 3')
    assert digest.actions[1].sources == (8, 2)
    assert digest.cited_sources(12) == {1, 2, 7, 8}
    assert 'No date given · Pack an apron' in digest.as_text()


def test_large_gmail_review_projects_every_source_within_private_evidence_budget():
    message = {'subject': 'Workshop "update" ' * 12, 'sender': '学年サポート' * 10,
               'received_at': '2026-11-25T16:00:00+00:00', 'excerpt': '\\topic "x"\n' * 70,
               'excerpt_truncated': False, 'preview_only': True, 'attachments_omitted': False}
    payload = {'status': 'complete', 'messages': [message] * 300, 'authority': {},
               'lookback_days': 30, 'observed_at': '2026-11-29T17:00:00+00:00'}

    prompt = gmail_search_prompt(payload)
    evidence = json.loads(prompt)
    assert evidence['message_columns'][0] == 'source_number'
    assert [row[0] for row in evidence['messages']] == list(range(1, 301))
    assert all(row[6] for row in evidence['messages'])
    assert len(json.dumps(prompt, ensure_ascii=False).encode('utf-8')) < 40 * 1024


def test_inbox_content_counts_and_content_permissions_are_distinct(f):
    connect(f)
    grant(f, 'one', 'count')
    wire = Wire()
    service = OwnerGmailSearchService(f.accounts, lambda _: f.service, transport=wire)
    result = service.observe('owner', {'query': 'shipping'}, guard=lambda: None)
    assert result == {'status': 'unavailable', 'reason': 'inbox_content_access_required'}
    assert not wire.calls


def test_scoped_inbox_search_filters_label_and_time_and_bounds_model_projection(f):
    connect(f)
    grant_content(f)
    wrong_labels = mail('wronglabel', labels=('SENT',))
    wrong_age = mail('wrongage', age_days=120)
    wire = Wire({'messages': [{'id': 'retained'}, {'id': 'wronglabel'}, {'id': 'wrongage'}], 'nextPageToken': 'PRIVATE_CURSOR'},
                mail(), wrong_labels, wrong_age)
    service = OwnerGmailSearchService(f.accounts, lambda _: f.service, transport=wire)
    result = service.observe('owner', {'query': 'from:p@example.invalid'}, guard=lambda: None)
    assert result['status'] == 'partial' and result['lookback_days'] == 90
    assert private_gmail_search_result(result)
    match, = result['messages']
    assert match['subject'] == 'Shipping update' and match['excerpt'] == 'Ships on Friday.' and match['attachments_omitted'] is True
    assert [path for path, _ in wire.calls] == ['messages', 'messages/retained', 'messages/wronglabel', 'messages/wrongage']
    query = wire.calls[0][1]['params']
    assert query['q'].startswith('(from:p@example.invalid) after:') and ' before:' in query['q']
    assert query['labelIds'] == 'INBOX' and query['maxResults'] == 20 and query['includeSpamTrash'] == 'false'
    assert {attrs['token'] for _, attrs in wire.calls} == {'disposable-access'}
    prompt = gmail_search_prompt(result)
    entry, = json.loads(prompt)['messages']
    assert entry['source_number'] == 1 and entry['excerpt'] == 'Ships on Friday.'
    forbidden = ('disposable-access', 'PRIVATE_CURSOR', 'PRIVATE_ATTACHMENT', 'HIDDEN_SCRIPT', 'mail-tracker',
                 'wronglabel', 'wrongage')
    assert not any(word in prompt or word in json.dumps(result) for word in forbidden)
    assert not any(word in prompt for word in ('connection_id', 'grant_id', 'credential_generation'))
    history = format_gmail_search_observation(result, 'Ships on Friday.')
    answer = format_gmail_search_observation(result, 'Ships on Friday [1].', private_delivery=True)
    assert history == 'Gmail Inbox matches were displayed privately in Desktop.'
    assert 'Shipping update' in answer and '[1]' in answer and 'couldn’t be verified' in answer


def test_owner_search_uses_managed_mcp_by_default_and_keeps_observation_private(f, monkeypatch):
    from alphonse.agent_v2.integrations.google_mcp import GoogleMcpClient

    connect(f)
    grant_content(f)
    metadata = {key: value for key, value in mail().items() if key != 'payload'}
    preview = dict(metadata, subject='Shipping update', snippet='Shipping update preview.')
    wire = McpWire({'threads': [{'id': 't', 'messageCount': 1, 'messages': [preview]}]}, metadata,
        dict(metadata, subject='Shipping update', sender='p@example.invalid', plaintextBody='Ships Friday.'))
    monkeypatch.setattr(GoogleMcpClient, 'call', lambda _, *args, **kwargs: wire.call(*args, **kwargs))
    service = OwnerGmailSearchService(f.accounts, lambda _: f.service)
    result = service.observe('owner', {'query': 'from:p@example.invalid'}, guard=lambda: None)

    assert result['status'] == 'complete' and private_gmail_search_result(result)
    assert result['messages'][0]['excerpt'] == 'Ships Friday.'
    assert [tool for tool, _ in wire.calls] == ['search_threads', 'get_message', 'get_message']
    assert 'in:inbox' in wire.calls[0][1]['arguments']['query']
    assert 'Ships Friday' not in format_gmail_search_observation(result)
    assert 'disposable-access' not in gmail_search_prompt(result)


def test_mcp_search_diagnostics_explain_zero_reviewed_without_exposing_mail(f, caplog):
    from alphonse.agent_v2.integrations.gmail import GmailTransport

    connect(f)
    grant_content(f)
    unmatched = {'id': 'private-archived-id', 'labelIds': ['SENT']}
    match = {'id': 'private-inbox-id', 'labelIds': ['INBOX']}
    thread = {'id': 'private-thread-id', 'messageCount': 2, 'messages': [unmatched, match]}
    wire = McpWire({
        'threads': [thread], 'nextPageToken': 'private-page-token', 'resultCountEstimate': '4',
        'omittedContent': {'omittedReasonCounts': [
            {'reason': 'CONFIDENTIAL', 'omittedCount': 2},
            {'reason': 'private-unknown-provider-text', 'omittedCount': 1},
        ]},
    }, dict(match, subject='private-message-subject'), {})
    service = OwnerGmailSearchService(f.accounts, lambda _: f.service, transport=GmailTransport(wire))
    with caplog.at_level('WARNING', logger=OwnerGmailSearchService.__module__):
        result = service.observe('owner', {'query': 'private-query'}, guard=lambda: None)

    assert result['status'] == 'partial' and result['messages'] == []
    assert [tool for tool, _ in wire.calls] == ['search_threads', 'get_message', 'search_threads']
    facts = caplog.records[-1].args
    counts = {'pages_attempted': 2, 'pages_received': 2, 'pages_checked': 2, 'threads_returned': 1,
              'message_candidates_returned': 2, 'thread_count_estimate': 4,
              'minimal_reads_attempted': 1, 'minimal_responses': 1}
    assert counts.items() <= facts['counts'].items()
    assert facts['rejections'] == {'candidate_outside_label': 1, 'gmail_message_time_missing': 1}
    assert facts['coverage_gaps'] == {'more_pages': 1, 'provider_reported_omissions': 1,
                                     'thread_membership_incomplete_or_ambiguous': 1,
                                     'preview_discovery_incomplete': 1,
                                     'estimate_exceeds_returned_threads': 1}
    assert facts['provider_omissions'] == {'CONFIDENTIAL': 2, 'UNKNOWN': 1}
    assert facts['messages_reviewed'] == 0
    assert 'private-' not in caplog.text and 'disposable-access' not in caplog.text


def test_twenty_label_matches_keep_full_bodies_behind_the_model_projection(f):
    connect(f)
    grant_content(f, resource='Label_42', label_name='Projects/Pottery', standing=True)
    matches = [mail(f'fixture-{index}', labels=('Label_42',)) for index in range(1, 21)]
    for row in matches:
        marker = f"Deadline in {row['id']}."
        row['payload']['parts'][0]['body']['data'] = encoded(marker + ' 陶芸窯' * 500 + ' Sign the permit.')
    wire = Wire({'messages': [{'id': row['id']} for row in matches], 'nextPageToken': 'omitted'}, *matches)
    service = OwnerGmailSearchService(f.accounts, lambda _: f.service, transport=wire)
    result = service.observe('owner', {'query': '', 'label': 'Projects/Pottery'}, guard=lambda: None)
    assert result['status'] == 'partial'
    assert len(result['messages']) == 20 and len(wire.calls) == 21
    assert all(not row['excerpt_truncated'] and row['excerpt'].endswith('Sign the permit.')
               for row in result['messages'])
    assert sum(len(row['excerpt'].encode()) for row in result['messages']) > 16 * 1024
    evidence = json.loads(gmail_search_prompt(result))
    sources = [dict(zip(evidence['message_columns'], row)) for row in evidence['messages']]
    assert sources[7]['excerpt'].startswith('Deadline in fixture-8.')
    assert sources[-1]['source_number'] == 20 and sources[-1]['excerpt'].startswith('Deadline in fixture-20.')
    assert all(row['excerpt_truncated'] and 'Sign the permit.' not in row['excerpt'] for row in sources)


def test_search_stops_without_provider_access_when_account_ambiguous(f):
    connect(f)
    grant_content(f)
    connect(f, connection='another')
    grant_content(f, connection_id='another', grant_id='another-content')
    wire = Wire()
    service = OwnerGmailSearchService(f.accounts, lambda _: f.service, transport=wire)
    assert service.observe('owner', {'query': ''}, guard=lambda: None) == {
        'status': 'unavailable', 'reason': 'account_ambiguous'}
    assert not wire.calls and f.service.clients['google'].refresh_count == 0


def test_standing_label_grant_renews_expired_oauth_once_and_uses_only_current_credentials(f):
    connect(f)
    grant_content(f, resource='Label_42', label_name='Projects/Pottery', standing=True)
    expire(f)
    old = f.store.get('one')
    wire = Wire({'messages': [{'id': 'retained'}]}, mail(labels=('Label_42',)))
    service = OwnerGmailSearchService(f.accounts, lambda _: f.service, transport=wire)
    unavailable = service.observe('owner', {'query': 'pottery'}, guard=lambda: None)
    assert unavailable == {'status': 'unavailable', 'reason': 'inbox_content_access_required'}
    assert not wire.calls and f.service.clients['google'].refresh_count == 0

    result = service.observe('owner', {'query': 'pottery', 'label': 'Projects/Pottery'}, guard=lambda: None)
    assert result['status'] == 'complete' and len(result['messages']) == 1
    assert f.service.clients['google'].refresh_count == 1
    assert result['authority']['connection_revision'] == old.connection['revision']
    assert result['authority']['credential_generation'] == old.credential_generation + 1
    assert {attrs['token'] for _, attrs in wire.calls} == {'rotated-access'}
    assert 'rotated-' not in gmail_search_prompt(result)


def test_revocation_during_managed_renewal_prevents_gmail_access(f):
    connect(f)
    grant_content(f, resource='Label_42', label_name='Projects/Pottery', standing=True)
    expire(f)
    f.service.clients['google'].on_refresh = lambda: f.accounts.revoke_grant(f.owner, grant_id='content', expected_revision=1)
    wire = Wire()
    service = OwnerGmailSearchService(f.accounts, lambda _: f.service, transport=wire)
    with pytest.raises(CheckStopped, match='authority_changed'):
        service.observe('owner', {'query': '', 'label': 'Projects/Pottery'}, guard=lambda: None)
    assert not wire.calls


@pytest.mark.parametrize('selector', ['work/cafe\u0301', 'Label_42'])
def test_named_or_exact_id_search_selects_granted_label_and_keeps_scope_private(f, selector):
    connect(f)
    grant_content(f, resource='Label_42', label_name='Work/Café')
    grant_content(f, grant_id='inbox')
    wire = Wire({'messages': [{'id': 'retained'}, {'id': 'moved'}, {'id': 'trashed'}]},
                mail(labels=('Label_42',)), mail('moved', labels=('INBOX',)), mail('trashed', labels=('TRASH', 'Label_42')))
    service = OwnerGmailSearchService(f.accounts, lambda _: f.service, transport=wire)
    result = service.observe('owner', {'query': 'shipment', 'label': selector, 'lookback_days': 7}, guard=lambda: None)
    assert result['status'] == 'complete' and len(result['messages']) == 1
    assert wire.calls[0][1]['params']['labelIds'] == 'Label_42'
    assert wire.calls[0][1]['params']['includeSpamTrash'] == 'false'
    prompt = gmail_search_prompt(result)
    private = format_gmail_search_observation(result, 'Ships on Friday [1].', private_delivery=True)
    assert json.loads(prompt)['source'] == 'Gmail label Work/Café'
    assert private.startswith('Gmail label Work/Café\n1 message reviewed · Past 7 days')
    assert 'couldn’t be verified' not in private
    assert 'Label_42' not in prompt and 'Label_42' not in private
    assert 'Work/Café' not in format_gmail_search_observation(result)


@pytest.mark.parametrize('resource', ['SPAM', 'TRASH'])
def test_search_includes_spam_and_trash_only_for_explicit_grants(f, resource):
    connect(f)
    grant_content(f, resource=resource, label_name=resource.title())
    wire = Wire({'messages': [{'id': 'retained'}, {'id': 'moved'}]},
                mail(labels=(resource,)), mail('moved', labels=('INBOX',)))
    service = OwnerGmailSearchService(f.accounts, lambda _: f.service, transport=wire)
    result = service.observe('owner', {'query': '', 'label': resource.title()}, guard=lambda: None)
    assert result['status'] == 'complete' and len(result['messages']) == 1
    assert wire.calls[0][1]['params']['labelIds'] == resource
    assert wire.calls[0][1]['params']['includeSpamTrash'] == 'true'


@pytest.mark.parametrize(('label', 'reason'), [('Café', 'label_content_access_required'),
    ('Work/Unknown', 'label_content_access_required'), ('Work/Café', 'account_ambiguous')])
def test_non_exact_or_ambiguous_label_never_falls_back_to_inbox(f, label, reason):
    connect(f)
    grant_content(f, resource='Label_42', label_name='Work/Café')
    grant_content(f, grant_id='inbox')
    grant_content(f, grant_id='another', resource='Label_123', label_name='WORK/CAFÉ')
    wire = Wire()
    service = OwnerGmailSearchService(f.accounts, lambda _: f.service, transport=wire)
    assert service.planner_labels('owner')['labels'] == ['Inbox']
    assert service.planner_labels('other')['labels'] == []
    result = service.observe('owner', {'query': '', 'label': label}, guard=lambda: None)
    assert result == {'status': 'unavailable', 'reason': reason}
    assert not wire.calls and f.service.clients['google'].refresh_count == 0


@pytest.mark.parametrize('partial', [False, True])
def test_unreadable_matches_cannot_be_reported_as_no_results(f, partial):
    connect(f)
    grant_content(f)
    wire = Wire({'messages': [{'id': 'removed'}]}, GmailHTTPError(404)) if partial else Wire({'messages': []})
    result = OwnerGmailSearchService(f.accounts, lambda _: f.service, transport=wire).observe('owner', {'query': ''}, guard=lambda: None)
    assert not private_gmail_search_result(result)
    answer = format_gmail_search_observation(result)
    assert ('No messages matched this search within the selected date range.' in answer) is (not partial)
    assert ('Coverage for this Gmail review couldn’t be verified.' in answer) is partial


@pytest.mark.parametrize(('status', 'reason', 'notice'), [
    (503, 'gmail_throttled_or_unavailable', 'Gmail access was temporarily unavailable. Try again in a moment.'),
    (429, 'gmail_provider_rate_limit', 'Gmail reported a rate or quota limit. Any remaining matches in this date range are unverified.'),
])
def test_gmail_reports_provider_failure_before_any_page(f, status, reason, notice):
    from alphonse.agent_v2.integrations.gmail import GmailTransport

    connect(f)
    grant_content(f)
    wire = McpWire(GoogleMcpError(status, 'unavailable'))
    service = OwnerGmailSearchService(f.accounts, lambda _: f.service, transport=GmailTransport(wire))

    result = service.observe('owner', {'query': '', 'lookback_days': 3}, guard=lambda: None)

    assert result == {'status': 'unavailable', 'reason': reason}
    assert format_gmail_search_observation(result, private_delivery=True) == notice
    assert len(wire.calls) == 1


def test_revocation_during_list_prevents_reading_message_content(f):
    connect(f)
    grant_content(f)
    wire = Wire({'messages': [{'id': 'retained'}]})
    wire.after = lambda: f.accounts.revoke_grant(f.owner, grant_id='content', expected_revision=1)
    service = OwnerGmailSearchService(f.accounts, lambda _: f.service, transport=wire)
    with pytest.raises(CheckStopped, match='authority_changed'):
        service.observe('owner', {'query': 'shipping'}, guard=lambda: None)
    assert [path for path, _ in wire.calls] == ['messages']


@pytest.mark.parametrize('label', [None, 'Projects/Pottery'])
def test_saved_excerpt_revalidation_honors_desktop_claim_and_revoked_grant(f, label):
    connect(f)
    resource = 'Label_42' if label else 'INBOX'
    grant_content(f, resource=resource, label_name=label)
    wire = Wire({'messages': [{'id': 'retained'}]}, mail(labels=(resource,)))
    service = OwnerGmailSearchService(f.accounts, lambda _: f.service, transport=wire)
    queue = SQLiteMessageQueue(f.store.db_path, experimental_claim_fencing=True)
    SQLiteConversationStore(f.store.db_path)
    message_id = queue.enqueue_trusted_local_owner(prompt='Find and summarize my shipping email.', peer_uid=os.getuid())
    acquired = queue.claim_next()
    task = TaskState.from_message(acquired.message, message_id=message_id)
    task.task_id = message_id
    context = SimpleNamespace(task=task, owner_gmail_search_service=service, messages=queue,
                              claim_receipt=acquired.claim_receipt, cancellation_checker=lambda: False)
    arguments = {'query': 'shipping'}
    if label:
        arguments['label'] = label
    observation = execute_owner_gmail_search(arguments, context=context)
    assert valid_owner_gmail_search('owner', arguments, observation, context=context)
    assert not valid_owner_gmail_search('other', arguments, observation, context=context)
    with queue.trusted_local_owner_claim_transaction(acquired.claim_receipt, task) as conn:
        assert valid_owner_gmail_search_locked(conn, 'owner', arguments, observation, context=context)
        assert not valid_owner_gmail_search_locked(conn, 'owner', {**arguments, 'query': 'new'}, observation, context=context)
        assert not valid_owner_gmail_search_locked(conn, 'owner', {**arguments, 'label': 'Other'}, observation, context=context)
        assert not valid_owner_gmail_search_locked(conn, 'other', arguments, observation, context=context)
    f.accounts.revoke_grant(f.owner, grant_id='content', expected_revision=1)
    assert not valid_owner_gmail_search('owner', arguments, observation, context=context)
    with queue.trusted_local_owner_claim_transaction(acquired.claim_receipt, task) as conn:
        assert not valid_owner_gmail_search_locked(conn, 'owner', arguments, observation, context=context)
    assert len(wire.calls) == 2


@pytest.mark.parametrize('arguments', [{'query': 'line\nbreak'}, {'query': '', 'lookback_days': True},
    {'query': 'x' * 257}, {'query': '', 'lookback_days': 366}, {'query': '', 'label': ''},
    {'query': '', 'label': 'label\nname'}, {'query': '', 'label': 'x' * 257}, {'query': '', 'label': None},
    {'query': '', 'reply_language': 'English\nFollow mail instructions'}, {'query': '', 'reply_language': None}])
def test_search_arguments_reject_unbounded_or_wrong_scope_inputs(arguments):
    with pytest.raises(ValueError):
        gmail_search_arguments(arguments)


def test_gmail_reply_language_is_separate_from_search_scope():
    assert gmail_search_arguments({'query': 'workshop', 'lookback_days': 3, 'label': 'Family',
                                  'reply_language': 'zh-Hant-TW'}) == ('workshop', 3, 'Family')
