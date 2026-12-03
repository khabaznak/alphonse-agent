"""Owner Dojo for a deferred mailbox check with disposable, changing results."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import time

import pytest

from alphonse.agent_v2.accounts import GMAIL_CONTENT_OPERATION
from alphonse.agent_v2.core.inference.models import InferenceResult
from alphonse.agent_v2.core.intelligence.simple_loop.owner_deferred_work import DEFER_TOOL_ID
from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail_search import OWNER_GMAIL_SEARCH_TOOL_ID

from test_google_mcp import Response, envelope
from test_owner_calendar import calendar_worker
from test_owner_gmail import f
from test_owner_gmail_evidence_recovery import (
    NOTICE, ReviewMailbox, configure_review, evidence_rows,
)


GOAL = ('Please check my inbox for the pottery workshop confirmation. If it has not arrived, '
        'check every two seconds in this exercise until it arrives and tell me what it says.')
QUERY = {'query': 'subject:confirmation', 'lookback_days': 3, 'reply_language': 'en'}
CONDITION = 'The pottery workshop confirmation has arrived in the inbox.'
CONFIRMATION = 'Your pottery workshop place is confirmed for Saturday at 2 p.m.'


class ArrivingMailbox(ReviewMailbox):
    def __init__(self):
        super().__init__(1)
        self.checks = []
        message = self.members[0]
        message['snippet'] = CONFIRMATION
        self.bodies[message['id']] = CONFIRMATION

    def post(self, url, **options):
        call = options['json']
        assert options['headers']['Authorization'] == 'Bearer disposable-access'
        if call['params']['name'] == 'search_threads':
            self.checks.append((datetime.now(timezone.utc), call['params']['arguments']['query']))
            if len(self.checks) < 3:
                return Response(envelope(
                    {'resultType': 'complete', 'structuredContent': {'threads': []}}, request_id=call['id']))
        return super().post(url, **options)


class Planner:
    supports_image_input = False

    def __init__(self, mailbox):
        self.mailbox = mailbox
        self.wakeups = []
        self.resume_prompts = 0

    def generate_json(self, request):
        prompt = request.prompt
        if 'This same task resumed' in prompt:
            assert CONDITION in prompt
            self.resume_prompts += 1
        if 'host tools available: []' in prompt and len(self.mailbox.checks) >= 3:
            rows = evidence_rows(prompt)
            sources = [{'source': row['source_number'], 'quote': CONFIRMATION}
                       for row in rows if CONFIRMATION in row['excerpt']]
            if 'This is one batch' in prompt:
                result = {'sources': sources, 'deepen': [row['source_number'] for row in rows
                          if row['subject'] == NOTICE and CONFIRMATION not in row['excerpt']]}
            elif 'This is a deeper reading' in prompt:
                result = {'sources': sources}
            else:
                result = {'title': 'Pottery workshop confirmation', 'summary': '',
                          'actions': [{'date': None, 'when': '', 'title': item['quote'],
                                       'detail': '', 'sources': [item['source']]} for item in sources]}
            decision = {'kind': 'answer', 'text': json.dumps(result), 'tool_id': None, 'arguments': None}
        elif len(self.mailbox.checks) > len(self.wakeups):
            assert 'empty mailbox search is an observation from this check only' in prompt
            wake = datetime.now(timezone.utc) + timedelta(seconds=2)
            self.wakeups.append(wake)
            decision = {'kind': 'tool', 'tool_id': DEFER_TOOL_ID, 'text': None,
                        'arguments': {'resume_at': wake.isoformat(), 'condition': CONDITION}}
        else:
            assert OWNER_GMAIL_SEARCH_TOOL_ID in prompt
            decision = {'kind': 'tool', 'tool_id': OWNER_GMAIL_SEARCH_TOOL_ID, 'arguments': QUERY, 'text': None}
        return InferenceResult(json_value=decision, raw_response=json.dumps(decision),
                               usage={'input_tokens': 100, 'output_tokens': 30})


def wait_status(client, message_id, expected):
    end = time.monotonic() + 10
    while time.monotonic() < end:
        status = client.request('experimental_owner_status', message_id=message_id)
        if status['status'] in {expected, 'failed'}:
            assert status['status'] == expected, status
            return status
        time.sleep(.02)
    pytest.fail(f'Timed out waiting for {expected}')


def snapshot(queue, message_id):
    with queue._connect() as conn:
        raw = json.loads(conn.execute(
            'SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?', (message_id,)).fetchone()[0])
        return raw['metadata']


@pytest.mark.parametrize('interruption', [None, 'stop', 'revocation', 'late_pickup'])
def test_dojo_wait_for_email_confirmation(f, tmp_path, monkeypatch, interruption):
    mailbox = ArrivingMailbox()
    model = Planner(mailbox)
    configure = configure_review(f, mailbox, monkeypatch)
    with tempfile.TemporaryDirectory(prefix='dojo-mail-', dir='/tmp') as directory:
        root = Path(directory)
        with calendar_worker(f, root, None, model, socket=True, configure_runtime=configure) as (_, queue, _, client):
            client.request('optional_management', action='save_grant', values={
                'grant_id': 'dojo-inbox', 'connection_id': 'one', 'expected_revision': 0,
                'beneficiary_user_id': 'owner', 'operations': [GMAIL_CONTENT_OPERATION],
                'resources': ['INBOX'], 'recipient_user_ids': ['owner'], 'expires_at': None,
            })
            message_id = client.request('experimental_owner_ingress', prompt=GOAL)['message_id']
            first_pause = wait_status(client, message_id, 'deferred')
            budget_before = snapshot(queue, message_id)['single_loop_checkpoint']['budget']
            assert first_pause['condition'] == CONDITION
            assert datetime.fromisoformat(first_pause['resume_at']) == model.wakeups[0]
            assert len(mailbox.checks) == 1
            [recovery] = [row for row in client.request('experimental_owner_recovery_list')['items']
                          if row['message_id'] == message_id]
            assert recovery['status'] == 'deferred' and recovery['can_abandon']
            if interruption == 'stop':
                assert client.request('experimental_owner_abandon', message_id=message_id)['status'] == 'abandoned'
            if interruption == 'revocation':
                f.accounts.revoke_grant(f.owner, grant_id='dojo-inbox', expected_revision=1)
        # A restart while the first condition is pending should not replay the
        # first lookup or begin the second lookup before the recorded wake-up.
        with calendar_worker(f, root, None, model, socket=True, configure_runtime=configure) as (daemon, queue, _, client):
            if interruption == 'stop':
                time.sleep(max(0, (model.wakeups[0] - datetime.now(timezone.utc)).total_seconds()) + .15)
                assert client.request('experimental_owner_status', message_id=message_id)['status'] == 'abandoned'
                assert len(mailbox.checks) == 1
                return
            if interruption == 'revocation':
                wait_status(client, message_id, 'failed')
                assert len(mailbox.checks) == 1 and model.resume_prompts == 0
                return
            wait_status(client, message_id, 'ready')
            if interruption == 'late_pickup':
                # Simulate the expired delivery lease a closed client would
                # encounter, without waiting through it in the test suite.
                daemon._lock_file = object()
                with queue._connect() as conn:
                    conn.execute('UPDATE v2_inbound_messages SET lease_expires_at=? WHERE message_id=?',
                                 ((datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat(), message_id))
                assert client.request('experimental_owner_status', message_id=message_id)['status'] == 'ready'
            result = client.request('experimental_owner_take_draft', message_id=message_id)
            assert result['private_gmail'] is True and CONFIRMATION in result['message']
            assert client.request('experimental_owner_ack_draft', message_id=message_id,
                                  acknowledgement_token=result['acknowledgement_token'])['status'] == 'client_acknowledged'
            assert len(mailbox.checks) == 3 and len(model.wakeups) == 2
            assert model.resume_prompts >= 2
            assert [query for _, query in mailbox.checks].count(mailbox.checks[0][1]) == 3
            assert all(observed >= wake for (observed, _), wake in zip(mailbox.checks[1:], model.wakeups))
            after = snapshot(queue, message_id)['single_loop_checkpoint']['budget']
            assert after['limits'] == budget_before['limits']
            assert all(after['reservations'][key] == value for key, value in budget_before['reservations'].items())
            assert len(after['continuation_windows']) == 2 and after['excluded_pause_ms'] > 0
