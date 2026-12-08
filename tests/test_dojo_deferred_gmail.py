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
                stopped = wait_status(client, message_id, 'failed')
                assert stopped['failure_code'] == 'source_changed'
                assert {'source': 'gmail', 'status': 'withheld'} in stopped['failure_recovery']['rows']
                assert len(mailbox.checks) == 1 and model.resume_prompts == 0
                return
            wait_status(client, message_id, 'ready')
            if interruption == 'late_pickup':
                # Advance the recovery clock past the intact claim deadline.
                # Rewriting the deadline backward can place it before claim start.
                with queue._connect() as conn:
                    previous = conn.execute('''SELECT processing_at, lease_expires_at, claim_generation
                        FROM v2_inbound_messages WHERE message_id=?''', (message_id,)).fetchone()
                expires_at = datetime.fromisoformat(previous['lease_expires_at'])
                assert datetime.fromisoformat(previous['processing_at']) < expires_at
                monkeypatch.setattr(daemon, '_owner_claim_clock', lambda: expires_at + timedelta(milliseconds=1))
                assert client.request('experimental_owner_status', message_id=message_id)['status'] == 'ready'
                with queue._connect() as conn:
                    recovered = conn.execute('SELECT claim_generation FROM v2_inbound_messages WHERE message_id=?',
                                             (message_id,)).fetchone()
                assert recovered['claim_generation'] != previous['claim_generation']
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


@pytest.mark.parametrize('case', ['corrected-refund', 'different-refund', 'older-receipt', 'unattested-quote'])
def test_dojo_recheck_whether_a_refund_question_still_matters(f, monkeypatch, case):
    """Probe the question list after the worker observes newer mailbox evidence."""
    refund_id = 'R-482' if case == 'different-refund' else 'R-481'
    approval = f'Refund {refund_id} for $100 is approved. Confirmation is no longer required. Payment is expected Monday.'
    question = 'Did you request refund R-481? The merchant is waiting for confirmation.'
    mailbox = ReviewMailbox(2)
    initial, update_message = mailbox.members
    mailbox.members[:] = [initial]
    first_notice = 'Refund R-481 is waiting for confirmation that you requested it.'
    sender = 'Example Merchant <refunds@example.invalid>'
    initial.update(subject='Verification needed for refund R-481', snippet=first_notice, sender=sender)
    mailbox.bodies[initial['id']] = first_notice

    class RefundPlanner:
        supports_image_input = False
        checking_mail = False

        def generate_json(self, request):
            if request.metadata.get('owner_reasoning_review'):
                value = {'supported': True}
            elif not self.checking_mail:
                value = {'kind': 'question', 'text': question, 'tool_id': None, 'arguments': None}
            elif 'host tools available: []' in request.prompt:
                sources = [{'source': row['source_number'], 'quote': approval}
                           for row in evidence_rows(request.prompt) if approval in row['excerpt']]
                if 'This is one batch' in request.prompt:
                    digest = {'sources': sources, 'deepen': []}
                elif 'This is a deeper reading' in request.prompt:
                    digest = {'sources': sources}
                else:
                    digest = {'title': f'Refund {refund_id}', 'summary': '', 'actions': [
                        {'date': None, 'when': '', 'title': item['quote'], 'detail': '',
                         'sources': [item['source']]} for item in sources]}
                    context = json.JSONDecoder().raw_decode(request.prompt.split(
                        'Preserve source quotations verbatim.\n', 1)[1])[0]
                    pending, = context['pending_owner_questions']
                    assert pending['question'] == question
                    if sources:
                        digest['resolved_questions'] = [{
                            'message_id': pending['message_id'], 'question_sha256': pending['question_sha256'],
                            'subject': 'R-481', **sources[0],
                        }]
                        if case == 'unattested-quote':
                            digest['resolved_questions'][0]['quote'] += ' This text was not in the source.'
                value = {'kind': 'answer', 'text': json.dumps(digest), 'tool_id': None, 'arguments': None}
            else:
                value = {'kind': 'tool', 'tool_id': OWNER_GMAIL_SEARCH_TOOL_ID, 'text': None,
                         'arguments': {'query': 'subject:refund', 'lookback_days': 3, 'reply_language': 'en'}}
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                   usage={'input_tokens': 100, 'output_tokens': 30})

    model = RefundPlanner()
    configure = configure_review(f, mailbox, monkeypatch)
    with tempfile.TemporaryDirectory(prefix='dojo-refund-', dir='/tmp') as directory:
        with calendar_worker(f, Path(directory), None, model, socket=True, configure_runtime=configure) as (
            _, _, conversation, client,
        ):
            client.request('optional_management', action='save_grant', values={
                'grant_id': 'dojo-refund-inbox', 'connection_id': 'one', 'expected_revision': 0,
                'beneficiary_user_id': 'owner', 'operations': [GMAIL_CONTENT_OPERATION],
                'resources': ['INBOX'], 'recipient_user_ids': ['owner'], 'expires_at': None,
            })

            def deliver(prompt, *, before_ack=lambda: None):
                message_id = client.request('experimental_owner_ingress', prompt=prompt)['message_id']
                wait_status(client, message_id, 'ready')
                draft = client.request('experimental_owner_take_draft', message_id=message_id)
                before_ack()
                acknowledged = client.request('experimental_owner_ack_draft', message_id=message_id,
                                              acknowledgement_token=draft['acknowledgement_token'])
                assert acknowledged['status'] == 'client_acknowledged'
                return message_id, draft

            def is_waiting(message_id):
                return any(row['message_id'] == message_id and row['waiting_for_reply']
                           for row in client.request('experimental_owner_questions')['questions'])

            message_id, draft = deliver('Let me know when the merchant approves my refund R-481. '
                                        'Their first email says they need confirmation from me.')
            assert draft['kind'] == 'question' and draft['message'] == question
            assert is_waiting(message_id)
            assert not mailbox.calls

            update_message.update(subject=f'Update on refund {refund_id}', snippet=approval, sender=sender)
            if case != 'older-receipt':
                update_message['internalDate'] = str(int((datetime.now(timezone.utc) + timedelta(milliseconds=1)).timestamp() * 1000))
            mailbox.bodies[update_message['id']] = approval
            mailbox.members.insert(0, update_message)
            model.checking_mail = True
            def remains_waiting_before_ack():
                assert is_waiting(message_id)

            _, update = deliver('Check my inbox for the latest refund update.', before_ack=remains_waiting_before_ack)
            assert update['private_gmail'] is True and approval in update['message']
            assert any(operation == 'search_threads' for operation, _ in mailbox.calls)
            assert any(event.role == 'assistant' and event.content == question
                       for event in conversation.list(owner_user_id='owner'))
            assert is_waiting(message_id) == (case != 'corrected-refund')

        provider_calls = len(mailbox.calls)
        with calendar_worker(f, Path(directory), None, model, socket=True, configure_runtime=configure) as (
            _, _, _, client,
        ):
            assert is_waiting(message_id) == (case != 'corrected-refund')
            assert len(mailbox.calls) == provider_calls
