"""A held owner read leaves unrelated Conversation and Stop available."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from threading import Event
import time
from urllib.parse import urlsplit

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult
from alphonse.agent_v2.core.intelligence.simple_loop import owner_claim_continuity, owner_read_processor
from alphonse.agent_v2.core.intelligence.simple_loop.owner_calendar import OWNER_CALENDAR_TOOL_ID
from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail import OWNER_GMAIL_TOOL_ID, OwnerGmailService
from alphonse.agent_v2.core.intelligence.simple_loop.owner_outlook import OWNER_OUTLOOK_TOOL_ID
from alphonse.agent_v2.core.intelligence.simple_loop.task_budget import TaskBudget
from alphonse.agent_v2.core.messages import sqlite_queue
from alphonse.agent_v2.core.tools.registry.native.web import WEB_FETCH_TOOL_ID, build_web_fetch_tool_definition
from alphonse.agent_v2.web_tools_settings import WebToolsSettings
from test_calendar_acquisition import Wire
from test_owner_calendar import CALENDAR_ID, PAGE, WINDOW, calendar_worker, connect_calendar, worker_status
from test_gmail_adapter import Wire as GmailWire
from test_gmail_unread import grant
from test_graph_mail import Transport as GraphTransport
from test_oauth_lifecycle import connect
from test_owner_gmail import f
from test_owner_outlook import connect_inbox, grant_inbox, graph_inbox, outlook_service


CALENDAR_REQUEST = 'Check the fixture Calendar in the requested interval and report what it shows.'
GMAIL_REQUEST = 'How many unread messages are in my fixture Gmail inbox?'
OUTLOOK_REQUEST = 'How many unread messages are in my fixture Outlook inbox?'
WEB_REQUEST = 'Check the fictional status endpoint at https://example.test/status.'
STATUS_URL = 'https://example.test/status'
WEB_RESULT = 'The fixture status endpoint is healthy.'
SEPARATE_REQUEST = 'For a separate fixture request, what is three plus four?'
SEPARATE_ANSWER = 'Seven.'


def claim(queue, message_id):
    with queue._connect() as connection:
        row = connection.execute(
            'SELECT claim_generation, lease_expires_at FROM v2_inbound_messages WHERE message_id=?', (message_id,),
        ).fetchone()
    return dict(row)


def _controlled_lease_and_budget_clock(daemon, monkeypatch):
    origin = current = datetime.now(timezone.utc)

    class ClaimClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return current.replace(tzinfo=None) if tz is None else current.astimezone(tz)

    monkeypatch.setattr(owner_claim_continuity, 'OWNER_WORKER_HEARTBEAT_SECONDS', .02)
    monkeypatch.setattr(sqlite_queue, '_now', lambda: current)
    monkeypatch.setattr(owner_read_processor, 'datetime', ClaimClock)
    daemon._owner_claim_clock = lambda: current
    daemon.runtime.processor.owner_read_candidate.now_ms = lambda: int(current.timestamp() * 1000)

    def advance(seconds):
        nonlocal current
        current = origin + timedelta(seconds=seconds)

    return origin, advance


@pytest.mark.parametrize('source, stop_original, cross_cutoffs', [
    pytest.param('calendar', None, False, id='finish-read-calendar'),
    pytest.param('web', None, False, id='finish-read-web'),
    pytest.param('gmail', None, False, id='gmail-with-cadence-and-two-separate-turns'),
    pytest.param('outlook', None, False, id='finish-private-outlook-read'),
    pytest.param('calendar', 'global', False, id='stop-read-calendar'),
    pytest.param('web', 'global', False, id='stop-read-web'),
    pytest.param('web', None, True, id='held-read-after-former-cutoffs'),
    pytest.param('web', 'named', False, id='named-stop-and-late-target'),
])
def test_held_owner_read_yields_to_a_separate_conversation(f, tmp_path, monkeypatch, source, stop_original, cross_cutoffs):
    if source == 'calendar':
        connect_calendar(f)
        wire = Wire({**PAGE, 'events': []})
        prompt, tool, arguments = CALENDAR_REQUEST, OWNER_CALENDAR_TOOL_ID, WINDOW
    elif source == 'gmail':
        connect(f)
        grant(f, 'one', 'inbox-grant')
        wire = GmailWire({'id': 'INBOX', 'messagesUnread': 4})
        prompt, tool, arguments = GMAIL_REQUEST, OWNER_GMAIL_TOOL_ID, {'unit': 'messages'}
    elif source == 'outlook':
        connect_inbox(f)
        grant_inbox(f)
        wire = GraphTransport(graph_inbox(count=7))
        prompt, tool, arguments = OUTLOOK_REQUEST, OWNER_OUTLOOK_TOOL_ID, {}
    else:
        wire = None
        prompt, tool, arguments = WEB_REQUEST, WEB_FETCH_TOOL_ID, {'url': STATUS_URL}
    provider_calls = []
    entered, release = Event(), Event()
    separate_entered, separate_release = Event(), Event()

    def hold_provider(operation, target):
        provider_calls.append((operation, target))
        entered.set()
        assert release.wait(timeout=12), 'the simulated provider was never released'

    if source == 'calendar':
        def calendar_response():
            name, request = wire.calls[-1]
            hold_provider(name, request['params']['calendarId'])

        wire.after = calendar_response
    elif source == 'gmail':
        wire.after = lambda: hold_provider(OWNER_GMAIL_TOOL_ID, wire.calls[-1][0])
    elif source == 'outlook':
        wire.after = lambda: hold_provider(OWNER_OUTLOOK_TOOL_ID, urlsplit(wire.calls[-1][0]).path)

    def configure(runtime):
        if source == 'gmail':
            runtime.owner_gmail_service = OwnerGmailService(f.accounts, lambda _: f.service, transport=wire)
        elif source == 'outlook':
            runtime.owner_outlook_service = outlook_service(f, wire)
        if source != 'web':
            return

        def fetch(fetch_arguments):
            assert fetch_arguments == arguments
            hold_provider(WEB_FETCH_TOOL_ID, STATUS_URL)
            return {'url': STATUS_URL, 'final_url': STATUS_URL, 'status_code': 200,
                    'content_type': 'text/plain', 'title': 'Fixture status',
                    'text': WEB_RESULT, 'truncated': False}

        web = build_web_fetch_tool_definition(
            WebToolsSettings(enabled=True, searxng_base_url='https://example.test'))
        runtime.core.tools.register(replace(web, callable=fetch))

    class Planner:
        supports_image_input = False

        def __init__(self):
            self.original_id = None
            self.requests = []

        def generate_json(self, request):
            self.requests.append(request.task_id)
            if self.original_id is None:
                assert prompt in request.prompt
                self.original_id = request.task_id
                value = {'kind': 'tool', 'tool_id': tool, 'arguments': arguments, 'text': None}
            elif request.task_id != self.original_id:
                assert SEPARATE_REQUEST in request.prompt
                if stop_original == 'named':
                    separate_entered.set()
                    assert separate_release.wait(timeout=12), 'the separate scripted decision was never released'
                value = {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': SEPARATE_ANSWER}
            else:
                assert not stop_original
                if source == 'web':
                    assert WEB_RESULT in request.prompt
                answer = {'web': WEB_RESULT, 'calendar': 'Calendar checked.', 'gmail': 'The inbox was checked.',
                          'outlook': 'Outlook Inbox check recorded.'}
                value = {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': answer[source]}
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    planner = Planner()
    with calendar_worker(f, tmp_path, wire, planner, socket=True, configure_runtime=configure) as (
            daemon, queue, conversation, client,
    ):
        if cross_cutoffs:
            origin, advance = _controlled_lease_and_budget_clock(daemon, monkeypatch)
        if source == 'gmail':
            settings = daemon.set_owner_continuation_settings({'enabled': True, 'metric': 'actions', 'interval': 3})
            assert settings['enabled'] is True
        separate_ids = []

        def status(message_id):
            return client.request('experimental_owner_status', message_id=message_id)

        def poll_desktop(*, user='owner', include_owner_waiting=False):
            return client.request('desktop_poll', client_id='owner-yield-fixture', user=user,
                                  local_date=datetime.now(timezone.utc).date().isoformat(),
                                  include_owner_waiting=include_owner_waiting)

        def foreground_yielded(message_id):
            current = status(message_id)
            return 'yielded' if current.get('foreground_yielded') is True else current['status']

        def acknowledge(message_id):
            draft = client.request('experimental_owner_take_draft', message_id=message_id)
            assert draft['message_id'] == message_id
            assert client.request('experimental_owner_ack_draft', message_id=message_id,
                                  acknowledgement_token=draft['acknowledgement_token'])['status'] == 'client_acknowledged'
            return draft

        original = client.request('experimental_owner_ingress', prompt=prompt)['message_id']
        try:
            assert entered.wait(timeout=5), 'ordinary owner ingress did not reach the simulated provider'
            original_generation = claim(queue, original)['claim_generation']
            assert original_generation
            assert worker_status(lambda: foreground_yielded(original), timeout=3) == 'yielded', status(original)
            original_status = status(original)
            assert original_status['status'] == 'pending'
            assert original_status['foreground_waiting'] is True
            pending = client.request('experimental_owner_work_log', message_id=original)
            assert pending['status'] == 'running'
            assert pending['activity']['pending_tool'] is True
            assert pending['activity']['recorded_action_count'] == 0
            if cross_cutoffs:
                assert datetime.fromisoformat(claim(queue, original)['lease_expires_at']) == (
                    origin + timedelta(seconds=180))
                advance(159)
                renewed_expiry = origin + timedelta(seconds=339)
                until = time.monotonic() + 3
                while time.monotonic() < until:
                    if datetime.fromisoformat(claim(queue, original)['lease_expires_at']) == renewed_expiry:
                        break
                    time.sleep(.01)
                assert datetime.fromisoformat(claim(queue, original)['lease_expires_at']) == renewed_expiry
                for elapsed in (161, 166, 181):
                    advance(elapsed)
                    assert foreground_yielded(original) == 'yielded'
                    assert claim(queue, original)['claim_generation'] == original_generation
                    assert not release.is_set()

            separate = client.request(
                'experimental_owner_ingress', prompt=SEPARATE_REQUEST, separate_conversation=True,
            )['message_id']
            separate_ids.append(separate)
            if stop_original == 'named':
                assert separate_entered.wait(timeout=3)
                assert not release.is_set() and status(separate)['status'] == 'pending'
                original_status = status(original)
                assert original_status['foreground_waiting'] is True
                assert 'foreground_yielded' not in original_status
                assert poll_desktop(include_owner_waiting=True)['active_owner_waiting_message_id'] == original
                assert 'active_owner_waiting_message_id' not in poll_desktop()
                with pytest.raises(RuntimeError, match='owner_waiting_status_unavailable'):
                    poll_desktop(user='different-member', include_owner_waiting=True)
                separate_generation = claim(queue, separate)['claim_generation']
                assert separate_generation and separate_generation != original_generation
                stopped = client.request('experimental_owner_stop_conversation', message_id=original)
                assert stopped['status'] == 'cancel_requested'
                assert stopped['active_task']['message_id'] == original
                release.set()
                assert worker_status(lambda: status(original)['status']) == 'failed'
                assert status(original)['failure_code'] == 'cancel_requested'
                assert status(separate)['status'] == 'pending'
                late_stop = client.request('experimental_owner_stop_conversation', message_id=original)
                assert late_stop['status'] == 'no_active_task'
                assert poll_desktop(include_owner_waiting=True)['active_owner_waiting_message_id'] is None
                assert claim(queue, separate)['claim_generation'] == separate_generation
                separate_release.set()

            assert worker_status(lambda: status(separate)['status'], timeout=3) == 'ready', {
                'original': status(original), 'separate': status(separate),
                'separate_generation': claim(queue, separate)['claim_generation'],
                'model_requests': list(planner.requests), 'provider_calls': list(provider_calls),
            }
            separate_generation = claim(queue, separate)['claim_generation']
            assert separate_generation and separate_generation != original_generation
            assert acknowledge(separate)['message'] == SEPARATE_ANSWER
            if stop_original != 'named':
                assert not release.is_set()
                original_status = status(original)
                assert original_status['status'] == 'pending'
                assert original_status['foreground_waiting'] is True
                assert worker_status(lambda: foreground_yielded(original), timeout=3) == 'yielded'
                assert claim(queue, original)['claim_generation'] == original_generation
                pending = client.request('experimental_owner_work_log', message_id=original)
                assert pending['status'] == 'running'
                assert pending['activity']['pending_tool'] is True
                assert pending['activity']['recorded_action_count'] == 0
            if source == 'gmail':
                another = client.request(
                    'experimental_owner_ingress', prompt=SEPARATE_REQUEST, separate_conversation=True,
                )['message_id']
                separate_ids.append(another)
                assert worker_status(lambda: status(another)['status'], timeout=3) == 'ready'
                assert claim(queue, another)['claim_generation'] not in {original_generation, separate_generation, ''}
                assert acknowledge(another)['message'] == SEPARATE_ANSWER
                assert not release.is_set() and status(original)['foreground_waiting'] is True
            if stop_original == 'global':
                stopped = client.trigger_killswitch(actor_user_id='owner')
                assert stopped['status'] == 'cancel_requested'
                assert stopped['active_task']['message_id'] == original
                assert not release.is_set()
        finally:
            release.set()
            separate_release.set()

        terminal = worker_status(lambda: status(original)['status'])
        if stop_original:
            assert terminal == 'failed'
            assert status(original)['failure_code'] == 'cancel_requested'
            with pytest.raises(RuntimeError, match='owner_desktop_pickup_unavailable'):
                client.request('experimental_owner_take_draft', message_id=original)
        else:
            assert terminal == 'ready'
            draft = acknowledge(original)
            if source == 'calendar':
                assert draft['private_calendar'] is True
                assert 'No events were returned' in draft['message']
            elif source == 'gmail':
                assert 'Gmail INBOX unread messages: 4' in draft['message']
            elif source == 'outlook':
                assert '7' in draft['message'] and 'Outlook' in draft['message']
                assert 'OUTLOOK_PRIVATE_SYNTHETIC_FIELD' not in json.dumps(draft)
            else:
                assert draft['message'] == WEB_RESULT

        if cross_cutoffs:
            with queue._connect() as connection:
                checkpoint = connection.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?',
                                                (original,)).fetchone()
            metadata = json.loads(checkpoint['task_state_json'])['metadata']
            budget = TaskBudget.from_dict(metadata['single_loop_checkpoint']['budget'])
            assert budget.limits.elapsed_ms is None
            assert budget.elapsed_ms(budget.last_observed_at_ms) == 181_000

        originals = [event for event in conversation.list(owner_user_id='owner')
                     if event.role == 'assistant' and event.source_message_id == 'outbound:owner:' + original]
        assert len(originals) == (0 if stop_original else 1)
        for separate_id in separate_ids:
            separate_replies = [event.content for event in conversation.list(owner_user_id='owner')
                                if event.role == 'assistant' and event.source_message_id == 'outbound:owner:' + separate_id]
            assert separate_replies == [SEPARATE_ANSWER]
    assert [task for task in planner.requests if task != original] == separate_ids
    expected_dispatch = {'calendar': ('list_events', CALENDAR_ID), 'web': (WEB_FETCH_TOOL_ID, STATUS_URL),
                         'gmail': (OWNER_GMAIL_TOOL_ID, 'labels/INBOX'),
                         'outlook': (OWNER_OUTLOOK_TOOL_ID, '/v1.0/me/mailFolders/inbox')}
    assert provider_calls == [expected_dispatch[source]]


def test_separate_request_keeps_local_scope_when_claimed_without_a_waiting_read(f, tmp_path):
    class Planner:
        supports_image_input = False

        def __init__(self):
            self.calls = 0

        def generate_json(self, request):
            self.calls += 1
            assert {tool.tool_id for tool in request.tools} <= {
                'native.search_memory', 'native.read_memory_source', 'native.owner_clock',
            }
            reply = {'kind': 'answer', 'tool_id': None, 'arguments': None,
                     'text': 'I cannot create a reminder from this separate conversation.'}
            return InferenceResult(json_value=reply, usage={'input_tokens': 200, 'output_tokens': 25})

    planner = Planner()
    with calendar_worker(f, tmp_path, None, planner, socket=True) as (_, queue, conversation, client):
        with pytest.raises(RuntimeError, match='owner_separate_conversation_payload_denied'):
            client.request('experimental_owner_ingress', prompt='Check this request.', separate_conversation=1)
        with pytest.raises(RuntimeError, match='owner_separate_conversation_payload_denied'):
            client.request('experimental_owner_ingress', prompt='Check this linked request.',
                           separate_conversation=True, reply_to_message_id='a' * 32)

        separate = client.request('experimental_owner_ingress',
                                  prompt='Remind me tomorrow at noon to test this.',
                                  separate_conversation=True)['message_id']
        assert worker_status(lambda: client.request(
            'experimental_owner_status', message_id=separate)['status']) == 'failed'
        assert client.request('experimental_owner_status', message_id=separate) == {
            'status': 'failed', 'failure_code': 'separate_scope_unavailable',
        }
        with pytest.raises(RuntimeError, match='owner_desktop_pickup_unavailable'):
            client.request('experimental_owner_take_draft', message_id=separate)
        with queue._connect() as conn:
            table = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                                 "AND name='owner_desktop_reminders'").fetchone()
            assert table is None or conn.execute('SELECT COUNT(*) FROM owner_desktop_reminders').fetchone()[0] == 0
        assert not any(event.role == 'assistant' for event in conversation.list(owner_user_id='owner'))
    assert planner.calls == 2
