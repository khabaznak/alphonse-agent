"""Exercise the Desktop owner monitor with two independent Inbox scenarios."""

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
from threading import Event, Lock
import time
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from alphonse.agent_v2.accounts import GMAIL_CONTENT_OPERATION
from alphonse.agent_v2.core.inference.models import InferenceResult
from alphonse.agent_v2.daemon import V2Daemon

from test_dojo_deferred_gmail import wait_status
from test_owner_calendar import calendar_worker
from test_owner_gmail import f  # noqa: F401 - shared disposable-account fixture
from test_owner_gmail_evidence_recovery import ReviewMailbox, configure_review


TOOL_ID = 'native.owner_monitor'
MEETING_REPLY = 'I’m about to go into a meeting. Give me an hour and then I’ll reply.'
FOREGROUND_DURING_SEARCH = 'In a word, what color are ripe lemons?'
FOREGROUND_DURING_REVIEW = 'What number comes immediately after four?'
SNOOZE = timedelta(hours=1)
CHECK_INTERVAL = timedelta(minutes=30)


@dataclass(frozen=True)
class Mail:
    subject: str
    excerpt: str
    message: str = ''


@dataclass(frozen=True)
class Scenario:
    request: str
    sender: str
    query: str
    criterion: str
    blocked: Mail
    resolved: Mail
    unrelated: Mail
    answer: str
    cleared: Mail | None = None
    language: str = 'en'
    snooze_request: str = MEETING_REPLY
    cancel_request: str | None = None


REFUND = Scenario(
    request='Please check my Gmail Inbox every 30 minutes for Example Merchant’s decision on refund R-481. '
            'Tell me here when they approve it, and ask here if you need my confirmation.',
    sender='Example Merchant <refunds@example.invalid>',
    query='Example Merchant',
    criterion='Example Merchant confirms that refund R-481 is approved.',
    blocked=Mail(
        'Refund R-481: verification required',
        'Refund R-481 is held until you confirm that you requested it.',
        'Did you request refund R-481? Your answer could unblock the merchant’s review.',
    ),
    resolved=Mail(
        'Refund R-481: approved',
        'Refund R-481 for $100 is approved. Confirmation is no longer needed. The payment is expected on Monday.',
        'Example Merchant approved refund R-481. They expect the payment on Monday.',
    ),
    unrelated=Mail(
        'Refund R-482: approved',
        'Refund R-482 for $60 is approved. Confirmation is no longer needed.',
    ),
    answer='Yes, I requested refund R-481.',
)

PANTRY = Scenario(
    request='Revisa mi bandeja de entrada de Gmail cada 30 minutos por el pedido de Despensa Norte. '
            'Avísame por aquí cuando confirmen el día y el horario de la entrega. '
            'Si necesitan saber cuándo estoy en casa, pregúntame.',
    sender='Despensa Norte <dispatch@example.invalid>',
    query='Despensa Norte',
    criterion='Despensa Norte confirma el día y el horario para entregar nuestro pedido.',
    blocked=Mail(
        'Entrega de tu pedido: disponibilidad',
        'Para programar tu entrega, necesitamos que elijas entre el miércoles por la tarde y el jueves por la mañana.',
        'Para la entrega de tu pedido, ¿te queda mejor el miércoles por la tarde o el jueves por la mañana?',
    ),
    cleared=Mail(
        'Entrega de tu pedido: ya recibimos tu disponibilidad',
        'Ya tenemos tu disponibilidad. No necesitas responder. Todavía falta asignar el día y el horario de la entrega.',
        'Despensa Norte ya tiene tu disponibilidad. Todavía están por asignar el horario de la entrega.',
    ),
    resolved=Mail(
        'Entrega de tu pedido: horario confirmado',
        'Entregaremos tu pedido el jueves de 10 a. m. a 12 p. m. Ya no necesitas elegir un horario.',
        'Despensa Norte confirmó la entrega para el jueves de 10 a. m. a 12 p. m.',
    ),
    unrelated=Mail(
        'Recolección de donaciones: horario confirmado',
        'Recogeremos los abrigos que vas a donar el viernes de 3 a 5 p. m.',
    ),
    answer='El jueves en la mañana nos queda bien, de preferencia antes de las 11.',
    language='es',
    snooze_request='Estoy por entrar a una junta. Dame una hora y te contesto.',
    cancel_request='Ya deja de revisar lo de Despensa Norte, por favor.',
)


class MonitorClock:
    """Wall time for the monitor worker, advanced by the evaluator."""

    def __init__(self):
        self.now = datetime.now(timezone.utc).replace(microsecond=0)

    def __call__(self):
        return self.now

    def advance(self, delta):
        self.now += delta


class HoldNextCall:
    """Pause one fake provider call until the evaluator releases it."""

    def __init__(self):
        self._hold = None
        self._lock = Lock()

    @contextmanager
    def armed(self):
        entered, release = Event(), Event()
        with self._lock:
            assert self._hold is None
            self._hold = (entered, release)
        try:
            yield entered, release
        finally:
            release.set()
            with self._lock:
                if self._hold == (entered, release):
                    self._hold = None

    def wait_if_armed(self):
        with self._lock:
            hold, self._hold = self._hold, None
        if hold is not None:
            entered, release = hold
            entered.set()
            assert release.wait(20), 'Dojo observer did not release the fake provider response'


class MonitorMailbox(ReviewMailbox):
    """Expose later Inbox observations on command."""

    def __init__(self, scenario):
        super().__init__(3)
        first, *self.updates = self.members
        self.members[:] = [first]
        self.sender = scenario.sender
        self.search_phrase = scenario.query
        self._set_message(first, scenario.blocked)
        # The adapter applies a real-clock Gmail search window independently
        # of our fixture's virtual watch cadence. Preserve chronological order
        # inside this window while controlling when the message becomes visible.
        for index, update in enumerate(self.updates, start=1):
            update['internalDate'] = str(int(first['internalDate']) + index * 60_000)
        self.search_gate = HoldNextCall()

    def _set_message(self, row, mail):
        row.update(subject=f'{self.search_phrase} | {mail.subject}', snippet=mail.excerpt, sender=self.sender)
        self.bodies[row['id']] = mail.excerpt

    def release_update(self, mail):
        row = self.updates.pop(0)
        self._set_message(row, mail)
        self.members.insert(0, row)

    def post(self, url, **options):
        call = options['json']
        if call['params']['name'] == 'search_threads':
            self.search_gate.wait_if_armed()
        return super().post(url, **options)


class MonitorPlanner:
    supports_image_input = False

    def __init__(self, clock, scenario):
        self.clock = clock
        self.scenario = scenario
        self.classified = []
        self.review_gate = HoldNextCall()

    @staticmethod
    def _tool(**arguments):
        return {'kind': 'tool', 'tool_id': TOOL_ID, 'arguments': arguments, 'text': None}

    def generate_json(self, request):
        if request.metadata.get('owner_reasoning_review'):
            value = {'supported': True}
        elif request.metadata.get('owner_monitor_review'):
            self.review_gate.wait_if_armed()
            value = self.classify(request)
        elif self.scenario.cancel_request and self.scenario.cancel_request in request.prompt:
            assert TOOL_ID in request.prompt
            value = self._tool(operation='cancel', query=self.scenario.query)
        elif self.scenario.answer in request.prompt:
            assert self.scenario.blocked.message in request.prompt and TOOL_ID in request.prompt
            value = self._tool(operation='answer')
        elif FOREGROUND_DURING_REVIEW in request.prompt:
            value = {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': 'Five.'}
        elif FOREGROUND_DURING_SEARCH in request.prompt:
            value = {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': 'Yellow.'}
        elif self.scenario.snooze_request in request.prompt:
            assert self.scenario.blocked.message in request.prompt and TOOL_ID in request.prompt
            value = self._tool(operation='snooze', resume_at=(self.clock() + SNOOZE).isoformat())
        else:
            assert self.scenario.request in request.prompt and TOOL_ID in request.prompt
            value = self._tool(operation='start', source='gmail_inbox', query=self.scenario.query,
                               acceptance_criterion=self.scenario.criterion, language=self.scenario.language,
                               interval_minutes=30)
        return InferenceResult(json_value=value, raw_response=json.dumps(value),
                               usage={'input_tokens': 100, 'output_tokens': 30})

    def classify(self, request):
        assert not request.tools
        decoder = json.JSONDecoder()
        evidence = next(decoder.raw_decode(line)[0] for line in request.prompt.splitlines()
                        if line.startswith('{') and '"messages"' in line)
        assert evidence['acceptance_criterion'] == self.scenario.criterion
        assert evidence['query'] == self.scenario.query
        assert evidence['language'] == self.scenario.language
        self.classified.append(evidence['messages'])

        newest_first = sorted(enumerate(evidence['messages'], 1),
                              key=lambda entry: entry[1]['received_at'], reverse=True)
        for source, message in newest_first:
            for status in ('resolved', 'cleared', 'blocked'):
                mail = getattr(self.scenario, status)
                if mail and mail.excerpt in message['excerpt']:
                    return {'status': status, 'source': source, 'quote': mail.excerpt, 'message': mail.message}
        return {'status': 'pending', 'source': 0, 'quote': '', 'message': ''}


def eventually(read: Callable[[], Any], *, because: str, timeout: float = 8):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        observed = read()
        if observed:
            return observed
        time.sleep(.025)
    pytest.fail(f'Timed out waiting for {because}')


def send_desktop(client, prompt, **parameters):
    message_id = client.request('experimental_owner_ingress', prompt=prompt, **parameters)['message_id']
    wait_status(client, message_id, 'ready')
    draft = client.request('experimental_owner_take_draft', message_id=message_id)
    ack = client.request('experimental_owner_ack_draft', message_id=message_id,
                         acknowledgement_token=draft['acknowledgement_token'])
    assert ack['status'] == 'client_acknowledged'
    return message_id, draft


def waiting_questions(client):
    return [row for row in client.request('experimental_owner_questions')['questions']
            if row['waiting_for_reply']]


def monitor_history(conversation, monitor_id):
    return [event for event in conversation.list(owner_user_id='owner')
            if event.source_message_id.startswith(f'monitor:{monitor_id}:')]


def monitor_row(queue, monitor_id):
    with queue._connect() as conn:
        row = conn.execute('SELECT * FROM v2_owner_monitors WHERE monitor_id=?', (monitor_id,)).fetchone()
    assert row is not None
    return dict(row)


@pytest.mark.parametrize(('scenario', 'update_status'), [
    pytest.param(REFUND, 'resolved', id='refund-resolution'),
    pytest.param(REFUND, 'unrelated', id='different-refund'),
    pytest.param(PANTRY, 'resolved', id='delivery-resolution'),
    pytest.param(PANTRY, 'cleared', id='delivery-blocker-cleared'),
    pytest.param(PANTRY, 'unrelated', id='unrelated-delivery-and-free-text-answer'),
])
def test_owner_monitor_survives_restart_and_keeps_conversation_responsive(f, monkeypatch, scenario, update_status):
    mailbox = MonitorMailbox(scenario)
    clock = MonitorClock()
    model = MonitorPlanner(clock, scenario)
    configure = configure_review(f, mailbox, monkeypatch)
    start_owner_only = V2Daemon._start_owner_only

    def start_with_controlled_clock(daemon):
        daemon.monitor.clock = clock
        return start_owner_only(daemon)

    monkeypatch.setattr(V2Daemon, '_start_owner_only', start_with_controlled_clock)
    update = getattr(scenario, update_status)
    with tempfile.TemporaryDirectory(prefix='dojo-monitor-', dir='/tmp') as directory:
        root = Path(directory)
        with calendar_worker(f, root, None, model, socket=True, configure_runtime=configure) as (
            first_daemon, queue, conversation, client,
        ):
            client.request('optional_management', action='save_grant', values={
                'grant_id': 'dojo-monitor-inbox', 'connection_id': 'one', 'expected_revision': 0,
                'beneficiary_user_id': 'owner', 'operations': [GMAIL_CONTENT_OPERATION],
                'resources': ['INBOX'], 'recipient_user_ids': ['owner'], 'expires_at': None,
            })
            started_at = clock()
            monitor_id, draft = send_desktop(client, scenario.request)
            assert draft['kind'] == 'answer'
            [question] = eventually(lambda: waiting_questions(client), because='the initial decision')
            assert question['question'] == scenario.blocked.message
            original_question = scenario.blocked.message
            with pytest.raises(RuntimeError, match='owner_question_context_unavailable'):
                client.request('experimental_owner_ingress', prompt='A stale reply',
                               reply_to_message_id=question['message_id'], require_pending_question=True,
                               pending_question_text='An earlier question using the same monitor ID')

            clock.advance(timedelta(minutes=5))
            wake_at = clock() + SNOOZE
            _, postponed = send_desktop(client, scenario.snooze_request, reply_to_message_id=question['message_id'])
            assert postponed['kind'] == 'answer'
            assert waiting_questions(client) == []
            with pytest.raises(RuntimeError, match='owner_question_context_unavailable'):
                client.request('experimental_owner_ingress', prompt='A stale reply',
                               reply_to_message_id=question['message_id'], require_pending_question=True,
                               pending_question_text=original_question)
            parked = monitor_row(queue, monitor_id)
            assert parked['acceptance_criterion'] == scenario.criterion
            assert datetime.fromisoformat(parked['snoozed_until']) == wake_at
            assert datetime.fromisoformat(parked['next_check_at']) == started_at + CHECK_INTERVAL
            initial_history = monitor_history(conversation, monitor_id)
            assert sum(event.content == original_question for event in initial_history) == 1
            initial_searches = sum(operation == 'search_threads' for operation, _ in mailbox.calls)
            assert initial_searches == 1

        if update_status == 'resolved':
            # Emulate the durable claim left behind by a process that exited
            # after claiming its next check and before writing the outcome.
            interrupted_token = 'd' * 32
            with queue._connect() as conn:
                conn.execute('UPDATE v2_owner_monitors SET claim_token=? WHERE monitor_id=?',
                             (interrupted_token, monitor_id))
            assert monitor_row(queue, monitor_id)['claim_token'] == interrupted_token

        with calendar_worker(f, root, None, model, socket=True, configure_runtime=configure) as (
            restarted, queue, conversation, client,
        ):
            assert restarted is not first_daemon
            resumed = monitor_row(queue, monitor_id)
            assert resumed['monitor_id'] == parked['monitor_id']
            assert resumed['claim_token'] is None
            assert resumed['question_state'] == parked['question_state']
            assert resumed['snoozed_until'] == parked['snoozed_until']
            assert resumed['next_check_at'] == parked['next_check_at']
            assert resumed['last_checked_at'] == parked['last_checked_at']
            assert waiting_questions(client) == []
            zone = ZoneInfo(f.accounts.users.timezone('owner'))
            with mailbox.search_gate.armed() as (mail_started, mail_release), model.review_gate.armed() as (
                review_started, review_release,
            ):
                assert not mail_started.is_set()
                mailbox.release_update(update)
                clock.advance(timedelta(minutes=25))
                assert clock() < wake_at
                assert clock() == started_at + CHECK_INTERVAL
                assert mail_started.wait(8), 'restarted monitor did not begin its next Gmail check'
                _, foreground = send_desktop(client, FOREGROUND_DURING_SEARCH)
                assert foreground['message'] == 'Yellow.'
                assert not mail_release.is_set(), 'foreground completed only after Gmail was released'
                assert waiting_questions(client) == []
                mail_release.set()
                assert review_started.wait(8), 'monitor did not get to the held evidence review'
                _, second_foreground = send_desktop(client, FOREGROUND_DURING_REVIEW)
                assert second_foreground['message'] == 'Five.'
                assert not review_release.is_set(), 'foreground completed only after evidence review was released'
                local_date = clock().astimezone(zone).date().isoformat()
                client.mark_desktop_conversation_seen(user='owner', local_date=local_date)

            def settled_check():
                row = monitor_row(queue, monitor_id)
                return row if row['last_checked_at'] != parked['last_checked_at'] else None

            updated = eventually(settled_check, because='the released Gmail check to settle')
            assert any(update.excerpt in row['excerpt'] for row in model.classified[-1])
            if update_status in ('resolved', 'cleared'):
                assert updated['snoozed_until'] is None
                assert updated['question_state'] == 'obsolete'
                assert updated['question_reason'] == f'source_{update_status}'
                if update_status == 'resolved':
                    assert updated['status'] == 'resolved'
                    assert updated['next_check_at'] is None
                else:
                    assert updated['status'] == 'watching'
                    assert datetime.fromisoformat(updated['next_check_at']) == clock() + CHECK_INTERVAL
                assert waiting_questions(client) == []
                events = monitor_history(conversation, monitor_id)
                [notice] = [event for event in events if event.content.startswith(update.message)]
                assert f':{update_status}' in notice.source_message_id.removeprefix(f'monitor:{monitor_id}')
                assert notice.visibility == 'private' and notice.owner_user_id == 'owner'
                assert not conversation.list(owner_user_id='other')
                assert sum(event.content == original_question for event in events) == 1
                assert not any(':reminder:' in event.source_message_id for event in events)
                # Read the same update through the Desktop history entry point.
                history = client.desktop_conversation_history(user='owner', local_date=local_date)['messages']
                assert sum(message['content'] == notice.content for message in history) == 1
                poll = client.desktop_poll(client_id='dojo-monitor', user='owner', local_date=local_date)
                assert poll['conversation_has_unseen_messages']
                with pytest.raises(RuntimeError):
                    client.request('experimental_owner_ingress', prompt=scenario.answer,
                                   reply_to_message_id=question['message_id'])
                if update_status == 'cleared':
                    mailbox.release_update(scenario.resolved)
                    clock.advance(CHECK_INTERVAL)

                    def resolved_monitor():
                        return monitor_row(queue, monitor_id)['status'] == 'resolved'

                    eventually(resolved_monitor, because='the later dispatch appointment to satisfy the criterion')
                    assert waiting_questions(client) == []
                    after_resolution = monitor_history(conversation, monitor_id)
                    assert sum(event.content == original_question for event in after_resolution) == 1
                    assert sum(event.content == scenario.resolved.message for event in after_resolution) == 1
                    assert not any(':reminder:' in event.source_message_id for event in after_resolution)
            else:
                assert updated['status'] == 'watching'
                assert datetime.fromisoformat(updated['snoozed_until']) == wake_at
                assert waiting_questions(client) == []
                assert not any(event.source_message_id.endswith(':resolved')
                               for event in monitor_history(conversation, monitor_id))
                reviews_before_wake = len(model.classified)
                clock.advance(wake_at - clock())
                [returned] = eventually(lambda: waiting_questions(client),
                                        because='the current decision at the agreed time')
                assert len(model.classified) == reviews_before_wake + 1
                assert returned['message_id'] == question['message_id']
                assert returned['question'] == original_question
                assert returned['question_revision'] != question['question_revision']
                with pytest.raises(RuntimeError, match='owner_question_context_unavailable'):
                    client.request('experimental_owner_ingress', prompt='A stale reply',
                                   reply_to_message_id=returned['message_id'], require_pending_question=True,
                                   pending_question_text=returned['question'],
                                   pending_question_revision=question['question_revision'])
                events = monitor_history(conversation, monitor_id)
                assert sum(':reminder:' in event.source_message_id for event in events) == 1
                assert not any(event.source_message_id.endswith(':resolved') for event in events)
                _, answered = send_desktop(client, scenario.answer, reply_to_message_id=returned['message_id'],
                                           require_pending_question=True, pending_question_text=returned['question'],
                                           pending_question_revision=returned['question_revision'])
                assert answered['kind'] == 'answer'
                still_watching = monitor_row(queue, monitor_id)
                assert still_watching['status'] == 'watching'
                assert still_watching['question_state'] == 'answered'
                assert still_watching['owner_answer'] == scenario.answer
                owner_history = conversation.list(owner_user_id='owner')
                assert all(event.content != 'A stale reply' for event in owner_history)
                assert sum(event.role == 'user' and event.content == scenario.answer for event in owner_history) == 1
                assert waiting_questions(client) == []
                if scenario.cancel_request:
                    next_due = datetime.fromisoformat(still_watching['next_check_at'])
                    _, cancelled = send_desktop(client, scenario.cancel_request)
                    assert cancelled['kind'] == 'answer'
                    stopped = monitor_row(queue, monitor_id)
                    assert stopped['status'] == 'cancelled'
                    assert stopped['next_check_at'] is None
                    calls_before_due = list(mailbox.calls)
                    clock.advance(next_due - clock())
                    assert restarted.monitor.run_once() is None
                    assert mailbox.calls == calls_before_due

            assert all(operation in {'search_threads', 'get_message'} for operation, _ in mailbox.calls)
            queries = [args['query'] for operation, args in mailbox.calls if operation == 'search_threads']
            assert len(queries) >= 2
            assert all('in:inbox' in query and f'"{scenario.query}"' in query for query in queries)
