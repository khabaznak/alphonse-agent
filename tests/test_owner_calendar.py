"""Owner Calendar agenda through the simpler loop with disposable Google data."""
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import time
from unittest.mock import patch
from urllib.parse import urlencode

import pytest
from jsonschema import Draft202012Validator

from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.intelligence.simple_loop.owner_calendar import (
    OWNER_CALENDAR_TOOL_ID, OwnerCalendarService, build_owner_calendar_tool_definition, calendar_window,
)
from alphonse.agent_v2.core.intelligence.simple_loop.owner_read_recovery import OwnerRecoveryUnavailable
from alphonse.agent_v2.core.io.outbox import SQLiteOutboundStore
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.questions import SQLiteQuestionStore
from alphonse.agent_v2.core.tools.registry import InMemoryToolRegistry
from alphonse.agent_v2.core.tools.registry.native.memory import build_read_memory_source_tool_definition, build_search_memory_tool_definition
from alphonse.agent_v2.daemon import V2Daemon
from alphonse.agent_v2.integrations.google_mcp import GoogleMcpError
from alphonse.agent_v2.ipc import V2DaemonClient, V2DaemonServer
from alphonse.agent_v2.runtime import build_runtime_host
from alphonse.agent_v2.web_tools_settings import SQLiteWebToolsSettingsStore
from test_calendar_acquisition import Wire
from test_oauth_lifecycle import expire
from test_owner_gmail import f

WINDOW = {'time_min': '2026-12-01T00:00:00-06:00', 'time_max': '2026-12-02T00:00:00-06:00'}
GOAL = '¿Qué tengo en mi calendario de Google el 1 de diciembre de 2026? Usa la hora de Ciudad de México.'
CALENDAR_ID = 'family@group.calendar.google.com'
TITLE = 'Synthetic pottery handoff'
PAGE = {'accessRole': 'owner', 'timeZone': 'America/Mexico_City', 'events': [
    {'summary': TITLE, 'start': {'dateTime': '2026-12-01T09:15:00-06:00'},
     'end': {'dateTime': '2026-12-01T10:15:00-06:00'}, 'description': 'PRIVATE_DESCRIPTION_MARKER'},
    {'summary': 'Synthetic multi-day item', 'start': {'date': '2026-12-01'}, 'end': {'date': '2026-12-03'}},
    {'id': 'cancelled-fixture', 'summary': 'CANCELLED_EVENT_MARKER', 'status': 'cancelled',
     'start': {'date': '2026-12-01'}, 'end': {'date': '2026-12-02'}},
]}


def connect_calendar(f, *, grant=True):
    f.service.begin(f.owner, connection_id='one', provider='google', capabilities=['calendar_read'], expected_revision=0)
    client = f.service.clients['google']
    f.service.complete(f.owner, client.config.redirect_uri + '?' + urlencode({'state': client.state, 'code': 'disposable-code'}))
    if grant:
        grant_calendar(f, CALENDAR_ID, 'grant')


def grant_calendar(f, resource, grant_id):
    f.accounts.save_grant(f.owner, grant_id=grant_id, connection_id='one', expected_revision=0,
        beneficiary_user_id='owner', operations=['calendar_read'], resources=[resource], recipient_user_ids=['owner'],
        expires_at=(datetime.now(timezone.utc) + timedelta(days=1)).isoformat())


class ScriptedProvider:
    supports_image_input = False

    def __init__(self, *, second=None, arguments=None):
        self.requests = []
        self.second = second
        self.arguments = WINDOW if arguments is None else arguments

    def generate_json(self, request):
        self.requests.append(request)
        if len(self.requests) == 1:
            action = {'kind': 'tool', 'tool_id': OWNER_CALENDAR_TOOL_ID, 'arguments': self.arguments, 'text': None}
        else:
            if self.second is not None:
                self.second()
            action = {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': 'An unrelated model draft.'}
        return InferenceResult(json_value=action, raw_response=json.dumps(action),
                               usage={'input_tokens': 100, 'output_tokens': 20})


@contextmanager
def calendar_worker(f, root, wire, provider, *, model='fixture', socket=False, configure_runtime=None,
                    daemon_id='calendar-dojo', default_registry=False, owner_telegram_enabled=False):
    path = Path(f.accounts.users.db_path)
    with (TemporaryDirectory(prefix='calendar-ipc-', dir='/private/tmp') as socket_dir,
          patch.dict(os.environ, {'ALPHONSE_V2_DB_PATH': str(path), 'ALPHONSE_CODEX_SANDBOX_IMAGE_ID': ''}),
          patch.object(Path, 'home', classmethod(lambda cls: root)),
          patch('alphonse.agent_v2.daemon.default_socket_path', lambda: Path(socket_dir) / 'owner.sock')):
        queue = SQLiteMessageQueue(path, experimental_claim_fencing=True)
        conversation = SQLiteConversationStore(path)
        registry = None
        if not default_registry:
            registry = InMemoryToolRegistry()
            registry.register(build_search_memory_tool_definition())
            registry.register(build_read_memory_source_tool_definition())
        runtime = build_runtime_host(user_store=f.accounts.users, integration_store=f.store, messages=queue,
            question_store=SQLiteQuestionStore(path), conversation_store=conversation, outbox=SQLiteOutboundStore(path),
            inference=InferenceRouter(provider=provider, default_profile=ModelProfile('openai', model, 'calendar-dojo')),
            tools=registry, coding_skill_service=None if default_registry else object(),
            web_tools_settings_store=SQLiteWebToolsSettingsStore(path) if default_registry else None,
            experimental_owner_read=True, owner_selected_draft_sink=lambda *_: None)
        runtime.owner_calendar_service = OwnerCalendarService(f.accounts, lambda _: f.service, transport=wire)
        if configure_runtime is not None:
            configure_runtime(runtime)
        daemon = V2Daemon(runtime, daemon_id=daemon_id, experimental_owner_only=True,
                          owner_telegram_enabled=owner_telegram_enabled)
        if socket:
            daemon.ipc = V2DaemonServer(daemon, socket_path=Path(socket_dir) / 'owner.sock', experimental_owner_ingress=True)
        else:
            daemon._acquire_single_instance_lock = lambda: None
            daemon._release_single_instance_lock = lambda: None
            daemon.ipc.start = lambda: None
            daemon.ipc.stop = lambda: None
        daemon.start()
        try:
            yield daemon, queue, conversation, V2DaemonClient(Path(socket_dir) / 'owner.sock') if socket else None
        finally:
            daemon.stop()


def worker_status(status, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = status()
        if result not in {'pending', 'processing'}:
            return result
        time.sleep(.02)
    return 'timeout'


def test_standing_calendar_grant_survives_reopening_and_stops_on_revocation(f):
    connect_calendar(f, grant=False)
    f.accounts.save_grant(f.owner, grant_id='standing', connection_id='one', expected_revision=0,
        beneficiary_user_id='owner', operations=['calendar_read'], resources=[CALENDAR_ID],
        recipient_user_ids=['owner'], expires_at=None)
    wire = Wire(PAGE, PAGE)
    for _ in range(2):
        service = OwnerCalendarService(f.accounts, lambda _: f.service, transport=wire)
        result = service.observe('owner', WINDOW, guard=lambda: None)
        assert result['status'] == 'complete' and result['events'][0]['title'] == TITLE
    f.accounts.revoke_grant(f.owner, grant_id='standing', expected_revision=1)
    assert service.observe('owner', WINDOW, guard=lambda: None)['reason'] == 'calendar_access_required'
    assert len(wire.calls) == 2


def test_calendar_titles_are_private_to_verified_desktop_pickup(f, tmp_path):
    connect_calendar(f)
    wire, provider = Wire(PAGE), ScriptedProvider()
    with calendar_worker(f, tmp_path, wire, provider) as (daemon, queue, conversation, _):
        message = queue.enqueue_trusted_local_owner(prompt=GOAL, peer_uid=os.getuid())
        assert worker_status(lambda: daemon.owner_message_status(message)) == 'ready'
        assert TITLE not in '\n'.join(request.prompt for request in provider.requests)
        answer = daemon.take_owner_desktop_draft(message)
        assert answer['private_calendar'] is True and answer['kind'] == 'answer'
        assert TITLE in answer['message'] and '09:15:00-06:00' in answer['message']
        assert '2026-12-01 to 2026-12-02 (all day)' in answer['message']
        create, update = answer['private_a2ui']
        assert create['createSurface']['surfaceId'] == f'private-calendar:{message}'
        visible = [item.get('text', '') for item in update['updateComponents']['components']]
        assert TITLE in visible
        assert 'All day' in visible and 'Continues through Wednesday, Dec 2' in visible
        assert not any(marker in answer['message'] for marker in ('PRIVATE_DESCRIPTION_MARKER', 'CANCELLED_EVENT_MARKER', 'model draft'))
        daemon.acknowledge_owner_desktop_draft(message, answer['acknowledgement_token'])
        daemon.acknowledge_owner_desktop_draft(message, answer['acknowledgement_token'])
        history = conversation.list(owner_user_id='owner')
        assert history[-1].content == 'Google Calendar results were displayed privately in Desktop.'
        assert TITLE not in '\n'.join(event.content for event in history)
        restored = daemon.desktop_conversation_history(user='owner', include_verified_private_cards=True)
        [reply] = [row for row in restored if row['id'] == f'owner:{message}']
        assert reply['private_card'] == {'provider': 'calendar', 'envelopes': answer['private_a2ui']}
        f.accounts.revoke_grant(f.owner, grant_id='grant', expected_revision=1)
        assert TITLE not in repr(daemon.desktop_conversation_history(user='owner', include_verified_private_cards=True))
        assert len(wire.calls) == 1 and wire.calls[0][0] == 'list_events'
        assert wire.calls[0][1]['params']['startTime'] == WINDOW['time_min']
        assert wire.calls[0][1]['params']['calendarId'] == CALENDAR_ID
        assert f.service.clients['google'].refresh_count == 0


@pytest.mark.parametrize('case, expected', [
    ('no_grant', 'grant access to the exact calendar'),
    ('expired', 'No events were returned'),
    ('ambiguous', 'More than one Google calendar'),
    ('partial', 'returned limited results'),
    ('empty', 'No events were returned'),
    ('approval_required', 'requires an additional approval'),
    ('api_disabled', 'enable Calendar MCP in the project configured for Alphonse'),
])
def test_calendar_observation_distinguishes_blockers_and_coverage(f, tmp_path, case, expected):
    connect_calendar(f, grant=case != 'no_grant')
    if case == 'expired':
        expire(f)
    if case == 'ambiguous':
        grant_calendar(f, 'other@group.calendar.google.com', 'second-grant')
    page = {**PAGE, 'nextPageToken': 'private-cursor'} if case == 'partial' else {**PAGE, 'events': []}
    provider_response = {'api_disabled': GoogleMcpError(403, 'service_disabled'),
                         'approval_required': GoogleMcpError(409, 'approval_required')}.get(case, page)
    wire = Wire(provider_response)
    with calendar_worker(f, tmp_path, wire, ScriptedProvider()) as (daemon, queue, _, _):
        message = queue.enqueue_trusted_local_owner(prompt=GOAL, peer_uid=os.getuid())
        assert worker_status(lambda: daemon.owner_message_status(message)) == 'ready'
        answer = daemon.take_owner_desktop_draft(message)
        assert expected in answer['message'] and 'private-cursor' not in answer['message']
        assert len(wire.calls) == (1 if case in {'partial', 'empty', 'expired', 'api_disabled', 'approval_required'} else 0)


def test_calendar_schema_and_host_agree_on_precision_and_day_limits():
    agenda = build_owner_calendar_tool_definition().descriptor_with_schema()
    assert 'whole seconds' in agenda.description and 'at most 32 days' in agenda.description
    schema = Draft202012Validator(agenda.argument_schema)
    full = {'time_min': '2027-01-01T00:00:00.000Z', 'time_max': '2027-02-01T18:00:00-06:00'}
    assert schema.is_valid(full)
    start, end = calendar_window(full)
    assert end - start == timedelta(days=32)
    for key, value in [('time_min', '2027-01-01T00:00:00.1Z'), ('time_max', '2027-02-01T18:00:00.000001-06:00'),
                       ('time_min', '2027-01-01T00:00:00')]:
        invalid = {**full, key: value}
        assert not schema.is_valid(invalid)
        with pytest.raises(ValueError):
            calendar_window(invalid)
    # Elapsed time between two fields is checked by the host after accounting for offsets.
    with pytest.raises(ValueError, match='owner_calendar_window_invalid'):
        calendar_window({**full, 'time_max': '2027-02-01T18:00:01-06:00'})
    relative = {'day_offset': 0, 'days': 31}
    assert schema.is_valid(relative)
    assert calendar_window(relative, at=start, timezone_name='UTC') == (start, start + timedelta(days=31))
    relative['days'] = 32
    assert not schema.is_valid(relative)
    with pytest.raises(ValueError, match='owner_calendar_relative_window_invalid'):
        calendar_window(relative, at=start, timezone_name='UTC')


@pytest.mark.parametrize('revoke', [False, True], ids=['authorized-followup', 'revoked-after-first-read'])
def test_extended_agenda_reports_only_verified_dates(f, tmp_path, revoke):
    """Exercise private Desktop delivery with a synthetic event just beyond the first read."""
    connect_calendar(f)
    f.accounts.users.set_timezone('UTC', f.owner.actor_user_id)
    events = [
        {'summary': 'Synthetic first appointment', 'start': {'dateTime': '2027-01-01T10:00:00.125Z'},
         'end': {'dateTime': '2027-01-01T11:00:00Z'}},
        {'summary': 'Synthetic day 33 appointment', 'start': {'dateTime': '2027-02-02T00:00:00Z'},
         'end': {'dateTime': '2027-02-02T01:00:00Z'}},
    ]

    class Agenda(Wire):
        def call(self, product, tool, arguments, **kwargs):
            start, end = (datetime.fromisoformat(arguments[key]) for key in ('startTime', 'endTime'))
            matches = [event for event in events if datetime.fromisoformat(event['start']['dateTime']) < end
                       and datetime.fromisoformat(event['end']['dateTime']) > start]
            self.responses.append({'accessRole': 'owner', 'timeZone': 'UTC', 'events': matches})
            return super().call(product, tool, arguments, **kwargs)

    first = '2027-01-01T00:00:00+00:00'
    boundary = '2027-02-02T00:00:00+00:00'
    end = '2027-02-03T00:00:00+00:00'
    wire, model = Agenda(), ScriptedProvider()
    with calendar_worker(f, tmp_path, wire, model, socket=True) as (_, _, conversation, client):
        def ask(prompt, lower, upper):
            model.requests.clear()
            model.arguments = {'time_min': lower, 'time_max': upper}
            task = client.request('experimental_owner_ingress', prompt=prompt)['message_id']
            assert worker_status(lambda: client.request('experimental_owner_status', message_id=task)['status']) == 'ready'
            draft = client.request('experimental_owner_take_draft', message_id=task)
            assert client.request('experimental_owner_ack_draft', message_id=task,
                                  acknowledgement_token=draft['acknowledgement_token'])['status'] == 'client_acknowledged'
            private = [event['summary'] for event in events]
            assert all(title not in request.prompt for request in model.requests for title in private)
            assert all(title not in row.content for row in conversation.list(owner_user_id='owner') for title in private)
            return draft

        initial = ask('Show my agenda from January 1 through February 2, 2027 inclusive, in UTC.', first, boundary)
        assert len(wire.calls) == 1
        assert first.replace('T', ' ') in initial['message'] and boundary.replace('T', ' ') in initial['message']
        assert '(exclusive). Only this window was checked.' in initial['message']
        assert events[0]['summary'] in initial['message'] and events[1]['summary'] not in repr(initial)
        card = initial['private_a2ui'][1]['updateComponents']['components']
        assert 'Jan 1–Feb 1 schedule' in [item.get('text') for item in card]
        if revoke:
            f.accounts.revoke_grant(f.owner, grant_id='grant', expected_revision=1)
            history = client.request('desktop_conversation_history', user='owner', include_private_cards=True)
            assert events[0]['summary'] not in repr(history)
        followup = ask('Ahora revisa el 2 de febrero de 2027 en UTC.', boundary, end)
        if revoke:
            assert 'grant access' in followup['message'] and 'private_a2ui' not in followup
            assert events[1]['summary'] not in repr(followup)
        else:
            assert events[1]['summary'] in followup['message'] and events[1]['summary'] in repr(followup['private_a2ui'])
        observed = [(call['params']['startTime'], call['params']['endTime']) for _, call in wire.calls]
        assert observed == ([(first, boundary)] if revoke else [(first, boundary), (boundary, end)])


def test_relative_calendar_days_use_owner_zone_and_local_midnights():
    start, end = calendar_window({'day_offset': 1}, at=datetime(2026, 11, 26, 2, 16, tzinfo=timezone.utc),
                                 timezone_name='America/Mexico_City')
    assert start.isoformat() == '2026-11-26T00:00:00-06:00'
    assert end.isoformat() == '2026-11-27T00:00:00-06:00'
    start, end = calendar_window({'day_offset': 1}, at=datetime(2026, 10, 31, 15, tzinfo=timezone.utc),
                                 timezone_name='America/New_York')
    assert start.isoformat() == '2026-11-01T00:00:00-04:00'
    assert end.isoformat() == '2026-11-02T00:00:00-05:00'


def test_owner_worker_resolves_relative_calendar_window(f, tmp_path):
    from zoneinfo import ZoneInfo

    connect_calendar(f)
    zone = ZoneInfo('America/Mexico_City')
    f.accounts.users.set_timezone(zone.key, f.owner.actor_user_id)
    local_day = datetime.now(zone).date()
    wire = Wire({**PAGE, 'events': []})
    with calendar_worker(f, tmp_path, wire, ScriptedProvider(arguments={'day_offset': 1})) as (daemon, queue, _, _):
        message = queue.enqueue_trusted_local_owner(prompt='What is on my Google Calendar tomorrow?', peer_uid=os.getuid())
        assert worker_status(lambda: daemon.owner_message_status(message)) == 'ready'
        answer = daemon.take_owner_desktop_draft(message)
        assert answer['private_calendar'] is True and 'No events were returned' in answer['message']
        params = wire.calls[0][1]['params']
        assert params['startTime'] == datetime.combine(local_day + timedelta(days=1), datetime.min.time(), zone).isoformat()
        assert params['endTime'] == datetime.combine(local_day + timedelta(days=2), datetime.min.time(), zone).isoformat()


@pytest.mark.parametrize('timing', ['during_read', 'before_pickup', 'during_pickup'])
def test_calendar_revocation_withholds_observed_events(f, tmp_path, monkeypatch, timing):
    connect_calendar(f)
    wire = Wire(PAGE)
    def revoke():
        f.accounts.revoke_grant(f.owner, grant_id='grant', expected_revision=1)
    if timing == 'during_read':
        wire.after = revoke
    provider = ScriptedProvider()
    with calendar_worker(f, tmp_path, wire, provider) as (daemon, queue, _, _):
        message = queue.enqueue_trusted_local_owner(prompt=GOAL, peer_uid=os.getuid())
        status = worker_status(lambda: daemon.owner_message_status(message))
        if timing == 'during_read':
            assert status == 'ready'
            assert len(provider.requests) == 2 and TITLE not in provider.requests[-1].prompt
            draft = daemon.take_owner_desktop_draft(message)
            assert not draft.get('private_calendar') and TITLE not in json.dumps(draft)
        else:
            assert status == 'ready'
            if timing == 'before_pickup':
                revoke()
            else:
                from alphonse.agent_v2.core.intelligence.simple_loop import owner_read_recovery
                restore = owner_read_recovery.restore_owner_read_observations
                def restore_then_revoke(*args, **kwargs):
                    restored = restore(*args, **kwargs)
                    revoke()
                    return restored
                monkeypatch.setattr(owner_read_recovery, 'restore_owner_read_observations', restore_then_revoke)
            with pytest.raises((OwnerRecoveryUnavailable, ValueError, RuntimeError)):
                daemon.take_owner_desktop_draft(message)
        assert len(wire.calls) == 1


def test_calendar_same_grant_survives_renewal_and_restart(f, tmp_path):
    connect_calendar(f)
    expire(f)
    wire = Wire(PAGE, PAGE)
    for _ in range(2):
        with calendar_worker(f, tmp_path, wire, ScriptedProvider()) as (daemon, queue, _, _):
            message = queue.enqueue_trusted_local_owner(prompt=GOAL, peer_uid=os.getuid())
            assert worker_status(lambda: daemon.owner_message_status(message)) == 'ready'
            answer = daemon.take_owner_desktop_draft(message)
            assert answer['private_calendar'] and TITLE in answer['message']
            daemon.acknowledge_owner_desktop_draft(message, answer['acknowledgement_token'])
    assert len(wire.calls) == 2
    assert f.service.clients['google'].refresh_count == 1


def test_calendar_refresh_rejected_never_reads_or_repeats_exchange(f):
    from oauthlib.oauth2 import InvalidGrantError

    connect_calendar(f)
    expire(f)
    wire = Wire(PAGE)
    service = OwnerCalendarService(f.accounts, lambda _: f.service, transport=wire)
    attempts = []

    def reject(*args):
        attempts.append(1)
        raise InvalidGrantError()

    f.service.clients['google'].refresh = reject
    for _ in range(2):
        assert service.observe('owner', WINDOW, guard=lambda: None)['reason'] == 'reconnect_required'
    assert not wire.calls and len(attempts) == 1
