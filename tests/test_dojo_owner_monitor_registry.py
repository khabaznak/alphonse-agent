"""Rehearse monitor creation through the daemon's default registry and Desktop IPC."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile

import pytest

from alphonse.agent_v2.accounts import GMAIL_CONTENT_OPERATION
from alphonse.agent_v2.core.inference.models import InferenceResult
from alphonse.agent_v2.core.intelligence.simple_loop import owner_read_processor, owner_telegram_listener
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_handoff import _FAILURE_REPLY
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_ingress import enqueue_telegram_owner

from test_dojo_owner_monitor import (
    MonitorMailbox, MonitorPlanner, MonitorClock, PANTRY, REFUND, TOOL_ID, eventually,
    monitor_row, send_desktop,
)
from test_dojo_deferred_gmail import wait_status
from test_owner_calendar import calendar_worker
from test_owner_gmail import f  # noqa: F401 - disposable account fixture
from test_owner_gmail_evidence_recovery import configure_review


WEB_SEARCH = 'native.web_search'
UNAVAILABLE = 'I could not start an Inbox monitor in this conversation.'
SCHEDULE_CHECK = 'Did the scheduled check finish?'
SCHEDULE_UNCERTAIN = 'The scheduled check needs attention. I could not confirm that it finished.'
SCHEDULED_REQUEST = f'In five minutes, do this: {REFUND.request}'


def grant_inbox(client):
    client.request('optional_management', action='save_grant', values={
        'grant_id': 'dojo-monitor-registry-inbox', 'connection_id': 'one', 'expected_revision': 0,
        'beneficiary_user_id': 'owner', 'operations': [GMAIL_CONTENT_OPERATION], 'resources': ['INBOX'],
        'recipient_user_ids': ['owner'], 'expires_at': None,
    })


class RegistryPlanner(MonitorPlanner):
    def __init__(self, clock, scenario):
        super().__init__(clock, scenario)
        self.catalogs = {}

    def generate_json(self, request):
        if request.metadata.get('owner_monitor_review') or request.metadata.get('owner_reasoning_review'):
            return super().generate_json(request)
        self.catalogs.setdefault(request.task_id, []).append(TOOL_ID in request.prompt)
        if TOOL_ID in request.prompt:
            return super().generate_json(request)
        value = {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': UNAVAILABLE}
        return InferenceResult(json_value=value, raw_response=json.dumps(value),
                               usage={'input_tokens': 100, 'output_tokens': 30})


def test_default_daemon_monitor_survives_settings_refresh_and_reload(f, monkeypatch):
    clock = MonitorClock()
    refund = replace(REFUND, blocked=REFUND.resolved)
    pantry = replace(PANTRY, blocked=PANTRY.resolved)
    model = RegistryPlanner(clock, refund)
    mailbox = MonitorMailbox(refund)
    configure = configure_review(f, mailbox, monkeypatch)
    observed = {}
    expected = {}

    with tempfile.TemporaryDirectory(prefix='dojo-monitor-registry-', dir='/tmp') as directory:
        root = Path(directory)
        with calendar_worker(f, root, None, model, socket=True, configure_runtime=configure,
                             default_registry=True) as (daemon, queue, _, client):
            grant_inbox(client)
            assert daemon.runtime.core.tools.get(WEB_SEARCH) is None
            for phase, scenario in (('startup', refund), ('settings refresh', pantry)):
                if phase == 'settings refresh':
                    registry = daemon.runtime.core.tools
                    settings = client.save_web_tools_settings(
                        actor_user_id='owner', values={'enabled': True, 'searxng_base_url': 'https://search.example.invalid'},
                    )
                    assert settings['settings']['available'] is True
                    assert daemon.runtime.core.tools is not registry
                    assert daemon.runtime.core.tools.get(WEB_SEARCH) is not None
                    model.scenario = scenario
                    mailbox.sender = scenario.sender
                    mailbox.search_phrase = scenario.query
                    mailbox._set_message(mailbox.members[0], scenario.resolved)

                message_id, draft = send_desktop(client, scenario.request)
                catalog = model.catalogs[message_id]
                observed[phase] = (daemon.runtime.core.tools.get(TOOL_ID) is not None, catalog)
                if not any(catalog):
                    assert draft['message'] == UNAVAILABLE
                    continue

                def checked():
                    row = monitor_row(queue, message_id)
                    return row if row['last_checked_at'] and row['status'] == 'resolved' else None

                row = eventually(checked, because=f'the {phase} monitor to check Gmail')
                assert row['verification_state'] == 'current'
                assert row['query'] == scenario.query and row['interval_minutes'] == 30
                assert row['goal'] == scenario.request and row['acceptance_criterion'] == scenario.criterion
                assert scenario.query in draft['message'] and '30' in draft['message']
                expected[message_id] = (row, draft['message'], scenario.resolved.message)

            assert observed == {'startup': (True, [True]), 'settings refresh': (True, [True])}
            assert len(expected) == 2
            assert sum(operation == 'search_threads' for operation, _ in mailbox.calls) == 2
            with queue._connect() as conn:
                assert conn.execute('SELECT COUNT(*) FROM v2_owner_monitors').fetchone()[0] == 2

        with calendar_worker(f, root, None, model, socket=True, configure_runtime=configure,
                             default_registry=True) as (restarted, queue, conversation, client):
            assert restarted.runtime.core.tools.get(WEB_SEARCH) is not None
            history = client.desktop_conversation_history(user='owner')['messages']
            stored = conversation.list(owner_user_id='owner')
            for message_id, (row, confirmation, result) in expected.items():
                assert monitor_row(queue, message_id) == row
                assert sum(item['content'] == confirmation for item in history) == 1
                assert sum(item['content'] == result for item in history) == 1
                [receipt] = [event for event in stored if event.content == confirmation]
                assert receipt.source_message_id == 'outbound:owner:' + message_id
                [outcome] = [event for event in stored if event.content == result]
                assert outcome.source_message_id.startswith(f'monitor:{message_id}:')


@pytest.mark.parametrize('origin', ['separate Conversation', 'Telegram', 'scheduled turn'])
def test_restricted_owner_turn_cannot_dispatch_monitor(f, monkeypatch, origin):
    mailbox = MonitorMailbox(REFUND)
    configure = configure_review(f, mailbox, monkeypatch)
    due = datetime.now(timezone.utc) + timedelta(minutes=5)
    monitor_dispatches = []
    telegram_replies = []

    class RestrictedPlanner(MonitorPlanner):
        def __init__(self):
            super().__init__(MonitorClock(), REFUND)
            self.catalogs = {}

        def generate_json(self, request):
            if request.metadata.get('owner_reasoning_review') == 'schedule_scope':
                value = {'supported': True, 'requested_cadence': 'once'}
                return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                       usage={'input_tokens': 100, 'output_tokens': 30})
            if request.metadata.get('owner_reasoning_review'):
                return super().generate_json(request)
            self.catalogs.setdefault(request.task_id, []).append(TOOL_ID in request.prompt)
            if origin == 'scheduled turn' and '"verified_operation": "create"' in request.prompt:
                value = {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': 'I scheduled the check.'}
            elif origin == 'scheduled turn' and request.task_id == next(iter(self.catalogs)):
                value = {'kind': 'tool', 'tool_id': 'native.scheduled_task', 'text': None,
                         'arguments': {'request_quote': SCHEDULED_REQUEST, 'run_at': due.isoformat()}}
            elif origin == 'scheduled turn' and SCHEDULE_CHECK in request.prompt:
                if len(self.catalogs[request.task_id]) == 1:
                    value = {'kind': 'tool', 'tool_id': 'native.owner_schedules', 'text': None, 'arguments': {}}
                else:
                    assert '"execution_state": "uncertain"' in request.prompt
                    value = {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': SCHEDULE_UNCERTAIN}
            else:
                value = self._tool(operation='start', source='gmail_inbox', query=REFUND.query,
                                   acceptance_criterion=REFUND.criterion, language='en', interval_minutes=30)
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                   usage={'input_tokens': 100, 'output_tokens': 30})

    class TelegramListener:
        def __init__(self, _queue, _store, integration_id):
            self.integration_id = integration_id

        def start(self):
            pass

        def stop(self, **_):
            return True

        def send_reply(self, **values):
            telegram_replies.append(values)
            return '99'

    def observe_dispatch(*args, **kwargs):
        monitor_dispatches.append((args, kwargs))
        raise AssertionError('A restricted turn dispatched a monitor')

    monkeypatch.setattr(owner_read_processor, 'commit_monitor_action', observe_dispatch)
    if origin == 'Telegram':
        f.accounts.users.bind_address(user_id='owner', integration_id='telegram-test', provider_key='telegram',
                                      provider_user_id='123')
        f.store.upsert(integration_id='telegram-test', provider_key='telegram', display_name='Telegram', enabled=True)
        monkeypatch.setattr(owner_telegram_listener, 'TelegramOwnerListener', TelegramListener)

    model = RestrictedPlanner()
    with tempfile.TemporaryDirectory(prefix='dojo-monitor-scope-', dir='/tmp') as directory:
        with calendar_worker(f, Path(directory), None, model, socket=True, configure_runtime=configure,
                             default_registry=True, owner_telegram_enabled=origin == 'Telegram') as (
                                 daemon, queue, conversation, client,
                             ):
            grant_inbox(client)
            assert daemon.runtime.core.tools.get(TOOL_ID) is not None
            if origin == 'separate Conversation':
                message_id = client.request('experimental_owner_ingress', prompt=REFUND.request,
                                            separate_conversation=True)['message_id']
                status = wait_status(client, message_id, 'failed')
                assert status['failure_code'] == 'needs_attention'
                with pytest.raises(RuntimeError, match='owner_desktop_pickup_unavailable'):
                    client.request('experimental_owner_take_draft', message_id=message_id)
            elif origin == 'Telegram':
                message_id = enqueue_telegram_owner(queue, integration_id='telegram-test', update={
                    'update_id': 123, 'message': {'message_id': 123, 'text': REFUND.request,
                                                'from': {'id': 123}, 'chat': {'id': 123, 'type': 'private'}},
                })

                def finalized_reply():
                    with queue._connect() as conn:
                        return conn.execute("SELECT text FROM v2_owner_telegram_replies WHERE message_id=? AND status='finalized'",
                                            (message_id,)).fetchone()

                assert eventually(finalized_reply, because='the durable Telegram failure reply')[0] == _FAILURE_REPLY
                assert telegram_replies == [{'integration_id': 'telegram-test', 'chat_id': '123', 'text': _FAILURE_REPLY}]
                assert any(event.content == _FAILURE_REPLY
                           and event.source_message_id == f'outbound:owner-failure:{message_id}'
                           for event in conversation.list(owner_user_id='owner'))
            else:
                send_desktop(client, SCHEDULED_REQUEST)
                queue._owner_schedule_clock = lambda: due + timedelta(seconds=1)

                def schedule_attention():
                    with queue._connect() as conn:
                        if conn.execute("SELECT 1 FROM sqlite_master WHERE name='v2_owner_schedule_attention'").fetchone():
                            return conn.execute('SELECT message_id FROM v2_owner_schedule_attention').fetchone()
                        return None

                message_id = eventually(schedule_attention, because='the scheduled monitor proposal to need attention')[0]
                _, visible = send_desktop(client, SCHEDULE_CHECK)
                assert SCHEDULE_UNCERTAIN in visible['message']
            assert model.catalogs[message_id] and not any(model.catalogs[message_id])
            assert not monitor_dispatches and not mailbox.calls
            assert not any(
                event.source_message_id.startswith(f'monitor:{message_id}:')
                or event.source_message_id in {f'outbound:owner:{message_id}', f'outbound:scheduled:{message_id}'}
                for event in conversation.list(owner_user_id='owner')
            )
            with queue._connect() as conn:
                exists = conn.execute("SELECT 1 FROM sqlite_master WHERE name='v2_owner_monitors'").fetchone()
                assert exists is None or conn.execute('SELECT COUNT(*) FROM v2_owner_monitors').fetchone()[0] == 0
