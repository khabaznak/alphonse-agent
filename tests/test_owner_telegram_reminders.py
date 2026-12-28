"""Exercise one-time reminders through the owner daemon with disposable data."""

from concurrent.futures import Future
from datetime import datetime, timedelta, timezone
import json
import threading
import time
from zoneinfo import ZoneInfo

import pytest

from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.io.outbox import SQLiteOutboundStore
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.projects import ProjectStore
from alphonse.agent_v2.core.questions import SQLiteQuestionStore
from alphonse.agent_v2.core.scheduled_tasks import ScheduledTaskStore
from alphonse.agent_v2.core.tools.registry import InMemoryToolRegistry
from alphonse.agent_v2.core.tools.registry.native.memory import (
    build_read_memory_source_tool_definition, build_search_memory_tool_definition,
)
from alphonse.agent_v2.core.tools.registry.native.scheduled_task import build_scheduled_task_tool_definition
from alphonse.agent_v2.daemon import V2Daemon
from alphonse.agent_v2.integrations.store import SQLiteIntegrationStore
from alphonse.agent_v2.runtime import build_runtime_host
from alphonse.agent_v2.users import V2UserStore


def wait_for(check, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if value := check():
            return value
        time.sleep(.02)
    pytest.fail('Timed out waiting for the expected owner daemon state')


def agenda_item(daemon, owner_id, schedule_id, due):
    day = due.astimezone(ZoneInfo('America/Mexico_City')).date()
    result = daemon.ipc._dispatch({
        'method': 'agenda',
        'params': {'actor_user_id': owner_id, 'start_day': day.isoformat(),
                   'end_day': (day + timedelta(days=1)).isoformat()},
    }, agenda_peer_verified=True)
    assert result['owner_scope'] == [owner_id]
    item, = (row for row in result['items'] if row['scheduled_task_id'] == schedule_id)
    assert (item['id'], item['at'], item['day'], item['kind']) == (
        f'{schedule_id}:{due.isoformat()}', due.isoformat(), day.isoformat(), 'occurrence',
    )
    assert item['run_id'] is None
    assert not {'integration_id', 'provider_user_id', 'chat_id', 'provider_message_id',
                'reply_provider_message_id', 'text'}.intersection(item)
    return item


@pytest.mark.parametrize('outcome', ['research_fails', 'unconfirmed', 'revoked', 'cancelled', 'stop_research',
                                    'delegated', 'delegated_revoke', 'decline', 'manual', 'forged_grant',
                                    'manual_with_grant', 'decline_cancel', 'direct_cancel',
                                    'staged_direct_cancel', 'staged_delegated_revise', 'staged_delegated_retire',
                                    'delegated_revise', 'delegated_retire', 'delegated_reject', 'delegated_failure'])
def test_telegram_reminder_delivers_independently_of_research(tmp_path, monkeypatch, outcome):
    stage_during_review = outcome.startswith('staged_')
    outcome = outcome.removeprefix('staged_')
    initial = ('Alphonse please recuérdame en cinco minutos que tengo que conseguir una cita para renovar el permiso '
               'del estacionamiento. La fecha ya pasó. (Hay que investigar horarios.)')
    reminder = 'Recuerda conseguir cuanto antes una cita para renovar el permiso del estacionamiento.'
    refused = outcome in {'decline', 'forged_grant'}
    if outcome in {'manual', 'manual_with_grant'} or refused:
        initial = ('No pongas recordatorios. Ya estoy en casa.' if refused
                   else 'Recuérdame apagar el horno dentro de cinco minutos.')
        reminder = 'Apaga el horno.'
    research = 'Si puedes, averigua también los horarios.'
    cancellation = 'Cancela el recordatorio del permiso del estacionamiento.'
    hours_url = 'https://parking.example.test/hours'
    if outcome == 'stop_research':
        initial += ' Revisa los horarios en ' + hours_url
    zone = 'America/Mexico_City'
    due = (datetime.now(timezone.utc) + timedelta(minutes=5)).replace(second=0, microsecond=0)
    clock = [due - timedelta(microseconds=1)]
    research_started, release, research_failed = threading.Event(), threading.Event(), threading.Event()

    path = tmp_path / 'owner.sqlite'
    users = V2UserStore(path)
    users.set_workspace_root(tmp_path / 'workspace')
    owner = users.onboard(display_name='Synthetic owner', users_root=tmp_path / 'users')
    users.set_timezone(zone, owner.user_id)
    users.bind_address(user_id=owner.user_id, integration_id='telegram-test', provider_key='telegram', provider_user_id='123')
    store = SQLiteIntegrationStore(path)
    store.upsert(integration_id='telegram-test', provider_key='telegram', display_name='Telegram',
                 enabled=True, config={'allowed_chat_ids': ['123']})
    monkeypatch.setattr(store, 'resolve_credentials', lambda _: {'bot_token': 'synthetic'})
    queue = SQLiteMessageQueue(path, experimental_claim_fencing=True)
    queue._owner_schedule_clock = lambda: clock[0]
    grant = None
    managed = outcome in {'delegated_revise', 'delegated_retire', 'delegated_reject', 'delegated_failure'}
    if managed:
        from test_owner_reminder_grants import current, update
        grant, = update(queue, current(queue), 'allow', confirm_create=True, confirm_manage=True,
                        activity='Riego', expires_at=(due + timedelta(hours=1)).isoformat())['destinations']
        initial = 'Ya empezó el riego y en cinco minutos se llena la cubeta.'
        reminder = 'Revisa la cubeta.'
        cancellation = {'delegated_revise': 'Le faltan ahora diez minutos.',
                        'delegated_retire': 'Ya apagué el riego.', 'delegated_reject': 'La otra está lista.',
                        'delegated_failure': 'Ya terminó el riego.'}[outcome]
    elif outcome.startswith('delegated'):
        from test_owner_reminder_grants import allow
        initial = 'Ya empezó el riego de las plantas. En cinco minutos se llena la cubeta.'
        reminder = 'Revisa la cubeta del riego.'
        grant = allow(queue, 'Riego de las plantas', (due + timedelta(hours=1)).isoformat())
    elif outcome in {'manual_with_grant', 'decline_cancel'}:
        if outcome == 'decline_cancel':
            cancellation = 'Ya terminé una parte, todavía me falta la otra.'
        from test_owner_reminder_grants import allow
        standing = allow(queue)
    conversation = SQLiteConversationStore(path)
    tools = InMemoryToolRegistry()
    for definition in (build_search_memory_tool_definition(), build_read_memory_source_tool_definition(),
                       build_scheduled_task_tool_definition()):
        tools.register(definition)

    if outcome == 'stop_research':
        from alphonse.agent_v2.core.tools.registry import ToolDefinition
        from alphonse.agent_v2.core.tools.registry.native.web import build_web_fetch_tool_definition
        from alphonse.agent_v2.web_tools_settings import WebToolsSettings

        def fetch(args):
            assert args['url'] == hours_url
            research_started.set()
            assert release.wait(8)
            return dict(url=hours_url, final_url=hours_url, status_code=200, content_type='text/plain',
                        title='Hours', text='10:00 to 16:00', truncated=False)

        definition = build_web_fetch_tool_definition(WebToolsSettings(enabled=True))
        tools.register(ToolDefinition(definition.descriptor, fetch, definition.argument_schema))

    class Provider:
        supports_image_input = False

        def __init__(self):
            self.calls = 0
            self.scope_checks = 0
            self.schedule_id = None

        def generate_json(self, request):
            if request.metadata.get('owner_reasoning_review') == 'schedule_recovery':
                evidence = json.loads(request.prompt.split('\n\n', 1)[1])
                assert not evidence['verified_changes']
                expected = {'decline_cancel': 'Queda pendiente el aviso.', 'delegated_reject': 'Sin cambios.'}
                assert evidence['proposed_reply'] == expected.get(outcome, 'Entendido, no programé ningún aviso.')
                review = dict(supported=True, claimed_changes=[], independent_request='', independent_reply='')
                return InferenceResult(json_value=review, raw_response=json.dumps(review),
                                       usage={'input_tokens': 100, 'output_tokens': 20})
            if request.metadata.get('owner_reasoning_review') == 'schedule_scope':
                self.scope_checks += 1
                if self.schedule_id and (managed or outcome == 'direct_cancel'):
                    assert cancellation in request.prompt and self.schedule_id in request.prompt
                    assert reminder in request.prompt and '"target"' in request.prompt
                    if stage_during_review:
                        clock[0] = due
                        assert staged_agenda.result(timeout=5)['execution_status'] == 'pending'
                    if outcome == 'delegated_failure':
                        raise RuntimeError('synthetic scope review unavailable')
                    review = {'supported': outcome != 'delegated_reject'}
                    if outcome == 'delegated_revise':
                        review.update(wording_ok=True, minimum_delay_seconds=None)
                    return InferenceResult(json_value=review, raw_response=json.dumps(review),
                                           usage={'input_tokens': 100, 'output_tokens': 20})
                if self.schedule_id and outcome in {'cancelled', 'decline_cancel'}:
                    assert cancellation in request.prompt and self.schedule_id in request.prompt
                    review = {'supported': outcome == 'cancelled'}
                    return InferenceResult(json_value=review, raw_response=json.dumps(review),
                                           usage={'input_tokens': 100, 'output_tokens': 20})
                assert initial in request.prompt and reminder in request.prompt
                if grant:
                    assert grant['version'] in request.prompt
                    review = {'supported': True}
                else:
                    review = {'supported': not refused, 'requested_cadence': 'once'}
                review.update(wording_ok=True, minimum_delay_seconds=None)
                return InferenceResult(json_value=review, raw_response=json.dumps(review),
                                       usage={'input_tokens': 100, 'output_tokens': 20})
            self.calls += 1
            if self.calls == 2 and outcome in {'stop_research', 'unconfirmed'}:
                # The save is durable even when the original clock reading ages
                # out before the next action or the handoff back to Telegram.
                from alphonse.agent_v2.core.intelligence.simple_loop import owner_clock
                monkeypatch.setattr(owner_clock, 'MAX_CLOCK_AGE', timedelta(0))
            if self.calls == 1:
                action = {'kind': 'tool', 'tool_id': 'native.scheduled_task', 'text': None,
                          'arguments': {'request_quote': initial, 'run_at': due.isoformat(),
                                        'reminder': {'message': reminder}}}
                if grant:
                    assert grant['version'] in request.prompt
                    action['arguments']['reminder_grant'] = grant['version']
                elif outcome == 'forged_grant':
                    action['arguments']['reminder_grant'] = 'a' * 32
            elif refused and self.calls == 2:
                action = {'kind': 'answer', 'tool_id': None, 'arguments': None,
                          'text': 'Entendido, no programé ningún aviso.'}
            elif outcome == 'stop_research' and self.calls == 2:
                action = {'kind': 'tool', 'tool_id': 'native.web_fetch', 'text': None,
                          'arguments': {'url': hours_url}}
            elif self.calls == 2:
                # The reminder save is evidence for the next decision. Delivery itself
                # remains independent and never calls inference.
                local = due.astimezone(ZoneInfo(zone))
                action = {'kind': 'answer', 'tool_id': None, 'arguments': None,
                          'text': f'Te lo recordaré el {local:%Y-%m-%d} a las {local:%H:%M} ({zone}).'
                                  f'\n\n{reminder}'}
            elif outcome == 'research_fails' and self.calls == 3:
                research_started.set()
                release.wait(timeout=8)
                research_failed.set()
                raise RuntimeError('Synthetic research unavailable')
            elif (managed or outcome == 'direct_cancel') and self.calls == 3:
                assert self.schedule_id in request.prompt and 'same_chat_checks' in request.prompt
                args = dict(operation='cancel', request_quote=cancellation, scheduled_task_id=self.schedule_id)
                if managed:
                    args.update(operation='retire', reminder_grant=grant['version'])
                    if outcome == 'delegated_revise':
                        args.update(operation='revise', run_at=(due + timedelta(minutes=5)).isoformat(),
                                    reminder={'message': 'Comprueba la cubeta.'})
                action = dict(kind='tool', tool_id='native.scheduled_task', text=None, arguments=args)
            elif (managed or outcome == 'direct_cancel') and self.calls == 4:
                if outcome == 'delegated_reject':
                    assert 'Do not create a substitute' in request.prompt
                if managed and outcome != 'delegated_reject':
                    assert ('revised' if outcome == 'delegated_revise' else 'retired') in request.prompt
                action = dict(kind='answer', tool_id=None, arguments=None,
                              text='Sin cambios.' if outcome == 'delegated_reject' else 'Hecho.')
            elif outcome in {'cancelled', 'decline_cancel'} and self.calls == 3:
                action = {'kind': 'tool', 'tool_id': 'native.owner_schedules', 'arguments': {}, 'text': None}
            elif outcome in {'cancelled', 'decline_cancel'} and self.calls == 4:
                action = {'kind': 'tool', 'tool_id': 'native.scheduled_task', 'text': None,
                          'arguments': {'operation': 'cancel', 'request_quote': cancellation,
                                        'scheduled_task_id': self.schedule_id}}
            elif outcome in {'cancelled', 'decline_cancel'} and self.calls == 5:
                action = {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': 'Cancelé el recordatorio.' if outcome == 'cancelled' else 'Queda pendiente el aviso.'}
            else:
                raise AssertionError('A due reminder must never run inference')
            return InferenceResult(json_value=action, raw_response=json.dumps(action),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    class Client:
        def __init__(self):
            self.updates, self.sent = [], []

        def get_updates(self, *, offset, timeout):
            return [event for event in self.updates if offset is None or event['update_id'] >= offset]

        def send_message(self, *, chat_id, text):
            self.sent.append((chat_id, text, clock[0]))
            if outcome == 'unconfirmed' and text == reminder:
                raise TimeoutError('Synthetic Telegram acknowledgement lost')
            return str(200 + len(self.sent))

        def add(self, update_id, text):
            self.updates.append({'update_id': update_id, 'message': {'date': 1001, 'message_id': update_id,
                'text': text, 'from': {'id': 123}, 'chat': {'id': 123, 'type': 'private'}}})

    from alphonse.agent_v2.core.intelligence.simple_loop import owner_telegram_listener, owner_telegram_reminders
    listener, client, provider = owner_telegram_listener.TelegramOwnerListener, Client(), Provider()
    monkeypatch.setattr(owner_telegram_listener, 'TelegramOwnerListener', lambda q, s, i: listener(
        q, s, i, client_factory=lambda **_: client, clock=lambda: datetime.fromtimestamp(1000, timezone.utc), poll_interval=.1))
    runtime = build_runtime_host(user_store=users, messages=queue, integration_store=store,
        question_store=SQLiteQuestionStore(path), project_store=ProjectStore(path), schedule_store=ScheduledTaskStore(path),
        conversation_store=conversation, outbox=SQLiteOutboundStore(path),
        tools=tools, inference=InferenceRouter(provider=provider, default_profile=ModelProfile('test', 'fixture', 'offline')),
        coding_skill_service=object(), experimental_owner_read=True, owner_selected_draft_sink=lambda *_: None)
    schedules = runtime.owner_schedule_store
    staged_agenda = Future()
    dispatch_checked = threading.Event()
    dispatch_once = owner_telegram_reminders.dispatch_once

    def inspect_before_dispatch(database, schedule_id, **kwargs):
        # Observe the real committed pending ledger entry before any provider call.
        if not staged_agenda.done():
            try:
                staged_agenda.set_result(agenda_item(daemon, owner.user_id, schedule_id, due))
            except Exception as error:
                staged_agenda.set_exception(error)
            if stage_during_review:
                # Model a worker descheduled between staging and claiming
                # the send. Resume through the real dispatch checks.
                assert release.wait(8)
        try:
            return dispatch_once(database, schedule_id, **kwargs)
        finally:
            dispatch_checked.set()

    monkeypatch.setattr(owner_telegram_reminders, 'dispatch_once', inspect_before_dispatch)

    def start_daemon():
        daemon = V2Daemon(runtime, daemon_id='telegram-reminder-fixture',
                          experimental_owner_only=True, owner_telegram_enabled=True)
        monkeypatch.setattr(daemon, '_acquire_single_instance_lock', lambda: None)
        monkeypatch.setattr(daemon, '_release_single_instance_lock', lambda: None)
        monkeypatch.setattr(daemon.ipc, 'start', lambda: None)
        monkeypatch.setattr(daemon.ipc, 'stop', lambda: None)
        daemon.start()
        return daemon

    def reply_status(message_id=None):
        with queue._connect() as conn:
            if message_id is None:
                return conn.execute("SELECT 1 FROM v2_owner_telegram_replies WHERE status='finalized'").fetchone()
            row = conn.execute('SELECT status FROM v2_owner_telegram_replies WHERE message_id=?', (message_id,)).fetchone()
            return row['status'] if row else None

    daemon = start_daemon()
    try:
        client.add(1, initial)
        if outcome == 'stop_research':
            assert research_started.wait(5)
        else:
            wait_for(reply_status)
        assert provider.scope_checks == (0 if outcome == 'forged_grant' else 1)
        if refused:
            assert schedules.list_tasks(owner_user_id=owner.user_id) == []
            clock[0] = due
            owner_telegram_reminders.deliver_due_reminders(queue, conversation, integration_id='telegram-test',
                send=lambda **_: pytest.fail('Unauthorized alert'), stopping=lambda: False)
            assert client.sent == [('123', 'Entendido, no programé ningún aviso.', due - timedelta(microseconds=1))]
            return
        saved, = schedules.list_tasks(owner_user_id=owner.user_id)
        schedule_id = provider.schedule_id = saved.scheduled_task_id
        assert saved.next_run_at == due.isoformat()
        assert saved.payload == {'message': reminder}
        before_due = agenda_item(daemon, owner.user_id, schedule_id, due)
        assert before_due['schedule_status'] == 'active'
        assert before_due['execution_status'] is None
        if outcome == 'stop_research':
            assert client.sent == []
            stopped = daemon.ipc._dispatch({'method': 'trigger_killswitch', 'params': {'actor_user_id': owner.user_id}})
            assert stopped['status'] == 'cancel_requested'
            mid = stopped['active_task']['message_id']
            release.set()
            wait_for(lambda: daemon.kill_switch.active() is None)
            assert reply_status(mid) is None
            daemon.stop()
            # Restart past the original worker lease. The veto must still prevent
            # a recovery notice, even though a different worker can see the turn.
            from test_owner_telegram_continuity import expire
            expire(queue)
            with queue._connect() as conn:
                assert conn.execute('SELECT message_id FROM v2_owner_continuation_cancellations').fetchone()[0] == mid
            daemon = start_daemon()
            clock[0] = due
            wait_for(lambda: schedules.get_task(schedule_id).status == 'completed')
            time.sleep(.3)
            assert reply_status(mid) is None
            assert client.sent == [('123', reminder, due)]
            assert provider.calls == 2
            assert agenda_item(daemon, owner.user_id, schedule_id, due)['execution_status'] == 'delivered'
            return
        local_due = due.astimezone(ZoneInfo(zone))
        assert client.sent == [('123', f'Te lo recordaré el {local_due:%Y-%m-%d} a las {local_due:%H:%M} ({zone}).'
                                f'\n\n{reminder}', clock[0])]
        if managed or outcome == 'direct_cancel':
            client.add(2, cancellation)
            wait_for(lambda: len(client.sent) == 2)
            blocked = outcome in {'delegated_reject', 'delegated_failure'}
            assert provider.scope_checks == 2 and provider.calls == (3 if outcome == 'delegated_failure' else 4)
            if outcome == 'delegated_failure':
                assert 'original reminder is still active' in client.sent[1][1]
            assert schedules.get_task(schedule_id).status == ('active' if blocked else 'cancelled')
            rows = schedules.list_tasks(owner_user_id=owner.user_id)
            assert len(rows) == (2 if outcome == 'delegated_revise' else 1)
            clock[0] = due
            if blocked:
                wait_for(lambda: reply_status(schedule_id) == 'provider_accepted')
            else:
                if stage_during_review:
                    assert reply_status(schedule_id) == 'pending'
                    release.set()
                    assert dispatch_checked.wait(5)
                    assert reply_status(schedule_id) == 'pending'
                    assert len(client.sent) == 2
                else:
                    assert not reply_status(schedule_id)
                if outcome == 'delegated_revise':
                    replacement, = [row for row in rows if row.status == 'active']
                    clock[0] = due + timedelta(minutes=5)
                    wait_for(lambda: reply_status(replacement.scheduled_task_id) == 'provider_accepted')
                    assert client.sent[2:] == [('123', 'Comprueba la cubeta.', clock[0])]
            return
        if outcome == 'research_fails':
            client.add(2, research)
            assert research_started.wait(5)
        elif outcome == 'revoked':
            store.upsert(integration_id='telegram-test', provider_key='telegram', display_name='Telegram',
                         enabled=False, config={'allowed_chat_ids': ['123']})
        elif outcome in {'cancelled', 'decline_cancel'}:
            client.add(2, cancellation)
            wait_for(lambda: len(client.sent) == 2)
            assert provider.scope_checks == 2
            assert schedules.get_task(schedule_id).status == ('cancelled' if outcome == 'cancelled' else 'active')
        elif outcome == 'delegated_revoke':
            from test_owner_reminder_grants import update
            assert update(queue, grant, 'revoke')['cancelled'] == 1
        elif outcome == 'manual_with_grant':
            from test_owner_reminder_grants import update
            assert update(queue, standing, 'revoke')['cancelled'] == 0
        assert reply_status(schedule_id) is None

        clock[0] = due
        if outcome in {'cancelled', 'revoked', 'delegated_revoke'}:
            time.sleep(.3)
            assert reply_status(schedule_id) is None
            assert all(text != reminder for _, text, _ in client.sent)
            assert not staged_agenda.done()
            assert agenda_item(daemon, owner.user_id, schedule_id, due)['execution_status'] is None
            return
        expected = 'started_unconfirmed' if outcome == 'unconfirmed' else 'provider_accepted'
        wait_for(lambda: reply_status(schedule_id) == expected)
        sends = wait_for(lambda: [send for send in client.sent if send[1] == reminder])
        assert sends == [('123', reminder, due)]
        if outcome == 'decline_cancel':
            wait_for(lambda: schedules.get_task(schedule_id).status == 'completed')
            assert provider.calls == 5
        elif outcome in {'delegated', 'manual', 'manual_with_grant'}:
            assert saved.origin_channel == ({'reminder_grant': grant['version']} if grant else {})
            wait_for(lambda: schedules.get_task(schedule_id).status == 'completed')
            assert provider.calls == 2
        elif outcome == 'research_fails':
            assert not research_failed.is_set()
            release.set()
            assert research_failed.wait(5)
            wait_for(lambda: schedules.get_task(schedule_id).status == 'completed')
            event = conversation.event_for_source_message_id(owner_user_id=owner.user_id,
                source_message_id=f'outbound:scheduled:{schedule_id}')
            assert event.content == reminder
            assert provider.calls == 3
        else:
            daemon.stop()
            daemon = start_daemon()
            items = [item for item in daemon.owner_recovery_list() if item['message_id'] == schedule_id]
            assert items == [{'message_id': schedule_id, 'status': 'telegram_delivery_unconfirmed',
                              'prompt': 'Telegram reminder · ' + reminder, 'can_abandon': False}]
            def notice():
                saved, = (item for item in daemon.owner_recovery_list(include_triage=True)
                          if item['message_id'] == schedule_id)
                return saved
            assert notice()['reminder_due_at'] == due.isoformat()
            daemon.triage_owner_recovery([schedule_id], True,
                expected_statuses={schedule_id: 'telegram_delivery_unconfirmed'})
            assert notice()['dismissed'] is True
            assert not any(item['message_id'] == schedule_id for item in daemon.owner_recovery_list())
            daemon.triage_owner_recovery([schedule_id], False)
            assert notice()['dismissed'] is False
            assert schedules.get_task(schedule_id).status == 'active'
            assert provider.calls == 2
        time.sleep(.3)
        assert sum(text == reminder for _, text, _ in client.sent) == 1
        assert staged_agenda.result(timeout=1)['execution_status'] == 'pending'
        after_due = agenda_item(daemon, owner.user_id, schedule_id, due)
        assert after_due['execution_status'] == ('unconfirmed' if outcome == 'unconfirmed' else 'delivered')
        assert after_due['schedule_status'] == ('active' if outcome == 'unconfirmed' else 'completed')
        with queue._connect() as conn:
            assert conn.execute('SELECT 1 FROM v2_scheduled_task_executions WHERE scheduled_task_id=?',
                                (schedule_id,)).fetchone() is None
        if outcome != 'unconfirmed':
            with queue._connect() as conn:
                provider_receipt = conn.execute('SELECT reply_provider_message_id FROM v2_owner_telegram_replies WHERE message_id=?',
                                                (schedule_id,)).fetchone()[0]
                conn.execute("UPDATE v2_owner_telegram_replies SET reply_provider_message_id='' WHERE message_id=?", (schedule_id,))
            assert agenda_item(daemon, owner.user_id, schedule_id, due)['execution_status'] is None
            with queue._connect() as conn:
                conn.execute('UPDATE v2_owner_telegram_replies SET reply_provider_message_id=? WHERE message_id=?',
                             (provider_receipt, schedule_id))
        with queue._connect() as conn:
            conn.execute("UPDATE v2_owner_telegram_replies SET owner_id='other-owner' WHERE message_id=?", (schedule_id,))
        assert agenda_item(daemon, owner.user_id, schedule_id, due)['execution_status'] is None
    finally:
        release.set()
        daemon.stop()
