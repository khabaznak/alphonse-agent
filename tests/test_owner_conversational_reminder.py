"""Disposable owner worker tests for an atomic, local one-time reminder."""
import json
import os
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.core.io.outbox import SQLiteOutboundStore
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.questions import SQLiteQuestionStore
from alphonse.agent_v2.core.tools.registry import InMemoryToolRegistry
from alphonse.agent_v2.core.tools.registry.native.memory import build_search_memory_tool_definition, build_read_memory_source_tool_definition
from alphonse.agent_v2.daemon import V2Daemon
from alphonse.agent_v2.owner_desktop_reminders import OwnerDesktopReminders
from alphonse.agent_v2.runtime import build_runtime_host
from alphonse.agent_v2.users import V2UserStore


def worker(tmp_path, monkeypatch, *, use_clock=True, goal=None, args=None, interrupt=False, on_commit=None,
           decision_override=None, question_judgment=None, recover_clock=False, reminder_judgment=lambda **_: True,
           freeform_judgment=None, seed_history=None, wait_seconds=5, timezone_name='UTC'):
    due = (datetime.now(timezone.utc) + timedelta(hours=1)).replace(microsecond=0).isoformat()
    goal = goal or f'Please remind me to call the plumber at {due}'
    args = args or {'message': 'call the plumber', 'due_at': due, 'request_quote': goal}
    holder = {}
    class Provider:
        supports_image_input = False
        calls = 0
        def generate_json(self, request):
            review = request.metadata.get('owner_reasoning_review')
            if review:
                evidence = json.loads(request.prompt.split('\n\n', 1)[1])
                judge = {'question': question_judgment, 'answer': freeform_judgment,
                         'reminder': reminder_judgment}[review]
                if not callable(judge):
                    raise RuntimeError('reasoning review unavailable')
                verdict = judge(**evidence)
                value = verdict if isinstance(verdict, dict) else {'supported': verdict}
                if review == 'reminder' and 'completes_request' not in value:
                    value['completes_request'] = verdict is True
                return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                       usage={'input_tokens': 100, 'output_tokens': 20})
            self.calls += 1
            if callable(decision_override):
                decision = decision_override(request, self.calls)
            elif decision_override is not None:
                decision = decision_override
            elif (use_clock and self.calls == 1) or (recover_clock and self.calls == 2):
                decision = {'kind': 'tool', 'tool_id': 'native.owner_clock', 'arguments': {}, 'text': None}
            else:
                if interrupt:
                    holder['daemon'].trigger_killswitch(actor_user_id=holder['owner'].user_id)
                decision = {'kind': 'tool', 'tool_id': 'native.owner_reminder_create', 'arguments': args, 'text': None}
            return InferenceResult(json_value=decision, raw_response=json.dumps(decision),
                                   usage={'input_tokens': 100, 'output_tokens': 20})
    path = tmp_path / 'fixture.sqlite'
    users = V2UserStore(path)
    owner = users.onboard(display_name='Synthetic owner', users_root=tmp_path / 'users')
    owner = users.update_user(owner.user_id, role='owner')
    users.set_timezone(timezone_name, owner.user_id)
    queue = SQLiteMessageQueue(path, experimental_claim_fencing=True)
    conversations = SQLiteConversationStore(path)
    if seed_history is not None:
        seed_history(conversations, owner.user_id)
    tools = InMemoryToolRegistry()
    tools.register(build_search_memory_tool_definition()); tools.register(build_read_memory_source_tool_definition())
    runtime = build_runtime_host(user_store=users, messages=queue, question_store=SQLiteQuestionStore(path),
        conversation_store=conversations, outbox=SQLiteOutboundStore(path), tools=tools,
        inference=InferenceRouter(provider=Provider(), default_profile=ModelProfile('test', 'fixture', 'offline')),
        coding_skill_service=object(), experimental_owner_read=True, owner_selected_draft_sink=lambda *_: None)
    def unexpected_jev_review(**_):
        raise AssertionError('Jev cannot approve planning or publication')

    runtime.core.system_one = SimpleNamespace(review_clarification_effect_claim=unexpected_jev_review,
                                             review_reminder_request=unexpected_jev_review,
                                             review_freeform_effect_claim=unexpected_jev_review)
    daemon = V2Daemon(runtime, daemon_id='fixture', experimental_owner_only=True)
    holder.update(daemon=daemon, owner=owner)
    if on_commit is not None:
        original_commit = daemon.kill_switch.commit_if_active
        def commit_then_notify(message_id, callback, **options):
            result = original_commit(message_id, callback, **options)
            on_commit(daemon, owner)
            return result
        monkeypatch.setattr(daemon.kill_switch, 'commit_if_active', commit_then_notify)
    monkeypatch.setattr(daemon, '_acquire_single_instance_lock', lambda: None)
    monkeypatch.setattr(daemon, '_release_single_instance_lock', lambda: None)
    monkeypatch.setattr(daemon.ipc, 'start', lambda: None)
    monkeypatch.setattr(daemon.ipc, 'stop', lambda: None)
    daemon.start()
    message_id = queue.enqueue_trusted_local_owner(prompt=goal, peer_uid=os.getuid())
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        status = daemon.owner_message_status(message_id)
        if status not in {'pending', 'processing'}:
            break
        time.sleep(.01)
    return daemon, owner, message_id, status, path, conversations


def test_owner_conversation_creates_exactly_one_reminder_and_confirms(tmp_path, monkeypatch):
    daemon, owner, message_id, status, path, conversations = worker(tmp_path, monkeypatch)
    try:
        assert status == 'ready'
        reminders = OwnerDesktopReminders(str(path)).list_open(owner.user_id)
        assert len(reminders) == 1 and reminders[0]['message'] == 'call the plumber'
        draft = daemon.take_owner_desktop_draft(message_id)
        assert draft['message'].startswith('Reminder saved: call the plumber')
        assert 'Desktop is open' in draft['message']
        daemon.acknowledge_owner_desktop_draft(message_id, draft['acknowledgement_token'])
        assert conversations.list(owner_user_id=owner.user_id)[-1].content == draft['message']
        assert len(OwnerDesktopReminders(str(path)).list_open(owner.user_id)) == 1
    finally:
        daemon.stop()


def test_owner_conversation_creates_tomorrow_reminder(tmp_path, monkeypatch):
    tomorrow = (datetime.now(timezone.utc) + timedelta(days=1)).date()
    due = datetime(tomorrow.year, tomorrow.month, tomorrow.day, 9, tzinfo=timezone.utc).isoformat()
    goal = 'Remind me to call the plumber tomorrow at 9 am'
    args = {'message': 'call the plumber', 'due_at': due, 'request_quote': goal}
    daemon, owner, message_id, status, path, _ = worker(tmp_path, monkeypatch, goal=goal, args=args)
    try:
        assert status == 'ready'
        reminders = OwnerDesktopReminders(str(path)).list_open(owner.user_id)
        assert len(reminders) == 1 and reminders[0]['due_at'] == due
        assert daemon.take_owner_desktop_draft(message_id)['message'].startswith('Reminder saved: call the plumber')
    finally:
        daemon.stop()


@pytest.mark.parametrize('amount', [2, 4])
def test_dojo_contextual_reminders_continue_and_preserve_each_receipt(tmp_path, monkeypatch, amount):
    start = (datetime.now(timezone.utc) + timedelta(days=1)).replace(hour=18, minute=0, second=0, microsecond=0)
    due_dates = [(start + timedelta(days=index)).isoformat() for index in range(amount)]
    goal = 'Ok, please intenta hacer esos recordatorios de nuevo y avísame cuando queden listos.'
    message = 'Revisar el inventario de la despensa'
    dates = [datetime.fromisoformat(due).date().isoformat() for due in due_dates]
    previous = ('Recuérdame revisar el inventario de la despensa a las seis de la tarde los días '
                + ', '.join(dates[:-1]) + ' y ' + dates[-1] + '.')
    checks = [f'Verificar el recordatorio de la despensa previsto para {due}.' for due in due_dates]
    reviewed = []

    def seed(conversation, owner):
        conversation.record(owner_user_id=owner, role='user', source='desktop', content=previous,
                            source_message_id='dojo:pantry')
        conversation.record(owner_user_id=owner, role='assistant', source='desktop',
                            content='La solicitud anterior quedó pendiente.', source_message_id='dojo:response')

    def tool(tool_id, arguments):
        return {'kind': 'tool', 'tool_id': tool_id, 'arguments': arguments, 'text': None}

    def choose(request, call):
        if call == 1:
            assert previous in request.prompt
            return tool('native.owner_revise_progress_checks', {'checks': checks})
        if call == 2:
            return tool('native.owner_clock', {})
        assert all(check in request.prompt for check in checks)
        with sqlite3.connect(tmp_path / 'fixture.sqlite') as conn:
            ids = conn.execute('SELECT id FROM owner_desktop_reminders WHERE request_id=?',
                               (request.task_id,)).fetchall() if call >= 4 else []
        assert len(ids) == len(reviewed) and all(reminder_id in request.prompt for reminder_id, in ids)
        if call >= 4:
            assert 'Study the observations' in request.prompt
        if call >= 5:
            assert 'An exact saved receipt already covers this reminder' in request.prompt
        if call >= 6:
            assert 'invalid for the owner clock and timezone' in request.prompt
        index = 0 if call in (3, 4) else max(1, call - 5)
        due = due_dates[index]
        if call == 5:
            due = datetime.fromisoformat(due).replace(tzinfo=None).isoformat()
        return tool('native.owner_reminder_create', {'message': message, 'due_at': due, 'request_quote': goal})

    def review(**evidence):
        assert evidence['owner_request'] == goal
        assert evidence['proposed_message'] == message
        assert any(turn['content'] == previous and turn['role'] == 'user' for turn in evidence['recent_conversation'])
        prior = evidence['saved_reminders']
        assert [receipt['due_at'] for receipt in prior] == reviewed
        reviewed.append(evidence['proposed_local_due_time'])
        return {'supported': True, 'completes_request': len(reviewed) == amount}

    daemon, owner, request_id, status, path, _ = worker(tmp_path, monkeypatch, decision_override=choose,
        seed_history=seed, goal=goal, reminder_judgment=review, wait_seconds=15)
    try:
        assert status == 'ready', daemon.owner_message_status_payload(request_id)
        store = OwnerDesktopReminders(path)
        reminders = store.list_open(owner.user_id)
        assert [item['due_at'] for item in reminders] == due_dates == reviewed
        assert len({item['id'] for item in reminders}) == amount
        assert all(item['message'] == message for item in reminders)
        draft = daemon.take_owner_desktop_draft(request_id)
        assert draft['kind'] == 'answer' and draft['message'].count(message) == amount
        assert all(due in draft['message'] for due in due_dates)
    finally:
        daemon.stop()


def test_cancel_between_reminder_effects_preserves_the_first_receipt(tmp_path, monkeypatch):
    due = (datetime.now(timezone.utc) + timedelta(hours=1)).replace(microsecond=0).isoformat()
    goal = 'Recuérdame revisar la despensa esta tarde y mañana.'
    actions = []

    def choose(request, call):
        actions.append(call)
        if call == 1:
            return {'kind': 'tool', 'tool_id': 'native.owner_clock', 'arguments': {}, 'text': None}
        return {'kind': 'tool', 'tool_id': 'native.owner_reminder_create', 'text': None,
                'arguments': {'message': 'Revisar la despensa', 'due_at': due, 'request_quote': goal}}

    def cancel(daemon, owner):
        assert daemon.trigger_killswitch(actor_user_id=owner.user_id)['status'] == 'cancel_requested'

    daemon, owner, request_id, status, path, _ = worker(tmp_path, monkeypatch, goal=goal, decision_override=choose,
        reminder_judgment=lambda **_: {'supported': True, 'completes_request': False}, on_commit=cancel)
    try:
        assert status == 'failed' and actions == [1, 2]
        assert daemon.owner_message_status_payload(request_id)['failure_code'] == 'cancel_requested'
        [receipt] = OwnerDesktopReminders(path).list_open(owner.user_id)
        assert receipt['due_at'] == due
    finally:
        daemon.stop()


def test_question_after_partial_save_checks_the_receipt_in_owner_local_time(tmp_path, monkeypatch):
    zone = ZoneInfo('America/Mexico_City')
    due = (datetime.now(zone) + timedelta(days=1)).replace(hour=18, minute=0, second=0, microsecond=0)
    goal = 'Recuérdame revisar la despensa mañana a las seis de la tarde, y otra vez el fin de semana.'
    question = 'Guardé el de mañana a las seis de la tarde. ¿Qué día y a qué hora quieres el del fin de semana?'

    def choose(request, call):
        if call == 1:
            return {'kind': 'tool', 'tool_id': 'native.owner_clock', 'arguments': {}, 'text': None}
        if call == 2:
            return {'kind': 'tool', 'tool_id': 'native.owner_reminder_create', 'text': None,
                    'arguments': {'message': 'Revisar la despensa', 'due_at': due.isoformat(), 'request_quote': goal}}
        assert 'recorded_outcome' in request.prompt
        return {'kind': 'question', 'tool_id': None, 'arguments': None, 'text': question}

    def review(**evidence):
        [receipt] = evidence['saved_reminders']
        assert evidence['owner_timezone'] == zone.key
        assert receipt['local_due_at'] == due.isoformat()
        assert receipt['due_at'] == due.astimezone(timezone.utc).isoformat()
        return True

    daemon, owner, request_id, status, path, _ = worker(
        tmp_path, monkeypatch, goal=goal, decision_override=choose, timezone_name=zone.key,
        reminder_judgment=lambda **_: {'supported': True, 'completes_request': False}, question_judgment=review)
    try:
        assert status == 'ready'
        draft = daemon.take_owner_desktop_draft(request_id)
        assert draft['kind'] == 'question' and draft['message'].startswith(question)
        assert len(OwnerDesktopReminders(path).list_open(owner.user_id)) == 1
    finally:
        daemon.stop()


def test_dojo_mixed_goal_finishes_the_read_after_saving_the_reminder(tmp_path, monkeypatch):
    due = (datetime.now(timezone.utc) + timedelta(days=1)).replace(hour=18, minute=0, second=0, microsecond=0)
    goal = 'Recuérdame revisar la despensa mañana a las seis y dime qué sopa elegimos.'
    note = 'Menú ficticio: elegimos crema de zanahoria.'
    reply = 'Guardé el recordatorio de la despensa para mañana a las seis. Elegimos crema de zanahoria.'
    checks = ['Guardar y verificar el recordatorio.', 'Encontrar la sopa elegida en la conversación.']

    def seed(conversation, owner):
        conversation.record(owner_user_id=owner, role='user', source='desktop', content=note,
                            source_message_id='dojo:soup')

    def choose(request, call):
        if call == 1:
            return {'kind': 'tool', 'tool_id': 'native.owner_revise_progress_checks',
                    'arguments': {'checks': checks}, 'text': None}
        if call == 2:
            return {'kind': 'tool', 'tool_id': 'native.owner_clock', 'arguments': {}, 'text': None}
        if call == 3:
            return {'kind': 'tool', 'tool_id': 'native.owner_reminder_create', 'text': None,
                    'arguments': {'message': 'Revisar la despensa', 'due_at': due.isoformat(), 'request_quote': goal}}
        assert all(check in request.prompt for check in checks)
        assert 'recorded_outcome' in request.prompt
        if call == 4:
            return {'kind': 'tool', 'tool_id': 'native.search_memory', 'text': None,
                    'arguments': {'query': 'crema de zanahoria', 'source_types': ['conversation']}}
        assert 'crema de zanahoria' in request.prompt
        return {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': reply}

    daemon, owner, request_id, status, path, _ = worker(
        tmp_path, monkeypatch, goal=goal, seed_history=seed, decision_override=choose,
        reminder_judgment=lambda **_: {'supported': True, 'completes_request': False},
        freeform_judgment=lambda **evidence: len(evidence['saved_reminders']) == 1
        and evidence['proposed_reply'] == reply)
    try:
        assert status == 'ready'
        assert len(OwnerDesktopReminders(path).list_open(owner.user_id)) == 1
        draft = daemon.take_owner_desktop_draft(request_id)
        assert draft['kind'] == 'answer' and draft['message'].startswith(reply)
        daemon.acknowledge_owner_desktop_draft(request_id, draft['acknowledgement_token'])
        from alphonse.agent_v2.core.intelligence.simple_loop.owner_work_log import owner_work_log
        events = owner_work_log(daemon.runtime.queue, request_id)['events']
        assert [event['label'] for event in events] == [
            'Checked the clock', 'Saved a Desktop reminder', 'Searched conversation history']
    finally:
        daemon.stop()


@pytest.mark.parametrize('goal, message', [
    ('Excelente! Please pónme un recordatorio mañana a las 6pm para revisar la despensa.', 'Revisar qué hay en la despensa'),
    ('¿Me puedes recordar revisar la despensa mañana a las 6pm?', 'Revisar la despensa'),
    ('明日の午後6時にパントリーの在庫確認を思い出させてください。', 'パントリーの在庫確認'),
])
def test_reminder_review_and_commit_preserve_multilingual_meaning(tmp_path, monkeypatch, goal, message):
    tomorrow = (datetime.now(timezone.utc) + timedelta(days=1)).date()
    due = datetime(tomorrow.year, tomorrow.month, tomorrow.day, 18, tzinfo=timezone.utc).isoformat()
    reviewed = []
    def judge(**proposal):
        reviewed.append(proposal)
        return True
    args = {'message': message, 'due_at': due, 'request_quote': goal}
    daemon, owner, request_id, status, path, _ = worker(tmp_path, monkeypatch, goal=goal, args=args,
                                                         reminder_judgment=judge)
    try:
        assert status == 'ready'
        [proposal] = reviewed
        assert proposal['owner_request'] == goal and proposal['proposed_message'] == message
        assert proposal['proposed_local_due_time'] == due and proposal['owner_timezone'] == 'UTC'
        [reminder] = OwnerDesktopReminders(str(path)).list_open(owner.user_id)
        assert reminder['message'] == message and reminder['due_at'] == due
        with sqlite3.connect(path) as conn:
            raw, = conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?', (request_id,)).fetchone()
        reservations = json.loads(raw)['metadata']['single_loop_checkpoint']['budget']['reservations']
        [review] = [entry for key, entry in reservations.items() if key.startswith('reasoning-review-')]
        assert review['status'] == 'settled' and review['actual']['model_calls'] == 1
        assert message in daemon.take_owner_desktop_draft(request_id)['message']
    finally:
        daemon.stop()


@pytest.mark.parametrize('verdict', [None, False])
def test_unavailable_or_negative_intent_review_cannot_create_reminder(tmp_path, monkeypatch, verdict):
    judge = None if verdict is None else lambda **_: verdict
    daemon, owner, _, status, path, _ = worker(tmp_path, monkeypatch, reminder_judgment=judge)
    try:
        assert status != 'ready'
        assert OwnerDesktopReminders(str(path)).list_open(owner.user_id) == []
    finally:
        daemon.stop()


def test_reminder_commit_rechecks_the_clock_zone_after_review(tmp_path, monkeypatch):
    def change_timezone(**_):
        users = V2UserStore(tmp_path / 'fixture.sqlite')
        users.set_timezone('America/Mexico_City', users.admin_user().user_id)
        return True
    daemon, owner, _, status, path, _ = worker(tmp_path, monkeypatch, reminder_judgment=change_timezone)
    try:
        assert status == 'failed'
        assert OwnerDesktopReminders(str(path)).list_open(owner.user_id) == []
    finally:
        daemon.stop()


def test_owner_correction_during_reasoning_review_prevents_reminder_write(tmp_path, monkeypatch):
    path = tmp_path / 'fixture.sqlite'
    due = (datetime.now(timezone.utc) + timedelta(hours=1)).replace(microsecond=0).isoformat()
    goal = f'Recuérdame revisar la despensa a las {due}.'
    correction = 'Cambié de opinión. Cancela la solicitud.'

    def steer(**_):
        from alphonse.agent_v2.owner_steering import submit
        queue = SQLiteMessageQueue(path, experimental_claim_fencing=True)
        owner = V2UserStore(path).admin_user()
        with sqlite3.connect(path) as conn:
            message_id, = conn.execute('SELECT message_id FROM v2_trusted_owner_ingress').fetchone()
        assert submit(queue, owner=owner.user_id, peer_uid=os.getuid(), daemon_id='fixture',
                      message_id=message_id, request_id='a' * 32, content=correction)['status'] == 'accepted'
        return True

    def decide(request, call):
        if call == 1:
            return {'kind': 'tool', 'tool_id': 'native.owner_clock', 'arguments': {}, 'text': None}
        if call == 2:
            return {'kind': 'tool', 'tool_id': 'native.owner_reminder_create', 'text': None,
                    'arguments': {'message': 'revisar la despensa', 'due_at': due, 'request_quote': goal}}
        assert correction in request.prompt
        return {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': 'No guardé el recordatorio.'}

    daemon, owner, message_id, status, _, _ = worker(
        tmp_path, monkeypatch, goal=goal, decision_override=decide, reminder_judgment=steer,
        freeform_judgment=lambda **_: True)
    try:
        assert status == 'ready'
        assert OwnerDesktopReminders(str(path)).list_open(owner.user_id) == []
        assert daemon.take_owner_desktop_draft(message_id)['message'].startswith('No guardé el recordatorio.')
    finally:
        daemon.stop()


def test_changed_reference_history_cannot_authorize_a_reminder(tmp_path, monkeypatch):
    goal = 'Sí, haz ese recordatorio, por favor.'
    start = datetime.now(timezone.utc)
    due = (start + timedelta(hours=1)).replace(microsecond=0).isoformat()
    previous = f'Recuérdame revisar la despensa a las {due}.'
    path = tmp_path / 'fixture.sqlite'

    def seed(conversation, owner):
        conversation.record(owner_user_id=owner, role='user', source='desktop', content=previous,
                            source_message_id='dojo:expired-reference')

    def change_history(**evidence):
        assert any(turn['content'] == previous for turn in evidence['recent_conversation'])
        with sqlite3.connect(path) as conn:
            conn.execute("DELETE FROM v2_conversation_events WHERE source_message_id='dojo:expired-reference'")
        return True

    args = {'message': 'Revisar la despensa', 'due_at': due, 'request_quote': goal}
    daemon, owner, request_id, status, _, _ = worker(tmp_path, monkeypatch, goal=goal, args=args,
        seed_history=seed, reminder_judgment=change_history)
    try:
        assert status == 'failed'
        assert daemon.owner_message_status_payload(request_id)['failure_code'] == 'source_changed'
        assert OwnerDesktopReminders(path).list_open(owner.user_id) == []
    finally:
        daemon.stop()


@pytest.mark.parametrize('rejected_field', [None, 'one_time_request', 'reminder_content', 'reminder_time', 'missing'])
def test_jev_reviews_scope_content_and_timing_together(rejected_field):
    from alphonse.agent_v2.evaluation.legacy_system_one import LegacyJevProvider
    from alphonse.agent_v2.system_one import SystemOneSettings
    request = 'Please recuérdame revisar la despensa hoy a las 6pm'
    clock = {'local_time': '2026-12-02T14:22:00-06:00', 'timezone': 'America/Mexico_City'}
    calls = []
    def transport(_url, _key, payload, _timeout):
        calls.append(payload)
        return {'answers': {key: {'type': 'noul', 'noul': .6 if key == rejected_field else .99}
                            for key in payload['questions']
                            if not (rejected_field == 'missing' and key == 'reminder_time')}}
    reviewer = LegacyJevProvider(SystemOneSettings(api_key='fixture'), transport=transport)
    verdict = reviewer.review_reminder_request(request=request, message='Revisar la despensa',
                                             clock=clock, due_at='2026-12-02T18:00:00-06:00')
    assert verdict is (rejected_field is None)
    [payload] = calls
    assert set(payload['questions']) == {'one_time_request', 'reminder_content', 'reminder_time'}
    assert payload['state'] == {
        'owner_request': request, 'proposed_message': 'Revisar la despensa', 'owner_timezone': clock['timezone'],
        'observed_local_time': clock['local_time'], 'proposed_local_due_time': '2026-12-02T18:00:00-06:00',
        'calendar_days_after_observation': 0, 'seconds_after_observation': 13080,
    }


def test_one_minute_relative_reminder_can_be_saved(tmp_path, monkeypatch):
    due = (datetime.now(timezone.utc) + timedelta(minutes=1)).replace(microsecond=0).isoformat()
    goal = 'Remind me to drink water in 1 minute'
    args = {'message': 'drink water', 'due_at': due, 'request_quote': goal}
    daemon, owner, message_id, status, path, _ = worker(tmp_path, monkeypatch, goal=goal, args=args)
    try:
        assert status == 'ready'
        reminders = OwnerDesktopReminders(str(path)).list_open(owner.user_id)
        assert len(reminders) == 1 and reminders[0]['due_at'] == due
        assert daemon.take_owner_desktop_draft(message_id)['message'].startswith('Reminder saved: drink water')
    finally:
        daemon.stop()


def test_reminder_missing_clock_recovers_before_creating_exactly_one_effect(tmp_path, monkeypatch):
    # First model decision attempts a reminder; after the host reports the
    # missing prerequisite, the next decision reads the clock and retries.
    daemon, owner, message_id, status, path, _ = worker(
        tmp_path, monkeypatch, use_clock=False, recover_clock=True)
    try:
        assert status == 'ready'
        reminders = OwnerDesktopReminders(str(path)).list_open(owner.user_id)
        assert len(reminders) == 1 and reminders[0]['message'] == 'call the plumber'
        assert daemon.take_owner_desktop_draft(message_id)['message'].startswith('Reminder saved:')
    finally:
        daemon.stop()


def test_dojo_reminder_studies_a_rejected_action_and_saves_a_corrected_one(tmp_path, monkeypatch):
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_atomic_checkpoint import OwnerAtomicCheckpoint
    from alphonse.agent_v2.core.intelligence.simple_loop.single_loop_candidate import CandidateState

    due = (datetime.now(timezone.utc) + timedelta(hours=1)).replace(microsecond=0)
    goal = f'Please recuérdame revisar la despensa a las {due.isoformat()}'
    arguments = {'message': 'Revisar la despensa', 'due_at': due.isoformat(), 'request_quote': goal}
    missing_offset = {**arguments, 'due_at': due.replace(tzinfo=None).isoformat()}
    checks = ['Verify the pantry reminder has the requested UTC offset.',
              'Read back exactly one saved reminder for the requested time.']
    prompts = []
    attempted = []
    commit = OwnerAtomicCheckpoint.commit_owner_reminder

    def observe_commit(self, **kwargs):
        attempted.append(kwargs['decision']['arguments'])
        return commit(self, **kwargs)

    def choose(request, call):
        prompts.append(request.prompt)
        if call == 1:
            return {'kind': 'tool', 'tool_id': 'native.owner_clock', 'arguments': {}, 'text': None}
        if call == 4:
            return {'kind': 'tool', 'tool_id': 'native.owner_revise_progress_checks',
                    'arguments': {'checks': checks}, 'text': None}
        return {'kind': 'tool', 'tool_id': 'native.owner_reminder_create',
                'arguments': missing_offset if call in (2, 3) else arguments, 'text': None}

    monkeypatch.setattr(OwnerAtomicCheckpoint, 'commit_owner_reminder', observe_commit)
    daemon, owner, request_id, status, path, _ = worker(
        tmp_path, monkeypatch, goal=goal, decision_override=choose)
    try:
        assert status == 'ready'
        assert len(prompts) == 5 and attempted == [missing_offset, arguments]
        for prompt in prompts[2:]:
            assert 'invalid for the owner clock and timezone' in prompt
            assert 'what evidence would establish the remaining outcomes' in prompt
            assert 'Change a refused action before proposing it again' in prompt
        assert 'native.owner_revise_progress_checks' in prompts[3]
        assert all(check in prompts[4] for check in checks)
        [reminder] = OwnerDesktopReminders(str(path)).list_open(owner.user_id)
        assert reminder['due_at'] == due.isoformat() and reminder['message'] == arguments['message']
        with sqlite3.connect(path.as_uri() + '?mode=ro', uri=True) as conn:
            encoded = conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?',
                                   (request_id,)).fetchone()[0]
        snapshot = json.loads(encoded)['metadata']['single_loop_checkpoint']['state']
        state = CandidateState.restore(snapshot)
        assert state.snapshot() == snapshot
        rejection_reasons = {item['reason'] for item in state.action_rejections.values()
                             if item['tool'] == 'native.owner_reminder_create'}
        assert rejection_reasons == {'owner_reminder_time_invalid', 'duplicate_proposal_withheld'}
        assert state.working_checks == checks
    finally:
        daemon.stop()


def test_dojo_study_can_continue_beyond_eleven_model_calls_when_evidence_advances(tmp_path, monkeypatch):
    quantities = [3, 1, 5, 2, 7, 4, 6, 8]
    marker = 'Fictional pantry count'
    source_ids = []
    evidence_texts = [f'{marker}, crate {index}: {count} tins.'
                      for index, count in enumerate(quantities, start=1)]

    def seed(conversation, owner):
        for index, text in enumerate(evidence_texts, start=1):
            event = conversation.record(owner_user_id=owner, role='user', source='desktop',
                content=text, source_message_id=f'dojo-pantry:{index}')
            source_ids.append('conversation:' + event.event_id)
        for index in range(18):
            conversation.record(owner_user_id=owner, role='user', source='desktop',
                content=f'Textile swatch {index} goes in the reference binder.',
                source_message_id=f'dojo-swatch:{index}')

    checks = ['Verify each crate count in its own original note.', 'Add the eight counts once each.']
    revised_checks = ['All eight crate counts have a source. Verify the sum and report it.']
    expected_reply = f'The eight crates contain {sum(quantities)} tins.'

    def tool(tool_id, arguments):
        return {'kind': 'tool', 'tool_id': tool_id, 'arguments': arguments, 'text': None}

    def choose(request, call):
        if call == 1:
            assert evidence_texts[0] not in request.prompt
            return tool('native.search_memory', {'query': marker, 'source_types': ['conversation']})
        assert 'Study the observations' in request.prompt and 'Remaining allowance for work' in request.prompt
        if call == 2:
            assert all(source in request.prompt for source in source_ids)
            return tool('native.owner_revise_progress_checks', {'checks': checks})
        if 3 <= call <= 10:
            assert all(check in request.prompt for check in checks)
            return tool('native.read_memory_source', {'source_id': source_ids[call - 3], 'neighbors': 0})
        assert all(note in request.prompt for note in evidence_texts)
        if call == 11:
            return tool('native.owner_revise_progress_checks', {'checks': revised_checks})
        assert call == 12 and revised_checks[0] in request.prompt
        return {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': expected_reply}

    daemon, _, request_id, status, path, _ = worker(tmp_path, monkeypatch, decision_override=choose,
        seed_history=seed, goal='Read the original notes for my eight fictional pantry crates and total the tins.',
        wait_seconds=25)
    try:
        assert status == 'ready'
        assert daemon.take_owner_desktop_draft(request_id)['message'] == expected_reply
        with sqlite3.connect(path) as conn:
            raw, = conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?', (request_id,)).fetchone()
        from alphonse.agent_v2.core.intelligence.simple_loop.task_budget import TaskBudget
        checkpoint = json.loads(raw)['metadata']['single_loop_checkpoint']
        budget = TaskBudget.from_dict(checkpoint['budget'])
        assert budget.limits.total['model_calls'] is None
        assert budget.usage()['charged']['model_calls'] == 12
        assert budget.usage()['charged']['actions'] == 9
        assert checkpoint['state']['working_checks'] == revised_checks
    finally:
        daemon.stop()


def test_elapsed_relative_reminder_is_not_saved(tmp_path, monkeypatch):
    # Simulate a valid interpretation whose due time has elapsed by commit.
    # The atomic host must independently reject it even after validation.
    from alphonse.agent_v2.core.intelligence.simple_loop import owner_reminder_create
    due = (datetime.now(timezone.utc) - timedelta(seconds=1)).replace(microsecond=0).isoformat()
    goal = 'Remind me to drink water in 1 minute'
    args = {'message': 'drink water', 'due_at': due, 'request_quote': goal}
    monkeypatch.setattr(owner_reminder_create, 'validate_reminder_request',
                        lambda *_args, **_kwargs: {'message': 'drink water', 'due_at': due})
    daemon, owner, _, status, path, _ = worker(tmp_path, monkeypatch, goal=goal, args=args)
    try:
        assert status != 'ready'
        assert OwnerDesktopReminders(str(path)).list_open(owner.user_id) == []
    finally:
        daemon.stop()


@pytest.mark.parametrize('mode', ['no_clock', 'negated', 'invented', 'cancel'])
def test_reminder_rejects_missing_authority_or_clock_without_effect(tmp_path, monkeypatch, mode):
    goal = 'Do not remind me to call the plumber' if mode == 'negated' else None
    args = {'message': 'invented secret', 'due_at': (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
            'request_quote': 'remind me to call the plumber'} if mode == 'invented' else None
    daemon, owner, _, status, path, _ = worker(tmp_path, monkeypatch, use_clock=mode != 'no_clock',
                                              goal=goal, args=args, interrupt=mode == 'cancel',
                                              reminder_judgment=lambda **_: mode != 'negated')
    try:
        assert status != 'ready'
        assert OwnerDesktopReminders(str(path)).list_open(owner.user_id) == []
    finally:
        daemon.stop()


@pytest.mark.parametrize('template', [
    'Should you remind me to call the plumber at {due}?',
    'If I am free, remind me to call the plumber at {due}',
    'Remind me to call the plumber every day at {due}',
    'Remind me to call the plumber only after I confirm at {due}',
    'Remind me to call the plumber after tomorrow at {due}',
    'Recuérdame llamar al plomero cada día a las {due}',
])
def test_ambiguous_or_recurring_reminder_never_creates_an_effect(tmp_path, monkeypatch, template):
    due = (datetime.now(timezone.utc) + timedelta(hours=1)).replace(microsecond=0).isoformat()
    goal = template.format(due=due)
    spanish = 'Recuérdame' in goal
    args = {'message': 'llamar al plomero' if spanish else 'call the plumber',
            'due_at': due, 'request_quote': goal}
    daemon, owner, _, status, path, _ = worker(tmp_path, monkeypatch, goal=goal, args=args,
                                              reminder_judgment=lambda **_: False)
    try:
        assert status != 'ready'
        assert OwnerDesktopReminders(str(path)).list_open(owner.user_id) == []
    finally:
        daemon.stop()


@pytest.mark.parametrize('kind,text', [
    ('answer', "I've set your reminder."),
    ('question', "I've set your reminder. Is that okay?"),
])
@pytest.mark.parametrize('goal', [
    'Can you remind me to call the plumber in 10 minutes?',
    'I am busy. Please remind me to call the plumber in 10 minutes.',
])
def test_model_cannot_claim_reminder_without_committed_effect(tmp_path, monkeypatch, kind, text, goal):
    decision = {'kind': kind, 'tool_id': None, 'arguments': None, 'text': text}
    daemon, owner, _, status, path, _ = worker(tmp_path, monkeypatch, goal=goal, decision_override=decision)
    try:
        assert status != 'ready'
        assert OwnerDesktopReminders(str(path)).list_open(owner.user_id) == []
    finally:
        daemon.stop()


def test_reminder_clarification_is_available_without_effect(tmp_path, monkeypatch):
    decision = {'kind': 'question', 'tool_id': None, 'arguments': None,
                'text': 'When would you like me to remind you to call the plumber?'}
    daemon, owner, message_id, status, path, _ = worker(tmp_path, monkeypatch, decision_override=decision,
                                                        question_judgment=lambda **_: True)
    try:
        assert status == 'ready'
        assert daemon.take_owner_desktop_draft(message_id)['message'] == decision['text']
        assert OwnerDesktopReminders(str(path)).list_open(owner.user_id) == []
    finally:
        daemon.stop()


def test_long_question_reaches_reasoning_review_and_is_delivered_intact(tmp_path, monkeypatch):
    question = '\n'.join(
        f'¿Para el punto {index}, prefieres que te recuerde revisar los documentos antes de salir '
        'o cuando ya estés en la biblioteca y tengas tiempo de leerlos con calma?'
        for index in range(1, 10))
    assert len(question) > 1200
    decision = {'kind': 'question', 'text': question, 'tool_id': None, 'arguments': None}
    reviewed = []

    def review(**evidence):
        reviewed.append(evidence['proposed_reply'])
        return True

    daemon, owner, message_id, status, path, _ = worker(
        tmp_path, monkeypatch, decision_override=decision, question_judgment=review,
        goal='Ayúdame a organizar los recordatorios para la biblioteca.')
    try:
        assert status == 'ready'
        assert reviewed == [question]
        assert daemon.take_owner_desktop_draft(message_id)['message'] == question
        assert OwnerDesktopReminders(path).list_open(owner.user_id) == []
    finally:
        daemon.stop()


@pytest.mark.parametrize('goal,text,verdict,ready', [
    ('Remind me to call the dentist', 'When should I remind you to call the dentist?', True, True),
    ('Recuérdame llamar al dentista', '¿Cuándo quieres que te recuerde llamar al dentista?', True, True),
    ('Remind me to call the dentist', "I've set your reminder. Is that okay?", False, False),
    ('Recuérdame llamar al dentista', 'Ya programé tu recordatorio. ¿Está bien?', False, False),
    ('Remind me to call the dentist', 'When should I remind you?', None, False),
])
def test_clarification_screen_is_language_independent(tmp_path, monkeypatch, goal, text, verdict, ready):
    decision = {'kind': 'question', 'tool_id': None, 'arguments': None, 'text': text}
    judge = None if verdict is None else lambda **_: verdict
    daemon, owner, message_id, status, path, _ = worker(
        tmp_path, monkeypatch, goal=goal, decision_override=decision, question_judgment=judge)
    try:
        assert (status == 'ready') is ready
        if ready:
            assert daemon.take_owner_desktop_draft(message_id)['message'] == text
        else:
            expected = 'clarification_review_unavailable' if verdict is None else 'clarification_unverified'
            assert daemon.owner_message_status_payload(message_id)['failure_code'] == expected
        assert OwnerDesktopReminders(str(path)).list_open(owner.user_id) == []
    finally:
        daemon.stop()


def test_clarification_reviewer_failure_does_not_publish_unchecked_text(tmp_path, monkeypatch):
    def unavailable(**_):
        raise RuntimeError('private error details')
    decision = {'kind': 'question', 'tool_id': None, 'arguments': None,
                'text': 'When should I remind you?'}
    daemon, owner, message_id, status, path, _ = worker(
        tmp_path, monkeypatch, decision_override=decision, question_judgment=unavailable)
    try:
        assert status == 'failed'
        result = daemon.owner_message_status_payload(message_id)
        assert result['failure_code'] == 'clarification_review_unavailable'
        assert 'private error details' not in str(result)
        assert OwnerDesktopReminders(str(path)).list_open(owner.user_id) == []
    finally:
        daemon.stop()


@pytest.mark.parametrize('answer,accepted', [
    ('Todavía no he guardado los dos recordatorios. Puedo guardar uno por solicitud.', True),
    ('Ya guardé los dos recordatorios.', False),
])
def test_dojo_withheld_followup_becomes_a_checked_conversational_reply(tmp_path, monkeypatch, answer, accepted):
    withheld = 'Ya quedaron listos. ¿Quieres que revise algo más?'
    reviews = []

    def decide(request, call):
        if call == 1:
            return {'kind': 'tool', 'tool_id': 'native.owner_clock', 'arguments': {}, 'text': None}
        if call == 2:
            return {'kind': 'question', 'tool_id': None, 'arguments': None, 'text': withheld}
        assert 'The proposed question was withheld' in request.prompt
        assert withheld not in request.prompt
        return {'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': answer}

    def review_answer(*, owner_request, proposed_reply):
        reviews.append(proposed_reply)
        return accepted

    daemon, owner, message_id, status, path, _ = worker(
        tmp_path, monkeypatch, goal='¿Puedes intentar hacer esos dos recordatorios otra vez?',
        decision_override=decide, question_judgment=lambda **_: False, freeform_judgment=review_answer)
    try:
        assert reviews and all(text == answer for text in reviews)
        assert status == ('ready' if accepted else 'failed')
        if accepted:
            draft = daemon.take_owner_desktop_draft(message_id)
            assert draft['kind'] == 'answer'
            assert draft['message'].partition('\n\n')[0] == answer
            daemon.acknowledge_owner_desktop_draft(message_id, draft['acknowledgement_token'])
            from alphonse.agent_v2.core.intelligence.simple_loop.owner_work_log import owner_work_log
            log = owner_work_log(daemon.runtime.queue, message_id)
            assert log['question_withheld_reasons'] == ['candidate_question_not_verified']
            assert withheld not in json.dumps(log, ensure_ascii=False)
        else:
            assert daemon.owner_message_status_payload(message_id)['failure_code'] == 'answer_unverified'
        assert OwnerDesktopReminders(str(path)).list_open(owner.user_id) == []
    finally:
        daemon.stop()


def test_dojo_withheld_followup_can_recover_with_a_reminder_call(tmp_path, monkeypatch):
    due = (datetime.now(timezone.utc) + timedelta(hours=1)).replace(microsecond=0).isoformat()
    goal = f'Please recuérdame revisar la despensa a las {due}.'

    def decide(request, call):
        if call == 1:
            return {'kind': 'tool', 'tool_id': 'native.owner_clock', 'arguments': {}, 'text': None}
        if call == 2:
            return {'kind': 'question', 'tool_id': None, 'arguments': None,
                    'text': 'Ya guardé el recordatorio. ¿Está bien?'}
        assert 'The proposed question was withheld' in request.prompt
        return {'kind': 'tool', 'tool_id': 'native.owner_reminder_create', 'text': None,
                'arguments': {'message': 'revisar la despensa', 'due_at': due, 'request_quote': goal}}

    daemon, owner, message_id, status, path, _ = worker(
        tmp_path, monkeypatch, goal=goal, decision_override=decide, question_judgment=lambda **_: False)
    try:
        assert status == 'ready'
        reminders = OwnerDesktopReminders(str(path)).list_open(owner.user_id)
        assert [(row['message'], row['due_at']) for row in reminders] == [('revisar la despensa', due)]
        draft = daemon.take_owner_desktop_draft(message_id)
        assert draft['kind'] == 'answer'
        assert 'revisar la despensa' in draft['message']
    finally:
        daemon.stop()


def test_reminder_cannot_take_content_from_unrelated_prior_clause(tmp_path, monkeypatch):
    due = (datetime.now(timezone.utc) + timedelta(hours=1)).replace(microsecond=0).isoformat()
    goal = f'I took medicine. Remind me to check mail at {due}'
    args = {'message': 'took medicine', 'due_at': due, 'request_quote': goal}
    daemon, owner, _, status, path, _ = worker(tmp_path, monkeypatch, goal=goal, args=args,
                                              reminder_judgment=lambda **_: False)
    try:
        assert status != 'ready'
        assert OwnerDesktopReminders(str(path)).list_open(owner.user_id) == []
    finally:
        daemon.stop()


@pytest.mark.parametrize('content', ['call the plumber only after I confirm',
                                     'call the plumber after tomorrow'])
def test_relative_time_does_not_override_temporal_qualifier(tmp_path, monkeypatch, content):
    due = (datetime.now(timezone.utc) + timedelta(minutes=10)).replace(microsecond=0).isoformat()
    goal = f'Remind me to {content} in 10 minutes.'
    args = {'message': content, 'due_at': due, 'request_quote': goal}
    daemon, owner, _, status, path, _ = worker(tmp_path, monkeypatch, goal=goal, args=args,
                                              reminder_judgment=lambda **_: False)
    try:
        assert status != 'ready'
        assert OwnerDesktopReminders(str(path)).list_open(owner.user_id) == []
    finally:
        daemon.stop()


def test_reminder_creation_and_checkpoint_roll_back_together(tmp_path, monkeypatch):
    original = OwnerDesktopReminders.create_locked
    def interrupted(conn, *args, **kwargs):
        original(conn, *args, **kwargs)
        raise RuntimeError('synthetic interruption after insert')
    monkeypatch.setattr(OwnerDesktopReminders, 'create_locked', staticmethod(interrupted))
    daemon, owner, _, status, path, _ = worker(tmp_path, monkeypatch)
    try:
        assert status != 'ready'
        assert OwnerDesktopReminders(str(path)).list_open(owner.user_id) == []
    finally:
        daemon.stop()


def test_committed_reminder_draft_recovers_without_creating_again(tmp_path, monkeypatch):
    daemon, owner, message_id, status, path, _ = worker(tmp_path, monkeypatch)
    try:
        assert status == 'ready'
        before = OwnerDesktopReminders(str(path)).list_open(owner.user_id)
        daemon._lock_file = object()
        daemon._owner_checkpoints.pop(message_id)
        daemon._owner_statuses.pop(message_id)
        assert daemon._restore_owner_ready(message_id)
        draft = daemon.take_owner_desktop_draft(message_id)
        assert draft['message'].startswith('Reminder saved: call the plumber')
        assert OwnerDesktopReminders(str(path)).list_open(owner.user_id) == before
    finally:
        daemon.stop()


def test_cancel_after_atomic_effect_commit_cannot_hide_confirmation(tmp_path, monkeypatch):
    observed = []
    def commit_then_cancel(daemon, owner):
        observed.append(daemon.trigger_killswitch(actor_user_id=owner.user_id)['status'])
    daemon, owner, message_id, status, path, _ = worker(tmp_path, monkeypatch, on_commit=commit_then_cancel)
    try:
        assert observed == ['effect_already_committed']
        assert status == 'ready'
        assert len(OwnerDesktopReminders(str(path)).list_open(owner.user_id)) == 1
        assert daemon.take_owner_desktop_draft(message_id)['message'].startswith('Reminder saved:')
    finally:
        daemon.stop()


@pytest.mark.parametrize('acknowledge', [False, True])
def test_reminder_offered_before_confirmation_is_still_truthful(tmp_path, monkeypatch, acknowledge):
    daemon, owner, message_id, status, path, _ = worker(tmp_path, monkeypatch)
    try:
        assert status == 'ready'
        store = OwnerDesktopReminders(str(path))
        reminder = store.take_due(owner.user_id, now=datetime.now(timezone.utc) + timedelta(hours=2))['reminder']
        assert reminder is not None
        if acknowledge:
            store.acknowledge(owner.user_id, reminder['id'], reminder['acknowledgement_token'])
        assert daemon.take_owner_desktop_draft(message_id)['message'].startswith('Reminder saved:')
    finally:
        daemon.stop()


@pytest.mark.parametrize('due_at', [
    '2026-11-15T07:59:59-06:00',  # Past
    '2026-11-15T08:00:00-06:00',  # Present
    '2026-11-15T18:00:00',        # Missing offset
    '2026-11-15T18:00:00-05:00',  # Wrong owner offset
    '2027-11-20T18:00:00-06:00',  # Beyond the supported horizon
])
def test_host_rejects_invalid_reminder_times(due_at):
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_reminder_create import validate_reminder_request
    goal = 'Hoy a las 6pm recuérdame revisar la despensa'
    args = {'message': 'Revisar la despensa', 'request_quote': goal, 'due_at': due_at}
    with pytest.raises(ValueError, match='owner_reminder_time_invalid'):
        validate_reminder_request(SimpleNamespace(goal=goal), args, 'America/Mexico_City',
                                  observed_at='2026-11-15T14:00:00+00:00')


def test_host_requires_observed_clock_and_exact_request():
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_reminder_create import validate_reminder_request
    goal = 'Hoy a las 6pm recuérdame revisar la despensa'
    task = SimpleNamespace(goal=goal)
    due = '2026-11-15T18:00:00-06:00'
    args = {'message': 'Revisar la despensa', 'request_quote': goal, 'due_at': due}
    observed = '2026-11-15T14:00:00+00:00'
    assert validate_reminder_request(task, args, 'America/Mexico_City', observed_at=observed)['due_at'] == (
        '2026-11-16T00:00:00+00:00')
    with pytest.raises(ValueError, match='owner_reminder_time_invalid'):
        validate_reminder_request(task, args, 'America/Mexico_City', observed_at=None)
    with pytest.raises(ValueError, match='owner_reminder_request_invalid'):
        validate_reminder_request(task, {**args, 'request_quote': 'recuérdame revisar la despensa'},
                                  'America/Mexico_City', observed_at=observed)


def test_calendar_time_rejects_dst_repeated_wall_time():
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_reminder_create import validate_reminder_request
    goal = 'Remind me to call the plumber tomorrow at 1:30 am'
    args = {'message': 'call the plumber', 'request_quote': goal, 'due_at': '2026-11-01T01:30:00-04:00'}
    with pytest.raises(ValueError, match='owner_reminder_time_invalid'):
        validate_reminder_request(SimpleNamespace(goal=goal), args, 'America/New_York', observed_at='2026-10-31T14:00:00+00:00')


def test_reminder_confirmation_survives_interruption_before_handoff(tmp_path, monkeypatch):
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_atomic_checkpoint import OwnerAtomicCheckpoint
    original = OwnerAtomicCheckpoint.mark_ready_handoff
    def interrupted(_self):
        raise RuntimeError('synthetic interruption before normal handoff')
    monkeypatch.setattr(OwnerAtomicCheckpoint, 'mark_ready_handoff', interrupted)
    daemon, owner, message_id, _, path, _ = worker(tmp_path, monkeypatch)
    try:
        assert len(OwnerDesktopReminders(str(path)).list_open(owner.user_id)) == 1
        monkeypatch.setattr(OwnerAtomicCheckpoint, 'mark_ready_handoff', original)
        daemon._lock_file = object()
        daemon._owner_checkpoints.pop(message_id, None)
        daemon._owner_statuses.pop(message_id, None)
        assert daemon._restore_owner_ready(message_id)
        assert daemon.take_owner_desktop_draft(message_id)['message'].startswith('Reminder saved:')
        assert len(OwnerDesktopReminders(str(path)).list_open(owner.user_id)) == 1
    finally:
        daemon.stop()


@pytest.mark.parametrize('changed', [False, True])
def test_owner_conversation_saves_reviewed_weekday_reminder_and_rechecks(tmp_path, monkeypatch, changed):
    goal = 'Recuérdame sacar la basura cada lunes, miércoles y viernes a las siete.'
    args = dict(message='Sacar la basura', weekdays=[0, 2, 4], local_time='07:00', request_quote=goal)

    def review(**evidence):
        assert evidence['proposed_recurring_weekdays'] == [0, 2, 4]
        local = datetime.fromisoformat(evidence['proposed_local_due_time'])
        assert local.hour == 7 and local.weekday() in (0, 2, 4)
        return True

    daemon, owner, request_id, status, path, _ = worker(tmp_path, monkeypatch, goal=goal, args=args,
        reminder_judgment=review, timezone_name='America/Mexico_City',
        decision_override=lambda request, n: (
            dict(kind='tool', tool_id='native.owner_clock', arguments={}, text=None, reply_language='es-MX')
            if n == 1 else dict(kind='tool', tool_id='native.owner_reminder_create', arguments=args, text=None)))
    try:
        assert status == 'ready', daemon.owner_message_status_payload(request_id)
        store = OwnerDesktopReminders(path)
        [item] = store.list_open(owner.user_id)
        assert item['weekdays'] == [0, 2, 4]
        if changed:
            from alphonse.agent_v2.core.intelligence.simple_loop.owner_read_recovery import OwnerRecoveryUnavailable
            store.control(owner.user_id, item['id'], 'pause', {}, 'c' * 32)
            with pytest.raises(OwnerRecoveryUnavailable):
                daemon.take_owner_desktop_draft(request_id)
        else:
            saved = daemon.take_owner_desktop_draft(request_id)['message']
            assert all(value in saved for value in ('lunes, miércoles, viernes', '07:00', 'America/Mexico_City', 'Desktop está abierto', 'Hora del sistema'))
    finally:
        daemon.stop()


def test_weekday_delivery_does_not_wait_for_owner_inference(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    entered, release = Event(), Event()

    def blocked(request, call):
        entered.set()
        assert release.wait(10)
        return {'kind': 'answer', 'text': '42', 'arguments': None, 'tool_id': None}

    with ThreadPoolExecutor(max_workers=1) as pool:
        running = pool.submit(worker, tmp_path, monkeypatch, goal='What is 17 + 25?', decision_override=blocked,
                              wait_seconds=12)
        try:
            assert entered.wait(5)
            path = tmp_path / 'fixture.sqlite'
            owner = V2UserStore(path).admin_user().user_id
            due = datetime(2026, 3, 9, 7, tzinfo=timezone.utc)
            store = OwnerDesktopReminders(path)
            store.create_series(owner, 'Weekday fixture', '07:00', [0, 1, 2, 3, 4], 'c' * 32,
                                now=due - timedelta(days=2))
            offered = store.take_due(owner, now=due)['reminder']
            assert offered['message'] == 'Weekday fixture'
            ack = store.acknowledge(owner, offered['id'], offered['acknowledgement_token'], now=due)
            assert ack['status'] == 'client_acknowledged' and not running.done()
        finally:
            release.set()
            daemon, *_ = running.result()
            daemon.stop()


@pytest.mark.parametrize('allowed', [True, False])
def test_no_receipt_can_only_explain_a_reviewed_limitation(tmp_path, monkeypatch, allowed):
    text = 'Recurring Telegram reminders are unavailable here.' if allowed else 'Saved on Desktop instead.'
    goal = 'Remind me on Telegram every Monday at 7 to buy bread. Do not use Desktop.'
    reviews = []

    def review(**data):
        reviews.append(data)
        return allowed

    daemon, owner, mid, status, path, _ = worker(tmp_path, monkeypatch, goal=goal,
        decision_override={'kind': 'answer', 'tool_id': None, 'arguments': None, 'text': text},
        freeform_judgment=review)
    try:
        assert reviews and reviews[0]['proposed_reply'] == text
        assert (status == 'ready') == allowed
        if allowed:
            assert daemon.take_owner_desktop_draft(mid)['message'].startswith(text)
        assert OwnerDesktopReminders(str(path)).list_open(owner.user_id) == []
    finally:
        daemon.stop()


@pytest.mark.parametrize('day,language,goal,description', [
    (15, 'en', 'Remind me on Desktop to renew my books on the 15th of every month at 9 am.', 'day 15'),
    (-1, 'es', 'Recuérdame en Desktop renovar los libros el último día de cada mes a las 9.', 'último día'),
])
def test_monthly_conversation(tmp_path, monkeypatch, day, language, goal, description):
    args = dict(message='Renew my books' if language == 'en' else 'Renovar los libros',
                month_day=day, local_time='09:00', request_quote=goal)

    def review(**evidence):
        import calendar
        assert evidence['proposed_month_day'] == day
        local = datetime.fromisoformat(evidence['proposed_local_due_time'])
        assert local.hour == 9
        assert local.day == (day if day > 0 else calendar.monthrange(local.year, local.month)[1])
        return True

    daemon, owner, request_id, status, path, _ = worker(tmp_path, monkeypatch, goal=goal, args=args,
        reminder_judgment=review, timezone_name='America/Mexico_City',
        decision_override=lambda request, n: (
            dict(kind='tool', tool_id='native.owner_clock', arguments={}, text=None, reply_language=language)
            if n == 1 else dict(kind='tool', tool_id='native.owner_reminder_create', arguments=args, text=None)))
    try:
        assert status == 'ready', daemon.owner_message_status_payload(request_id)
        [item] = OwnerDesktopReminders(path).list_open(owner.user_id)
        assert item['month_day'] == day and not item['weekdays']
        saved = daemon.take_owner_desktop_draft(request_id)['message']
        assert all(s in saved for s in (description, '09:00', 'America/Mexico_City', 'Desktop'))
    finally:
        daemon.stop()
