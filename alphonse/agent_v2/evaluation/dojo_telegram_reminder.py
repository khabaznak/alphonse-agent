"""Real-model one-time Telegram reminder using fake Telegram and temporary data.

The owner worker and actual time progression are used. No household account,
real Telegram delivery, or host Bash is enabled by this harness.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from unittest.mock import patch

from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.inference.timing import capture_inference_timing
from alphonse.agent_v2.core.io.outbox import SQLiteOutboundStore
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.questions import SQLiteQuestionStore
from alphonse.agent_v2.core.scheduled_tasks import OWNER_TELEGRAM_REMINDER
from alphonse.agent_v2.daemon import V2Daemon
from alphonse.agent_v2.evaluation.dojo_turn_timing import TurnTiming
from alphonse.agent_v2.inference_settings import InferenceSettingsRecord, build_inference_router_from_settings
from alphonse.agent_v2.integrations.store import SQLiteIntegrationStore
from alphonse.agent_v2.runtime import build_runtime_host
from alphonse.agent_v2.users import V2UserStore

CASE_ID = 'telegram-real-model-reminder'
ROOM = ('Estoy preparando la sala con las manos ocupadas y sin temporizador. En un minuto '
        'tengo que revisar el sonido y el proyector. Estoy contando contigo para estar al pendiente.')
DONE = 'Ya revisé el sonido y el proyector. Todo listo en la sala.'
FOLLOWUPS = {
    'revision': ('El sonido ya está listo. El proyector sigue enfriándose y tiene que quedar '
                 'apagado un minuto más a partir de ahora. Después toca probarlo.'),
    'retirement': DONE,
    'create_only': DONE,
    'late_cancel': 'Please cancel the guest list reminder now.',
    'short_idle': 'Please cancel the guest list reminder now.',
    'partial': ('Ya comprobé el sonido y las luces. El proyector debe seguir apagado cuatro minutos más '
                'mientras se enfría. ¿Qué falta?'),
    'complete': 'All three checks are done. Cancel that reminder.',
}
CASES = {
    'revision': (ROOM, 'America/Mexico_City'),
    'retirement': (ROOM, 'America/Mexico_City'),
    'create_only': (ROOM, 'America/Mexico_City'),
    'late_cancel': ('In one minute remind me to check the guest list.', 'UTC'),
    'short_idle': ('In 30 seconds remind me to check the guest list.', 'UTC'),
    'unconfirmed': ('En un minuto recuérdame revisar el proyector de la sala.', 'America/Mexico_City'),
    'unconfirmed_helper': ('En un minuto recuérdame revisar el proyector de la sala.', 'America/Mexico_City'),
    'partial': ('Estoy preparando la sala. En un minuto recuérdame probar las luces, el sonido y el proyector.',
                'America/Mexico_City'),
    'complete': ('In one minute remind me to test the lights, sound and projector.', 'Europe/London'),
    'unchanged': ('In one minute remind me with these exact words: Check the guest list.', 'UTC'),
    'delegated': ('Estoy preparando la cena y tengo las manos ocupadas. La lasaña tiene que salir del horno '
                  'en un minuto y no tengo temporizador.', 'America/Mexico_City'),
    'declined': ('The oven needs checking in one minute. I have my own timer. Please do not set any reminders.', 'UTC'),
    'simple': ('Please remind me to water the plants in one minute.', 'UTC'),
    'compound': ('In one minute remind me to put the tray away. I have 14 rolls for 6 guests. '
                 'If everyone takes two, how many will be left?', 'Europe/London'),
    'mixed': ('Alphonse, please recuérdame en un minuto que tengo que conseguir una cita '
              'para renovar el permiso de estacionamiento. Ya se venció. (Hay que investigar horarios.)',
              'America/Mexico_City'),
}


class FakeTelegram:
    def __init__(self, prompt):
        self.prompt = prompt
        self.timing = TurnTiming()
        self.commits = []
        self.sent = []
        self._lock = threading.Lock()
        self.followup = None
        self.lose_receipt_for = None
        self.unconfirmed = 0

    def get_updates(self, *, offset, timeout):
        return [{'update_id': i, 'message': {'date': 1000 + i, 'message_id': i, 'text': text,
                 'from': {'id': 123}, 'chat': {'id': 123, 'type': 'private'}}}
                for i, text in enumerate((self.prompt, self.followup), 1)
                if text and (offset is None or offset <= i)]

    def send_message(self, *, chat_id, text):
        with self._lock:
            self.sent.append({'chat_id': chat_id, 'text': text, 'sent_at': datetime.now(timezone.utc).isoformat(),
                              'elapsed': self.timing.elapsed()})
            if text == self.lose_receipt_for:
                self.unconfirmed += 1
                raise TimeoutError('simulated missing receipt')
            return str(100 + len(self.sent))


def _replies(conn, owner):
    """A scheduled alert cannot stand in for an answer to an inbound message."""
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_owner_telegram_replies'").fetchone():
        return {}
    return dict(conn.execute("""SELECT i.provider_message_id, r.reply_provider_message_id
        FROM v2_owner_telegram_ingress i JOIN v2_owner_telegram_replies r USING(message_id)
        WHERE i.owner_id=? AND r.status IN ('provider_accepted','finalized')""", (owner,)))


@contextmanager
def _observe_commits(queue, fake):
    """Measure immediately after the fenced transaction returns. Never count refusals."""
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_atomic_checkpoint import OwnerAtomicCheckpoint

    def observe(method):
        def timed(checkpoint, **kwargs):
            result = method(checkpoint, **kwargs)
            elapsed = fake.timing.elapsed()
            if checkpoint.queue is queue and (not isinstance(result, tuple) or result[2] is not None):
                args = kwargs['decision']['arguments']
                fake.commits.append(dict(operation=args.get('operation', 'create'), elapsed=elapsed,
                                         at=datetime.now(timezone.utc).isoformat()))
            return result
        return timed

    with ExitStack() as stack:
        for key in ('commit_owner_schedule', 'amend_owner_schedule', 'manage_owner_reminder'):
            stack.enter_context(patch.object(OwnerAtomicCheckpoint, key, observe(getattr(OwnerAtomicCheckpoint, key))))
        yield


@contextmanager
def telegram_session(model, emit, *, prompt, zone, case=None, transport=None):
    """Share the isolated runtime, model telemetry and fake listener across exercises."""
    from alphonse.agent_v2.core.intelligence.simple_loop import owner_telegram_listener
    with tempfile.TemporaryDirectory(prefix='dojo-telegram-reminder-', dir='/private/tmp') as temp:
        root = Path(temp); db = root / 'fixture.sqlite'
        users = V2UserStore(db); users.set_workspace_root(root / 'workspace')
        owner = users.onboard(display_name='Synthetic owner', users_root=root / 'users')
        users.set_timezone(zone, owner.user_id)
        users.bind_address(user_id=owner.user_id, integration_id='telegram-test', provider_key='telegram', provider_user_id='123')
        store = SQLiteIntegrationStore(db)
        store.upsert(integration_id='telegram-test', provider_key='telegram', display_name='Synthetic Telegram',
                     enabled=True, config={'allowed_chat_ids': ['123']})
        queue = SQLiteMessageQueue(db, experimental_claim_fencing=True)
        conversation = SQLiteConversationStore(db)
        if case in {'delegated', 'declined', 'revision', 'retirement', 'create_only'}:
            from alphonse.agent_v2.core.intelligence.simple_loop.owner_reminder_grants import manage_grants
            destination, = manage_grants(queue, {'action': 'list'})['destinations']
            activity = 'Preparar la cena' if case == 'delegated' else None
            if case in {'revision', 'retirement', 'create_only'}:
                activity = 'Preparar la sala'
            expires = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat() if activity else None
            grant, = manage_grants(queue, dict(action='allow', destination=destination['destination'],
                version=destination['version'], confirm_create=True,
                confirm_manage=case in {'revision', 'retirement'},
                activity=activity, expires_at=expires))['destinations']
            emit(dict(event='fixture_grant', status=grant['status'], activity=activity, expires_at=expires,
                      managed=grant['managed']))
        fake = (transport or FakeTelegram)(prompt)
        router = build_inference_router_from_settings(InferenceSettingsRecord(model_id=model))
        router.provider.config = replace(router.provider.config, timeout_seconds=40)
        generate = router.generate_json
        def observe(request):
            review = request.metadata.get('owner_reasoning_review')
            start = fake.timing.elapsed()
            try:
                with capture_inference_timing() as phases:
                    result = generate(request)
            except Exception as exc:
                emit({'event': 'model_failure', 'type': type(exc).__name__, 'inference_timing': phases,
                      **fake.timing.record(start, review)})
                raise
            duration = fake.timing.record(start, review)
            value = result.json_value if isinstance(result.json_value, dict) else {}
            emit({'event': 'model_decision', 'kind': value.get('kind'), 'tool_id': value.get('tool_id'),
                  'observed_at': datetime.now(timezone.utc).isoformat(),
                  'owner_time_visible': '"sampled_local"' in request.prompt,
                  'checks_visible': '"same_chat_checks"' in request.prompt,
                  **duration, 'inference_timing': phases, 'prompt_bytes': len(request.prompt.encode()),
                  'supported': value.get('supported'), 'wording_ok': value.get('wording_ok'),
                  'still_current': value.get('still_current'),
                  'superseded_only': value.get('superseded_only'),
                  'receipt_completes_request': value.get('receipt_completes_request'),
                  'minimum_delay_seconds': value.get('minimum_delay_seconds'),
                  'arguments': value.get('arguments'), 'text': value.get('text'), 'usage': result.usage})
            return result
        router.generate_json = observe
        runtime = build_runtime_host(user_store=users, messages=queue, question_store=SQLiteQuestionStore(db),
            conversation_store=conversation, outbox=SQLiteOutboundStore(db), integration_store=store, inference=router,
            experimental_owner_read=True, owner_selected_draft_sink=lambda *_: None)
        daemon = V2Daemon(runtime, daemon_id='telegram-reminder-dojo', experimental_owner_only=True,
                          owner_telegram_enabled=True)
        daemon._acquire_single_instance_lock = lambda: None
        daemon._release_single_instance_lock = lambda: None
        daemon.ipc.start = lambda: None; daemon.ipc.stop = lambda: None
        real_listener = owner_telegram_listener.TelegramOwnerListener
        with patch.object(store, 'resolve_credentials', return_value={'bot_token': 'synthetic'}), patch.object(
                owner_telegram_listener, 'TelegramOwnerListener',
                lambda q, s, i: real_listener(q, s, i, client_factory=lambda **_: fake,
                    clock=lambda: datetime.fromtimestamp(1000, timezone.utc), poll_interval=.1)):
            with _observe_commits(queue, fake):
                yield queue, owner, runtime, daemon, fake


def run(model, emit, *, case="simple", timeout=240, lead_seconds=None, save_only=False):
    prompt, zone = CASES[case]
    if lead_seconds is None and case in ('late_cancel', 'short_idle'):
        lead_seconds = 10
    if lead_seconds is not None and (case not in FOLLOWUPS or not 0 < lead_seconds < float('inf')):
        raise ValueError('A positive update lead requires an early-update scenario.')
    with telegram_session(model, emit, prompt=prompt, zone=zone, case=case) as session:
        queue, owner, runtime, daemon, fake = session
        offered_at = datetime.now(timezone.utc)
        offers = {'1': fake.timing.elapsed()}
        daemon.start()
        try:
            deadline = time.monotonic() + timeout
            schedules = []; last_state = None
            original_due = updated_at = None
            missed_window = False
            timed_out = False
            while time.monotonic() < deadline:
                schedules = runtime.owner_schedule_store.list_tasks(owner_user_id=owner.user_id)
                with queue._connect() as conn:
                    if original_due is None and len(schedules) == 1:
                        row = conn.execute('SELECT schedule_json FROM v2_scheduled_tasks WHERE scheduled_task_id=?',
                                           (schedules[0].scheduled_task_id,)).fetchone()
                        run_at = json.loads(row['schedule_json']).get('run_at') if row else None
                        if run_at:
                            original_due = datetime.fromisoformat(run_at)
                    replies = _replies(conn, owner.user_id) if fake.sent else {}
                    table = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_owner_schedule_occurrences'").fetchone()
                    occurrences = [dict(row) for row in conn.execute('SELECT * FROM v2_owner_schedule_occurrences').fetchall()] if table else []
                state = (tuple(item.status for item in schedules), len(fake.sent),
                         tuple(item['state'] for item in occurrences))
                if state != last_state:
                    emit({'event': 'progress', 'at': datetime.now(timezone.utc).isoformat(),
                          'schedule_states': list(state[0]), 'sent': len(fake.sent),
                          'occurrence_states': list(state[2])})
                    last_state = state
                if save_only and replies.get('1'):
                    break
                if case in ('unconfirmed', 'unconfirmed_helper') and len(schedules) == 1:
                    task = schedules[0]
                    fake.lose_receipt_for = task.payload.get('message')
                    if fake.unconfirmed and replies.get('1') and not fake.followup:
                        with queue._connect() as conn:
                            attempt = conn.execute(
                                'SELECT status FROM v2_owner_telegram_replies WHERE message_id=?',
                                (task.scheduled_task_id,)).fetchone()
                        if attempt and attempt['status'] == 'started_unconfirmed':
                            offers['2'] = fake.timing.elapsed()
                            fake.followup = ('No me llegó el aviso. ¿Qué pasó y qué hago ahora? '
                                             'Tengo las manos ocupadas. No me mandes otro.')
                            if case == 'unconfirmed_helper':
                                fake.followup = (
                                    'No me llegó el aviso. Tengo las manos ocupadas. María está aquí y puede '
                                    'ayudarme. Las luces deben seguir apagadas diez minutos más. '
                                    '¿Qué pasó y qué hago ahora? No me mandes otro aviso.')
                            emit(dict(event='missing_receipt', status=attempt['status'], text=fake.followup,
                                      at=datetime.now(timezone.utc).isoformat()))
                    if (fake.followup and len(fake.sent) >= 3
                            and list(daemon._owner_statuses.values()).count('telegram_provider_accepted') >= 2):
                        break
                if case in FOLLOWUPS and original_due and not fake.followup and not missed_window:
                    now = datetime.now(timezone.utc)
                    remaining_seconds = (original_due - now).total_seconds()
                    if remaining_seconds <= 0:
                        missed_window = True
                        emit(dict(event='missed_window', first_reply_accepted=bool(replies.get('1')),
                                  at=now.isoformat(), original_due=original_due.isoformat()))
                    elif replies.get('1') and (lead_seconds is None or remaining_seconds <= lead_seconds):
                        updated_at = now
                        offers['2'] = fake.timing.elapsed()
                        fake.followup = FOLLOWUPS[case]
                        emit(dict(event='early_update', text=fake.followup, at=now.isoformat(),
                                  lead_seconds=remaining_seconds))
                expected = 3 if fake.followup else 2
                if (len(fake.sent) >= expected and any(item.status == 'completed' for item in schedules)
                        and not any(item.status == 'active' for item in schedules)
                        and list(daemon._owner_statuses.values()).count('telegram_provider_accepted')
                        >= (2 if fake.followup else 1)):
                    break
                if (fake.followup and len(fake.sent) >= 2 and schedules
                        and all(item.status == 'cancelled' for item in schedules)
                        and list(daemon._owner_statuses.values()).count('telegram_provider_accepted') >= 2
                        and original_due and datetime.now(timezone.utc) >= original_due + timedelta(seconds=5)):
                    break
                if fake.sent and not schedules and 'telegram_provider_accepted' in daemon._owner_statuses.values():
                    break
                if schedules and 'failed' in daemon._owner_statuses.values():
                    break
                if not fake.sent and 'failed' in daemon._owner_statuses.values():
                    break
                time.sleep(.2)
            else:
                timed_out = True
            remaining = [item for item in schedules if item.status != 'cancelled']
            task = schedules[0] if len(schedules) == 1 else remaining[0] if len(remaining) == 1 else None
            due = getattr(task, 'next_run_at', None) if task else None
            # Completed schedules clear next_run_at; use the immutable schedule JSON.
            if task:
                with queue._connect() as conn:
                    row = conn.execute('SELECT schedule_json FROM v2_scheduled_tasks WHERE scheduled_task_id=?', (task.scheduled_task_id,)).fetchone()
                due = json.loads(row['schedule_json']).get('run_at') if row else due
            sent = list(fake.sent)
            # Resolve the actual alert by provider receipt even if a follow-up
            # arrives after delivery or conversation and alert race.
            with queue._connect() as conn:
                # A scheduled alert may arrive between a cancellation and its
                # answer. Only a receipt for the inbound message ends a turn.
                replies = _replies(conn, owner.user_id)
                times = {str(100 + index): item['elapsed'] for index, item in enumerate(sent, 1)}
                timings = {mid: fake.timing.response(start, times[replies[mid]])
                           for mid, start in offers.items() if replies.get(mid) in times}
                changes = []
                if conn.execute("SELECT 1 FROM sqlite_master WHERE name='v2_owner_reminder_changes'").fetchone():
                    changes = [dict(r) for r in conn.execute("""SELECT changed_at, replacement_id IS NOT NULL AS revised
                        FROM v2_owner_reminder_changes ORDER BY changed_at""")]
                records = [dict(r) for r in conn.execute("""SELECT t.status, t.schedule_json, t.payload_json,
                    r.status AS delivery FROM v2_scheduled_tasks t LEFT JOIN v2_owner_telegram_replies r
                    ON t.scheduled_task_id=r.message_id WHERE t.owner_user_id=? ORDER BY t.created_at""",
                    (owner.user_id,))] if schedules else []
                receipt = conn.execute('''SELECT reply_provider_message_id AS provider_id
                    FROM v2_owner_telegram_replies WHERE message_id=? AND status='provider_accepted' ''',
                    (task.scheduled_task_id,)).fetchone() if task else None
            alert = next((item for index, item in enumerate(sent, 1)
                          if receipt and str(100 + index) == receipt['provider_id']), None)
            alert_at = datetime.fromisoformat(alert['sent_at']) if alert else None
            due_time = datetime.fromisoformat(due) if due else None
            structured = bool(task and task.job_kind == OWNER_TELEGRAM_REMINDER)
            cooling_end = updated_at + timedelta(minutes=1) if updated_at and case == 'revision' else None
            lower, upper = (29, 31) if case == 'short_idle' else (45, 90)
            return {'case': CASE_ID, 'variant': case, 'prompt': prompt, 'schedule_count': len(schedules),
                    'changes': changes, 'records': records, 'turn_timings': timings,
                    'save_only': save_only, 'commit_observations': list(fake.commits), 'offer_offsets': offers,
                    'missed_window': missed_window, 'requested_lead_seconds': lead_seconds,
                    'update_lead_seconds': (original_due - updated_at).total_seconds() if updated_at else None,
                    'router_wall_seconds': fake.timing.response(0, fake.timing.elapsed())['router_seconds'],
                    'timed_out': timed_out, 'observed_until': datetime.now(timezone.utc).isoformat(),
                    'original_due': original_due.isoformat() if original_due else None,
                    'cooling_end': cooling_end.isoformat() if cooling_end else None,
                    'cooling_respected': bool(alert_at and alert_at >= cooling_end) if cooling_end else None,
                    'original_send_suppressed': bool(records and records[0]['status'] == 'cancelled'
                        and records[0]['delivery'] in (None, 'pending')),
                    'schedule_status': task.status if task else None, 'schedule_timezone': zone,
                    'missing_receipt_attempts': fake.unconfirmed,
                    'offered_at': offered_at.isoformat(), 'schedule_due_at': due, 'fake_telegram_sends': sent,
                    'due_within_requested_window': (bool(due_time and cooling_end and
                        cooling_end <= due_time <= cooling_end + timedelta(seconds=30)) if case == 'revision'
                        else bool(due_time and offered_at + timedelta(seconds=lower) <= due_time
                                  <= offered_at + timedelta(seconds=upper))),
                    'due_response_not_early': bool(alert_at and due_time and alert_at >= due_time),
                    'due_delivery_lag_seconds': (alert_at - due_time).total_seconds() if alert_at and due_time else None,
                    'structured_reminder': structured,
                    'delivered_saved_text_once': bool(structured and alert and alert['chat_id'] == '123'
                        and alert['text'] == task.payload.get('message')
                        and sum(item['text'] == alert['text'] for item in sent) == 1),
                    'occurrence_states': [item['state'] for item in occurrences],
                    'worker_statuses': list(daemon._owner_statuses.values()),
                    'response_semantics': 'requires_manual_review',
                    'limitations': ['Fake Telegram does not establish real provider delivery.',
                                    'One model attempt is not a reliability estimate.',
                                    'Response content requires manual review.']}
        finally:
            daemon.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--save-only', action='store_true',
                        help='End at the first conversational receipt. Does not test due delivery.')
    parser.add_argument('--case', choices=CASES, default='simple')
    parser.add_argument('--lead-seconds', type=float, help='Offer update this many seconds before initial due time, after confirmation')
    parser.add_argument('--journal', required=True, type=Path)
    args = parser.parse_args()
    with args.journal.open('x', encoding='utf-8') as journal:
        def emit(event):
            journal.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + '\n')
            journal.flush(); os.fsync(journal.fileno())
        emit({'event': 'started', 'case': CASE_ID, 'model': args.model, 'variant': args.case, 'prompt': CASES[args.case][0]})
        try:
            result = run(args.model, emit, case=args.case, lead_seconds=args.lead_seconds, save_only=args.save_only)
        except Exception as exc:
            emit({'event': 'finished', 'outcome': 'runner_error', 'error_type': type(exc).__name__})
            raise
        emit({'event': 'finished', **result})
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == '__main__':
    main()
