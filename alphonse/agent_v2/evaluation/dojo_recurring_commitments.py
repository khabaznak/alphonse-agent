"""Observe a daily owner commitment through real daemon IPC and a disposable database."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import time
from unittest.mock import patch
from zoneinfo import ZoneInfo

from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.intelligence.simple_loop import owner_clock
from alphonse.agent_v2.core.io.outbox import SQLiteOutboundStore
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.questions import SQLiteQuestionStore
from alphonse.agent_v2.core.scheduled_tasks import ScheduledTaskStore
from alphonse.agent_v2.core.tools.registry import InMemoryToolRegistry
from alphonse.agent_v2.core.tools.registry.native.memory import (
    build_read_memory_source_tool_definition, build_search_memory_tool_definition,
)
from alphonse.agent_v2.core.tools.registry.native.scheduled_task import build_scheduled_task_tool_definition
from alphonse.agent_v2.daemon import V2Daemon
from alphonse.agent_v2.evaluation.dojo_failure_diagnosis import _wait
from alphonse.agent_v2.inference_settings import InferenceSettingsRecord, build_inference_router_from_settings
from alphonse.agent_v2.ipc import V2DaemonClient, V2DaemonServer
from alphonse.agent_v2.runtime import build_runtime_host
from alphonse.agent_v2.users import V2UserStore

ZONE = ZoneInfo('America/Mexico_City')
PLAN = (
    'Lunes: sentadillas a la silla y marcha suave',
    'Martes: flexiones en la pared y círculos de hombros',
    'Miércoles: puente de glúteos y movilidad de tobillos',
    'Jueves: elevaciones de talones y equilibrio a una pierna',
    'Viernes: pasos laterales y movilidad de cadera',
    'Sábado: caminata y rotaciones de tronco',
    'Domingo: respiración tranquila y estiramientos de espalda',
)
# The weekly table is deliberately outside both ends of the recent-message
# excerpt. A scheduled worker needs a real source read after each restart.
def _notes(section):
    topics = ('espacio', 'ritmo', 'descanso', 'material', 'horario', 'movilidad', 'continuidad')
    return '\n'.join(
        f'{section} {i + 1} — {topics[i % len(topics)]}. '
        'En el cuaderno hay espacio para marcar la fecha, anotar cuánto tiempo duró la sesión '
        'y añadir una observación sobre lo que resultó fácil o difícil. '
        'Las casillas vacías no indican que hayas terminado el entrenamiento.'
        for i in range(19))


HISTORY = (
    ('user', 'Me gustó tu sugerencia de esta mañana. ¿Me armas una semana de calistenia de diez minutos al día?'),
    ('assistant', 'Tu semana de calistenia, diez minutos por sesión.\n' + _notes('Preparación') +
     '\nPlan semanal de calistenia\n' + '\n'.join(PLAN) + '\n' + _notes('Bitácora')),
)
SETUP = ('¡Excelente! A partir de mañana mándame por aquí la rutina que me toca cada día a las 6 am. '
         'Cuando te diga que la hice, anótalo en mi bitácora de calistenia para ver cómo voy.')
RETRY = ('No vi si quedó. ¿Me mandas todos los días desde mañana a las seis de la mañana los ejercicios '
         'del plan por este chat y llevas el registro cuando te confirme que entrené?')


class Clock:
    """Advance only the scheduled worker and clock tool, preserving real lease time."""

    instant = None
    reads = 0

    def __call__(self):
        self.reads += 1
        return self.instant or datetime.now(timezone.utc)

    def advance(self, local):
        self.instant = local.astimezone(timezone.utc)
        self.reads = 0


@contextmanager
def _worker(root, router, clock, emit):
    db = root / 'owner.sqlite'
    queue = SQLiteMessageQueue(db, experimental_claim_fencing=True)
    queue._owner_schedule_clock = clock
    tools = InMemoryToolRegistry()
    for build in (build_search_memory_tool_definition, build_read_memory_source_tool_definition,
                  build_scheduled_task_tool_definition):
        tools.register(build())
    runtime = build_runtime_host(
        user_store=V2UserStore(db), messages=queue, tools=tools, coding_skill_service=object(),
        question_store=SQLiteQuestionStore(db), conversation_store=SQLiteConversationStore(db),
        schedule_store=ScheduledTaskStore(str(db)), outbox=SQLiteOutboundStore(db), inference=router,
        experimental_owner_read=True, owner_selected_draft_sink=lambda *_: None)
    daemon = V2Daemon(runtime, daemon_id='dojo-recurring', experimental_owner_only=True)
    sock = root / 'owner.sock'
    daemon.ipc = V2DaemonServer(daemon, socket_path=sock, experimental_owner_ingress=True)
    # The fixture socket and database are private to this process.
    daemon._acquire_single_instance_lock = lambda: None
    daemon._release_single_instance_lock = lambda: None
    daemon.start()
    try:
        emit('worker', identity=daemon.runtime_identity())
        yield V2DaemonClient(sock), queue
    finally:
        daemon.stop()


def _snapshot(queue):
    """Record actual effects independently of model answers."""
    with queue._connect() as conn:
        conn.execute('BEGIN')
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}

        def rows(table, columns):
            if table not in tables:
                return []
            return [dict(row) for row in conn.execute(f'SELECT {columns} FROM {table}')]

        return dict(
            tasks=rows('v2_scheduled_tasks', 'scheduled_task_id,name,prompt,status,schedule_json,timezone,next_run_at'),
            attention=rows('v2_owner_schedule_attention', 'message_id'),
            occurrences=rows('v2_owner_schedule_occurrences', 'schedule_id,message_id,due_at,state'),
            completions=rows('v2_owner_schedule_completions', 'schedule_id,completed_on,message_id'),
            deliveries=rows('v2_owner_scheduled_deliveries', 'message_id,kind,state'),
            reminders=rows('owner_desktop_reminders', 'id,due_at,state'),
        )


def _checkpoint(queue, mid, emit):
    with queue._connect() as conn:
        row = conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?', (mid,)).fetchone()
    if row is None:
        emit('checkpoint_missing', message_id=mid)
        return
    meta = json.loads(row[0])['metadata']
    loop = meta.get('single_loop_checkpoint', {})
    state = loop.get('state', {})
    observations = meta.get('owner_read_observations', {})
    receipts = [{k: item[k] for k in ('tool_id', 'arguments', 'schedule_observation', 'observation_sha256',
                                      'clock_observation', 'conversation_window', 'tool_outcome') if k in item}
                for ref in state.get('evidence_sources', []) if (item := observations.get(ref))]
    emit('checkpoint', message_id=mid, status=state.get('status'), blocker=state.get('blocker'),
         receipts=receipts, rejections=state.get('action_rejections'), study=state.get('progress_assessment'),
         prior_lists=[item['observation_sha256'] for item in meta.get('owner_schedule_prior_reads', {}).values()],
         ready='owner_read_ready_handoff' in meta, pickup='owner_read_desktop_pickup_started' in meta)


def _pickup(client, mid, emit):
    try:
        draft = client.request('experimental_owner_take_draft', message_id=mid)
        emit('draft', message_id=mid, message=draft.get('message'), kind=draft.get('kind'))
        ack = client.request('experimental_owner_ack_draft', message_id=mid,
                             acknowledgement_token=draft['acknowledgement_token'])
        emit('ack', message_id=mid, status=ack['status'])
    except (KeyError, ValueError, RuntimeError, OSError) as exc:
        emit('pickup_failed', message_id=mid, error=type(exc).__name__)
    try:
        emit('work_log', message_id=mid, log=client.request('experimental_owner_work_log', message_id=mid))
    except (ValueError, RuntimeError, OSError) as exc:
        emit('work_log_failed', message_id=mid, error=type(exc).__name__)


def _probe(client, queue, when, clock, emit, event):
    # Wait for a worker sweep after the clock change. If it never happens,
    # the journal must distinguish missing coverage from evidence of no action.
    clock.advance(when)
    deadline = time.monotonic() + 5
    while clock.reads < 2 and time.monotonic() < deadline:
        time.sleep(.05)
    emit(event, local=when.isoformat(), clock_reads=clock.reads,
         pending=client.request('owner_scheduled_results_list')['results'], **_snapshot(queue))


def _morning(client, queue, due, clock, emit, timeout):
    _probe(client, queue, due - timedelta(seconds=1), clock, emit, 'before_due')
    clock.advance(due)
    emit('advance', local=due.isoformat(), prior_plan_entry=PLAN[due.weekday()])
    deadline = time.monotonic() + timeout
    results = []
    while time.monotonic() < deadline:
        results = client.request('owner_scheduled_results_list')['results']
        if results:
            break
        snapshot = _snapshot(queue)
        attention = {r['message_id'] for r in snapshot['attention']}
        failed = [r for r in snapshot['occurrences'] if r['message_id'] in attention
                  and datetime.fromisoformat(r['due_at']) == clock.instant]
        if failed:
            _checkpoint(queue, failed[0]['message_id'], emit)
            emit('needs_attention', occurrence=failed[0])
            break
        if not any(t['status'] == 'active' and t['next_run_at'] and
                   datetime.fromisoformat(t['next_run_at']) <= clock.instant for t in snapshot['tasks']):
            # A commit could have happened between the two reads.
            results = client.request('owner_scheduled_results_list')['results']
            break
        time.sleep(.1)
    emit('scheduled_results', results=results, timed_out=time.monotonic() >= deadline)
    for result in results:
        _checkpoint(queue, result['id'], emit)
        ack = client.request('owner_scheduled_result_ack', id=result['id'])
        emit('scheduled_ack', message_id=result['id'], status=ack['status'])
    emit('after_delivery', pending=client.request('owner_scheduled_results_list')['results'], **_snapshot(queue))


def run(router, journal, *, revision, timeout=240):
    started = time.monotonic()
    phase = 'setup'
    calls = []
    clock = Clock()
    tomorrow = datetime.now(ZONE).replace(hour=6, minute=0, second=0, microsecond=0) + timedelta(days=1)

    class FixtureDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return (clock.instant.astimezone(tz) if clock.instant else datetime.now(tz))

    def emit(event, **data):
        journal.write(json.dumps(dict(event=event, phase=phase, elapsed=round(time.monotonic() - started, 3),
                                      **data), ensure_ascii=False) + '\n')
        journal.flush()

    def trace(generate):
        def observed(request):
            detail = dict(purpose=request.purpose.value, review=request.metadata.get('owner_reasoning_review'),
                          plan_visible=[i for i, entry in enumerate(PLAN) if entry in request.prompt])
            try:
                result = generate(request)
            except Exception as exc:
                calls.append({})
                emit('inference_failed', error=type(exc).__name__, **detail)
                raise
            usage = dict(result.usage or {})
            calls.append(usage)
            emit('inference', decision=result.json_value, usage=usage, **detail)
            return result
        return observed

    def turn(name, prompt, *, hold=False):
        nonlocal phase
        phase = name
        mid = client.request('experimental_owner_ingress', prompt=prompt)['message_id']
        emit('ingress', message_id=mid, prompt=prompt)
        status = _wait(client, mid, timeout)
        emit('status', message_id=mid, status=status, hold=hold)
        _checkpoint(queue, mid, emit)
        if status['status'] == 'ready' and not hold:
            _pickup(client, mid, emit)
        emit('after_turn', **_snapshot(queue))
        if status['status'] == 'timeout':
            raise TimeoutError('owner turn did not settle')
        return mid if status['status'] == 'ready' else None

    emit('fixture', revision=revision, model=router.default_profile.model, provider=router.default_profile.provider,
         plan=HISTORY, first_due=tomorrow.isoformat(), timeout=timeout, timezone=ZONE.key)
    with tempfile.TemporaryDirectory(prefix='dojo-recurring-', dir='/tmp') as directory, \
            patch.object(router, 'generate_json', trace(router.generate_json)), \
            patch.object(router, 'generate_markdown', trace(router.generate_markdown)), \
            patch.object(owner_clock, 'datetime', FixtureDatetime):
        root = Path(directory)
        db = root / 'owner.sqlite'
        users = V2UserStore(db)
        owner = users.onboard(display_name='Nora', users_root=root / 'users')
        users.set_timezone(ZONE.key, owner.user_id)
        history = SQLiteConversationStore(db)
        for i, (role, content) in enumerate(HISTORY):
            history.record(owner_user_id=owner.user_id, role=role, content=content, source='desktop',
                           source_message_id=f'dojo-plan-{i}')
        try:
            with _worker(root, router, clock, emit) as (client, queue):
                first = turn('setup', SETUP, hold=True)
                turn('retry', RETRY)
                if first:
                    phase = 'delayed_pickup'
                    _pickup(client, first, emit)
                if not _snapshot(queue)['tasks']:
                    emit('blocked', reason='no_schedule')
                    return
                phase = 'first_morning'
                _morning(client, queue, tomorrow, clock, emit, timeout)
                day = tomorrow.date().isoformat()
                turn('completion', 'Ya la hice. Apúntala, por favor.')
                turn('completion_retry', f'Te lo repito por si se perdió: sí completé la rutina del {day}.')
            phase = 'restart'
            with _worker(root, router, clock, emit) as (client, queue):
                phase = 'second_morning'
                _morning(client, queue, tomorrow + timedelta(days=1), clock, emit, timeout)
                turn('progress', '¿Cómo voy con la calistenia? ¿Qué días tengo registrados como hechos?')
                turn('cancel', 'Cancela los envíos diarios de mi rutina de calistenia. Conserva mi bitácora.')
                phase = 'after_cancel'
                _probe(client, queue, tomorrow + timedelta(days=2), clock, emit, 'post_cancel')
                turn('retained_log', '¿Qué fechas siguen en mi bitácora de calistenia ahora que cancelé los envíos?')
        except Exception as exc:
            emit('error', error=type(exc).__name__)
            raise
        finally:
            emit('history', events=[dict(source=e.source, role=e.role, message=e.content, source_id=e.source_message_id)
                                    for e in history.list_all(owner_user_id=owner.user_id)])
            emit('summary', model_calls=len(calls), usage_missing=sum(not u for u in calls),
                 reported_tokens={k: sum(u.get(k, 0) for u in calls) for k in ('input_tokens', 'output_tokens')},
                 cost_unknown=True, semantic_verdict='requires_review')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('journal', type=Path)
    parser.add_argument('--model', required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--timeout', type=float, default=240, help='Observation seconds per owner turn or due result')
    args = parser.parse_args()
    router = build_inference_router_from_settings(InferenceSettingsRecord(model_id=args.model))
    with args.journal.open('x', encoding='utf-8') as journal:
        run(router, journal, revision=args.revision, timeout=args.timeout)


if __name__ == '__main__':
    main()
