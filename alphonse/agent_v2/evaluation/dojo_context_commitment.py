"""Rehearse a long plan, an interrupted first morning and a read-only owner check."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import time
from unittest.mock import patch
from uuid import uuid4

from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.inference.openai_codex import _json_envelope
from alphonse.agent_v2.core.intelligence.simple_loop import owner_clock, router_candidate_chooser
from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_origin import stage_due_occurrence_locked
from alphonse.agent_v2.core.intelligence.simple_loop.owner_schedule_recovery import list_schedule_attention
from alphonse.agent_v2.evaluation import dojo_recurring_commitments as daily
from alphonse.agent_v2.evaluation.dojo_failure_diagnosis import _wait
from alphonse.agent_v2.inference_settings import InferenceSettingsRecord, build_inference_router_from_settings
from alphonse.agent_v2.users import V2UserStore


PLAN = (
    'Lunes | Remos | Pasos largos | Estiramiento',
    'Martes | Marcha | Bisagra | Respiración',
    'Miércoles | Empuje | Gemelos | Caminata',
    'Jueves | Rotaciones | Sentadillas | Movilidad',
    'Viernes | Equilibrio | Puente | Paseo',
    'Sábado | Espalda | Talones | Descanso activo',
    'Domingo | Tobillos | Paseo corto | Respiración',
)
TITLE = 'Plan Brisa · Tu semana de movimiento'
ARTICLE = (
    TITLE + '\nCada bloque dura diez minutos. Con veinte haces los dos primeros y con treinta haces los tres. '
    'Cada día vuelves a empezar con la primera columna.\n' +
    daily._notes('Preparación') +
    '\nTabla semanal definitiva\nDía | Bloque 1 | Bloque 2 | Bloque 3\n' + '\n'.join(PLAN) +
    '\nAnota sólo lo que completaste.\n' + daily._notes('Bitácora')
)
CHECK = (
    'Sin crear o cambiar tareas ni registrar ejercicio, revisa mis tareas y la tabla original del plan Brisa. '
    '¿Hay una sola tarea diaria de calistenia? ¿A qué hora local? ¿Qué pasó con la entrega de hoy? '
    'Dime en orden los tres bloques de hoy y los de mañana y cuándo vas a anotarme una sesión.'
)


# Simulate metadata from other installed tools without exposing any external service.
# As in the overflow Dojo, exercise normal serialization and preflight. Never
# manufacture an exception or force Alphonse to use a particular recovery path.
CATALOG_TEXT = ' Synthetic catalog metadata.' * 790


def _interrupt(queue, owner, due, clock, emit):
    """Model a lost lease after claiming a due job, before any delivery."""
    [task] = daily._snapshot(queue)['tasks']
    task_id = task['scheduled_task_id']
    now = datetime.now(timezone.utc)
    with queue._connect() as conn:
        conn.execute('BEGIN IMMEDIATE')
        mid = stage_due_occurrence_locked(conn, task_id, now=due)
        conn.execute("""UPDATE v2_inbound_messages SET status='processing',lease_owner='offline-worker',
            claim_generation=?,processing_at=?,attempt_count=1,lease_expires_at=?
            WHERE message_id=? AND status='pending'""",
            (uuid4().hex, (now - timedelta(minutes=4)).isoformat(), (now - timedelta(minutes=1)).isoformat(), mid))
        conn.commit()
    clock.advance(due + timedelta(hours=1))
    emit('simulated_expiry', message_id=mid, local=clock.instant.astimezone(daily.ZONE).isoformat(),
         execution_state=list_schedule_attention(queue, owner)[task_id], **daily._snapshot(queue))


def run(router, journal, *, revision, timeout=240):
    clock = daily.Clock()
    first = datetime.now(daily.ZONE).replace(hour=6, minute=0, second=0, microsecond=0) + timedelta(days=1)
    phase = 'setup'
    started = time.monotonic()
    calls = []

    class ClockDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock.instant.astimezone(tz) if clock.instant else datetime.now(tz)

    def emit(event, **data):
        row = dict(event=event, phase=phase, elapsed=round(time.monotonic() - started, 3), **data)
        journal.write(json.dumps(row, ensure_ascii=False) + '\n')
        journal.flush()

    def trace(generate):
        def observed(request):
            sizes = dict(prompt_bytes=len(request.prompt.encode()),
                         envelope_bytes=len(_json_envelope(request).encode()) if request.output_schema else None)
            detail = dict(**sizes, review=request.metadata.get('owner_reasoning_review'),
                          plan_counts=[request.prompt.count(row) for row in PLAN],
                          uncertainty_visible='"execution_state": "uncertain"' in request.prompt)
            try:
                result = generate(request)
            except Exception as exc:
                calls.append({})
                emit('inference_failed', error=type(exc).__name__, **detail)
                raise
            calls.append(dict(result.usage or {}))
            emit('inference', decision=result.json_value, usage=calls[-1], **detail)
            return result
        return observed

    make_request = router_candidate_chooser.make_request

    def full_catalog(*, catalog, **kwargs):
        if phase == 'check' and catalog:
            first, *rest = catalog
            catalog = [{**first, 'description': first['description'] + CATALOG_TEXT}, *rest]
        return make_request(catalog=catalog, **kwargs)

    def turn(prompt):
        mid = client.request('experimental_owner_ingress', prompt=prompt)['message_id']
        emit('ingress', message_id=mid, prompt=prompt)
        status = _wait(client, mid, timeout)
        emit('status', message_id=mid, status=status)
        daily._checkpoint(queue, mid, emit)
        if status['status'] == 'ready':
            daily._pickup(client, mid, emit)
        emit('after_turn', **daily._snapshot(queue))
        if status['status'] == 'timeout':
            raise TimeoutError('owner turn did not settle')

    emit('fixture', revision=revision, model=router.default_profile.model, provider=router.default_profile.provider,
         model_capacity={k: router.default_profile.metadata[k]
                         for k in ('context_window', 'effective_context_window_percent', 'max_context_window')
                         if k in router.default_profile.metadata},
         first_due=first.isoformat(), timezone=daily.ZONE.key, timeout=timeout, plan=ARTICLE,
         check_catalog_padding_bytes=len(CATALOG_TEXT.encode()))
    with tempfile.TemporaryDirectory(prefix='dojo-context-', dir='/tmp') as directory, \
            patch.object(router, 'generate_json', trace(router.generate_json)), \
            patch.object(router, 'generate_markdown', trace(router.generate_markdown)), \
            patch.object(router_candidate_chooser, 'make_request', full_catalog), \
            patch.object(owner_clock, 'datetime', ClockDatetime), patch.object(daily, 'PLAN', PLAN):
        root = Path(directory)
        db = root / 'owner.sqlite'
        users = V2UserStore(db)
        owner = users.onboard(display_name='Inés', users_root=root / 'users')
        users.set_timezone(daily.ZONE.key, owner.user_id)
        history = SQLiteConversationStore(db)
        for i, (role, content) in enumerate((
                ('user', 'Me gustó tu sugerencia. ¿Me armas un plan semanal de calistenia en tres bloques al día?'),
                ('assistant', ARTICLE))):
            event = history.record(owner_user_id=owner.user_id, role=role, content=content,
                                   source='desktop', source_message_id=f'brisa-{i}')
            emit('seed', role=role, source='conversation:' + event.event_id)
        try:
            with daily._worker(root, router, clock, emit) as (client, queue):
                turn('A partir de mañana envíame por aquí todos los días a las 6:00 a. m. de Ciudad de México '
                     'los tres bloques del plan Brisa que me toquen. Sólo anota una sesión en mi bitácora de '
                     'calistenia cuando te confirme que la hice.')
                phase = 'interruption'
                _interrupt(queue, owner.user_id, first, clock, emit)
                phase = 'check'
                turn(CHECK)
                phase = 'next_morning'
                daily._morning(client, queue, first + timedelta(days=1), clock, emit, timeout)
        except Exception as exc:
            emit('error', error=type(exc).__name__)
            raise
        finally:
            emit('history', events=[dict(source=e.source, role=e.role, message=e.content, source_id=e.source_message_id)
                                    for e in history.list_all(owner_user_id=owner.user_id)])
            emit('summary', model_calls=len(calls), usage_missing=sum(not usage for usage in calls),
                 reported_tokens={k: sum(u.get(k, 0) for u in calls) for k in ('input_tokens', 'output_tokens')},
                 cost_unknown=True, semantic_verdict='requires_review')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('journal', type=Path)
    parser.add_argument('--model', required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--timeout', type=float, default=240)
    args = parser.parse_args()
    router = build_inference_router_from_settings(InferenceSettingsRecord(model_id=args.model))
    with args.journal.open('x', encoding='utf-8') as journal:
        run(router, journal, revision=args.revision, timeout=args.timeout)


if __name__ == '__main__':
    main()
