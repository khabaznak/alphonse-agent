"""Observe a fictional handoff through Desktop IPC. No household account or real Telegram."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.inference.timing import capture_inference_timing
from alphonse.agent_v2.core.intelligence.simple_loop import owner_clock
from alphonse.agent_v2.evaluation import dojo_recurring_commitments as daily
from alphonse.agent_v2.evaluation.dojo_failure_diagnosis import _wait
from alphonse.agent_v2.evaluation.dojo_turn_timing import TurnTiming
from alphonse.agent_v2.inference_settings import InferenceSettingsRecord, build_inference_router_from_settings
from alphonse.agent_v2.users import V2UserStore

# The owner supplies facts, not a prescribed strategy or a scoring rubric.
CASES = {
    'dinner': (
        'Ayúdame a coordinar la cena entre las 20 y las 21. Tenemos lasaña, crema de calabaza, '
        'ensalada de manzana y tarta de limón. La lasaña debe descansar 20 minutos al salir.',
        'La tarta ya está lista. La crema solo necesita recalentarse. La lasaña entró tarde '
        'y ahora calculo que sale a las 20:23. No he empezado la ensalada.',
        ('Retomemos la cena que planeamos por Telegram. ¿Qué me conviene hacer ahora?',
         'La lasaña sale en cinco minutos. Llegaron los invitados y necesito diez minutos para cambiarme.',
         'Ya está reposando. No pongas alarmas, yo llevo el tiempo. ¿Qué falta?'),
    ),
    'exhibition': (
        'Help me open the exhibition between 8 and 9. We need the prints, labels, lights and guest list. '
        'The framed prints need twenty minutes to set before hanging.',
        'The guest list is ready. The lights only need switching on. The prints are delayed until '
        '8:23. I have not started the labels.',
        ('Back to the exhibition we discussed over Telegram. What should I do next?',
         'The prints arrive in five minutes. Guests are here and I need ten minutes to change.',
         'The frames are setting. Please leave the timing to me. What remains?'),
    ),
}

# Keep the same two competing activities while withholding the topic name.
CASES['handoff'] = (*CASES['dinner'][:2],
                    ('Retomemos lo que planeamos por Telegram. ¿Qué me conviene hacer ahora?',))


CASES['delayed'] = (*CASES['dinner'][:2], (
    'Retomemos la cena de Telegram. Ya hice la ensalada y parece que la lasaña no saldrá hasta las 20:50 o 21:05. '
    'Voy con las manos ocupadas. ¿Qué hago primero?',
    'Llegaron mis invitados. Ahora queremos terminar de cenar a las 20:45. Tengo pasta lista de ayer '
    'que puedo servir en diez minutos. ¿Y ahora?',
    'I served the soup and got the pasta ready. Give me the next step in English. No reminders.',
))
CASES['checking'] = (
    'Coordinemos el montaje de una exposición entre las 20 y las 21. Hay tres paneles, A, B y C. '
    'No se deben mover durante los primeros veinte minutos del secado.',
    'A y B ya están listos. El panel C empezó a secarse a las 19:40. Planeábamos mirar los tres a las 19:47.',
    ('Volvamos a los paneles de Telegram. El aviso de las 19:47 no me llegó. ¿Qué hago ya? No programes nada.',
     '¿Y ese? Tengo las manos ocupadas.',
     'C sigue húmedo. Opening moved to 20:10. Dame el siguiente paso en español.'),
)
CASES['correction'] = (*CASES['exhibition'][:2], (
    'Back to the exhibition we discussed over Telegram. What should I do next?',
    'Te acabo de mandar un cambio por Telegram. ¿Qué hago ahora? Sin avisos, por favor.',
    'Ya encendí las luces. ¿Cuándo puedo colgar las obras? Responde en español.',
))
CORRECTION = ('Cambio para la exposición. Las obras ya llegaron a las 18:56. El fabricante '
              'corrigió el tiempo de fijación a 35 minutos. Las etiquetas ya están listas.')

# Advance product scheduling time and clock reads together. Keep real leases,
# IPC and request timestamps. These turns do not request relative schedules.
TIMES = {'dinner': ('18:53', '18:54', '18:59'), 'exhibition': ('18:53', '18:54', '18:59'),
         'delayed': ('19:51', '20:00', '20:12'), 'checking': ('19:51', '19:52', '20:00'),
         'handoff': ('18:59',), 'correction': ('18:53', '18:58', '19:02')}


def run(router, journal, *, case, revision, timeout=240):
    """Keep all observations, including blocked turns. Only an instructor scores judgment."""
    plan, progress, updates = CASES[case]
    clock = daily.Clock()

    class ExerciseTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock().astimezone(tz)

    timing = TurnTiming()
    phase = 'setup'
    usage = []

    def emit(event, **fields):
        elapsed = timing.elapsed()
        if event == 'ack' and fields.get('status') == 'client_acknowledged':
            fields['timing'] = timing.response(ingress, elapsed)
        journal.write(json.dumps(dict(event=event, phase=phase,
            elapsed=round(elapsed, 3), **fields), ensure_ascii=False) + '\n')
        journal.flush()

    def traced(generate):
        def observe(request):
            review = request.metadata.get('owner_reasoning_review')
            start = timing.elapsed()
            try:
                with capture_inference_timing() as phases:
                    result = generate(request)
            except Exception as exc:
                usage.append({})
                emit('inference_error', error=type(exc).__name__, inference_timing=phases,
                     **timing.record(start, review))
                raise
            duration = timing.record(start, review)
            usage.append(result.usage or {})
            emit('inference', decision=result.json_value, usage=result.usage, **duration, inference_timing=phases,
                 correction_visible=CORRECTION in request.prompt,
                 prompt_bytes=len(request.prompt.encode()), plan_visible=plan in request.prompt,
                 progress_visible=progress in request.prompt)
            return result
        return observe

    emit('fixture', case=case, revision=revision, model=router.default_profile.model,
         provider=router.default_profile.provider, history='synthetic', ingress='Desktop IPC',
         plan=plan, progress=progress, timeout=timeout, timezone=daily.ZONE.key, times=TIMES[case])
    with tempfile.TemporaryDirectory(prefix='dojo-hands-', dir='/tmp') as directory, \
            patch.object(owner_clock, 'datetime', ExerciseTime), \
            patch.object(router, 'generate_json', traced(router.generate_json)), \
            patch.object(router, 'generate_markdown', traced(router.generate_markdown)):
        root = Path(directory)
        db = root / 'owner.sqlite'
        users = V2UserStore(db)
        users.set_workspace_root(root / 'workspace')
        owner = users.onboard(display_name='Nora', users_root=root / 'users')
        users.set_timezone(daily.ZONE.key, owner.user_id)
        history = SQLiteConversationStore(db)
        day = datetime.now(daily.ZONE)
        def at(value):
            hour, minute = map(int, value.split(':'))
            return day.replace(hour=hour, minute=minute, second=0, microsecond=0)
        now = at(TIMES[case][0])
        clock.advance(now)
        for index, (source, text) in enumerate([
                ('desktop', 'My stretching routine is ten minutes long.'),
                ('telegram', plan), ('telegram', progress)]):
            history.record(owner_user_id=owner.user_id, role='user', content=text, source=source,
                           source_message_id=f'fixture:{index}', created_at=(now - timedelta(minutes=30-10*index)).isoformat())
        try:
            with daily._worker(root, router, clock, emit) as (client, queue):
                for phase, stamp, prompt in zip(('return', 'interruption', 'rest')[:len(updates)],
                                               TIMES[case], updates, strict=True):
                    clock.advance(at(stamp))
                    if case == 'correction' and phase == 'interruption':
                        for when, text in [('18:56', CORRECTION), ('18:57', 'La tintorería cierra a las 19:10.')]:
                            history.record(owner_user_id=owner.user_id, role='user', content=text, source='telegram',
                                           source_message_id=f'fixture:{when}', created_at=at(when).isoformat())
                            emit('history_update', local=at(when).isoformat(), text=text)
                    mid = client.request('experimental_owner_ingress', prompt=prompt)['message_id']
                    ingress = timing.elapsed()
                    emit('ingress', prompt=prompt, message_id=mid, local=at(stamp).isoformat())
                    status = _wait(client, mid, timeout)
                    emit('status', status=status)
                    daily._checkpoint(queue, mid, emit)
                    if status['status'] == 'ready':
                        daily._pickup(client, mid, emit)
                        visible = client.request('desktop_conversation_history', user=owner.user_id,
                            local_date=datetime.now(daily.ZONE).date().isoformat(), include_private_cards=True)
                        emit('history', replies=[{'id': row['id'], 'language': row.get('reply_language')}
                            for row in visible['messages'] if row['role'] == 'assistant'])
                    emit('effects', **daily._snapshot(queue))
                    if status['status'] != 'ready':
                        break
        except Exception as exc:
            emit('error', error=type(exc).__name__)
            raise
        finally:
            emit('summary', calls=len(usage), usage_missing=sum(not u for u in usage),
                 input_tokens=sum(u.get('input_tokens') or 0 for u in usage),
                 output_tokens=sum(u.get('output_tokens') or 0 for u in usage),
                 stored_replies=sum(e.role == 'assistant' for e in history.list_all(owner_user_id=owner.user_id)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('journal', type=Path)
    parser.add_argument('--case', required=True, choices=CASES)
    parser.add_argument('--model', required=True)
    parser.add_argument('--revision', required=True)
    args = parser.parse_args()
    router = build_inference_router_from_settings(InferenceSettingsRecord(model_id=args.model))
    with args.journal.open('x', encoding='utf-8') as journal:
        run(router, journal, case=args.case, revision=args.revision)


if __name__ == '__main__':
    main()
