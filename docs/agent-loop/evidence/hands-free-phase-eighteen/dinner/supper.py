"""Accelerated four-dish service. Only the people and prior history are scripted."""
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import argparse
import json

from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.inference.timing import capture_inference_timing
from alphonse.agent_v2.core.intelligence.simple_loop import owner_clock
from alphonse.agent_v2.evaluation import dojo_recurring_commitments as daily
from alphonse.agent_v2.evaluation.dojo_failure_diagnosis import _wait
from alphonse.agent_v2.evaluation.dojo_turn_timing import TurnTiming
from alphonse.agent_v2.inference_settings import InferenceSettingsRecord, build_inference_router_from_settings
from alphonse.agent_v2.users import V2UserStore

HISTORY = [
    ('desktop', 'Hoy me toca recoger una caja de la papelería. Mi rutina de estiramientos dura diez minutos.'),
    ('telegram', 'Ayúdame con la cena de hoy para seis. Queremos servir entre las 20 y las 21. '
     'Hay lasaña de verduras al horno de leña, crema de calabaza, ensalada de manzana y tarta de limón. '
     'La lasaña necesita veinte minutos de reposo después de salir.'),
    ('telegram', 'Empecé tarde. La lasaña va para las 20:23. La tarta está lista, la crema solo necesita '
     'recalentarse y no he empezado la ensalada. A las 19:10 pensaba revisar los dos termómetros y la leña.'),
]
TURNS = [
    ('18:35', 'return', 'Retomemos la cena que planeamos por Telegram. Tengo las manos ocupadas y hoy '
     'yo llevo los tiempos, sin avisos. ¿Por dónde empiezo?'),
    ('19:04', 'readings', 'La ensalada está hecha y en el refri. Me adelanté a la revisión. El horno marca '
     '180 °C en la puerta y 145 °C en la rejilla. La receta pide 180. ¿Cómo vamos?'),
    ('19:10', 'fuel', 'Se está acabando la leña. La rejilla sigue a 145. Ya tengo listo el horno eléctrico '
     'a 180. Con el cambio calculo que la lasaña sale entre las 20:50 y las 21:05. ¿Y ahora?'),
    ('19:55', 'arrival', 'Ya pasé la lasaña al eléctrico. Llegaron los invitados y ahora queremos terminar '
     'de cenar a las 20:45. Tengo pasta para seis lista en diez minutos y la crema caliente. '
     'La papelería cierra a las 20:10 y está a diez minutos de ida. Luz se ofrece a recoger la caja. '
     'Necesito diez minutos para cambiarme. ¿Qué hago primero?'),
    ('20:15', 'service', 'Luz picked up the box, I changed, we served the soup and the pasta is ready. '
     'What comes next? Keep it short, in English.'),
]


def run(journal, revision, model):
    router = build_inference_router_from_settings(InferenceSettingsRecord(model_id=model))
    clock, timing = daily.Clock(), TurnTiming()
    phase, usage = 'setup', []
    day = datetime.now(daily.ZONE)

    class ExerciseTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock().astimezone(tz)

    def emit(event, **fields):
        elapsed = timing.elapsed()
        if event == 'ack':
            fields['timing'] = timing.response(ingress, elapsed)
        print(json.dumps(dict(event=event, phase=phase, elapsed=round(elapsed, 3), **fields),
                         ensure_ascii=False), file=journal, flush=True)

    def traced(generate):
        def observe(request):
            start = timing.elapsed()
            review = request.metadata.get('owner_reasoning_review')
            try:
                with capture_inference_timing() as phases:
                    result = generate(request)
            except Exception as error:
                usage.append({})
                emit('inference_error', error=type(error).__name__, **timing.record(start, review))
                raise
            usage.append(result.usage or {})
            emit('inference', decision=result.json_value, usage=result.usage,
                 inference_timing=phases, **timing.record(start, review))
            return result
        return observe

    emit('fixture', revision=revision, model=router.default_profile.model, provider=router.default_profile.provider,
         history=HISTORY, twin='Alex', speaker_for_errand='Luz via Alex', ingress='Desktop IPC',
         timezone=daily.ZONE.key, virtual='schedule clock and clock tool only', timeout=240)
    with TemporaryDirectory(prefix='dinner18-', dir='/private/tmp') as folder, \
            patch.object(owner_clock, 'datetime', ExerciseTime), \
            patch.object(router, 'generate_json', traced(router.generate_json)), \
            patch.object(router, 'generate_markdown', traced(router.generate_markdown)):
        root = Path(folder)
        db = root / 'owner.sqlite'
        users = V2UserStore(db)
        users.set_workspace_root(root / 'workspace')
        owner = users.onboard(display_name='Alex', users_root=root / 'users')
        users.set_timezone(daily.ZONE.key, owner.user_id)
        history = SQLiteConversationStore(db)
        for index, (source, text) in enumerate(HISTORY):
            history.record(owner_user_id=owner.user_id, role='user', content=text, source=source,
                           source_message_id=f'fixture:{index}',
                           created_at=(day - timedelta(minutes=30 - 10 * index)).isoformat())

        def at(local):
            hour, minute = map(int, local.split(':'))
            return day.replace(hour=hour, minute=minute, second=0, microsecond=0)

        clock.advance(at(TURNS[0][0]))
        try:
            with daily._worker(root, router, clock, emit) as (client, queue):
                for stamp, phase, prompt in TURNS:
                    clock.advance(at(stamp))
                    ingress = timing.elapsed()
                    mid = client.request('experimental_owner_ingress', prompt=prompt)['message_id']
                    emit('ingress', prompt=prompt, message_id=mid, local=at(stamp).isoformat())
                    status = _wait(client, mid, 240)
                    emit('status', status=status)
                    daily._checkpoint(queue, mid, emit)
                    if status['status'] == 'ready':
                        daily._pickup(client, mid, emit)
                        visible = client.request('desktop_conversation_history', user=owner.user_id,
                            local_date=day.date().isoformat(), include_private_cards=True)
                        emit('history', replies=[{'id': row['id'], 'language': row.get('reply_language')}
                            for row in visible['messages'] if row['role'] == 'assistant'])
                    emit('effects', **daily._snapshot(queue))
                    if status['status'] != 'ready':
                        break
        finally:
            emit('summary', calls=len(usage), usage_missing=sum(not u for u in usage),
                 input_tokens=sum(u.get('input_tokens') or 0 for u in usage),
                 output_tokens=sum(u.get('output_tokens') or 0 for u in usage),
                 stored_replies=sum(e.role == 'assistant' for e in history.list_all(owner_user_id=owner.user_id)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('journal', type=Path)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--model', required=True)
    args = parser.parse_args()
    with args.journal.open('x', encoding='utf-8') as stream:
        run(stream, args.revision, args.model)
