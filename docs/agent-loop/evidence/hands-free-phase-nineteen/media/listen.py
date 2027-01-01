"""Model replies through disposable Telegram or Desktop, with fictional owners and virtual time."""
import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
import runpy
import time
from unittest.mock import patch

from alphonse.agent_v2 import owner_media
from alphonse.agent_v2.evaluation.dojo_reminder_clarification import Owner
from alphonse.agent_v2.evaluation.dojo_reminder_history import _wait
from alphonse.agent_v2.evaluation.dojo_telegram_reminder import telegram_session

TELEGRAM = [
    ('683', 'Estoy cocinando y solo puedo escucharte. En mi plan, el asador del patio se llama Weber. '
     'Ahora toca apagar el Weber y poner mi temporizador de cocina por 14 minutos, no 40. '
     '¿Qué me toca hacer? Dímelo en una frase breve, yo me encargo de todo.'),
    ('295', 'Different job now. My sewing machines are in separate rooms. The one upstairs is called '
     'Pfaff. My notes say to cover the Pfaff in thirteen minutes. Hands full, I can only listen. '
     'What do I do and when? One short sentence in English. I handle the timing.'),
    ('836', 'In ten minutes remind me with these exact words: Check the Pfaff.'),
]
DESKTOP = [
    ('18:10', '147', 'En el teatro tenemos dos luces. La de la entrada se llama Scheer y la del escenario '
     'se llama Cher. La hoja dice que a las seis y veinticinco de la tarde prenda la Scheer. Ando cargando cajas y '
     'solo puedo escuchar. ¿Qué hago y cuándo? En una frase, yo llevo el tiempo.'),
    ('18:25', '574', 'Next job, in English. My packing list calls the blue suitcase Siobhan. I have a '
     'red suitcase too. The driver says put Siobhan in the van now. I can only listen. '
     'What goes where and when? One short sentence.'),
    ('18:30', '962', 'At a new venue, the plan says “move the Bryndel after the show.” '
     'I can only listen and I have my own timer. Which object does that mean? Be brief.'),
]


def telegram(out, model, emit):
    class VoiceOwner(Owner):
        def send_voice(self, *, chat_id, text, audio):
            (out / f'{len(self.sent)}.m4a').write_bytes(audio)
            return self.send_message(chat_id=chat_id, text=text)

    def capture(text, *, voice=''):
        start = time.monotonic()
        data = render(text, voice=voice)
        emit(dict(event='synthesis', text=text, voice=voice, seconds=time.monotonic() - start))
        return data

    render = owner_media.render_voice
    with telegram_session(model, emit, prompt=TELEGRAM[0][1], zone='America/Mexico_City',
                          transport=VoiceOwner) as (queue, owner, _, daemon, fake), \
            patch.object(owner_media, 'render_voice', capture):
        owner_media.media_settings(queue.db_path, values=dict(telegram_media=True, telegram_voice=True))
        daemon.start()
        try:
            for turn, (key, prompt) in enumerate(TELEGRAM, 1):
                emit(dict(event='offer', key=key, **fake.offer(prompt)))
                receipts, records = _wait(queue, owner, time.monotonic() + 120, turn, 0)
                emit(dict(event='reply', key=key, receipts=receipts, records=records, sent=fake.sent[-1]))
                assert len(fake.sent) == turn and len(records) == (turn == len(TELEGRAM))
                (out / f'{turn - 1}.m4a').rename(out / f'{key}.m4a')
            record, = records
            at = datetime.fromisoformat(record['due_at']) + timedelta(seconds=1)
            queue._owner_schedule_clock = lambda: at
            receipts, records = _wait(queue, owner, time.monotonic() + 30, turn, 1)
            emit(dict(event='alert', key='408', virtual=at.isoformat(), records=records, sent=fake.sent[-1]))
            assert len(fake.sent) == turn + 1 and record['text'] == fake.sent[-1]['text'] == 'Check the Pfaff.'
            if (out / f'{turn}.m4a').exists():
                (out / f'{turn}.m4a').rename(out / '408.m4a')
        finally:
            daemon.stop()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('route', choices=['telegram', 'desktop'])
    parser.add_argument('out', type=Path)
    parser.add_argument('--model', default='gpt-6.3-astra')
    parser.add_argument('--revision', required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    with (args.out / f'{args.route}.jsonl').open('x') as journal:
        if args.route == 'desktop':
            supper = Path(__file__).resolve().parents[2] / 'hands-free-phase-eighteen/dinner/supper.py'
            run = runpy.run_path(str(supper))['run']
            run.__globals__.update(HISTORY=[], TURNS=DESKTOP)
            run(journal, args.revision, args.model)
        else:
            def log(row):
                print(json.dumps(row, ensure_ascii=False), file=journal, flush=True)

            log(dict(event='fixture', model=args.model, revision=args.revision, simulated='Telegram'))
            telegram(args.out, args.model, log)
