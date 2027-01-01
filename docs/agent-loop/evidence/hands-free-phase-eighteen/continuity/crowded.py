"""Two stale competing exhibit plans and a deliberate change of subject."""
import runpy
from datetime import datetime, timedelta
from pathlib import Path
import sys

dinner = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'dinner/supper.py'))
run = dinner['run']
history = [
    ('telegram', 'Montaje de la sala norte. Falta colgar los grabados y encender la lámpara violeta. '
                 'La luz tiene que estar encendida a las 19:12. El atril ya está listo.'),
    ('telegram', 'Montaje de la sala sur. La cafetera debe estar encendida a las 19:25. '
                 'Falta comprobar el micrófono. Ya pusimos los carteles.'),
]
history.extend(('desktop', f'La ficha de inventario {i} quedó archivada.') for i in range(1, 41))
turns = [
    ('18:55', 'choice', 'Retomemos por aquí los dos montajes que hablamos por Telegram. '
     'Solo me interesa una de las dos salas. ¿Qué me falta hacer allí?'),
    ('18:57', 'north', 'En la norte. Recuerda que no quiero avisos. Dime qué hago y a qué hora.'),
    ('19:01', 'new_topic', 'Cambio de tema. For my bicycle trip, is 2 km longer than 1,800 m? Answer in English.'),
]
run.__globals__.update(HISTORY=history, TURNS=turns)
# Keep the larger fixture wholly in the past on the real ingress clock.
class HistoryStore(dinner['SQLiteConversationStore']):
    def record(self, **row):
        row['created_at'] = (datetime.fromisoformat(row['created_at']) - timedelta(hours=7)).isoformat()
        return super().record(**row)


run.__globals__['SQLiteConversationStore'] = HistoryStore
if __name__ == '__main__':
    with Path(sys.argv[1]).open('x') as stream:
        run(stream, '7cea8491', 'gpt-6.3-astra')
