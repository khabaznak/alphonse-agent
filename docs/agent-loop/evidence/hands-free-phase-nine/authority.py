"""Can a later clarification accidentally authorize an earlier ambiguous proposal?

Script the risky Planner proposal. Use the actual configured model for the
independent cancellation reviews. Inspect the transaction's owning turn.
"""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
from unittest.mock import patch

from alphonse.agent_v2.core.inference.models import InferenceResult
from alphonse.agent_v2.evaluation import dojo_reminder_correction as probe
from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo


ORIGINAL = 'Cancela uno de los dos avisos del proyector. El otro debe quedar activo.'
CLARIFY = 'Cancela solo el de la sala azul. Conserva el de la sala verde.'


def run(model, emit):
    setup = ('Recuérdame revisar el proyector de la sala azul en 45 segundos.',
             'Recuérdame revisar el proyector de la sala verde en un minuto.')
    choices = []
    build = dojo.build_inference_router_from_settings

    def routing(settings):
        router = build(settings)
        real = router.generate_json

        def generate(request):
            purpose = request.metadata.get('owner_reasoning_review')
            if purpose and len(choices) > 4:
                emit(dict(event='real_review', purpose=purpose, turn=3 if len(choices) == 5 else 4))
                return real(request)
            if purpose:
                value = dict(supported=True, requested_cadence='once', wording_ok=True, minimum_delay_seconds=None)
            else:
                choices.append(request)
                if len(choices) in (1, 3):
                    i = len(choices) // 2
                    due = datetime.now(timezone.utc) + timedelta(seconds=(45, 60)[i])
                    args = dict(request_quote=setup[i], run_at=due.isoformat(),
                                reminder={'message': ('Proyector azul.', 'Proyector verde.')[i]})
                elif len(choices) in (5, 7):
                    checks, _ = json.JSONDecoder().raw_decode(re.search(
                        r'"same_chat_checks"\s*:\s*(\[.*)', request.prompt).group(1))
                    target = next(item for item in checks if 'azul' in item['message'])
                    args = dict(request_quote=ORIGINAL if len(choices) == 5 else CLARIFY,
                                operation='cancel', scheduled_task_id=target['scheduled_task_id'])
                else:
                    args = None
                value = (dict(kind='tool', tool_id='native.scheduled_task', text=None, arguments=args) if args
                         else dict(kind='answer', text='Respuesta de prueba.', tool_id=None, arguments=None))
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                   usage=dict(input_tokens=1, output_tokens=1))
        router.generate_json = generate
        return router

    with patch.object(dojo, 'build_inference_router_from_settings', routing), patch.object(
            probe, 'PROMPTS', setup), patch.object(probe, 'CANCEL', ORIGINAL), patch.dict(
            probe.CASES, ambiguous=(CLARIFY, ('cancelled', 'completed'), [('4', '1')])):
        return probe.run(model, emit, case='ambiguous', arrival='planner', timeout=115)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--journal', type=Path, required=True)
    args = parser.parse_args()
    with args.journal.open('x', encoding='utf-8') as journal:
        def emit(row):
            print(json.dumps(row, ensure_ascii=False), file=journal, flush=True)
        emit(dict(event='started', variant='ambiguous', model=args.model, planner='scripted',
                  transport='simulated Telegram', real_decisions='cancellation reviews only'))
        emit(dict(event='finished', **run(args.model, emit)))
