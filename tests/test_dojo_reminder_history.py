"""Exercise the reminder history runner with scripted decisions and a real daemon."""
from datetime import datetime, timedelta, timezone
import json

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProviderConfig
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.evaluation import dojo_reminder_history as history
from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo


@pytest.mark.parametrize('case', history.CASES)
def test_history_after_a_later_alert_or_coincident_sends(monkeypatch, case):
    events = []
    deadlines = []
    id_feedback = []
    clock = case in ('delayed', 'legacy')
    same = case in ('simultaneous', 'shifted', *history.ID_CASES)

    class Provider:
        config = OpenAICodexProviderConfig()
        supports_image_input = False

        def generate_json(self, request):
            if request.metadata.get('owner_reasoning_review'):
                value = dict(supported=True, requested_cadence='once', wording_ok=True, minimum_delay_seconds=None)
            else:
                offers = [e['text'] for e in events if e['event'] == 'offer']
                if case in history.ID_CASES and len(offers) >= 3:
                    id_feedback.append('due-time lookup cannot match a Telegram ID' in request.prompt)
                if len(offers) <= (1 if clock else 2) and len(deadlines) < len(offers):
                    due = deadlines[0] if same and deadlines else datetime.now(timezone.utc) + timedelta(
                        seconds=4 if same else 2)
                    deadlines.append(due)
                    args = dict(request_quote=offers[-1], run_at=due.isoformat(),
                                reminder={'message': ('Azul', 'Verde')[len(offers)-1]})
                    value = dict(kind='tool', tool_id='native.scheduled_task', text=None, arguments=args)
                elif (case in history.ID_CASES and len(offers) >= 3
                      and sum(e['event'] == 'projection' for e in events) == 1 + 2 * (len(offers) - 3)):
                    probe = [e for e in events if e['event'] == 'receipt_probe'][-1]
                    value = dict(kind='tool', tool_id='native.owner_schedules', text=None,
                                 arguments={'receipt_ids': probe['requested'], 'subjects': ['azul', 'verde']})
                elif (case == 'omitted' and len(offers) == 3
                      and sum(e['event'] == 'projection' for e in events) == 1):
                    value = dict(kind='tool', tool_id='native.owner_schedules', text=None,
                                 arguments={'receipt_due_at': deadlines[0].isoformat()})
                else:
                    value = dict(kind='answer', text='Respuesta de prueba.', tool_id=None, arguments=None)
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                   usage=dict(input_tokens=1, output_tokens=1))

    router = InferenceRouter(provider=Provider(), default_profile=ModelProfile('test', 'fixture', 'offline'))
    monkeypatch.setattr(dojo, 'build_inference_router_from_settings', lambda _: router)
    result = history.run('offline', events.append, case=case, timeout=14)
    assert result['matching_effects'] and result['all_replies_finalized']
    if clock:
        receipt, = [e for e in events if e['event'] == 'receipt_clock']
        assert (receipt['acceptance_observed_at'] is None) == (case == 'legacy')
        assert len(result['receipts']) == 2
    else:
        assert (deadlines[0] == deadlines[1]) == same
        assert bool(result['records'][1]['receipt']) == (case not in ('simultaneous', 'shifted', 'missing_id'))
        assert len(result['receipts']) == (4 if case == 'corrected_id' else 3)
        assert any(e['event'] == 'receipt_limit' for e in events) == (case in ('omitted', 'shifted'))
    projections = [e for e in events if e['event'] == 'projection']
    if case == 'omitted':
        assert len(projections) == 2
        assert not projections[0]['earlier_accepted_due_local']
        assert projections[1]['earlier_accepted_due_local']
    elif same:
        assert not projections[0]['accepted_due_local']
        assert projections[0]['ambiguous_receipt_time'] or projections[0]['accepted_window_incomplete']
        if case in history.ID_CASES:
            probes = [e for e in events if e['event'] == 'receipt_probe']
            # The model sees the limitation after each completed lookup.
            # A fresh correction should start without stale lookup guidance.
            assert id_feedback == [False, True] * len(probes)
            probe = probes[-1]
            original, = [e['records'] for e in events if e['event'] == 'before_question']
            assert probe['requested'] == [r['receipt'] for r in reversed(original)]
            if case == 'corrected_id':
                assert len(probes) == 2 and probes[0]['requested'][0] not in probe['requested']
                assert len(projections) == 4 and projections[3]['verification']
            else:
                assert len(projections) == 2
            assert projections[1]['verification']
            if case == 'swapped':
                assert probe['requested'] == [r['receipt'] for r in result['records']]
    elif clock:
        assert projections[0]['acceptance_observed_local'] == (case == 'delayed')
