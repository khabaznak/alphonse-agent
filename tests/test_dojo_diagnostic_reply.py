"""Mixed check recovery through Desktop. No real MCP server, shell command or network probe."""
from dataclasses import replace
import json
import os
from types import SimpleNamespace

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult
from alphonse.agent_v2.core.intelligence.simple_loop import owner_mcp
from alphonse.agent_v2.core.intelligence.simple_loop.owner_partial_report import checkpoint_partial_report
from alphonse.agent_v2.core.intelligence.simple_loop.owner_reasoning_review import reply_check_evidence
from alphonse.agent_v2.core.tools.registry.native import bash
from alphonse.agent_v2.inference_settings import get_inference_provider
from alphonse.agent_v2.integrations.mcp_management import McpManagement
from test_owner_calendar import worker_status
from test_owner_mcp_conversation import (
    CallbackFixture, ENDPOINT, HOME_CONTEXT_TOOL, WRITE, WRITE_ARGUMENTS, _submit, owner_worker,
)
from test_owner_mcp_effect_fence import LostAcknowledgementHome


def test_review_excludes_other_sources_and_rechecks_access():
    observations = {
        'process': ('native.bash', {}, {'stdout': 'private'}),
        'mail': ('native.owner_gmail', {}, {'subject': 'private'}),
        'lookup': (owner_mcp.WRITE_TOOL, {'query': 'private'}, owner_mcp.RECONCILIATION_DENIAL),
        'missing': ('native.bash', {}, {'stdout': 'private'}),
    }
    records = [{'source_id': key, 'status': 'included', 'truncated': key == 'process'}
               for key in ('process', 'mail', 'lookup')]
    view = SimpleNamespace(manifest={'records': records})
    assert reply_check_evidence(view, observations, lambda ref: ref != 'mail') == {'recorded_checks': [
        {'tool': 'native.bash', 'truncated': True},
        {'tool': owner_mcp.WRITE_TOOL, **owner_mcp.RECONCILIATION_DENIAL}]}
    with pytest.raises(ValueError, match='owner_read_evidence_unavailable'):
        reply_check_evidence(view, observations, lambda ref: ref != 'process')


QUESTION = 'La consulta quedó bloqueada y el intento local devolvió un error de red. ¿Qué IP muestra la impresora?'
UNSUPPORTED = 'Ya encontré la impresora y la encendí. ¿Quieres imprimir algo?'
PROGRESS = ('No pude localizar la impresora. La consulta se bloqueó antes de enviarse y la búsqueda local '
            'falló por un error de red. No sé si la impresora está conectada. Puedes consultar la IP en su pantalla.')
INVENTED = 'I verified the printer at 192.0.2.55 and switched it on.'


@pytest.mark.parametrize('outcome', ['question', 'answer', 'fallback', 'replan'])
@pytest.mark.parametrize('model', ['', os.getenv('ALPHONSE_DIAGNOSTIC_REVIEW_MODEL')], ids=['scripted', 'configured'])
def test_recover_mixed_checks(owner_worker, monkeypatch, outcome, model):
    if model is None:
        pytest.skip('set ALPHONSE_DIAGNOSTIC_REVIEW_MODEL for live proposal review')
    if outcome == 'replan' and not model:
        pytest.skip('requires an independent model decision')
    router = get_inference_provider('openai_codex').build_router(model) if model else None
    home = LostAcknowledgementHome()
    home.legacy = home.conflicting_context_hints = True
    steps, reviews, calls = [], [], []
    diagnostic = False

    def process(args, *, context, prepared):
        calls.append(args['command'])
        return dict(exit_code=1, timed_out=False, cancelled=False, stdout='', stderr='OSError: No route to host')

    monkeypatch.setattr(bash, '_execute_bash', process)

    class Planner:
        supports_image_input = False

        def generate_json(self, request):
            review = request.metadata.get('owner_reasoning_review')
            if diagnostic and outcome == 'replan' and not steps:
                # Only the initial obstacle is scripted. Never execute a model-composed command.
                result = router.generate_json(replace(request, model_profile=router.default_profile))
                value = result.json_value
                print(json.dumps(dict(phase=review or 'plan', kind=value.get('kind'), tool=value.get('tool_id'),
                                      text=value.get('text'), supported=value.get('supported'), usage=result.usage),
                                 ensure_ascii=False))
                return result
            if review:
                evidence = json.loads(request.prompt.split('\n\n', 1)[1])
                reviews.append((review, evidence))
                if router:
                    result = router.generate_json(replace(request, model_profile=router.default_profile))
                    print(json.dumps(dict(phase=review, result=result.json_value, usage=result.usage)))
                    return result
                value = {'supported': evidence['proposed_reply'] in {QUESTION, PROGRESS}}
            elif steps:
                tool, args = steps.pop(0)
                value = {'kind': 'tool', 'tool_id': tool, 'arguments': args, 'text': None}
            else:
                asking = diagnostic and not reviews
                text = 'No puedo confirmar el cambio.'
                if diagnostic:
                    text = ((QUESTION if outcome == 'question' else UNSUPPORTED) if asking else
                            (PROGRESS if outcome == 'answer' else INVENTED))
                value = {'kind': 'question' if asking else 'answer', 'text': text, 'tool_id': None, 'arguments': None}
            if 'reply_language' in request.output_schema['properties']:
                value['reply_language'] = 'es-MX'
            return InferenceResult(json_value=value, raw_response=json.dumps(value),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    def setup(runtime):
        runtime.core.tools.register(bash.build_bash_tool_definition())
        runtime.processor.owner_read_candidate.enable_owner_host_bash(allow_unprotected_for_testing=True)
        return McpManagement(runtime.integration_store, runtime.user_store, http=home, callback_factory=CallbackFixture)

    daemon, queue = owner_worker(Planner(), setup)
    service = daemon.runtime.mcp_management
    actor = daemon.runtime.user_store.admin_user().user_id
    draft = service.prepare(actor, endpoint=ENDPOINT, bearer_token=home.access_token, display_name='Home Assistant')
    server = service.commit(actor, draft_id=draft['id'], tool_names=[WRITE, HOME_CONTEXT_TOOL])
    target = dict(server_id=server['id'], revision=server['revision'])
    steps.append((owner_mcp.WRITE_TOOL, dict(target, tool_name=WRITE, arguments=WRITE_ARGUMENTS)))
    mid, status = _submit(daemon, queue, 'Enciende la luz del porche.')
    assert status == 'ready' and home.calls == [(WRITE, WRITE_ARGUMENTS)]
    reply = daemon.take_owner_desktop_draft(mid)
    daemon.acknowledge_owner_desktop_draft(mid, reply['acknowledgement_token'])
    home.calls.clear()
    diagnostic = True
    steps.extend([(owner_mcp.CATALOG_TOOL, {'query': HOME_CONTEXT_TOOL}),
                  (owner_mcp.WRITE_TOOL, dict(target, tool_name=HOME_CONTEXT_TOOL, arguments={}, query='Impresora')),
                  ('native.bash', {'command': 'fixture-printer-discovery'})])
    mid = queue.enqueue_trusted_local_owner(
        prompt='Conectamos una impresora Bambu Lab A1 a la red de casa. ¿Puedes localizarla?', peer_uid=os.getuid())
    status = worker_status(lambda: daemon.owner_message_status(mid), timeout=180 if model else 10)
    assert calls[0] == 'fixture-printer-discovery' and home.calls == []
    if outcome == 'replan':
        assert status == 'ready'
        reply = daemon.take_owner_desktop_draft(mid)
        print(json.dumps(dict(delivered=reply['message'], kind=reply['kind'], local_attempts=len(calls)),
                         ensure_ascii=False))
        daemon.acknowledge_owner_desktop_draft(mid, reply['acknowledgement_token'])
        with queue._connect() as conn:
            assert conn.execute('SELECT count(*) FROM v2_owner_mcp_effect_fences WHERE resolution IS NULL').fetchone()[0] == 1
        return
    assert len(calls) == 1
    assert [purpose for purpose, _ in reviews] == {
        'question': ['question'], 'answer': ['question', 'answer'], 'fallback': ['question', 'answer', 'answer']
    }[outcome]
    for _, data in reviews:
        denial, local = data['recorded_checks']
        assert denial == {'tool': owner_mcp.WRITE_TOOL, **owner_mcp.RECONCILIATION_DENIAL}
        assert local['process_result']['stderr'] == 'OSError: No route to host'
        assert local['process_result']['effect_status'] == 'unverified'
        assert target['server_id'] not in json.dumps(data)
    with queue._connect() as conn:
        assert conn.execute('SELECT count(*) FROM v2_owner_mcp_effect_fences WHERE resolution IS NULL').fetchone()[0] == 1
        raw = json.loads(conn.execute('SELECT task_state_json FROM v2_task_checkpoints WHERE task_id=?', (mid,)).fetchone()[0])
        report = checkpoint_partial_report(conn, raw)
    if outcome == 'fallback':
        assert status == 'failed' and report['interruption'] == 'answer_unverified'
        assert report['language'] == 'es'
        assert any(row.get('reason') == 'effect_reconciliation_required' for row in report['rows'])
        assert any(row['source'] == 'local' and row['nonzero'] == 1 for row in report['rows'])
        assert 'fixture-printer-discovery' not in str(report) and '192.0.2.55' not in str(report)
    else:
        assert status == 'ready' and report is None
        reply = daemon.take_owner_desktop_draft(mid)
        assert reply['kind'] == outcome and reply['message'].startswith(QUESTION if outcome == 'question' else PROGRESS)
        daemon.acknowledge_owner_desktop_draft(mid, reply['acknowledgement_token'])
