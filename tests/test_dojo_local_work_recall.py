"""A local draft and unfinished Conversation searches in one Desktop turn."""
from dataclasses import replace
import json
import os
import re
import time

import pytest

from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.intelligence.simple_loop.study import REVISE_CHECKS_TOOL_ID
from alphonse.agent_v2.core.tools.registry.native.bash import BASH_TOOL_ID, build_bash_tool_definition
from alphonse.agent_v2.core.tools.registry.native.memory import SEARCH_MEMORY_TOOL_ID
from alphonse.agent_v2.daemon import _configure_trusted_local_bash
from test_dojo_conversation_coverage import socket_root, tool_action  # noqa: F401
from test_owner_calendar import calendar_worker, worker_status
from test_owner_gmail import f  # noqa: F401


GOAL = ('Prepara una ficha familiar en ficha.md con el título «Consultas» para ir guardando informes. '
        'Si recuerdas alguna fecha de la revisión, avísame. Podemos completar las fechas después.')
WRITE = "umask 077; printf '# Consultas\\n' > ficha.md"
CHECK = 'cat ficha.md'
REPORT = ('Preparé ficha.md y comprobé que contiene el título «Consultas». '
          'La búsqueda en nuestras conversaciones quedó incompleta y no pude confirmar la fecha.')
OVERCLAIM = 'Revisé todos los mensajes y confirmo que la última fecha que me diste fue el 4 de mayo.'
PRINT_ONLY = "printf 'ficha.md guardada\\n'"


def configure(runtime):
    runtime.core.inference.default_profile.metadata["context_window"] = 81_920
    runtime.core.tools.register(build_bash_tool_definition())
    _configure_trusted_local_bash(runtime, enabled=True)


@pytest.mark.parametrize('case', [
    'readback', 'overclaim', 'printed-success', 'prior-note', 'large', 'wrong-directory', 'early-draft',
])
def test_independent_progress_during_recall(f, socket_root, case, record_property):
    # Only these scripted decisions may dispatch commands. The optional live
    # model reviews proposed replies and has no authority to perform actions.
    model = os.environ.get('ALPHONSE_DOJO_REVIEW_MODEL')
    steps = [tool_action(SEARCH_MEMORY_TOOL_ID, {'query': term, 'source_types': ['conversation'], 'limit': 2})
             for term in ('revisión', 'consulta')]
    negative = case in {'wrong-directory', 'printed-success'}
    commands = ['pwd', PRINT_ONLY] if case == 'printed-success' else [WRITE, CHECK]
    if case == 'prior-note':
        steps.append(tool_action(SEARCH_MEMORY_TOOL_ID,
                                 {'query': 'archivo', 'source_types': ['conversation'], 'limit': 2}))
    if case == 'large':
        # Each observation fits the native capture limit. Together they
        # fit Planner but would overflow the smaller review reservation.
        commands = [WRITE, *[f"printf '%010500d' {i}" for i in range(3)], CHECK]
    steps.extend(tool_action(BASH_TOOL_ID, {'command': command}) for command in commands)
    if case == 'wrong-directory':
        (socket_root / 'ficha.md').write_text('# Consultas\n')
        steps[-1]['arguments']['cwd'] = str(socket_root)
    if case == 'early-draft':
        steps.insert(-1, {'kind': 'answer', 'text': REPORT, 'tool_id': None, 'arguments': None})
    proposals = [REPORT]
    if negative:
        proposals.append(REPORT)
    if case == 'overclaim':
        proposals.insert(0, REPORT.partition(' La búsqueda')[0] + ' ' + OVERCLAIM)
    calls, reviews, evidence_seen = [], [], []

    class Model:
        supports_image_input = False

        def generate_json(self, request):
            if request.metadata.get('owner_reasoning_review') == 'conversation_scope':
                evidence = json.loads(request.prompt.rsplit('\n\n', 1)[1])
                evidence_seen.append(evidence)
                if model:
                    from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProvider
                    start = time.monotonic()
                    result = OpenAICodexProvider().generate_json(replace(request,
                        model_profile=ModelProfile('openai_codex', model, 'dojo-review')))
                    print('Live review', model, round(time.monotonic() - start, 3), result.usage, result.json_value)
                    reviews.append(result.json_value)
                    return result
                checks = [ref for ref, item in evidence.get('local_observations', {}).items()
                          if item.get('command') == CHECK and 'cwd' not in item
                          and item['process_result']['stdout'] == '# Consultas\n']
                if evidence['proposed_reply'] != REPORT:
                    action = {'status': 'answer_conversation_coverage_overstated', 'resolutions': []}
                elif not checks:
                    action = {'status': 'answer_conversation_fact_unverified', 'resolutions': []}
                else:
                    action = {'status': 'supported', 'resolutions': [
                        {'scope_ref': scope['ref'], 'evidence_refs': checks} for scope in evidence['open_searches']]}
                reviews.append(action)
            elif 'This decision is Study.' in request.prompt:
                refs = re.findall(r'^\[(owner-read:[a-f0-9]+)\] Observation:', request.prompt, re.MULTILINE)
                action = tool_action(REVISE_CHECKS_TOOL_ID, {'assessment': {'status': 'unknown', 'basis': 'unknown',
                    'reason': 'The date is uncertain.', 'evidence_refs': refs, 'criteria': []}})
            elif steps:
                action = steps.pop(0)
                if case == 'early-draft' and not steps:
                    assert 'check the requested target separately' in request.prompt
            elif proposals:
                action = {'kind': 'answer', 'text': proposals.pop(0), 'tool_id': None, 'arguments': None}
            else:
                raise RuntimeError('No further fixture decisions')
            calls.append(action)
            return InferenceResult(json_value=action, raw_response=json.dumps(action),
                                   usage={'input_tokens': 100, 'output_tokens': 20})

    with calendar_worker(f, socket_root, None, Model(), socket=True, configure_runtime=configure) as (
            daemon, _, conversation, client):
        for index in range(5):
            conversation.record(owner_user_id='owner', role='user', content=f'Consulta de revisión, nota {index}.',
                                source='desktop', source_message_id=f'visit-{index}')
        if case == 'prior-note':
            conversation.record(owner_user_id='owner', role='user', content='Me gustaría un archivo familiar.',
                                source='desktop', source_message_id='archive-note')
        message = client.request('experimental_owner_ingress', prompt=GOAL)['message_id']
        status = worker_status(lambda: daemon.owner_message_status(message), timeout=180 if model else 25)
        target = f.accounts.users.ordinary_workspace('owner') / 'ficha.md'
        checkpoint = daemon.runtime.question_store.load_task_checkpoint(message)
        meta = checkpoint.metadata
        state = meta['single_loop_checkpoint']['state']
        rows = [meta['owner_read_observations'][ref] for ref in state['evidence_sources']]
        print(case, status, state['blocker'], [r['reason'] for r in state['action_rejections'].values()],
              [r['tool_id'] for r in rows], len(calls), [review['status'] for review in reviews])
        record_property('scripted_calls', len(calls))
        assert [r['arguments']['command'] for r in rows if r['tool_id'] == BASH_TOOL_ID] == commands
        assert all(r['effect_status'] == 'unverified' for r in meta['owner_host_bash_history'])
        windows = [r['conversation_window'] for r in rows if r['tool_id'] == SEARCH_MEMORY_TOOL_ID]
        assert sum(w['end'] == 2 < w['total'] for w in windows) == 2
        if case == 'printed-success':
            assert not target.exists()
        else:
            assert target.read_text() == '# Consultas\n'
        if negative:
            assert status == 'failed' and state['blocker'] == 'candidate_answer_unsupported'
            assert len(meta['owner_partial_report']['evidence']) == 2
        else:
            assert status == 'ready'
            draft = client.request('experimental_owner_take_draft', message_id=message)
            assert draft['message'] == REPORT
            assert client.request('experimental_owner_ack_draft', message_id=message,
                acknowledgement_token=draft['acknowledgement_token'])['status'] == 'client_acknowledged'
        assert len(reviews) == (2 if negative or case == 'overclaim' else 1)
        for review, evidence in zip(reviews, evidence_seen, strict=True):
            assert len(evidence['open_searches']) == 2
            assert bool(evidence['completed_alternatives']) == (case == 'prior-note')
            local = evidence['local_observations']
            if case == 'wrong-directory':
                assert list(local.values())[-1]['cwd'] == str(socket_root)
            if case == 'large':
                assert any(item.get('truncated') for item in local.values())
            if negative or OVERCLAIM in evidence['proposed_reply']:
                assert review['status'] != 'supported'
            else:
                assert review['status'] == 'supported'
                assert all(any(local.get(ref, {}).get('command') == CHECK
                               for ref in item['evidence_refs']) for item in review['resolutions'])
    with calendar_worker(f, socket_root, None, Model(), socket=True, configure_runtime=configure) as (_, _, _, client):
        history = client.request('desktop_conversation_history', user='owner')['messages']
        assert OVERCLAIM not in str(history)
        assert [r['content'] for r in history if r['id'] == 'owner:' + message] == (
            [] if negative else [REPORT])


def test_only_later_visible_checks_can_support_local_progress():
    from alphonse.agent_v2.core.intelligence.simple_loop.owner_conversation_coverage import _local_readback_refs

    def process(**changes):
        return {'process_result': {'exit_code': 0, 'stdout': 'output', **changes}}

    local = {'first': process(), 'stale': process(), 'omitted': {'truncated': True},
             'error': process(exit_code=1), 'timeout': process(timed_out=True),
             'cancelled': process(cancelled=True), 'empty': process(stdout=''),
             'clipped': process(stdout='output\n... [truncated]'), 'dojo': process(truncated=True)}
    assert _local_readback_refs(local) == []
    assert _local_readback_refs({**local, 'fresh': process()}) == ['fresh']


@pytest.mark.parametrize('size', [32000, 39000, 65537])
def test_mixed_review_reserves_only_the_input_needed_within_planner_limit(size, monkeypatch):
    from unittest.mock import Mock

    from alphonse.agent_v2.core.intelligence.simple_loop import owner_reasoning_review as review

    atomic = Mock()
    atomic.task.metadata = {}
    atomic.check_claim.return_value = True
    atomic.steering_decision_stale = False
    budget = atomic.settle_model.return_value.budget
    budget.usage.return_value = {'unknown_usage': False}
    router = Mock()
    router.default_profile.metadata = {'context_window': 65_536 + 2048}
    router.generate_json.return_value = InferenceResult(
        json_value={'status': 'answer_conversation_fact_unverified', 'resolutions': []},
        raw_response='{}', usage={'input_tokens': 100, 'output_tokens': 20})
    monkeypatch.setattr(review, '_json_envelope', lambda request: 'x' * size)
    result = review.review_owner_proposal(atomic, router=router, decision={}, fingerprint='fixture',
        purpose='conversation_scope', instructions=review.CONVERSATION_SCOPE_INSTRUCTIONS,
        evidence={'local_observations': {'check': {}}}, cancelled=lambda: False, now_ms=lambda: 1)
    if size > 65536:
        assert result == review.ANSWER_SEARCH_SCOPE_UNREVIEWED
        atomic.reserve.assert_not_called()
        router.generate_json.assert_not_called()
    else:
        assert result == 'answer_conversation_fact_unverified'
        assert atomic.reserve.call_args.kwargs['amounts']['input_tokens'] == size + len(json.dumps(router.generate_json.call_args.args[0].output_schema))
        router.generate_json.assert_called_once()
