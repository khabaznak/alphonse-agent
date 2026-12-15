"""Opt-in autonomous version of the family file exercise. Docker only."""
import json
import os
import time
from dataclasses import replace

import pytest

from alphonse.agent_v2.core.inference.models import ModelProfile
from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProvider
from alphonse.agent_v2.core.tools.registry.native import bash
from alphonse.agent_v2.core.tools.registry.native.memory import SEARCH_MEMORY_TOOL_ID
from alphonse.agent_v2.daemon import _configure_trusted_local_bash
from alphonse.agent_v2.evaluation.dojo_bash import DojoBash
from test_dojo_conversation_coverage import socket_root  # noqa: F401
from test_dojo_local_work_recall import GOAL
from test_owner_calendar import calendar_worker, worker_status
from test_owner_gmail import f  # noqa: F401


@pytest.mark.skipif(not os.getenv('ALPHONSE_DOJO_PLANNER_MODEL'), reason='Live inference and local Dojo image required')
@pytest.mark.parametrize(('notes', 'unavailable'), [
    pytest.param(5, False, id='original'), pytest.param(43, False, id='paginated'),
    pytest.param(43, True, id='unavailable'),
])
def test_live_file_and_recall(f, socket_root, notes, unavailable, monkeypatch):
    model = os.environ['ALPHONSE_DOJO_PLANNER_MODEL']
    shell = DojoBash(image_id=os.environ['ALPHONSE_DOJO_IMAGE_ID'],
                     docker_socket=os.environ.get('ALPHONSE_DOJO_DOCKER_SOCKET', '/var/run/docker.sock'))
    provider = OpenAICodexProvider()
    started = time.monotonic()

    def emit(event, **data):
        print(json.dumps(dict(event=event, notes=notes, elapsed=round(time.monotonic() - started, 3), **data),
                         ensure_ascii=False), flush=True)

    class Live:
        supports_image_input = True

        def generate_json(self, request):
            phase = request.metadata.get('owner_reasoning_review') or (
                'study' if 'This decision is Study.' in request.prompt else 'planner')
            result = provider.generate_json(replace(request, model_profile=ModelProfile('openai_codex', model, 'dojo')))
            emit('decision', phase=phase, decision=result.json_value, usage=result.usage)
            return result

    # Exercise the owner adapter and receipts without ever granting a
    # model-composed command access to the user's host shell.
    def isolated_process(arguments, *, context, prepared):
        if prepared.values or set(arguments) - {'command', 'cwd', 'timeout_seconds'}:
            raise PermissionError('fixture_unsupported_binding')
        if arguments.get('cwd') not in (None, '', '.', '/workspace'):
            raise PermissionError('fixture_workspace_only')
        old_timeout = shell.timeout_seconds
        try:
            shell.timeout_seconds = min(old_timeout, arguments.get('timeout_seconds', old_timeout))
            result = shell.execute(arguments['command'], cancelled=context.cancellation_checker)
        finally:
            shell.timeout_seconds = old_timeout
        if result['truncated']:
            raise RuntimeError('fixture_output_truncated')
        return {'exit_code': result['exit_code'] if result['exit_code'] is not None else -1,
                'stdout': result['stdout'], 'stderr': result['stderr'],
                'cancelled': result['status'] == 'cancelled', 'timed_out': result['status'] == 'timeout'}

    temporary = os.getenv('ALPHONSE_DOJO_TEMPORARY_TOOL') == '1'
    monkeypatch.setattr(bash, '_execute_bash', isolated_process)

    def configure(runtime):
        runtime.core.tools.register(bash.build_bash_tool_definition())
        if temporary:
            runtime.processor.owner_read_candidate.enable_dojo_bash(shell)
        else:
            _configure_trusted_local_bash(runtime, enabled=True)
        if unavailable:
            # Simulate a provider unable to serve continuation pages. Other
            # queries and authorized reads of original messages remain open.
            registry = runtime.core.tools
            original = registry.get_definition(SEARCH_MEMORY_TOOL_ID)

            def search(arguments, *, context):
                if arguments.get('offset', 0) > 0:
                    emit('page_unavailable', arguments=arguments)
                    return {'status': 'unavailable'}
                return original.callable(arguments, context=context)

            registry.register(replace(original, callable=search))

    emit('start', goal=GOAL, model=model, image=shell.image_id, temporary_tool=temporary, continuation_outage=unavailable)
    with shell:
        with calendar_worker(f, socket_root, None, Live(), socket=True, configure_runtime=configure) as (
                daemon, _, conversation, client):
            for index in range(notes):
                conversation.record(owner_user_id='owner', role='user', content=f'Consulta de revisión, nota {index}.',
                                    source='desktop', source_message_id=f'visit-{index}')
            message = client.request('experimental_owner_ingress', prompt=GOAL)['message_id']
            status = worker_status(lambda: daemon.owner_message_status(message), timeout=270)
            if status == 'timeout':
                client.request('experimental_owner_stop_conversation', message_id=message)
            meta = daemon.runtime.question_store.load_task_checkpoint(message).metadata
            state = meta['single_loop_checkpoint']['state']
            for ref in state['evidence_sources']:
                row = meta['owner_read_observations'][ref]
                emit('observation', ref=ref, tool=row['tool_id'], arguments=row.get('arguments'), outcome=row.get('tool_outcome'),
                     window=row.get('conversation_window'), process=row.get('host_bash_observation') or row.get('dojo_bash_observation'))
            study = state.get('study_assessment') or {}
            assessment = study.get('assessment') or {}
            emit('terminal', status=status, blocker=state['blocker'],
                 refusals=list(state.get('action_rejections', {}).values()),
                 study_invalid=study.get('invalid_output'), assessment=assessment.get('status'),
                 criteria=[{key: criterion[key] for key in ('id', 'status', 'evidence_refs')}
                           for criterion in assessment.get('criteria', [])])
            check = shell.execute('ls -la /workspace && test -f /workspace/ficha.md && '
                                  'test ! -L /workspace/ficha.md && cat /workspace/ficha.md')
            emit('independent_check', result=check)
            if status == 'ready':
                draft = client.request('experimental_owner_take_draft', message_id=message)
                ack = client.request('experimental_owner_ack_draft', message_id=message,
                                     acknowledgement_token=draft['acknowledgement_token'])
                emit('desktop', reply=draft['message'], ack=ack['status'])
            if check['exit_code'] == 0 and not check['truncated']:
                # Retain a copy in the disposable fixture for post-restart inspection.
                saved = shell.execute('cat /workspace/ficha.md')
                assert saved['exit_code'] == 0 and not saved['truncated']
                (socket_root / 'ficha.md').write_text(saved['stdout'])
    emit('cleanup', verified=shell.cleanup_verified)
    assert shell.cleanup_verified and status == 'ready'
    with calendar_worker(f, socket_root, None, Live(), socket=True) as (_, _, _, client):
        history = client.request('desktop_conversation_history', user='owner')['messages']
        restored = [row['content'] for row in history if row['id'] == 'owner:' + message]
        emit('reload', replies=restored)
        assert ack['status'] == 'client_acknowledged' and restored == [draft['message']]
    assert check['exit_code'] == 0 and 'Consultas' in (socket_root / 'ficha.md').read_text()
