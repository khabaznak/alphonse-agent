"""Live owner judgments with fictional Calendar data and no real Google connection."""
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

from alphonse.agent_v2.core.inference.models import ModelProfile
from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProvider
from alphonse.agent_v2.core.projects import ProjectStore
from test_owner_calendar import GOAL, TITLE, PAGE, Wire, connect_calendar, calendar_worker, worker_status
from test_owner_gmail import f

MODEL = 'gpt-6.1-terra'


def exercise(mode, language):
    started = time.monotonic()
    provider = OpenAICodexProvider()
    calls = []
    wire = Wire(PAGE)
    goal = GOAL if language == 'es' else (
        'What is on my Google Calendar on December 1, 2026? Use Mexico City time.')
    record = dict(mode=mode, model=MODEL, owner=goal, calls=calls)

    class Live:
        supports_image_input = True

        def generate_json(self, request):
            assert TITLE not in request.prompt
            call = {'purpose': request.metadata.get('owner_reasoning_review') or request.purpose.value}
            calls.append(call)
            result = provider.generate_json(replace(request, model_profile=ModelProfile('openai_codex', MODEL, 'dojo')))
            call.update(usage=result.usage, decision=result.json_value)
            return result

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        fixture = f.__wrapped__(root)
        if mode != 'fresh':
            connect_calendar(fixture)
        if mode == 'revoked':
            fixture.accounts.revoke_grant(fixture.owner, grant_id='grant', expected_revision=1)

        def configure(host):
            host.project_checks.projects = ProjectStore(fixture.store.db_path)

        with calendar_worker(fixture, root, wire, Live(), model=MODEL, socket=True,
                             configure_runtime=configure) as (_, _, history, client):
            mid = client.request('experimental_owner_ingress', prompt=goal)['message_id']
            status = worker_status(lambda: client.request(
                'experimental_owner_status', message_id=mid)['status'], timeout=180)
            record.update(status=status, reads=[method for method, _ in wire.calls])
            if status == 'ready':
                draft = client.request('experimental_owner_take_draft', message_id=mid)
                answer = draft['message']
                ack = client.request('experimental_owner_ack_draft', message_id=mid,
                                     acknowledgement_token=draft['acknowledgement_token'])
                card = json.dumps(draft.get('private_a2ui'), ensure_ascii=False)
                record.update(answer=answer, private=bool(draft.get('private_calendar')), ack=ack['status'],
                              card_has_title=TITLE in card, card_has_spanish_header='Agenda del' in card,
                              title_in_history=any(TITLE in e.content for e in history.list(owner_user_id='owner')))
    record.update(seconds=round(time.monotonic() - started, 3))
    return record


if __name__ == '__main__':
    with Path(sys.argv[1]).open('x') as output:
        for mode in ('fresh', 'granted', 'revoked'):
            result = exercise(mode, sys.argv[2])
            print(json.dumps(result, ensure_ascii=False), file=output, flush=True)
            print(mode, result['status'], len(result['calls']), result['reads'], flush=True)
