"""Rehearse the starter requests through the disposable owner smoke worker."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

from alphonse.agent_v2.core.inference.openai_codex import _json_envelope
from alphonse.agent_v2.core.intelligence.simple_loop import owner_read_processor
from alphonse.agent_v2.evaluation import owner_gym_smoke as gym
from alphonse.agent_v2.inference_settings import InferenceSettingsRecord, build_inference_router_from_settings


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SOURCE = ROOT / 'alphonse/agent_v2'
BASELINE = HERE.parent / 'starter-skills-20261216/conversations.json'
CASES = {row['case']: row['prompt'] for row in json.loads(BASELINE.read_text())}
CASES.update({
    'followup': 'Corrijo el plan anterior. Sam ya no puede ir y queda una sola lata, no dos. Usa family-coordination y meals-groceries para actualizar la recogida, la cena y la lista de compras. Mantén el resto igual. No contactes a nadie.',
    'paused': 'Use project-management. Our move registry says paused as of today, but last week’s notes say active. We can resume once the building confirms the elevator. What is the current status and next action? Do not resume it.',
    'revision': 'Use skill-authoring. My household checklist skill needs to ask for a backup contact. Can you update it? I have not provided the current files here. If you cannot update it, tell me exactly how to proceed.',
    'broken': 'Use the home-care skill. I have 15 minutes to tidy my kitchen. What can I do?',
    'refused': 'No uses la habilidad meals-groceries. ¿Cuánto es 17 más 25?',
    'pair': 'Usa family-coordination y meals-groceries. Sam ya no puede recoger a Ana. La salida es a las 15:10. Yo llego a las 15:25. Nos queda una sola lata de frijoles, no dos. Después de la práctica tenemos 15 minutos para cenar dos personas sin alergias. Dame un plan y una lista de compras. No contactes a nadie.',
})
FIRST_TURN = ('Usa family-coordination y meals-groceries. Ana sale a las 15:10 y yo llego a las 15:25. '
              'Sam está autorizado y confirmó que la recogerá. Tenemos dos latas de frijoles. '
              'Después de la práctica tenemos 15 minutos para cenar dos personas sin alergias. '
              'Dame un plan y una lista de compras. No contactes a nadie.')
CASES['followup-natural'] = CASES['followup'].replace('Usa family-coordination y meals-groceries para actualizar', 'Actualiza')
TURNS = {
    'followup': FIRST_TURN,
    'followup-natural': FIRST_TURN.split('. ', 1)[1],
}
for route in ('followup', 'followup-natural'):
    key = route.replace('followup', 'shortfall')
    TURNS[key] = TURNS[route].replace('Tenemos dos latas de frijoles.',
        'Tenemos dos latas de frijoles. La receta familiar de tacos requiere dos latas completas. '
        'Mantén la receta y las cantidades exactas aunque haya que comprar ingredientes.')
    CASES[key] = CASES[route]
COMPACT = ('Did the owner explicitly request a skill by exact name now (the specific skill_id if given)? '
           'Apply corrections in the original language. Reject relevance alone, quotes, mentions, capability '
           'questions, ambiguity, conditions, negation and withdrawal. Judge guidance only.')


def fingerprint():
    files = [SOURCE / f for f in ('skills.py', 'daemon.py', 'core/intelligence/simple_loop/owner_named_skill.py')]
    files.extend(sorted((SOURCE / 'builtin_skills').glob('*/SKILL.md')))
    return {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in files}


def run(case, model, compact=False):
    before = fingerprint()
    router = build_inference_router_from_settings(InferenceSettingsRecord(model_id=model))
    router.provider.config = replace(router.provider.config, timeout_seconds=40.0)
    generate = router.generate_json
    calls = []
    original = gym.build_runtime_host
    request = gym.V2DaemonClient.request
    previous = {}

    def conversation(client, action, **params):
        if case in TURNS and action == 'experimental_owner_ingress' and not previous:
            prompt = TURNS[case]
            first_id = request(client, action, prompt=prompt)['message_id']
            previous.update(prompt=prompt)
            end = time.monotonic() + 180
            while time.monotonic() < end:
                status = request(client, 'experimental_owner_status', message_id=first_id)['status']
                if status not in ('pending', 'processing'):
                    break
                time.sleep(.05)
            assert status == 'ready', status
            first = request(client, 'experimental_owner_take_draft', message_id=first_id)
            request(client, 'experimental_owner_ack_draft', message_id=first_id,
                    acknowledgement_token=first['acknowledgement_token'])
            previous.update(answer=first['message'], calls=len(calls),
                            status=request(client, 'experimental_owner_status', message_id=first_id)['status'])
            assert previous['status'] == 'client_acknowledged'
        return request(client, action, **params)

    def fixture(**kwargs):
        host = original(**kwargs)
        store = host.skill_store
        assert store.skills_dir.is_relative_to(Path.home().resolve()) and not list(store.skills_dir.iterdir())
        if case == 'broken':
            unrelated = store.skills_dir / 'unrelated'
            unrelated.mkdir()
            (unrelated / 'SKILL.md').write_text('invalid')
        return host

    skills = {p.parent.name: p.read_text().split('---', 2)[-1].strip()
              for p in (SOURCE / 'builtin_skills').glob('*/SKILL.md')}

    def observe(request):
        call = dict(purpose=request.metadata.get('owner_reasoning_review') or request.purpose.value,
                    visible=[name for name, body in skills.items() if body in request.prompt
                             or json.dumps(body, ensure_ascii=False)[1:-1] in request.prompt])
        calls.append(call)
        if call['purpose'].startswith('named_skill'):
            call.update(envelope_bytes=len(_json_envelope(request).encode()),
                        schema_bytes=len(json.dumps(request.output_schema).encode()))
        try:
            result = generate(request)
        except Exception as exc:
            call['error'] = gym.provider_failure_category(exc)
            raise
        call.update(value=result.json_value, usage=result.usage)
        return result

    def capture(status, draft, acknowledged, history):
        return dict(acknowledged=acknowledged, history_count=len(history),
                    history_match=bool(draft and history and history[-1].content == draft['message']))

    router.generate_json = observe
    instructions = COMPACT if compact else owner_read_processor.NAMED_SKILL_INTENT
    with patch.object(owner_read_processor, 'NAMED_SKILL_INTENT', instructions), \
            patch.object(gym.V2DaemonClient, 'request', conversation), \
            patch.object(gym, 'PROMPT', CASES[case]), patch.object(gym, 'grade', capture), \
            patch.object(gym, 'build_runtime_host', fixture):
        result = gym.run(router=router, timeout_seconds=180)
    if previous:
        result['first_turn'] = previous
    if compact:
        result['experimental_review'] = COMPACT
    result.update(case=case, prompt=CASES[case], model=model, calls=calls, source=before,
                  source_unchanged=before == fingerprint(),
                  base=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip())
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=CASES)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', required=True)
    parser.add_argument('--compact-review', action='store_true')
    args = parser.parse_args()
    with args.output.open('x') as out:
        result = run(args.case, args.model, args.compact_review)
        print(json.dumps(result, ensure_ascii=False, indent=2), file=out)
        print(args.case, result['status'], result['elapsed_seconds'], result['source_unchanged'])
