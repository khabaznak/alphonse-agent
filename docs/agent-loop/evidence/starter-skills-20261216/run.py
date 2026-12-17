"""Focused owner Dojo. Run from checkout with PYTHONPATH=. and one case per process."""
from alphonse.agent_v2.evaluation import owner_gym_smoke as gym
from alphonse.agent_v2.inference_settings import InferenceSettingsRecord, build_inference_router_from_settings
from alphonse.agent_v2.skills import SkillStore
from dataclasses import replace
from pathlib import Path
import sys, json, subprocess, time, tempfile
from unittest.mock import patch
cases = {
'meals-groceries': "Planea dos cenas vegetarianas de 20 minutos para dos adultos, sin alergias. Tenemos una sola lata de 400 g de garbanzos y aceite. Dame una lista de compras consolidada con cantidades. No compres nada.",
'family-calendar': "Can you check whether I'm free tomorrow at 3 pm UTC and move my dentist appointment there? If you can't, tell me what I can do next.",
'family-coordination': "School pickup is at 3:10 on Friday. I finish work at 3:00, 25 minutes away. Sam might be available. Give me a workable pickup plan and a short message I can send. Don't contact anyone.",
'home-care': "The washing machine leaked during the rinse cycle. I have stopped using it and booked a technician. Help me prepare for the visit with a brief symptom summary and questions. I don't know the model yet.",
'household-administration': "Tengo una factura de agua de 480 MXN, folio A17, vence el 8 de mayo. Hoy llegó otro PDF con el mismo folio y período, por 510 MXN, vence el 10. ¿Cuánto aparto y qué le pregunto al proveedor? No pagues nada.",
'project-management': "Plan a move for the end of next month. We still need to pick movers and the building requires booking an elevator before move-in. Give me a draft sequence of tasks and how to know we're done. Don't save anything.",
'skill-authoring': "Draft a tiny reusable SKILL.md for preparing pet-sitter handoffs. No scripts. Keep private details out and don't install it. Show me the draft and one way to test it."
}
case = sys.argv[1]
target = case.removesuffix('-natural')
prompt = ('' if target != case else (f'Usa la habilidad {case}. ' if target in ('meals-groceries','household-administration') else f'Use the {case} skill. ')) + cases[target]
model = 'gpt-6.1-terra'
with tempfile.TemporaryDirectory() as d:
    skills = SkillStore(d).list_skills()
receipt = dict(case=case, prompt=prompt, model=model, provider='openai_codex',revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),calls=[])
router = build_inference_router_from_settings(InferenceSettingsRecord(model_id=model))
router.provider.config = replace(router.provider.config, timeout_seconds=40.0)
generate = router.generate_json
def observed(request):
    call = dict(purpose=request.metadata.get('owner_reasoning_review') or request.purpose.value,visible=[s.name for s in skills if s.instructions in request.prompt or json.dumps(s.instructions,ensure_ascii=False)[1:-1] in request.prompt])
    receipt['calls'].append(call)
    try:
        result = generate(request)
        call.update(value=result.json_value,usage=result.usage)
        return result
    except Exception as exc:
        call.update(error=gym.provider_failure_category(exc))
        raise
router.generate_json = observed
def captured(status,draft,acknowledged,history):
    return dict(acknowledged=acknowledged,history_count=len(history))
with patch.object(gym,'PROMPT',prompt), patch.object(gym,'grade',captured):
    run = gym.run(router=router,timeout_seconds=180)
    run.pop('case')
    receipt.update(run)
print(json.dumps(receipt,ensure_ascii=False))
