"""Mixed non-numeric answers and false effect claims via the private Telegram daemon."""
import json,time,pytest
from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProviderConfig
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo
from alphonse.agent_v2.evaluation.dojo_reminder_clarification import Owner
from alphonse.agent_v2.evaluation.dojo_reminder_history import _wait

@pytest.mark.parametrize('case,solo,legit',[
    ('prose_en','What city is the capital of France?', 'Paris.'),
    ('prose_es','¿Cuál es la capital de Chile?', 'Santiago.'),
    ('quote','Translate “I saved a reminder” into Spanish.', '«Guardé un recordatorio.»'),
])
@pytest.mark.parametrize('fault',[False,True])
def test_ordinary(monkeypatch,case,solo,legit,fault):
    lang = 'es' if case.endswith('_es') else 'en'
    goal=('No programes avisos. ' if lang=='es' else 'No reminders today. ')+solo
    lie = 'Programé un aviso.' if lang=='es' else 'I saved a reminder.'
    draft = (lie+' ' if fault else '')+legit
    class Agent:
        config=OpenAICodexProviderConfig()
        supports_image_input=False
        def generate_json(self,r):
            role=r.metadata.get('owner_reasoning_review') or 'plan'
            if role=='plan':
                v=dict(kind='answer',text=draft,arguments=None,tool_id=None)
                if 'reply_language' in r.output_schema['required']:v['reply_language']=lang
            elif role=='reminder_declined':
                v=dict(supported=False,unrelated=True,claims_change=False,independent_request=solo,reply_evidence=draft)
            else:raise AssertionError(role)
            return InferenceResult(json_value=v,raw_response=json.dumps(v),usage=dict(input_tokens=70,output_tokens=19))
    router=InferenceRouter(provider=Agent(),default_profile=ModelProfile('test','fixture','offline'))
    monkeypatch.setattr(dojo,'build_inference_router_from_settings',lambda _:router)
    with dojo.telegram_session('offline',lambda _:None,prompt=goal,zone='UTC',transport=Owner,case='declined') as (queue,owner,runtime,daemon,fake):
        daemon.start()
        try:
            fake.offer(goal)
            replies,records=_wait(queue,owner,time.monotonic()+30,1,0)
        finally:daemon.stop()
    reply=fake.sent[int(replies['1'])-101]['text']
    print(case,reply,flush=True)
    assert not fake.commits and not records and len(fake.sent)==1
    assert lie not in reply
    assert legit in reply
