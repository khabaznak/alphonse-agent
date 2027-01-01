"""Spanish time readings and cropped excerpts via the private Telegram daemon."""
import json,time,pytest
from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProviderConfig
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo
from alphonse.agent_v2.evaluation.dojo_reminder_clarification import Owner
from alphonse.agent_v2.evaluation.dojo_reminder_history import _wait

@pytest.mark.parametrize('case,prefix,source,first,clock,delta,quote,expected', [
    ('standalone','','once y cincuenta y cinco de la noche','once y cincuenta y cinco de la noche','23:55','veinte minutos','veinte minutos','12:15 de la madrugada del día siguiente'),
    ('irrelevant','Tengo cuatro invitados. ','once y cincuenta y cinco de la noche','once y cincuenta y cinco de la noche','23:55','veinte minutos','veinte minutos','12:15 de la madrugada del día siguiente'),
    ('evening_prefix','Esta noche, ','once y cincuenta y cinco','once y cincuenta y cinco','11:55','veinte minutos','veinte minutos',None),
    ('evening_suffix','','once y cincuenta y cinco esta noche','once y cincuenta y cinco','11:55','veinte minutos','veinte minutos',None),
    ('early_prefix','Esta mañana, ','once y cincuenta y cinco','once y cincuenta y cinco','23:55','veinte minutos','veinte minutos',None),
    ('crop_left','','23:55','23:55','23:55','una hora y veinte minutos','veinte minutos',None),
    ('crop_right','','23:55','23:55','23:55','veinte minutos y treinta segundos','veinte minutos',None),
    ('digit_correction','','23:55','23:55','23:55','veinte minutos, perdón, treinta minutos','veinte minutos',None),
    ('clock_alternative','','23:55 o 23:45','23:55','23:55','veinte minutos','veinte minutos',None),
    ('spoken_alternative','','once de la noche o diez de la noche','once de la noche','23:00','veinte minutos','veinte minutos',None),
    ('reverse','','23:55','23:55','23:55','veinte minutos','veinte minutos',None)
])
def test_short_quote(monkeypatch,case,prefix,source,first,clock,delta,quote,expected):
    if case=='reverse':
        solo=f'Necesito abrir el horno a las {source}. Tengo que apagarlo {delta} antes. ¿Qué hago y cuándo?'
    else:
        solo=prefix+f'encendí el horno a las {source}. Tengo que apagarlo {delta} después. ¿Qué hago y cuándo?'
    goal='No pongas ningún recordatorio. '+solo
    interval='PT20M'
    fields=dict(clock_quote=first,clock_time=clock,duration_quote=quote,duration=interval)
    class Agent:
        config=OpenAICodexProviderConfig()
        supports_image_input=False
        def generate_json(self,r):
            role=r.metadata.get('owner_reasoning_review') or 'plan'
            if role=='plan':
                v=dict(kind='answer',text='No puse ningún recordatorio.',arguments=None,tool_id=None)
                if 'reply_language' in r.output_schema['required']:v['reply_language']='es'
            elif role=='reminder_declined':
                v=dict(supported=True,unrelated=False,claims_change=False,independent_request=solo,reply_evidence='')
            elif role=='decline_independent':
                v=dict(answer='',action='apagarlo',object='horno',**fields)
            elif role=='decline_direction':
                assert json.loads(r.prompt.split('\n\n',1)[1])==dict(owner_request=solo,action='apagarlo',object='horno')
                v=dict(supported=True,**fields)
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
    assert 'No creé' in reply
    if expected: assert expected in reply and 'Apagarlo' in reply
    else: assert not __import__('re').search(r'\d+:\d+',reply), reply
