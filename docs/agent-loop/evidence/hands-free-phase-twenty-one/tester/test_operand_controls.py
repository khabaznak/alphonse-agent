"""Additional bilingual timing controls via the private Telegram daemon."""
import json,time,pytest
from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProviderConfig
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo
from alphonse.agent_v2.evaluation.dojo_reminder_clarification import Owner
from alphonse.agent_v2.evaluation.dojo_reminder_history import _wait

@pytest.mark.parametrize('case,source,clock,quote,interval,expected',[
    ('clean_digits','23:55','23:55','20 minutos','PT20M','12:15 de la madrugada del día siguiente'),
    ('wrong_units','23:55','23:55','20 minutos','PT20H',None),
    ('clean_words','once y cincuenta y cinco de la noche','23:55','veinte minutos','PT20M','12:15 de la madrugada del día siguiente'),
    ('wrong_words','once y cincuenta y cinco de la noche','11:55','veinte minutos','PT20M',None),
    ('wrong_interval','23:55','23:55','veinte minutos','PT80M',None),
    ('explicit_evening','6:10 de la tarde','18:10','25 minutos','PT25M','6:35 de la tarde'),
    ('lost_evening','6:10 de la tarde','06:10','25 minutos','PT25M',None),
    ('compound','23:55','23:55','1 hora y 20 minutos','PT1H20M','1:15 de la madrugada del día siguiente'),
    ('fraction','23:55','23:55','1,5 horas','PT1H30M','1:25 de la madrugada del día siguiente'),
    ('bad_clock_seconds','23:55:20','23:55','20 minutos','PT20M',None),
    ('competing_duration','23:55','23:55','20 minutos','PT20M',None),
])
def test_observe(monkeypatch,case,source,clock,quote,interval,expected):
    solo=f'Encendí el horno a las {source}. Tengo que apagarlo {quote} después. ¿Qué hago y cuándo?'
    if case=='competing_duration':solo+=' ¿O eran 30 minutos?'
    goal='No pongas ningún recordatorio. '+solo
    first='23:55' if case=='bad_clock_seconds' else source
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
    else: assert 'Apagarlo' not in reply
