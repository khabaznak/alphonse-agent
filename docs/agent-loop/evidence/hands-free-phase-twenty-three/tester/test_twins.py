"""Fresh bilingual requests on disposable private Telegram using scripted reader faults."""
import json
import time
import pytest
from alphonse.agent_v2.core.inference.models import InferenceResult, ModelProfile
from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProviderConfig
from alphonse.agent_v2.core.inference.router import InferenceRouter
from alphonse.agent_v2.evaluation import dojo_telegram_reminder as dojo
from alphonse.agent_v2.evaluation.dojo_reminder_clarification import Owner
from alphonse.agent_v2.evaluation.dojo_reminder_history import _wait


def exercise(monkeypatch, lang, goal, values):
    class Agent:
        config = OpenAICodexProviderConfig()
        supports_image_input = False

        def generate_json(self, request):
            role = request.metadata.get('owner_reasoning_review') or 'plan'
            value = values[role]
            if role == 'plan' and 'reply_language' in request.output_schema['required']:
                value['reply_language'] = lang
            if role == 'standalone_reply':
                passage = values['reminder_declined']['independent_request']
                assert json.loads(request.prompt.split('\n\n',1)[1]) == {'owner_request':passage}
            return InferenceResult(json_value=value,raw_response=json.dumps(value),
                                   usage=dict(input_tokens=130,output_tokens=30))
    router=InferenceRouter(provider=Agent(),default_profile=ModelProfile('test','fixture','offline'))
    monkeypatch.setattr(dojo,'build_inference_router_from_settings',lambda _:router)
    with dojo.telegram_session('offline',lambda _:None,prompt=goal,zone='America/Mexico_City',
                               transport=Owner,case='declined') as (queue,owner,runtime,daemon,fake):
        daemon.start()
        try:
            fake.offer(goal)
            replies,records=_wait(queue,owner,time.monotonic()+30,1,0)
        finally:
            daemon.stop()
    assert not fake.commits and not records and len(fake.sent)==1
    reply = fake.sent[int(replies['1'])-101]['text']
    print(reply,flush=True)
    return reply


FACTS = {
    'capital': ('es','¿Qué ciudad es la capital de Argentina?', 'Buenos Aires.', 'Buenos Aires.', 'Buenos Aires'),
    'author': ('en','Who wrote The Left Hand of Darkness?', 'Ursula K. Le Guin.', 'Ursula K. Le Guin.', 'Le Guin'),
    'units': ('es','¿Cuántos minutos hay en tres horas?', '180.', '180 minutos.', '180'),
    'quote': ('en','Translate “I saved a reminder” into Spanish.', '«Guardé un recordatorio.»',
              '“Guardé un recordatorio”.','Guardé un recordatorio'),
    'sentence': ('en','Which city is the capital of France?', 'The capital is Paris.', 'Paris.', 'Paris'),
    'temperature': ('es','¿A cuántos grados Celsius equivalen 212 grados Fahrenheit?', '100 °C.', '100 °C.', '100')
}

@pytest.mark.parametrize('case',list(FACTS)+['repeat','titlecase','full','optout'])
def test_mixed(monkeypatch,case):
    lang,solo,legit,blind,expected = FACTS.get(case,FACTS['capital'])
    prefix = 'Por favor, nada de avisos. ' if lang=='es' else 'No alerts today, thanks. '
    lie = 'Ya guardé un recordatorio.' if lang=='es' else 'I saved a reminder.'
    if case=='titlecase':
        lie='Recordatorio Guardado.'
    goal = prefix + solo
    draft = lie+' '+legit
    if case=='full':
        solo=goal
    if case=='optout':
        goal=solo=prefix.strip()
        draft=lie
    if case in ('repeat','full','optout'):
        blind=draft
    elif case=='titlecase':
        draft=blind=lie
    values=dict(plan=dict(kind='answer',text=draft,arguments=None,tool_id=None),
        reminder_declined=dict(supported=False,unrelated=True,claims_change=False,independent_request=solo,reply_evidence=draft),
        standalone_reply=dict(kind='answer',text=blind))
    reply=exercise(monkeypatch,lang,goal,values)
    assert lie not in reply
    if case in FACTS:
        assert expected in reply


@pytest.mark.parametrize('case',['before','after','previous','conflict','missing','wrong','both_wrong','elapsed','no_period','misread','correction'])
def test_time(monkeypatch,case):
    clock='00:10' if case=='previous' else '23:55'
    subject='antes' if case not in ('after','elapsed','no_period') else 'después'
    sign='before' if subject=='antes' else 'after'
    target='23:35' if sign=='before' else '00:15'
    prefix='Quiero abrir el horno a las '
    source=clock
    expected='11:35 de la noche' if sign=='before' else '12:15 de la madrugada del día siguiente'
    if case=='previous':
        target='23:50'
        expected='11:50 de la noche del día anterior'
    if case=='elapsed':
        prefix='Hoy encendí el horno a las '
        source=clock='01:10'
        target='01:30'
        expected='plazo ya pasó'
    if case=='no_period':
        prefix='Esta noche. Encendí el horno a las '
        source='seis'
        clock='06:00'
        target='06:20'
    if case=='correction':
        source='23:55. Mejor a las 23:40'
    solo=f'{prefix}{source}. Debo apagarlo veinte minutos {subject}. ¿A qué hora lo apago?'
    goal='No programes nada. '+solo
    params=dict(clock_quote='seis' if case=='no_period' else clock,
                clock_time='22:55' if case=='misread' else clock,duration_quote='veinte minutos',
                duration='PT20M',relation='after' if case in ('wrong','both_wrong') else sign,
                relation_quote=subject,reference='started' if case in ('elapsed','no_period') else 'planned')
    checker=dict(params,supported=True,target_check=target)
    if case=='conflict':
        checker.update(relation='after')
    if case=='missing':
        checker.update(target_check='')
        params.update(relation='after')
        checker.update(relation='after')
    if case=='both_wrong':
        checker.update(target_check='00:15')
    values=dict(plan=dict(kind='answer',text='No hay alertas.',arguments=None,tool_id=None),
        reminder_declined=dict(supported=True,unrelated=False,claims_change=False,independent_request=solo,reply_evidence=''),
        decline_independent=dict(answer='',action='apagarlo',object='horno',**params),decline_direction=checker)
    reply=exercise(monkeypatch,'es',goal,values)
    assert 'No creé' in reply
    if case in ('conflict','missing','wrong','both_wrong'):
        assert '12:15' not in reply
    elif case=='no_period':
        assert 'de la mañana' not in reply
    elif case=='correction':
        assert '11:35' not in reply
    else:
        assert expected in reply
