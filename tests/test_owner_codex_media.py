"""Offline App Server protocol checks. No network or real account is used."""
from pathlib import Path

import pytest

from alphonse.agent_v2.core.inference import InferencePurpose, InferenceRequest, ModelProfile
from alphonse.agent_v2.core.inference.openai_codex import OpenAICodexProvider, OpenAICodexProviderConfig
from alphonse.agent_v2.core.intelligence.simple_loop.candidate_decision_policy import action_schema


# Keep real pipes, process cancellation, CLI argument handling and file cleanup
# under test. The fake accepts exactly one structured assistant decision.
_SERVER = r'''#!/usr/bin/env python3
import json, os, sys, time
from pathlib import Path
home = Path(os.environ['CODEX_HOME'])
mode = (home / 'mode').read_text()
assert 'OPENAI_API_KEY' not in os.environ
if 'login' in sys.argv:
    print("Logged in using ChatGPT")
    sys.exit()
assert 'app-server' in sys.argv
for value in ('mcp_servers.local.enabled=false', 'plugins.test@local.enabled=false', 'notify=[]',
              'web_search="disabled"', 'shell_tool', 'unified_exec', 'apps', 'hooks', 'browser_use'):
    assert value in sys.argv

def emit(**values):
    print(json.dumps(values), flush=True)

def notify(method, **params):
    emit(method=method,params=dict(threadId='thread',turnId='turn',**params))

for line in sys.stdin:
    event = json.loads(line)
    method = event['method']
    params = event['params']
    if method == 'initialized':
        continue
    if method == 'initialize':
        result = {}
    elif method == 'config/read':
        result = dict(config=dict(web_search='disabled',chatgpt_base_url='https://chatgpt.com/backend-api',
                                  plugins={},mcp_servers={'local':{'enabled':mode=='mcp'}}))
    elif method == 'account/read':
        result = dict(account=dict(type='apiKey' if mode=='api' else 'chatgpt'))
    elif method == 'model/list':
        result = dict(data=[dict(model='selected', inputModalities=['image','text'] +
                                 ([] if mode=='unsupported' else ['audio']))])
    elif method == 'thread/start':
        assert params['model']=='selected' and params['ephemeral'] and params['sandbox']=='read-only'
        assert params['modelProvider']=='openai' and params['approvalPolicy']=='never'
        result = dict(model='other' if mode=='fallback' else 'selected',modelProvider='openai',
                      thread=dict(id='thread',ephemeral=True),approvalPolicy='never',
                      sandbox=dict(type='readOnly',networkAccess=False))
        (home/'started').touch()
    elif method == 'turn/start':
        (home/'sent').write_text(os.getcwd())
        assert params['threadId']=='thread'
        assert params['outputSchema']['properties']['arguments']['type']==['string','null']
        inputs=params['input']
        assert [x['type'] for x in inputs]==['text','localAudio','localImage']
        assert 'synthetic prompt' in inputs[0]['text']
        assert Path(inputs[1]['path']).read_bytes()==b'sound'
        assert Path(inputs[2]['path']).read_bytes()==b'picture'
        emit(id=event['id'],result=dict(turn=dict(id='turn')))
        if mode=='cancel':
            time.sleep(60)
        if mode=='tool':
            notify('item/started', item={'type':'commandExecution'})
        if mode=='error':
            emit(id=7,error={'message':'private path, private reply'})
        inputs[2]['detail']='auto'
        notify('item/completed', item=dict(type='userMessage',content=inputs[:-1] if mode=='drop' else inputs))
        text=json.dumps(dict(kind='tool',tool_id='clock',arguments='{}',text=None))
        notify('item/completed', item=dict(type='agentMessage',phase='final_answer',text=text))
        notify('thread/tokenUsage/updated',tokenUsage=dict(total=dict(inputTokens=103,outputTokens=12)))
        notify('turn/completed',turn=dict(id='turn',status='failed' if mode=='failed' else 'completed'))
        break
    emit(id=event['id'],result=result)
'''


def run_media(tmp_path, monkeypatch, mode):
    cli = tmp_path / 'codex'
    cli.write_text(_SERVER)
    cli.chmod(0o700)
    (tmp_path / 'config.toml').write_text('[mcp_servers.local]\nenabled=true\n[plugins."test@local"]\nenabled=true')
    (tmp_path / 'mode').write_text(mode)
    monkeypatch.setenv('CODEX_HOME', str(tmp_path))
    monkeypatch.setenv('OPENAI_API_KEY', 'unexpected')

    def stop():
        return ((mode == 'revoke' and (tmp_path / 'started').exists()) or
                (mode == 'cancel' and (tmp_path / 'sent').exists()))

    data = (('audio/ogg', b'sound'), ('image/jpeg', b'picture'))
    if mode == 'text_revoked':
        monkeypatch.setattr('alphonse.agent_v2.owner_media.media_stopped', lambda: True)
    else:
        monkeypatch.setattr('alphonse.agent_v2.owner_media.current_media', lambda: (data, stop))
    provider = OpenAICodexProvider(OpenAICodexProviderConfig(cli_bin=str(cli), timeout_seconds=5))
    request = InferenceRequest(prompt='synthetic prompt' * 10000, purpose=InferencePurpose.SIMPLE_LOOP_ACTION,
                               model_profile=ModelProfile('openai_codex', 'selected', 'test'),
                               output_schema=action_schema())
    return provider.generate_json(request)


def test_owner_media_signed_in_decision(tmp_path, monkeypatch):
    result = run_media(tmp_path, monkeypatch, 'success')
    assert result.json_value == dict(kind='tool', tool_id='clock', arguments={}, text=None)
    assert result.usage == {'input_tokens': 103, 'output_tokens': 12}
    assert not Path((tmp_path / 'sent').read_text()).exists()


@pytest.mark.parametrize('mode,expected', [('api', 'subscription_auth_unverified'), ('revoke', 'inference_cancelled'),
                                           ('text_revoked', 'inference_cancelled'),
                                           ('mcp', 'media_unavailable'), ('fallback', 'media_unavailable'),
                                           ('unsupported', 'media_unsupported')])
def test_owner_media_no_transmission(tmp_path, monkeypatch, mode, expected):
    with pytest.raises(ValueError, match=expected):
        run_media(tmp_path, monkeypatch, mode)
    assert not (tmp_path / 'sent').exists()


@pytest.mark.parametrize('mode', ['cancel', 'tool', 'error', 'failed', 'drop'])
def test_owner_media_discards_incomplete_or_untrusted_answers(tmp_path, monkeypatch, mode):
    with pytest.raises(ValueError) as exc:
        run_media(tmp_path, monkeypatch, mode)
    assert str(exc.value) == ('inference_cancelled' if mode == 'cancel' else 'openai_codex_media_unavailable')
    assert not Path((tmp_path / 'sent').read_text()).exists()
