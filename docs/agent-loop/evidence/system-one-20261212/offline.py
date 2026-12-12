"""Offline Dojo diagnostics. Assertions describe observed behavior, including defects."""
import json
from pathlib import Path
from collections import Counter
import pytest

from conftest import secure_vault
from test_project_triage import acquisition, scheduled, checks, f, record, SourcePage, ProjectTriage, AccountSession, Client, provider
from test_owner_mcp_conversation import owner_worker, _submit, FixtureService, ScriptedProvider, READ_ARGS, owner_mcp
from test_memory_knowledge import setup, event
from alphonse.agent_v2 import owner_message_suggestion as suggestion
from alphonse.agent_v2.system_one import SystemOneSettings, JevCriterionDecisionProvider
from alphonse.agent_v2.core.intelligence.simple_loop.owner_progress_review import review_progress

HERE = Path(__file__).resolve().parent
LIVE = {r['case']: r for r in map(json.loads, (HERE/'live.jsonl').read_text().splitlines()) if 'answers' in r}
SETTINGS = SystemOneSettings(enabled=True, validated_at='fixture', api_key='fixture')


def note(case, **data):
    print('RECORD ' + json.dumps(dict(case=case, **data), ensure_ascii=False))


@pytest.mark.parametrize('mode', ['enabled', 'disabled'])
def test_owner_read(owner_worker, mode):
    calls = []
    llm = ScriptedProvider(owner_mcp.READ_TOOL, READ_ARGS)
    service = FixtureService(True)
    daemon, queue = owner_worker(llm, service)
    if mode == 'enabled':
        daemon.runtime.core.system_one = JevCriterionDecisionProvider(
            SETTINGS, transport=lambda *args: calls.append(1) or {'answers': {}})
    else:
        daemon.runtime.core.system_one = None
    mid, status = _submit(daemon, queue, '¿Cuál es la temperatura de la sala?')
    assert status == 'ready'
    draft = daemon.take_owner_desktop_draft(mid)
    daemon.acknowledge_owner_desktop_draft(mid, draft['acknowledgement_token'])
    note('owner-read-' + mode, status=status, tools=service.calls, scripted_decisions=len(llm.requests),
         jev_calls=len(calls), reply=draft['message'])
    assert draft['message'] == 'La sala está a 21.6 °C.' and service.calls == ['GetLiveContext'] and not calls


@pytest.mark.parametrize('mode', ['disabled', 'current-ab', 'current-ba', 'over-limit', 'smaller'])
def test_project(acquisition, mode):
    fixture = acquisition
    client = Client()
    if mode in LIVE:
        client.evaluate = lambda **kw: client.calls.append(kw) or {'answers': LIVE[mode]['answers']}
    fixture.acquisition.triage = ProjectTriage(fixture.acquisition, lambda: None if mode == 'disabled' else provider(client))
    if mode in ('over-limit', 'smaller'):
        texts = ['x' * 3450] * (8 if mode == 'over-limit' else 7)
    else:
        texts = [c['content']['parts'][0]['text'] for c in LIVE.get(mode, LIVE['current-ab'])['payload']['state']['untrusted_candidates']]
    records = tuple(record(fixture, source_id=f'message-{i}', mime=('Content-Type: text/plain; charset=utf-8\r\n\r\n'+t).encode())
                    for i, t in enumerate(texts))
    fixture.adapter.pages = [SourcePage(records, 'cursor', True)]
    assert fixture.process()['state'] == 'pending'
    assert fixture.process()['state'] == 'pending'
    result = fixture.process()
    receipts = fixture.acquisition.triage.receipts(AccountSession('child'), fixture.run_id)
    assert len(receipts) == len(records)
    note('project-' + mode, outcome=result['outcome'], statuses=Counter(r['status'] for r in receipts),
         telemetry=receipts[0]['telemetry']['status'], questions=receipts[0]['telemetry']['questions'],
         charged=fixture.dispatcher.get(fixture.run_id)['model_calls'], transports=len(client.calls))


@pytest.mark.parametrize('mode', ['memory-mixed', 'memory-reversed', 'memory-unsupported', 'automatic-accept'])
def test_memory(setup, mode):
    conversations, store, memory, outputs, calls = setup
    row = LIVE.get(mode, LIVE['memory-unsupported'])
    state = row['payload']['state']
    source = state['evidence']['source']['content']
    outputs[source] = state['candidates']
    pairs = []
    memory.comparison_reviewer = lambda batch: pairs.extend(batch) or ['conflicting'] * len(batch)
    memory.reviewer = lambda payload, batch: [True] * len(batch) if mode == 'automatic-accept' else row['result']
    user = 'fixture'
    saved = event(conversations, source, owner=user)
    memory.process_event(saved, user)
    note(mode, comparison_pairs=len(pairs), processed=store.processed(user, 'conversation:' + saved.event_id),
         recalled=sorted((r.content, r.status) for r in memory.recall(user, historical=True)))


def test_suggestions():
    rows = []
    for path in sorted(HERE.parent.glob('jev-message-suggestion-20261125-*.jsonl')):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            assert row['payload']['questions'] == suggestion.QUESTIONS
            p = JevCriterionDecisionProvider(SETTINGS, transport=lambda *_: row)
            route = suggestion.suggest(SETTINGS, **row['payload']['state'], client=p.client)
            assert route == row['expected']
            rows.append(route or 'abstain')
    assert len(rows) == 36
    note('suggestions', routes=Counter(rows))


def test_progress():
    calls = []
    result = review_progress(request='What time is it?', observations=[dict(tool='clock', arguments={}, observation={'hour': 8})],
                             authorize_disclosure=None, judge=lambda **kw: calls.append(kw) or .98,
                             no_threshold=.2, yes_threshold=.8)
    note('progress-without-disclosure', result=result, calls=len(calls))
    assert result == 'unknown' and not calls


def test_routing():
    for mode in ('current', 'bound', 'solo'):
        results, alternative = [], []
        for name, row in LIVE.items():
            if not name.startswith(mode + '-'):
                continue
            for i, expected in enumerate(row['expected']):
                r = row['answers'][f'{i}_relevance']['noul']
                c = row['answers'][f'{i}_commitment']['noul']
                route = 'interpret' if min(r, c) >= .8 else ('irrelevant' if max(r, c) <= .2 else 'pending')
                results.append(row['result'][i] == expected)
                alternative.append(route == expected)
        note('triage-' + mode, placements=len(results), current_matches=sum(results), two_question_replay=sum(alternative))


@pytest.mark.parametrize('mode', ['disabled', 'state', 'causation', 'outage'])
def test_write(owner_worker, mode):
    import os
    from types import SimpleNamespace
    from test_owner_mcp_conversation import (HomeFixture, McpManagement, CallbackFixture,
        InferenceResult, ENDPOINT, HOME_CONTEXT_TOOL, WRITE, WRITE_ARGUMENTS, PROTOCOL_VERSION)
    row = LIVE['receipt-causation' if mode == 'causation' else 'receipt-state']
    state = row['payload']['state']
    home = HomeFixture()
    home.legacy = home.changed = True
    home.sensor = json.dumps({'success': True, 'result': [
        {'names': 'Synthetic porch light', 'domain': 'light', 'state': 'on'}]})
    calls = []

    def transport(url, key, payload, timeout):
        calls.append(payload)
        if mode == 'outage':
            raise RuntimeError('system_one_connection_failed')
        return {'answers': row['answers']}

    class CopyProvider(ScriptedProvider):
        def generate_json(self, request):
            if not request.metadata.get('owner_mcp_reply_copy'):
                return super().generate_json(request)
            self.requests.append(request)
            return InferenceResult(json_value={'reply': state['translation']},
                                   usage={'input_tokens': 13450, 'output_tokens': 32})

    llm = CopyProvider(owner_mcp.WRITE_TOOL, {})
    daemon, queue = owner_worker(llm, lambda rt: McpManagement(rt.integration_store, rt.user_store,
                               http=home, callback_factory=CallbackFixture))
    daemon.runtime.core.system_one = None if mode == 'disabled' else JevCriterionDecisionProvider(SETTINGS, transport=transport)
    daemon.ipc._accepting_handlers = True
    peer = SimpleNamespace(getpeereid=lambda: (os.getuid(), 0))

    def admin(action, **values):
        return daemon.ipc._mcp_management(peer, {'version': PROTOCOL_VERSION,
            'params': {'action': action, 'values': values}})

    draft = admin('prepare', endpoint=ENDPOINT, bearer_token=home.access_token)
    server = admin('commit', draft_id=draft['id'], tool_names=[WRITE, HOME_CONTEXT_TOOL])
    llm.arguments = dict(server_id=server['id'], revision=server['revision'], tool_name=WRITE, arguments=WRITE_ARGUMENTS)
    mid, status = _submit(daemon, queue, 'Enciende la luz del porche de prueba.')
    assert status == 'ready'
    pickup = daemon.take_owner_desktop_draft(mid)
    daemon.acknowledge_owner_desktop_draft(mid, pickup['acknowledgement_token'])
    assert home.lamp_on and home.calls == [(WRITE, WRITE_ARGUMENTS), (HOME_CONTEXT_TOOL, {})]
    assert calls == ([] if mode == 'disabled' else [row['payload']])
    assert pickup['message'] == state['translation' if mode == 'state' else 'receipt']
    note('owner-write-' + mode, tools=[t for t, _ in home.calls], copy_calls=len(llm.requests)-1,
         jev_replays=len(calls), reply=pickup['message'])
