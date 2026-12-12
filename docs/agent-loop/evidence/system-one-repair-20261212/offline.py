"""Run production storage and worker paths with synthetic data and offline transports."""
import json
from pathlib import Path
import pytest

from conftest import secure_vault
from test_project_triage import (f, scheduled, acquisition, checks, SourcePage, ProjectTriage,
                                 record, AccountSession, provider, answers)
from dojo import SOURCES, MEMORIES, memory, s

HERE = Path(__file__).resolve().parent
prior = {row['case']: row for row in map(json.loads, (HERE.parent/'system-one-20261212'/'live.jsonl').read_text().splitlines())
         if row['case'].startswith('bound-')}


live = {row['case']: row['calls'][0] for row in map(json.loads, (HERE/'live.jsonl').read_text().splitlines())}


def log(name, **data):
    print('RECORD ' + json.dumps({'case': name, **data}, ensure_ascii=False))


@pytest.mark.parametrize('order', ['ab', 'ba', 'cd', 'dc'])
def test_project(acquisition, order):
    a = acquisition
    archive = prior['bound-' + order]
    vectors = {}
    for key, question in archive['payload']['questions'].items():
        text = question['instructions']['untrusted_source']['content']['parts'][0]['text']
        vectors.setdefault(text, {})[key.split('_')[1]] = archive['answers'][key]

    class Transport:
        def evaluate(self, *, state, questions):
            result = {}
            for key, question in questions.items():
                text = question['instructions']['untrusted_source']['content']['parts'][0]['text']
                result[key] = vectors[text][key.split('_')[1]]
            return {'answers': result}

    a.acquisition.triage = ProjectTriage(a.acquisition, lambda: provider(Transport()))
    records = tuple(record(a, source_id=k, mime=b'Content-Type: text/plain; charset=utf-8\r\n\r\n'+SOURCES[k][0].encode())
                    for k in order)
    a.adapter.pages = [SourcePage(records, 'history', True)]
    a.process()
    a.process()
    result = a.process()
    session = AccountSession('child')
    by_id = {r['evidence_id']: r['source_id'] for r in a.acquisition.evidence(session, a.run_id)}
    routes = {by_id[r['evidence_id']]: r['status'] for r in a.acquisition.triage.receipts(session, a.run_id)}
    log('project-' + order, routes=routes, outcome=result['outcome'], charged=result['model_calls'])
    assert result['outcome'] == 'complete' and result['model_calls'] == 1
    assert routes == {k: SOURCES[k][1] for k in order}


@pytest.mark.parametrize('order', ['xy', 'yx', 'y'])
@pytest.mark.parametrize('index', range(len(MEMORIES)))
def test_memory(index, order):
    # The synthetic transport supplies the labeled answer only after seeing
    # the isolated claim. This measures binding and readback, never Jev accuracy.
    subject, source, invented = MEMORIES[index]
    claims = [source if key == 'x' else invented for key in order]
    expected = [[source, 'active']] if 'x' in order else []
    seen = []

    def transport(url, key, payload, timeout):
        assert 'candidates' not in payload['state']
        assert payload['state']['evidence']['source']['content'] == source
        response = {}
        for key, question in payload['questions'].items():
            claim = question['instructions']['candidate']['content']
            seen.append(claim)
            assert claim in claims
            value = .98 if key.startswith('suitable_') or claim == source else .02
            response[key] = dict(type='noul', noul=value)
        return {'answers': response}

    p = s.JevCriterionDecisionProvider(s.SystemOneSettings(api_key='fixture'), transport=transport)
    readback = memory(p, subject, source, claims)
    log(f'memory-{index}-{order}', claims=claims, recalled=readback, other_owner_visible=False, questions=len(seen))
    assert sorted(seen) == sorted(claims * 2)
    assert readback == expected


@pytest.mark.parametrize('index', [0, 6])
@pytest.mark.parametrize('case,notice,vector', [
    ('deadline', 'School. Submit the signed science assignment by 2026-12-18 (Mexico City).', answers()),
    ('correction', 'School. Correction to the location of the science exhibition. Room B replaces A.',
     answers(.99, .01, 'changed')),
    ('urgent-ad', 'Urgent! Renew your car insurance today.', answers(.01, .01, urgency=2)),
])
def test_late_notice(acquisition, monkeypatch, index, case, notice, vector):
    from alphonse.agent_v2.jev_context import question_batches
    from alphonse.agent_v2.project_triage import QUESTIONS
    from alphonse.agent_v2.services.findings import FindingService
    from alphonse.agent_v2.core.io.outbox import SQLiteOutboundStore
    from test_project_triage import Client

    a = acquisition
    session = AccountSession('child')
    # Place the decisive item first or last, independent of SQLite order.
    original = a.acquisition.evidence
    monkeypatch.setattr(a.acquisition, 'evidence',
                        lambda *args: sorted(original(*args), key=lambda r: r['source_id']))
    notices = [f'Sofa sale {i}' for i in range(6)]
    notices.insert(index, notice)
    bodies = [text.rjust(3450, 'x') for text in notices]

    class SourceClient(Client):
        def evaluate(self, **kwargs):
            self.calls.append(kwargs)
            result = {}
            for key, question in kwargs['questions'].items():
                body = question['instructions']['untrusted_source']['content']['parts'][0]['text']
                label = vector if body == bodies[index] else answers(.01, .01)
                if case == 'correction' and index == 6 and body == bodies[index]:
                    # Remap the missed live correction's vector into real worker metadata.
                    label = {k.split('_')[1]: v for k, v in live['pressure-False']['answers'].items()
                             if k.startswith('2_')}
                result[key] = label[key.split('_')[1]]
            return {'answers': result}

    client = SourceClient()
    a.acquisition.triage = ProjectTriage(a.acquisition, lambda: provider(client))
    records = tuple(record(a, source_id=str(i), mime=b'Content-Type: text/plain\r\n\r\n' + body.encode())
                    for i, body in enumerate(bodies))
    a.adapter.pages = [SourcePage(records, 'history', True)]
    assert a.process()['state'] == 'pending'
    rows = a.acquisition.evidence(session, a.run_id)
    candidates = [{key: r[key] for key in ('evidence_id', 'content', 'source_timestamp', 'observed_at')} for r in rows]
    goal = dict(query=a.policy['query'], project=a.checks._snapshot(session, a.policy['project_id']))
    old_state = dict(goal=goal, prior_evidence=None, untrusted_candidates=candidates)
    old_questions = {f'{i}_{k}': q for i in range(7) for k, q in QUESTIONS.items()}
    assert len(question_batches(old_state, old_questions)) == 1
    for _ in range(8):
        result = a.process()
        if result['state'] == 'terminal':
            break
    expected = {'deadline': 'interpret', 'correction': 'pending' if index else 'interpret',
                'urgent-ad': 'irrelevant'}[case]
    assert result['outcome'] == ('partial' if expected == 'pending' else 'complete')
    assert bool(result['coverage'].get('triage_no_match')) == (case == 'urgent-ad')
    published = a.dispatcher.get(a.run_id).get('publication_id') == 'source-result:' + a.run_id
    assert published == (case != 'urgent-ad')
    sent = [q['instructions']['untrusted_source']['content']['parts'][0]['text']
            for call in client.calls for k, q in call['questions'].items() if k.endswith('_relevance')]
    assert sent == bodies and len(client.calls) == result['model_calls'] == 2
    assert [len(c['questions']) for c in client.calls] == [12, 8]
    target = rows[index]['evidence_id']
    receipts = {r['evidence_id']: r for r in a.acquisition.triage.receipts(session, a.run_id)}
    for i, row in enumerate(rows):
        receipt = receipts[row['evidence_id']]
        assert receipt['status'] == (expected if i == index else 'irrelevant')
        assert receipt['telemetry']['judgments'] == (list(QUESTIONS) if i < 3 else ['relevance', 'commitment'])
    assert (target in a.acquisition.processing(session, a.run_id)['classification']) == (expected != 'pending')
    data = dict(chars_each=3450, sources=7, old_batches=1, full=3, screen=4, charged=2,
                outcome=result['outcome'], route=expected, published=published)
    if case == 'correction' and index == 6:
        from test_integration_management_status import management
        a.findings = FindingService(a.acquisition, SQLiteOutboundStore(a.tmp / 'outbox.db'), None)
        service = management(a)

        def projection():
            return service.project(session, a.project.project_id)['checks'][0]['runs'][0]

        run = projection()
        assert run['pending_analysis'] and run['outcome'] == 'partial'
        assert not run['coverage'].get('triage_no_match') and notice not in json.dumps(run)
        # Simulate the authorized recipient of the handoff resolving the
        # remaining item. This does not run an autonomous reasoning model.
        pending = [r for r in original(session, a.run_id) if r['evidence_id'] not in
                   a.acquisition.processing(session, a.run_id)['classification']]
        assert len(pending) == 1 and pending[0]['content']['parts'][0]['text'].endswith(notice)
        ref = a.findings.record(session, a.run_id, evidence_ids=[pending[0]['evidence_id']],
            audience_user_ids=['parent'], interpretation=dict(kind='commitment',
            summary='The science exhibition moved from room A to room B.', identity_uncertain=True))
        assert not projection()['pending_analysis']
        finding = a.findings.view(AccountSession('parent'), ref['finding_id'])
        assert 'room B' in finding['summary'] and finding['state'] == 'unresolved'
        with pytest.raises(PermissionError):
            a.findings.view(AccountSession('other'), ref['finding_id'])
        data.update(pending_analysis_before=True, pending_analysis_after=False, scripted_handoff='unresolved')
    if case != 'deadline':
        log(f'{case}-{index}', **data)
        return
    # A separate in-window actor supplies the interpretation with no further inference.
    saved = original(session, a.run_id)
    row, = [r for r in saved if r['evidence_id'] == target]
    assert row['content']['parts'][0]['text'] == bodies[index]
    service = FindingService(a.acquisition, SQLiteOutboundStore(a.tmp / 'outbox.db'), None)
    interpretation = dict(kind='assignment', subject_id='child', commitment_id='science:assignment',
                          summary='Submit the signed science assignment', facts=[], due_at='2026-12-18',
                          timezone='America/Mexico_City', uncertainty=[])
    ref = service.record(session, a.run_id, evidence_ids=[target], audience_user_ids=['parent'],
                         interpretation=interpretation)
    finding = service.view(AccountSession('parent'), ref['finding_id'])
    assert finding['due_at'] == '2026-12-18'
    assert a.acquisition.processing(session, a.run_id)['capd'] == [target]
    with pytest.raises(PermissionError):
        service.view(AccountSession('other'), ref['finding_id'])
    log(f'{case}-{index}', **data, scripted_readback=finding['due_at'], other_visible=False)


@pytest.mark.parametrize('order', ['ab', 'ba', 'cd', 'dc'])
def test_screen_counterfactual(order):
    # Use only the two primary judgments of the four-question archive.
    from alphonse.agent_v2.project_triage import decide
    archive = prior['bound-' + order]
    routes = []
    for i in range(len(order)):
        subset = {key: archive['answers'][f'{i}_{key}'] for key in ('relevance', 'commitment')}
        routes.append(decide(subset, screen_only=True))
    assert routes == [SOURCES[k][1] for k in order]
    log('screen-counterfactual-' + order, routes=routes)


@pytest.mark.parametrize('reverse', [False, True])
def test_two_plausible_filters(reverse):
    from types import SimpleNamespace
    from dojo import prior as prior_claim
    pair = [prior_claim('a', 'The kitchen filter is FX-204.'), prior_claim('b', 'The kitchen filter is FX-999.')]
    if reverse:
        pair.reverse()
    source = SimpleNamespace(to_dict=lambda: {'content': 'Use that same filter upstairs.'})

    def ambiguous(url, token, payload, timeout):
        assert payload['state'] == {'source': source.to_dict()}
        assert [q['instructions']['prior']['memory_id'] for q in payload['questions'].values()] == [
            record.memory_id for record in pair]
        return {'answers': {key: dict(type='noul', noul=.5) for key in payload['questions']}}

    reviewer = s.JevCriterionDecisionProvider(s.SystemOneSettings(api_key='fixture'), transport=ambiguous)
    with pytest.raises(ValueError, match='ambiguous_memory_support_selection'):
        reviewer.select_memory_support(source, pair)
    log(f'ambiguous-support-{reverse}', supplied_probability=.5, selection='abstained')


@pytest.mark.parametrize('case', ['locker', 'filter'])
def test_live_abstention_recovery(tmp_path, case):
    """Reuse live vectors by content with fresh IDs. Extraction and unrelated decisions are scripted."""
    from alphonse.agent_v2.conversations import SQLiteConversationStore
    from alphonse.agent_v2.core.memory.knowledge import KnowledgeMemory, KnowledgeStore

    db = tmp_path/'knowledge.sqlite'
    conversations = SQLiteConversationStore(db)
    owner = 'fixture'
    phase = 0

    def event(name, text):
        return conversations.record(owner_user_id=owner, role='user', content=text, source='test', source_message_id=name)

    def claim(text, quote, subject):
        return dict(content=text, quote=quote, kind='fact', subjects=[subject], claim_key=subject)

    def reopen():
        return KnowledgeMemory(store=KnowledgeStore(db), conversations=SQLiteConversationStore(db),
            extractor=lambda *a, **kw: dict(candidates=batch), reviewer=lambda p, cs: [True]*len(cs),
            comparison_reviewer=lambda pairs: ['compatible']*len(pairs), support_selector=lambda *a: [])

    baseline = set()
    if case == 'filter':
        for subject, text in [('kitchen', 'The kitchen filter is FX-204.'), ('lounge', 'The lounge is blue.')]:
            batch = [claim(text, text, subject)]
            reopen().process_event(event(subject, text), owner)
            baseline.add(text)
        src = event('current', 'Use that same kitchen filter model for the upstairs sink.')
        expected = 'The upstairs sink uses FX-204.'
        batch = [claim(expected, src.content, 'upstairs')]
        journals = ['support-True', 'retry-filter']
    else:
        subject, expected, unsupported = MEMORIES[3]
        src = event('current', expected)
        batch = [claim(t, expected, subject) for t in (expected, unsupported)]
        journals = ['memory-3-xy', 'retry-locker', 'memory-3-yx']

    def transport(url, token, payload, timeout):
        saved = live[journals[phase]]
        def subject_of(question):
            instructions = question['instructions']
            return (instructions.get('prior') or instructions['candidate'])['content']
        by_claim = {(k.split('_')[0], subject_of(q)): saved['answers'][k]
                    for k, q in saved['payload']['questions'].items()}
        return {'answers': {k: by_claim[k.split('_')[0], subject_of(q)] for k, q in payload['questions'].items()}}

    reviewer = s.JevCriterionDecisionProvider(s.SystemOneSettings(api_key='fixture'), transport=transport)
    for phase, name in enumerate(journals):
        memory_store = reopen()
        assert not memory_store.store.processed(owner, 'conversation:' + src.event_id)
        assert {r.content for r in memory_store.recall(owner, historical=True)} == baseline
        assert not memory_store.recall('other', historical=True)
        if case == 'filter':
            memory_store.support_selector = reviewer.select_memory_support
        else:
            memory_store.reviewer = reviewer.review_memory_candidates
        if phase < len(journals) - 1:
            with pytest.raises(ValueError, match='ambiguous_memory_'):
                memory_store.process_event(src, owner)
        else:
            memory_store.process_pending(owner)
    restored = reopen()
    assert restored.store.processed(owner, 'conversation:' + src.event_id)
    restored.extractor = lambda *a, **kw: pytest.fail('processed input retried')
    restored.process_pending(owner)
    records = restored.recall(owner, historical=True)
    assert len(records) == len(baseline) + 1 and {r.content for r in records} == baseline | {expected}
    saved, = [r for r in records if r.content == expected]
    if case == 'filter':
        kitchen, = [r for r in records if r.content == 'The kitchen filter is FX-204.']
        assert saved.dependencies == (kitchen.memory_id,)
    else:
        assert not saved.dependencies
    assert not restored.recall('other', historical=True)
    log('recovery-' + case, vectors=journals, reopened=True, committed_once=True,
        dependency_count=len(saved.dependencies), other_visible=False)
