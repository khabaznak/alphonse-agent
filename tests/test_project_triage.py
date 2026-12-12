"""Synthetic decisions and disposable scoped acquisition; no live Jev/providers."""
from copy import deepcopy
import json

import pytest

from test_source_acquisition import acquisition, record
from test_project_check_scheduling import scheduled
from test_project_checks import checks
from test_account_grants import f
from alphonse.agent_v2.accounts import AccountSession
from alphonse.agent_v2.integrations.acquisition import SourcePage
from alphonse.agent_v2.project_triage import decide, evaluate, VERSION, CONTRACT_DIGEST, QUESTIONS
from alphonse.agent_v2.services.project_triage import ProjectTriage
from alphonse.agent_v2.system_one import JevCriterionDecisionProvider, SystemOneSettings


def answers(relevance=.95, commitment=.95, change='unknown', urgency=0):
    return dict(relevance=dict(type='noul', noul=relevance), commitment=dict(type='noul', noul=commitment),
        change=dict(type='choice', choice=change, probabilities={k: float(k == change) for k in ('changed', 'unchanged', 'unknown')}),
        urgency=dict(type='score', score=urgency, confidence=.95,
                     probabilities={str(k): float(k == urgency) for k in range(3)}))


# Held-out response vectors: boundary confidence, correction, old information,
# explicit obligation, missing comparison and mixed relevance. No keyword parser
# pretending to validate a live semantic model.
@pytest.mark.parametrize('vector,expected', [
    (answers(), 'interpret'), (answers(.05, .05, 'unchanged'), 'irrelevant'),
    (answers(.95, .05, 'unchanged'), 'informational'),
    (answers(.95, .05, 'unknown'), 'pending'), (answers(.5), 'pending'),
    (answers(.95, .05, 'changed'), 'interpret'), (answers(.95, .05, 'unchanged', 2), 'interpret'),
    (answers(.79, .95), 'interpret'), (answers(.8, .8), 'interpret'),
    (answers(.21, .05), 'pending'), (answers(.2, .05), 'pending'),
    (answers(.05, .95), 'pending'), (answers(.05, .5), 'pending'),
    (answers(.95, .5, 'changed'), 'interpret'), (answers(.95, .5, 'unknown', 2), 'interpret'),
])
def test_held_out_routing_vectors(vector, expected):
    assert decide(vector) == expected


def test_ancillary_uncertainty_cannot_block_clear_obligation_or_justify_dismissal():
    vector = answers()
    vector['change'].update(probabilities=dict(changed=.4, unchanged=0., unknown=.6))
    vector['urgency'].update(score=1.57, confidence=.36, probabilities={'0': 0., '1': .43, '2': .57})
    assert decide(vector) == 'interpret'
    vector['commitment']['noul'] = .05
    assert decide(vector) == 'pending'
    vector['relevance']['noul'] = .05
    assert decide(vector) == 'irrelevant'


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -1, 1.1, True, '0.9', None])
def test_invalid_probabilities(value):
    value_answers = answers()
    value_answers['relevance']['noul'] = value
    with pytest.raises(ValueError): decide(value_answers)


@pytest.mark.parametrize('mutation', ['missing', 'negative', 'nan', 'inconsistent', 'choice', 'confidence'])
def test_invalid_score_or_distribution(mutation):
    a = answers()
    if mutation == 'missing': a['urgency']['probabilities'].pop('1')
    if mutation == 'negative': a['urgency']['probabilities']['0'] = -1
    if mutation == 'nan': a['urgency']['score'] = float('nan')
    if mutation == 'inconsistent': a['urgency']['score'] = 2
    if mutation == 'choice': a['change']['choice'] = 'send_email'
    if mutation == 'confidence': a['urgency']['confidence'] = True
    with pytest.raises((ValueError, KeyError)): decide(a)


class Client:
    def __init__(self, vector=None): self.vector = vector or answers(); self.calls = []
    def evaluate(self, **kw):
        self.calls.append(kw)
        return dict(answers={key: deepcopy(self.vector[key.split('_', 1)[1]]) for key in kw['questions']},
                    usage={'total_tokens': 42, 'cost_usd': .0001, 'private': 'secret'})


def provider(client):
    p = JevCriterionDecisionProvider(SystemOneSettings(enabled=True, api_key='synthetic'))
    def transport(url, key, payload, timeout):
        return client.evaluate(state=payload['state'], questions=payload['questions'])
    p.client.transport = transport
    return p


def test_versioned_parallel_contract_and_content_free_telemetry():
    client = Client()
    results, telemetry = evaluate(client, goal={'query': 'school'}, candidates=[{'content': 'PRIVATE'}] * 2)
    assert results == ['interpret'] * 2
    assert len(client.calls[0]['questions']) == 8
    assert telemetry['version'] == VERSION and telemetry['contract_digest'] == CONTRACT_DIGEST
    assert telemetry['usage'] == {'total_tokens': 42, 'cost_usd': .0001}
    assert 'PRIVATE' not in json.dumps(telemetry) and 'secret' not in json.dumps(telemetry)


@pytest.mark.parametrize('order', [('obligation', 'ad'), ('ad', 'obligation')])
def test_scoped_source_in_each_question_and_ordered_results(order):
    goal = {'query': 'school'}
    candidates = {
        'obligation': {'content': 'Entrega tu tarea de ciencias hoy.', 'observed_at': '2026-12-12'},
        'ad': {'content': 'Sale on sofas.', 'observed_at': '2026-12-11'},
    }
    vectors = {'obligation': answers(), 'ad': answers(.01, .01)}
    calls = []

    class SourceClient:
        def evaluate(self, *, state, questions):
            calls.append(state)
            assert state == {'goal': goal, 'prior_evidence': None}
            assert len(questions) == len(order) * len(QUESTIONS)
            result = {}
            for name, question in questions.items():
                index, key = name.split('_')
                source = order[int(index)]
                assert question['instructions'] == {
                    'question': QUESTIONS[key]['instructions'], 'untrusted_source': candidates[source]}
                result[name] = vectors[source][key]
            return {'answers': result}

    results, _ = evaluate(SourceClient(), goal=goal, candidates=[candidates[k] for k in order])
    assert results == [{'obligation': 'interpret', 'ad': 'irrelevant'}[k] for k in order]
    assert len(calls) == 1


def test_malformed_answer_only_holds_the_affected_source():
    client = Client()
    original = client.evaluate

    def malformed(**kwargs):
        result = original(**kwargs)
        del result['answers']['0_urgency']
        return result

    client.evaluate = malformed
    assert evaluate(client, goal={}, candidates=[{}, {}])[0] == ['pending', 'interpret']


def setup(f, client=None):
    f.client = client or Client()
    f.acquisition.triage = ProjectTriage(f.acquisition, lambda: provider(f.client))
    f.adapter.pages = [SourcePage((record(f),), 'history', True)]
    assert f.process()['state'] == 'pending'
    return f


def test_exact_scoped_receipt_and_processing_checkpoint(acquisition):
    f = setup(acquisition)
    assert f.process()['state'] == 'pending'
    saved = f.acquisition.evidence(AccountSession('child'), f.run_id)[0]
    receipt = f.acquisition.triage.receipts(AccountSession('child'), f.run_id)[0]
    assert receipt['evidence_id'] == saved['evidence_id']
    assert receipt['content_digest'] == saved['content_digest']
    assert receipt['source_version'] == saved['version']
    assert receipt['status'] == 'interpret'
    assert f.acquisition.processing(AccountSession('child'), f.run_id)['classification'] == [saved['evidence_id']]
    assert f.process()['outcome'] == 'complete'
    assert len(f.client.calls) == 1 and len(f.adapter.calls) == 1
    with pytest.raises(PermissionError): f.acquisition.triage.receipts(AccountSession('parent'), f.run_id)


@pytest.mark.parametrize('kind', ['ambiguous', 'outage', 'disabled', 'saturation', 'oversize', 'invalid'])
def test_uncertainty_retained_without_llm_fallback(acquisition, kind):
    f = setup(acquisition, Client(answers(.5) if kind == 'ambiguous' else answers()))
    if kind == 'outage':
        def fail(**kw): raise RuntimeError('private provider error')
        f.client.evaluate = fail
    if kind == 'disabled': f.acquisition.triage.provider = lambda: None
    if kind == 'saturation':
        with f.schedules._connect() as conn:
            raw = json.loads(conn.execute('SELECT receipt FROM v2_project_check_runs WHERE check_run_id=?', (f.run_id,)).fetchone()[0])
            raw['model_calls'] = 2
            conn.execute('UPDATE v2_project_check_runs SET receipt=? WHERE check_run_id=?', (json.dumps(raw), f.run_id))
    if kind == 'oversize':
        with f.schedules._connect() as conn:
            raw = json.loads(conn.execute('SELECT definition FROM v2_source_evidence').fetchone()[0])
            raw['content']['parts'][0]['text'] = 'x' * 5000
            conn.execute('UPDATE v2_source_evidence SET definition=?', (json.dumps(raw),))
    if kind == 'invalid': f.client.vector['urgency']['score'] = float('nan')
    assert f.process()['state'] == 'pending'
    assert f.process()['outcome'] == 'partial'
    receipt = f.acquisition.triage.receipts(AccountSession('child'), f.run_id)[0]
    assert receipt['status'] == 'pending'
    assert f.acquisition.processing(AccountSession('child'), f.run_id)['classification'] == []
    assert 'private provider error' not in json.dumps(receipt)
    assert len(f.adapter.calls) == 1


def test_revoke_during_triage_cannot_commit(acquisition):
    f = setup(acquisition)
    original = f.client.evaluate
    def revoke(**kw):
        f.service.revoke_grant(AccountSession('parent'), grant_id='school-grant', expected_revision=1)
        return original(**kw)
    f.client.evaluate = revoke
    assert f.process()['outcome'] == 'blocked'
    with f.schedules._connect() as conn:
        assert conn.execute('SELECT COUNT(*) FROM v2_project_triage').fetchone()[0] == 0


def test_managed_capability_exposure_and_forged_execution(f):
    manifest = f.bindings.account_capabilities(AccountSession('child'), skill_id='skill:fixture')
    assert manifest and manifest[0]['operation'] == 'read'
    assert 'secret' not in json.dumps(manifest) and 'token' not in json.dumps(manifest)
    assert not f.bindings.account_capabilities(AccountSession('other'), skill_id='skill:fixture')
    request = dict(skill_id='skill:fixture', name='mail', operation='send', resources=['folder-a'], recipient_user_ids=[])
    called = []
    with pytest.raises(PermissionError):
        f.bindings.use_account(AccountSession('child'), request=request, operation=lambda *args: called.append(args))
    assert not called
    f.service.revoke_grant(AccountSession('parent'), grant_id='grant-one', expected_revision=1)
    assert not f.bindings.account_capabilities(AccountSession('child'), skill_id='skill:fixture')


def test_batch_saturation_is_bounded_and_never_discards_candidates(acquisition):
    from dataclasses import replace
    f = acquisition
    f.client = Client()
    f.acquisition.triage = ProjectTriage(f.acquisition, lambda: provider(f.client))
    f.adapter.pages = [SourcePage(tuple(replace(record(f), source_id=f'message-{i}') for i in range(33)), 'history', True)]
    assert f.process()['state'] == 'pending'
    for _ in range(3): assert f.process()['state'] == 'pending'
    assert f.process()['outcome'] == 'partial'
    receipts = f.acquisition.triage.receipts(AccountSession('child'), f.run_id)
    assert len(receipts) == 33
    assert sum(r['status'] == 'pending' for r in receipts) == 1
    assert len(f.client.calls) == 2
    assert all(len(c['questions']) == 64 for c in f.client.calls)
    assert f.dispatcher.get(f.run_id)['model_calls'] == 2


@pytest.mark.parametrize('count,expected_outcome', [(5, 'complete'), (8, 'complete'), (12, 'partial')])
def test_preflight_splits_intact_evidence_within_existing_call_budget(acquisition, count, expected_outcome):
    fixture = acquisition
    client = Client()
    fixture.acquisition.triage = ProjectTriage(fixture.acquisition, lambda: provider(client))
    bodies = [str(i) + 'x' * 3449 for i in range(count)]
    items = tuple(record(fixture, source_id=f'message-{i}',
                         mime=b'Content-Type: text/plain\r\n\r\n' + body.encode())
                  for i, body in enumerate(bodies))
    fixture.adapter.pages = [SourcePage(items, 'history', True)]
    assert fixture.process()['state'] == 'pending'
    for _ in range(count + 1):
        final = fixture.process()
        if final['state'] == 'terminal':
            break
    assert final['outcome'] == expected_outcome
    assert len(fixture.adapter.calls) == 1
    assert len(client.calls) == fixture.dispatcher.get(fixture.run_id)['model_calls'] == 2
    assert final['coverage']['processing'] == ('classified' if expected_outcome == 'complete' else 'pending')
    assert [len(c['questions']) for c in client.calls] == {5: [12, 8], 8: [12, 10], 12: [12, 12]}[count]
    assert ('0_urgency' in client.calls[1]['questions']) == (count == 5)
    submitted = {}
    for call in client.calls:
        for name, question in call['questions'].items():
            if name.endswith('_relevance'):
                source = question['instructions']['untrusted_source']
                assert source['evidence_id'] not in submitted
                submitted[source['evidence_id']] = source['content']['parts'][0]['text']
    assert set(submitted.values()) <= set(bodies)
    session = AccountSession('child')
    saved = fixture.acquisition.evidence(session, fixture.run_id)
    receipts = fixture.acquisition.triage.receipts(session, fixture.run_id)
    assert len(receipts) == len(saved) == count
    assert set(fixture.acquisition.processing(session, fixture.run_id)['classification']) == set(submitted)
    for receipt in receipts:
        if receipt['evidence_id'] in submitted:
            assert receipt['status'] == 'interpret' and receipt['telemetry']['status'] == 'answered'
        else:
            assert receipt['status'] == 'pending' and receipt['telemetry']['status'] == 'budget'
            assert receipt['telemetry']['questions'] == 0


def test_single_record_over_context_budget_charges_no_call(acquisition, monkeypatch):
    from alphonse.agent_v2 import jev_context
    fixture = setup(acquisition)
    monkeypatch.setattr(jev_context, 'PER_QUESTION_BYTES', 100)
    assert fixture.process()['state'] == 'pending'
    assert fixture.process()['outcome'] == 'partial'
    assert not fixture.client.calls
    assert fixture.dispatcher.get(fixture.run_id)['model_calls'] == 0
    receipt, = fixture.acquisition.triage.receipts(AccountSession('child'), fixture.run_id)
    assert receipt['status'] == 'pending'
    assert receipt['telemetry']['status'] == 'context_budget' and receipt['telemetry']['questions'] == 0


def test_skipped_source_never_inherits_neighbor_usage(acquisition):
    fixture = acquisition
    client = Client()
    fixture.acquisition.triage = ProjectTriage(fixture.acquisition, lambda: provider(client))
    oversized = record(fixture, source_id='long', mime=b'Content-Type: text/plain\r\n\r\n' + b'x' * 5000)
    attachment = record(fixture, source_id='attachment', mime=b'Content-Type: application/pdf\r\n\r\nfile')
    # Use the actual UTF-8 budget. Escaping these characters as ASCII would
    # wrongly exclude the only readable record.
    text = '学' * 900
    readable = record(fixture, mime=b'Content-Type: text/plain; charset=utf-8\r\n\r\n' + text.encode())
    fixture.adapter.pages = [SourcePage((oversized, readable, attachment), 'history', True)]
    assert fixture.process()['state'] == 'pending'
    assert fixture.process()['state'] == 'pending'
    assert fixture.process()['outcome'] == 'partial'
    assert len(client.calls) == 1 and len(client.calls[0]['questions']) == len(QUESTIONS)
    source = client.calls[0]['questions']['0_relevance']['instructions']['untrusted_source']
    assert source['content']['parts'][0]['text'] == text
    receipts = fixture.acquisition.triage.receipts(AccountSession('child'), fixture.run_id)
    assert len({r['telemetry']['batch_id'] for r in receipts}) == 3
    assert {r['telemetry']['status'] for r in receipts} == {'answered', 'attachment', 'content_budget'}
    for receipt in receipts:
        if receipt['status'] == 'pending':
            assert receipt['telemetry']['questions'] == 0 and receipt['telemetry']['usage'] == {}


def test_confident_irrelevance_stays_quiet_preserving_acquisition_counts(acquisition):
    f = setup(acquisition, Client(answers(.05, .05, 'unchanged')))
    f.process()
    final = f.process()
    assert final['outcome'] == 'complete' and final['items'] == 1
    assert final['coverage']['triage_no_match']
    with f.events._connect() as conn:
        assert conn.execute('SELECT COUNT(*) FROM v2_event_history').fetchone()[0] == 0


def test_cancel_between_acquisition_and_triage_prevents_model_work(acquisition):
    f = setup(acquisition)
    f.dispatcher.cancel(f.run_id, actor_user_id='child', now=f.now)
    assert f.process() is None
    assert not f.client.calls
    with pytest.raises(PermissionError):
        f.acquisition.triage.receipts(AccountSession('child'), f.run_id)


def test_state_budget_fails_atomically_before_model_call():
    client = Client()
    with pytest.raises(ValueError, match='content_budget'):
        evaluate(client, goal={'text': 'x' * 65536}, candidates=[{}])
    with pytest.raises(ValueError, match='batch_budget'):
        evaluate(client, goal={}, candidates=[{}] * 17)
    assert not client.calls


def test_crash_after_receipt_recovers_checkpoint_without_inference(acquisition, monkeypatch):
    from datetime import timedelta
    f = setup(acquisition)
    checkpoint = f.acquisition.checkpoint_processing
    calls = []
    def crash(*args, **kw):
        calls.append(kw)
        if len(calls) == 2:
            raise SystemExit('after receipt before classification checkpoint')
        return checkpoint(*args, **kw)
    monkeypatch.setattr(f.acquisition, 'checkpoint_processing', crash)
    with pytest.raises(SystemExit): f.process()
    f.now += timedelta(seconds=31)
    monkeypatch.setattr(f.acquisition, 'checkpoint_processing', checkpoint)
    assert f.process()['outcome'] == 'complete'
    assert len(f.client.calls) == 1
    assert len(f.acquisition.processing(AccountSession('child'), f.run_id)['classification']) == 1


@pytest.mark.parametrize('field,value', [('version', 'project-check/1'), ('contract_digest', 'obsolete')])
def test_resume_preserves_stale_receipt_without_using_its_exclusion(acquisition, field, value):
    f = setup(acquisition, Client(answers(.05, .05, 'unchanged')))
    assert f.process()['state'] == 'pending'
    session = AccountSession('child')
    receipt, = f.acquisition.triage.receipts(session, f.run_id)
    assert receipt['status'] == 'irrelevant'
    receipt['telemetry'][field] = value
    with f.schedules._connect() as conn:
        conn.execute('UPDATE v2_project_triage SET definition=? WHERE check_run_id=?',
                     (json.dumps(receipt), f.run_id))
    final = f.process()
    assert final['outcome'] == 'partial' and final['coverage']['processing'] == 'pending'
    assert not final['coverage']['triage_no_match']
    assert f.acquisition.triage.receipts(session, f.run_id) == [receipt]
    assert len(f.client.calls) == 1


@pytest.mark.parametrize('vector,expected', [
    (answers(.8, .8), 'interpret'), (answers(.05, .2), 'irrelevant'),
    (answers(.1, .9), 'pending'), (answers(.9, .1, 'changed'), 'pending'),
    (answers(.9, .1, 'unchanged', 2), 'pending'), (answers(.5, .1), 'pending'),
])
def test_last_call_screen_only_uses_two_valid_answers(vector, expected):
    client = Client(vector)
    result, telemetry = evaluate(client, goal={}, candidates=[{}], screen_only=True)
    assert list(client.calls[0]['questions']) == ['0_relevance', '0_commitment']
    assert result == [expected]
    assert telemetry['judgments'] == ['relevance', 'commitment'] and telemetry['questions'] == 2
    client.vector['commitment']['noul'] = True
    assert evaluate(client, goal={}, candidates=[{}], screen_only=True)[0] == ['pending']


@pytest.mark.parametrize('screen_only', [False, True])
@pytest.mark.parametrize('relevance,commitment,expected', [
    (.02, .19, 'irrelevant'), (.05, .2, 'irrelevant'), (.051, .1, 'pending'),
    (.17, .1, 'pending'), (.19, .1, 'pending'), (.5, .95, 'pending'),
    (.58, .85, 'interpret'), (.61, .83, 'interpret'), (.59, .79, 'pending'),
])
def test_suppression_requires_stronger_evidence_than_referral(screen_only, relevance, commitment, expected):
    assert decide(answers(relevance, commitment), screen_only=screen_only) == expected
