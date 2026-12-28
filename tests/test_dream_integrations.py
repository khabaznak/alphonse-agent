"""Private per-scope exploration in an isolated owner daemon, never real connected accounts."""
from datetime import timedelta
import json
import os

import pytest

from alphonse.agent_v2 import dream_access
from alphonse.agent_v2.core.inference import InferenceResult
from test_owner_gmail import f  # noqa: F401
from test_dreaming import rehearsal, record  # noqa: F401

BINDINGS = dict(gmail='a'*64, calendar='b'*64, home_assistant='c'*64, outlook='d'*64)
OFFER = dict(title='Prepare a packing list?', reason='You mentioned Tuesday rehearsals.',
             draft='Draft a list for my review.')


@pytest.fixture
def review(rehearsal, monkeypatch):
    r = rehearsal
    r.catalog = BINDINGS.copy()
    r.reads, r.steps = [], []
    r.replies = []
    r.now += timedelta(minutes=10)
    r.policy['scopes'] = [dict(frequency='daily', days=7, integrations=dict(BINDINGS))]
    monkeypatch.setattr(dream_access, 'catalog', lambda *a, **kw: r.catalog.copy())

    def read(runtime, owner, source, binding, start, finish, query, allowed):
        assert allowed() and binding == BINDINGS[source] and owner == 'owner'
        assert finish - start == timedelta(days=7)
        r.reads.append((source, query))
        text = {'gmail': 'Rehearsal packing list, bring music stands to Hall B',
                'calendar': 'Hall B rehearsal Tuesday at noon',
                'home_assistant': 'Home Assistant matching lights currently on · 1',
                'outlook': 'Unread count 12'}[source]
        return [dict(id='private-id', date=(finish-timedelta(hours=1)).isoformat(), text=text,
                     role=source)], True

    def generate(request):
        data = json.loads('{"evidence":' + request.prompt.split('{"evidence":', 1)[1])
        r.steps.append(data)
        assert not request.tools and 'private-id' not in request.prompt
        if request.metadata['activity'] == 'dream_explore':
            source, query = r.replies.pop(0)
            choice = dict(source=source, query=query, evidence_id=data['evidence'][-1]['id'])
        else:
            choice = {'offers': [dict(OFFER, source_ids=[e['id'] for e in data['evidence']])]}
        return InferenceResult(json_value=choice, usage=dict(input_tokens=10, output_tokens=4))
    monkeypatch.setattr(dream_access, 'read', read)
    r.model.generate_json = generate
    return r


def configure(r, approve=True):
    saved = r.call('set_dream_settings', **r.policy)
    assert saved['pending_consent']
    consent = r.call('list_dream_suggestions')['consent']
    assert consent['scopes'] == saved['scopes']
    assert r.call('dream_consent', revision=consent['revision'], approve=approve,
                  google_local_only=approve, household_permission=approve)['ok']
    r.now += timedelta(hours=1)


def test_permission_before_any_read_and_decline(review):
    r = review
    with pytest.raises(RuntimeError):
        r.call('set_dream_settings', **dict(r.policy, scopes=[dict(frequency='daily', days=1,
                                                                 integrations={'gmail': 'e'*64})]))
    saved = r.call('set_dream_settings', **r.policy)
    r.now += timedelta(hours=1)
    r.dream.tick()
    assert not r.steps and not r.reads
    for invalid in [dict(approve=True), dict(approve=True, training_disabled=False),
                    dict(approve=True, training_disabled=True, revision=0)]:
        with pytest.raises(RuntimeError):
            r.call('dream_consent', **{'revision': saved['revision'], **invalid})
    r.call('dream_consent', revision=saved['revision'], approve=False)
    with pytest.raises(RuntimeError):
        r.call('dream_consent', revision=saved['revision'], approve=True, training_disabled=True)
    assert 'integrations' not in r.call('get_dream_settings')['scopes'][0]
    assert not r.reads


def test_adaptive_chain_and_disconnection(review):
    r = review
    r.store.record(owner_user_id='owner', role='user', source='telegram',
                   source_message_id='tg', content='telegram-private', created_at=r.now.isoformat())
    configure(r)
    r.replies = [('gmail', 'rehearsal'), ('calendar', 'rehearsal'), ('finish','')]
    r.dream.tick()
    assert r.reads == [('gmail','rehearsal'), ('calendar','rehearsal')]
    assert 'Hall B' not in str(r.steps) and 'gmail' not in r.steps[1]['available']
    assert 'telegram-private' not in str(r.steps)
    assert '56 tokens' in r.call('get_dream_settings')['status']
    offer, = r.list()
    assert '_access' not in offer and [e.get('source') for e in offer['sources']] == [None,'Gmail','Google Calendar']
    assert r.call('dream_suggestion', action='draft', id=offer['id'])['ok']
    r.catalog.pop('gmail')
    assert not r.list()
    with pytest.raises(RuntimeError):
        r.call('dream_suggestion', action='validate', id=offer['id'])


def test_same_lookback_different_permissions(review):
    r = review
    r.policy['scopes'] = [dict(frequency=freq, days=7, integrations={k:BINDINGS[k]})
                          for freq,k in [('daily','calendar'),('weekly','gmail')]]
    configure(r)
    r.now += timedelta(days=1)
    r.replies = [('gmail','rehearsal'),('calendar','rehearsal')]
    r.dream.tick()
    r.dream.tick()
    assert [list(x['available']) for x in r.steps if 'available' in x] == [['gmail'],['calendar']]
    assert 'packing list' not in str(r.steps[2:])
    # Both scopes proposed the same draft. Skip the redundant second read.
    assert r.reads == [('gmail', 'rehearsal')]


def test_out_of_scope_selection_denied(review):
    r = review
    r.policy['scopes'][0]['integrations'].pop('gmail')
    configure(r)
    r.replies = [('gmail','unauthorized')]
    r.dream.tick()
    r.dream.tick()
    assert not r.reads and not r.list() and len(r.steps) == 1
    assert 'incomplete' in r.call('get_dream_settings')['status']


def test_mid_read_revocation(review, monkeypatch):
    r = review
    configure(r)
    r.replies = [('calendar','hall'), ('finish','')]
    def revoke(*args):
        r.catalog.pop('calendar')
        return [], False
    monkeypatch.setattr(dream_access, 'read', revoke)
    r.dream.tick()
    assert not r.list() and len(r.steps) == 3


def test_expiry_and_purge_suppression(review):
    r = review
    configure(r)
    r.replies = [('gmail','rehearsal'), ('finish','')]
    r.dream.tick()
    r.call('dream_suggestion', id=r.list()[0]['id'], action='dismiss')
    r.now += timedelta(days=1)
    assert not r.list()
    with r.queue._connect() as conn:
        raw = conn.execute('SELECT proposal FROM v2_dream_offers').fetchone()[0]
        assert 'Hall B' not in raw and 'draft' not in raw and '_suppressed' in raw
    r.catalog.clear()
    assert not r.list()
    with r.queue._connect() as conn:
        assert not conn.execute('SELECT 1 FROM v2_dream_offers').fetchone()


@pytest.mark.skipif(not os.getenv('ALPHONSE_DREAM_DOJO_MODEL'), reason='explicit live model required')
def test_live_discovery(review):
    from alphonse.agent_v2.inference_settings import InferenceSettingsRecord, build_inference_router_from_settings
    r = review
    r.dream.runtime.core.inference = build_inference_router_from_settings(
        InferenceSettingsRecord(model_id=os.environ['ALPHONSE_DREAM_DOJO_MODEL']))
    r.policy['provider'] = r.call('get_dream_settings')['provider']
    r.store.delete(event_id=r.event.event_id, owner_user_id='owner')
    record(r.store, 'I keep forgetting what to pack for rehearsal. Each week I hunt down the '
           'rehearsal packing list email and compare it with the room on my calendar. '
           'I would love a checklist to look over before leaving.', r.now)
    configure(r)
    r.dream.tick()
    print(json.dumps(dict(reads=r.reads, offers=r.list(), status=r.call('get_dream_settings')['status'])))
    assert {k for k, _ in r.reads} == {'gmail','calendar'}
    assert len(r.list()) == 1
    with r.queue._connect() as conn:
        assert not conn.execute('SELECT 1 FROM v2_inbound_messages').fetchone()


@pytest.mark.parametrize('fallback', [True, False])
def test_incomplete_and_independent_local_scope(review, monkeypatch, fallback):
    r = review
    r.policy['scopes'] = [dict(frequency='daily', days=7),
                          dict(frequency='weekly', days=7, integrations=dict(BINDINGS))]
    configure(r)
    r.now += timedelta(days=1)
    r.replies = [('gmail', 'rehearsal')]
    if fallback:
        r.replies.append(('calendar', 'rehearsal'))
    r.replies.append(('finish',''))
    original = dream_access.read

    def partial(*args):
        if args[2] == 'gmail':
            return [], False
        return original(*args)
    monkeypatch.setattr(dream_access, 'read', partial)
    r.dream.tick()
    assert all('gmail' not in step.get('observations', {}) for step in r.steps)
    assert '(incomplete)' in r.list()[0]['sources'][1]['text']
    assert 'gmail' not in r.steps[1]['available']
    assert len(r.reads) == int(fallback)
    r.dream.tick()
    assert 'Hall B' not in str(r.steps[-1])
    status = r.call('get_dream_settings')['status']
    assert 'Daily' in status and 'Weekly' in status and 'gmail' in status


def test_no_lead_or_selection_requires_no_provider_read(review):
    r = review
    configure(r)
    r.replies = [('finish', '')]
    r.dream.tick()
    assert not r.reads and len(r.steps) == 2


def test_pending_grant_changed_before_confirmation(review):
    r = review
    saved = r.call('set_dream_settings', **r.policy)
    r.catalog['calendar'] = 'e'*64
    assert 'consent' not in r.call('list_dream_suggestions')
    with pytest.raises(RuntimeError):
        r.call('dream_consent', revision=saved['revision'], approve=True, training_disabled=True)
    r.now += timedelta(hours=1)
    r.dream.tick()
    assert not r.reads and not r.steps


def test_release_gate(rehearsal, monkeypatch, tmp_path):
    from hashlib import sha256
    from alphonse.agent_v2 import dream_sources
    r = rehearsal
    r.now += timedelta(minutes=10)
    monkeypatch.setenv('CODEX_HOME', str(tmp_path))
    auth = tmp_path / 'auth.json'
    auth.write_bytes(b'fixture-one')
    monkeypatch.setattr(dream_sources, 'catalog', lambda *a, **kw: BINDINGS.copy())
    settings = lambda: r.call('get_dream_settings')
    assert set(settings()['integrations']) == {'gmail', 'calendar'}
    (tmp_path / 'alphonse-dream-lights.sha256').write_text(sha256(auth.read_bytes()).hexdigest())
    grants = settings()['integrations']
    assert set(grants) == {'home_assistant','gmail','calendar'}
    scope = dict(frequency='daily', days=7, integrations={'gmail': BINDINGS['gmail']})
    r.policy['scopes'] = [scope]
    with pytest.raises(RuntimeError):
        r.call('set_dream_settings', **r.policy)
    scope['integrations'] = grants
    saved = r.call('set_dream_settings', **r.policy)
    with pytest.raises(RuntimeError):
        r.call('dream_consent', revision=saved['revision'], approve=True)
    r.call('dream_consent', revision=saved['revision'], approve=True, household_permission=True, google_local_only=True)
    r.now += timedelta(hours=1)
    auth.write_bytes(b'fixture-two')
    r.dream.tick()
    assert 'home_assistant' not in settings()['integrations'] and not r.model.inputs
    auth.write_bytes(b'fixture-one')
    assert settings()['scopes'][0]['integrations'] != grants
    r.now += timedelta(days=1)
    r.dream.tick()
    assert not r.model.inputs


@pytest.mark.skipif(not os.getenv('ALPHONSE_DREAM_DOJO_MODEL'), reason='explicit live model required')
def test_live_lights(review):
    from alphonse.agent_v2.inference_settings import InferenceSettingsRecord, build_inference_router_from_settings
    r = review
    r.dream.runtime.core.inference = build_inference_router_from_settings(
        InferenceSettingsRecord(model_id=os.environ['ALPHONSE_DREAM_DOJO_MODEL']))
    r.policy['provider'] = r.call('get_dream_settings')['provider']
    r.policy['scopes'][0]['integrations'] = {'home_assistant': BINDINGS['home_assistant']}
    r.store.delete(event_id=r.event.event_id, owner_user_id='owner')
    record(r.store, 'We keep forgetting the garage lights after rehearsal. I would like help '
           'remembering to check them before bed if any garage lights are still on. '
           'Please leave control of the lights to me.', r.now)
    configure(r)
    r.dream.tick()
    print(json.dumps(dict(reads=r.reads, offers=r.list(), status=r.call('get_dream_settings')['status'])))
    assert len(r.reads) == 1 and 'garage' in r.reads[0][1].casefold()
    assert len(r.list()) == 1
    with r.queue._connect() as conn:
        assert not conn.execute('SELECT 1 FROM v2_inbound_messages').fetchone()
