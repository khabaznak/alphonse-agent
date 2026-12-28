"""Owner IPC. Synthetic Google records only, even for the opt-in subscription rehearsal."""
from datetime import datetime, timedelta
import json
import os

import pytest

from alphonse.agent_v2 import dream_access
from alphonse.agent_v2.core.inference import InferenceResult
from alphonse.agent_v2.inference_settings import InferenceSettingsRecord, build_inference_router_from_settings
from test_dream_blind import FIXTURE, GRANTS, NOW
from test_dream_google_local import google, local_session, MARKER  # noqa: F401
from test_dreaming import rehearsal, record  # noqa: F401
from test_owner_gmail import f  # noqa: F401


@pytest.mark.skipif(not os.getenv("ALPHONSE_PLUS_DOJO_MODEL"), reason="opt-in synthetic subscription test")
@pytest.mark.parametrize("resolved,preview", [(False, 250), (False, 350), (True, 350)])
def test_subscription(rehearsal, monkeypatch, resolved, preview):
    r = rehearsal
    data = json.loads(FIXTURE.read_text())
    if resolved:
        data['inbox'].append(dict(date='2027-01-10T15:22:00-06:00', subject='Faro · Renovación emitida FA-3816',
                                  body='Marina, quedó emitida la renovación del Mazda. Pago recibido. Saldo cero.'))
    with r.queue._connect() as conn:
        conn.execute("DELETE FROM v2_conversation_events WHERE owner_user_id='owner'")
    for msg in data['messages']:
        record(r.store, msg['text'], datetime.fromisoformat(msg["date"]))
    for i, text in enumerate(data['memories']):
        record(r.store, text, NOW - timedelta(days=45+i))
    rt = r.dream.runtime
    rt.core.inference = build_inference_router_from_settings(
        InferenceSettingsRecord(model_id=os.environ['ALPHONSE_PLUS_DOJO_MODEL']))
    original = rt.core.inference.generate_json
    calls = []

    def capture(request):
        assert not request.tools and request.metadata['dream_file_session']
        result = original(request)
        calls.append([request.metadata['activity'], result.usage])
        return result

    def review(runtime, owner, source, binding, start, finish, allowed):
        assert allowed() and owner == 'owner' and binding == GRANTS[source]
        batch = []
        for i, msg in enumerate(data['inbox' if source == 'gmail' else 'calendar']):
            date = msg.get('date') or msg['start']
            if start <= datetime.fromisoformat(date) < finish:
                text = msg['subject'] + ' · ' + msg['body'][:preview] if source == 'gmail' else msg['title']
                batch.append(dict(role=source, id=str(i), text=text, date=date))
        return batch, True

    monkeypatch.setattr(rt.core.inference, 'generate_json', capture)
    monkeypatch.setattr(dream_access, 'catalog', lambda *a, **kw: GRANTS.copy())
    monkeypatch.setattr(dream_access, 'google_accounts', lambda *a, **kw: {})
    monkeypatch.setattr(dream_access, 'review', review)
    r.now = NOW - timedelta(hours=2)
    r.policy.update(provider=r.call('get_dream_settings')['provider'],
                    scopes=[dict(frequency='daily', days=365, integrations=GRANTS, google_reasoning=True)])
    saved = r.call('set_dream_settings', **r.policy)
    assert dream_access.reasoning_available(), 'CLI file session unavailable'
    assert r.call('list_dream_suggestions')['consent']['scopes'] == r.policy['scopes']
    r.call('dream_consent', revision=saved['revision'], approve=True, google_reasoning=True)
    r.now = NOW
    r.dream.tick()
    private = [item for item in r.list() if item.get('private_only')]
    print(json.dumps(dict(resolved=resolved, preview=preview, calls=calls, private=private, status=r.call('get_dream_settings')['status']),
                     ensure_ascii=False))
    assert any(activity == 'dream_google_review' for activity, _ in calls)
    assert all('draft' not in item for item in private)


def pending(r, sources=('gmail', 'calendar'), mixed=False):
    scopes = [dict(frequency='daily', days=7, google_reasoning=True,
                   integrations={key: r.grants[key] for key in sources})]
    if mixed:
        scopes.append(dict(frequency='weekly', days=7, integrations={'calendar': r.grants['calendar']}))
    r.policy.update(scopes=scopes)
    saved = r.call('set_dream_settings', **r.policy)
    assert saved['pending_consent']
    consent = r.call('list_dream_suggestions')['consent']
    assert consent['scopes'] == scopes and consent['timezone'] and consent['windowed'] == r.policy['windowed']
    assert set(consent['google_accounts']) == set().union(*(s['integrations'] for s in scopes))
    return saved['revision']


def enable(r, sources=('gmail', 'calendar')):
    r.call('dream_consent', revision=pending(r, sources), approve=True, google_reasoning=True)
    r.now += timedelta(hours=1)
    previous = r.model.generate_json
    r.prompts = []

    def generate(request):
        if request.metadata['activity'] != 'dream_google_review':
            assert MARKER not in request.prompt
            return previous(request)
        assert not request.tools and request.metadata['dream_file_session']
        r.prompts.append(request.prompt)
        data = json.loads('{"as_of":' + request.prompt.split('{"as_of":', 1)[1])
        refs = [row['id'] for row in data['evidence'] if row['role'] in GRANTS]
        assert 'a@example.invalid' not in request.prompt
        return InferenceResult(json_value={'offers': [dict(title='Check pottery?',
            reason='PRIVATE_FINDING', source_ids=refs)]}, usage={'input_tokens': 5, 'output_tokens': 5})
    r.model.generate_json = generate


@pytest.mark.parametrize('mixed', [True, False])
def test_separate_permission(google, mixed):
    r = google
    revision = pending(r, ('gmail',), mixed)
    for fields in [{}, dict(google_local_only=True), dict(google_reasoning=1, google_local_only=True),
                   *([dict(google_reasoning=True)] if mixed else [])]:
        with pytest.raises(RuntimeError):
            r.call('dream_consent', revision=revision, approve=True, **fields)
    r.now += timedelta(hours=1)
    r.dream.tick()
    assert not (r.steps or r.mail.calls or r.calendar.calls)
    r.call('dream_consent', revision=revision, approve=False)
    assert all(not s.get('google_reasoning') and not s.get('integrations')
               for s in r.call('get_dream_settings')['scopes'])


@pytest.mark.parametrize('sources', [('gmail',), ('calendar',), ('gmail','calendar')])
def test_private_google_review(google, sources):
    r = google
    enable(r, sources)
    r.dream.tick()
    assert bool(r.mail.calls) == ('gmail' in sources) and bool(r.calendar.calls) == ('calendar' in sources)
    assert len(r.prompts) == 1 and MARKER in r.prompts[0]
    card, = [item for item in r.list() if item.get('private_only')]
    assert 'draft' not in card and MARKER not in str(card) and card['reason'] == 'PRIVATE_FINDING'
    assert len(card['sources']) == len(sources)
    with r.queue._connect() as conn:
        stored = str([tuple(row) for table in ['v2_dream_policy','v2_dream_offers']
                      for row in conn.execute(f'SELECT * FROM {table}')])
        assert 'PRIVATE_FINDING' not in stored and MARKER not in stored
    with pytest.raises(RuntimeError):
        r.call('dream_suggestion', id=card['id'], action='draft')
    r.call('dream_suggestion', id=card['id'], action='dismiss')
    assert not any(item.get('private_only') for item in r.list())


@pytest.mark.parametrize('when', ['during', 'after', 'expired'])
def test_private_revocation(google, when):
    r = google
    enable(r)
    original = r.model.generate_json

    def generate(request):
        result = original(request)
        if when == 'during' and request.metadata['activity'] == 'dream_google_review':
            r.revoke()
            assert request.cancel_checker()
        return result

    r.model.generate_json = generate
    r.dream.tick()
    assert r.prompts
    if when != 'during':
        assert any(item.get('private_only') for item in r.list())
        if when == 'after':
            r.revoke()
        else:
            r.now += timedelta(days=1)
    assert not any(item.get('private_only') for item in r.list())
