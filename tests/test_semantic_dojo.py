"""Real subscription planner, real Mac classifier, synthetic Google records."""
from datetime import datetime, timedelta
import json
import os

import pytest

from alphonse.agent_v2 import dream_access, dream_semantic
from alphonse.agent_v2.inference_settings import InferenceSettingsRecord, build_inference_router_from_settings
from test_dream_blind import FIXTURE, GRANTS, NOW
from test_dreaming import rehearsal, record  # noqa: F401
from test_owner_gmail import f  # noqa: F401


@pytest.mark.skipif(not os.getenv('ALPHONSE_DREAM_DOJO_MODEL'), reason='explicit live model required')
@pytest.mark.parametrize('resolved', [False, True])
def test_device_review(rehearsal, monkeypatch, resolved):
    r = rehearsal
    data = json.loads(FIXTURE.read_text())
    assert dream_semantic.available()
    with r.queue._connect() as conn:
        conn.execute("DELETE FROM v2_conversation_events WHERE owner_user_id='owner'")
    for msg in data['messages']:
        record(r.store, msg['text'], datetime.fromisoformat(msg["date"]))
    for i, text in enumerate(data['memories']):
        record(r.store, text, NOW - timedelta(days=45+i))
    rt = r.dream.runtime
    rt.core.inference = build_inference_router_from_settings(
        InferenceSettingsRecord(model_id=os.environ['ALPHONSE_DREAM_DOJO_MODEL']))
    original = rt.core.inference.generate_json
    reads = []

    def capture(request):
        assert not request.tools and not reads
        assert all(word not in request.prompt for word in ('FA-3816', '18,960', '22,657', 'renovación'))
        return original(request)

    def review(runtime, owner, source, binding, start, finish, allowed):
        assert allowed() and owner == 'owner' and binding == GRANTS[source]
        reads.append(source)
        rows = []
        for i, msg in enumerate(data['inbox' if source == 'gmail' else 'calendar']):
            date = msg.get('date', msg.get('start'))
            if start <= datetime.fromisoformat(date) < finish:
                text = msg['subject'] + ' · ' + msg['body'] if source == 'gmail' else msg['title']
                rows.append(dict(id=source+str(i), date=date, role=source, text=text))
        return rows, True

    if resolved:
        data['inbox'].append(dict(date='2027-01-10T15:22:00-06:00', subject='Faro · Renovación emitida FA-3816',
                                  body='Marina, quedó emitida la renovación del Mazda. Pago recibido. Saldo cero.'))
    monkeypatch.setattr(rt.core.inference, 'generate_json', capture)
    monkeypatch.setattr(dream_access, 'catalog', lambda *a, **kw: GRANTS.copy())
    monkeypatch.setattr(dream_access, 'review', review)
    r.now = NOW - timedelta(hours=2)
    r.policy.update(provider=r.call('get_dream_settings')['provider'],
                    scopes=[dict(frequency='daily', days=365, integrations=GRANTS, semantic=True)])
    saved = r.call('set_dream_settings', **r.policy)
    r.call('dream_consent', revision=saved['revision'], approve=True, google_local_only=True, semantic_review=True)
    r.now = NOW
    r.dream.tick()
    items = [o for o in r.list() if o.get('private_only')]
    print(json.dumps(dict(resolved=resolved, status=r.call('get_dream_settings')['status'],
                          reads=reads, offers=items), ensure_ascii=False))
    assert set(reads) == set(GRANTS)
    assert not any('draft' in item for item in items)
    assert ('3,697.20' in str(items) and '19.5%' in str(items)) is not resolved
    if resolved:
        assert 'FA-3816' not in str(items)
    with r.queue._connect() as conn:
        assert 'FA-3816' not in str([r[0] for r in conn.execute('select proposal from v2_dream_offers')])
        assert not conn.execute('select 1 from v2_inbound_messages').fetchone()
