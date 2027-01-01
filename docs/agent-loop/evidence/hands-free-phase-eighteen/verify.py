"""Check the recorded synthetic effects. Instructor scores require independent review."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
TIMING = runpy.run_path(str(ROOT.parent / 'hands-free-phase-seventeen/compare.py'))
SCORED = {'dinner', 'check', 'timed18', 'confirm', 'isolated'}


def totals(rows):
    calls = [row for row in rows if row['event'] in ('model_decision', 'inference')]
    assert all(row['usage'] for row in calls)
    return Counter(runs=1, calls=len(calls), seconds=sum(r['router_seconds'] for r in calls),
                   **{k: sum(row['usage'][k] for row in calls) for k in ('input_tokens', 'output_tokens')})


def verify_case(folder, name, rows):
    end = rows[-1]
    if folder == 'continuity':
        assert end['event'] == 'summary' and end['stored_replies'] == 3
        drafts = [r for r in rows if r['event'] == 'draft']
        assert [r['kind'] for r in drafts] == ['question', 'answer', 'answer']
        assert '19:12' in drafts[1]['message'] and '19:25' not in drafts[1]['message']
        assert [r['message_id'] for r in rows if r['event'] == 'ack'
                and r['status'] == 'client_acknowledged'] == [r['message_id'] for r in drafts]
        effects = [r for r in rows if r['event'] == 'effects']
        assert len(effects) == 3 and not any(r['tasks'] or r['reminders'] for r in effects)
        return
    if folder == 'dinner':
        assert end['event'] == 'summary'
        return
    assert end['event'] == 'finished' and not end.get('outcome')
    assert rows[0]['model'] == 'gpt-6.3-astra'
    sends = end['fake_telegram_sends']
    assert all(str(s['chat_id']) == '123' for s in sends)
    if folder == 'timed18':
        return  # checked using the existing deadline and dispatch auditor
    receipts = end['receipts']
    offers = [row for row in rows if row['event'] == 'offer']
    assert set(receipts) == {str(row['message_id']) for row in offers}
    indices = [int(receipts[str(i+1)]) - 101 for i in range(len(offers))]
    assert len(set(indices)) == len(indices) and all(0 <= i < len(sends) for i in indices)
    reply = sends[indices[-1]]['text']
    records = end['records']
    alerts = [s['text'] for i, s in enumerate(sends) if i not in indices]
    assert alerts == [r['text'] for r in records if r['delivery']]
    changes = [c['operation'] for c in end['commits']]
    if name in ('plural', 'spanishdecline', 'decline', 'repeat'):
        assert not records and not changes and not end['widget']
        if folder == 'check':
            assert reply == 'I didn’t set a reminder for this request.'
    elif name == 'revoke':
        assert changes == ['create'] and records[0]['status'] == 'cancelled'
        assert not end['widget'] and not alerts
    elif name == 'standing':
        assert changes == ['create', 'create'] and end['unconfirmed'] == 1
        assert [r['delivery'] for r in records] == ['started_unconfirmed', 'provider_accepted']
        alert, = end['widget']
        assert alert['state'] == 'unconfirmed' and alert['id'] == records[0]['id']
    elif name == 'manage':
        assert changes == ['create', 'revise'] and [r['status'] for r in records] == ['cancelled', 'completed']
        assert len(alerts) == 1 and not end['widget']
        states = [r['widget'] for r in rows if r['event'] == 'state']
        assert [[s['id'] for s in snapshot] for snapshot in states] == [[r['id']] for r in records]
    else:
        assert changes == ['create'] * (1 if name in ('natural', 'meeting') else 2)
        assert all(r['delivery'] == 'provider_accepted' for r in records)
        if folder == 'isolated':
            isolated, = [r['evidence'] for r in rows if r['event'] == 'isolated']
            assert set(isolated) == {'owner_request'} and isolated['owner_request'] in offers[-1]['text']
            assert 'Cancelé' not in reply
            assert ('63' in reply) == (name in ('original', 'reversed'))
        if name in ('mislabel', 'omitted'):
            assert 'un aviso pendiente' in reply and 'aceptó un aviso' in reply
        if folder == 'confirm':
            assert reply.count('¿A qué hora nos reunimos?') == 1


if __name__ == '__main__':
    runpy.run_path(str(ROOT / 'dinner/verify.py'), run_name='__main__')
    TIMING['report'](ROOT / 'timed18')
    scored, all_runs = Counter(), Counter()
    for path in sorted(ROOT.glob('*/*.jsonl')):
        folder = path.parent.name
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        verify_case(folder, path.stem, rows)
        cost = totals(rows)
        all_runs.update(cost)
        if folder in SCORED or (folder == 'proof' and path.stem in ('mislabel', 'omitted')):
            scored.update(cost)
    assert scored['runs'] == 22 and all_runs['runs'] == 34
    for key, render in json.loads((ROOT / 'media/renders.json').read_text()).items():
        assert hashlib.sha256((ROOT / 'media/clips' / f'{key}.wav').read_bytes()).hexdigest() == render['sha256']
    print('Scored', dict(scored))
    print('All recorded live trials', dict(all_runs))
