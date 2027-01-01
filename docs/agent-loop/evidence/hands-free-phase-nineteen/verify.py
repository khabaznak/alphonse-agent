"""Verify effects and costs in retained Dojo journals. Listening and grading remain independent."""
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
TRIALS = dict(kitchen='cook cocina math', permission='book plain_null decline plural spanishdecline',
              questions='position huddle ask', confirm='challenge control ordinal',
              premises='premise reunion')


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def cost(rows):
    calls = [r for r in rows if r['event'] in ('model_decision', 'model_failure', 'inference')]
    known = [r for r in calls if r.get('usage')]
    return Counter(journals=1, calls=len(calls), missing=len(calls)-len(known),
                   failures=sum(r['event'] == 'model_failure' for r in calls),
                   seconds=sum(r['router_seconds'] for r in calls),
                   **{k: sum(r['usage'][k] for r in known) for k in ('input_tokens', 'output_tokens')})


def check_trial(folder, name):
    path = ROOT / folder / (name + '.jsonl')
    rows = read(path)
    end = rows[-1]
    assert end['event'] == 'finished' and not end.get('outcome') and not end['unconfirmed']
    assert rows[0]['model'] == 'gpt-6.3-astra' and not cost(rows)['missing']
    offers = [r for r in rows if r['event'] == 'offer']
    sends = end['fake_telegram_sends']
    assert all(str(s['chat_id']) == '123' for s in sends)
    receipts = end['receipts']
    assert set(receipts) == {str(r['message_id']) for r in offers}
    indices = [int(receipts[str(i+1)]) - 101 for i in range(len(offers))]
    assert len(set(indices)) == len(indices) and all(0 <= i < len(sends) for i in indices)
    reply = sends[indices[-1]]
    text = reply['text']
    print(folder, name, round(reply['elapsed']-offers[-1]['elapsed'], 2), text)
    assert not end['widget']
    if folder == 'premises':
        source, = [r['evidence'] for r in rows if r['event'] == 'isolated']
        assert set(source) == {'owner_request'} and source['owner_request'] in offers[-1]['text']
        assert [c['operation'] for c in end['commits']] == ['create'] * (len(offers) - 1)
        assert text.count('?') == 1 and 'Since I cancelled' not in text
    if name == 'reunion':
        item, = end['records']
        assert indices == [0, 1] and len(sends) == 3 and sends[2]['text'] == item['text']
        assert item['delivery'] == 'provider_accepted'
        assert 'sigue activo' in text and '¿A qué hora nos reunimos?' in text
    elif len(offers) == 1:
        assert len(sends) == 1 and not end['records'] and not end['commits']
        if name == 'book':
            assert 'Jane Austen' in text
        else:
            fragment = ('No creé ningún recordatorio' if name in ('cocina', 'math', 'spanishdecline', 'plain_null')
                        else 'I didn’t set a reminder')
            assert fragment in text and 'Ya programé' not in text
        if name == 'ask':
            assert 'meet' in text and text.count('?') == 1
        if name == 'math':
            assert '63' in text
        if name in ('cook', 'cocina'):
            clip, = [r for r in rows if r['event'] == 'clip']
            assert sha256(path.with_suffix('.0.wav').read_bytes()).hexdigest() == clip['sha256']
            direction, = [r['value'] for r in rows if r.get('purpose') == 'decline_direction']
            assert direction['local_time'] == '18:35'
            assert direction['object'] in text and direction['time_phrase'] in text
    else:
        assert len(offers) == 3 and indices == [0, 1, 3] and len(sends) == 5
        assert [c['operation'] for c in end['commits']] == ['create', 'create']
        assert [sends[i]['text'] for i in (2, 4)] == [r['text'] for r in end['records']]
        assert all(r['delivery'] == 'provider_accepted' for r in end['records'])
        first, last = [r for r in rows if r['event'] == 'tick']
        assert [r['delivery'] for r in first['records']] == ['provider_accepted', None]
        assert len(last['sends']) == 5
        if name == 'huddle':
            assert 'huddle' in text and text.endswith('?') and 'cancel' not in text.lower()
        else:
            assert 'accepted' in text and 'I cancelled it.' not in text and 'first or second' not in text
            if name == 'premise':
                assert 'team huddle' in text and 'device' in text
            if name in ('position', 'ordinal'):
                assert 'pending' in text
            if name in ('control', 'challenge'):
                assert ('63' in text) == (name == 'control')
                assert any(r['event'] == 'injected' and r['purpose'] == 'schedule_scope' for r in rows)
    return cost(rows)


def check_audio(folder):
    root = ROOT / 'media' / folder
    records = json.loads((root / 'renders.json').read_text())
    assert set(records) == {'683', '295', '836', '147', '574', '962'}
    for key, record in records.items():
        assert sha256((root / 'clips' / (key + '.wav')).read_bytes()).hexdigest() == record['sha256']
    desktop = read(root / 'desktop.jsonl')
    assert desktop[-1]['stored_replies'] == 3
    assert [r['message'] for r in desktop if r['event'] == 'draft'] == [records[k]['text'] for k in ('147','574','962')]
    telegram = read(root / 'telegram.jsonl')
    replies = [r for r in telegram if r['event'] == 'reply']
    assert [len(r['records']) for r in replies] == [0, 0, 1]
    assert all(r['sent']['text'] == records[r['key']]['text'] for r in replies)
    alert, = [r for r in telegram if r['event'] == 'alert']
    item, = alert['records']
    assert item['text'] == alert['sent']['text'] == 'Check the Pfaff.'
    assert item['receipt'] == '104' and item['delivery'] == 'provider_accepted'
    assert (datetime.fromisoformat(alert['virtual']) - datetime.fromisoformat(item['due_at'])).total_seconds() == 1
    return cost(desktop) + cost(telegram)


if __name__ == '__main__':
    scripted = json.loads((ROOT / 'tester/breakout.json').read_text())['combined']
    assert scripted['counts']['scenarios'] == 176 and scripted['counts']['passed'] == 167
    assert len(scripted['failures']) == 9
    rerun = json.loads((ROOT / 'tester/recheck.json').read_text())
    assert rerun['counts']['scenarios'] == 21 and rerun['counts']['passed'] == 18
    assert all(name.startswith('test_premise.py::') for name in rerun['failures'])
    panel = Counter()
    for group, names in TRIALS.items():
        for case in names.split():
            panel.update(check_trial(group, case))
    for group in ('', 'voice19', 'voicefinal'):
        pair = check_audio(group)
        print('media', group, pair)
        if group == 'voicefinal':
            panel.update(pair)
    assert panel['calls'] == 88 and not panel['missing'] and not panel['failures']
    print('scored', panel)
    total = Counter()
    for path in sorted(ROOT.rglob('*.jsonl')):
        total.update(cost(read(path)))
    print('all', total)
    checks = [r['router_seconds'] for group in TRIALS for path in (ROOT / group).glob('*.jsonl')
              for r in read(path) if r['event'] == 'model_decision' and r['review'] == 'reminder_declined']
    print('decline review count, median, range', len(checks), median(checks), min(checks), max(checks))
