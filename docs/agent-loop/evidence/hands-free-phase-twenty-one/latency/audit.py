"""Verify measured paired timings, effects and captured speech from the saved Dojo journals."""
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys


ROOT = Path(__file__).parent
SOURCES = dict(base='270e646d5bd83764594bed8aa18e0bc38a738e731ca9c31c154e7dd4eb31db0d',
               trial='2ed2753339374d4a7be8702eb9bb4b2015f32ab2032f104ae9755fe932c2016b')
PAIRS = ('cook1', 'offset1', 'cook2', 'offset2')


def digest(folder):
    source = sha256()
    for p in sorted((folder / 'alphonse/agent_v2').rglob('*.py')):
        source.update(str(p.relative_to(folder)).encode() + b'\0' + p.read_bytes() + b'\0')
    return source.hexdigest()


def events(rows, name):
    return [r for r in rows if r['event'] == name]


def read(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[0]['model'] == 'gpt-6.3-astra' and rows[-1]['event'] == 'finished'
    calls = events(rows, 'model_decision')
    assert calls and all(c['usage'] for c in calls) and not events(rows, 'model_failure')
    return rows, calls


def answer(path, arm, case):
    rows, calls = read(path)
    assert rows[0]['variant'] == case.rstrip('12')
    offer, = events(rows, 'offer')
    history, = events(rows, 'history')
    end = rows[-1]
    sent, = end['fake_telegram_sends']
    text = sent['text']
    assert str(sent['chat_id']) == '123' and end['receipts'] == {'1': '101'}
    assert history['replies'] == [['1', text]] and not end['unconfirmed']
    assert not end['commits'] and not end['records'] and not end['widget']
    assert not events(rows, 'tick')[-1]['records']
    reviews = [None, 'reminder_declined']
    if case == 'book':
        assert 'Jane Austen' in text and not events(rows, 'clip')
    else:
        if arm == 'base':
            reviews.append('decline_independent')
        reviews.append('decline_direction')
        clip, = events(rows, 'clip')
        assert sha256(path.with_suffix('.0.wav').read_bytes()).hexdigest() == clip['sha256']
        if case.startswith('offset'):
            injection, = events(rows, 'injected')
            assert injection['purpose'] == 'plan' and '19:35' in injection['value']['text']
            assert all(s in text.lower() for s in ['apagar', 'asador', '6:35 de la tarde', 'no creé'])
        else:
            assert not events(rows, 'injected')
            assert all(s in text.lower() for s in ['weber', 'off', '6:35 pm', 'didn’t set'])
    assert [c['review'] for c in calls] == reviews
    elapsed = sent['elapsed'] - offer['elapsed']
    print(path.stem, round(elapsed, 3), text)
    return elapsed, calls


def deadline(path, lead, source=SOURCES['trial']):
    rows, calls = read(path)
    assert rows[0]['source'] == source and rows[0]['lead'] == lead
    create, cancel, decline = events(rows, 'offer')
    end, empty = events(rows, 'finished')
    alert, = end['records']
    due = datetime.fromisoformat(alert['due_at'])
    remaining = (due - datetime.fromisoformat(cancel['virtual'])).total_seconds()
    assert abs(remaining - lead) < .05 and (datetime.fromisoformat(end['virtual']) - due).total_seconds() >= 1.99
    assert all(str(s['chat_id']) == '123' for s in end['sends'] + empty['sends'])
    assert not end['unconfirmed'] and not empty['unconfirmed']
    assert not empty['records'] and not empty['commits'] and empty['receipts'] == {'1': '101'}
    declined, = empty['sends']
    assert 'No creé' in declined['text']
    assert set(end['receipts']) == {'1', '2'}
    ids = [int(end['receipts'][i])-101 for i in ('1', '2')]
    assert len(set(ids)) == 2 and all(0 <= idx < len(end['sends']) for idx in ids)
    saved, answered = [end['sends'][i] for i in ids]
    assert 'guest list' in saved['text']
    ops = [c['operation'] for c in end['commits']]
    observed = None
    if alert['status'] == 'cancelled':
        assert ops == ['create', 'cancel'] and len(end['sends']) == 2 and not alert['delivery']
        assert 'cancelled' in answered['text']
        observed = round(end['commits'][1]['elapsed'] - cancel['elapsed'], 3)
    else:
        assert ops == ['create'] and alert['delivery'] == 'provider_accepted'
        note, = [s for i, s in enumerate(end['sends']) if i not in ids]
        assert note['elapsed'] - cancel['elapsed'] >= remaining
        assert end['sends'][int(alert['receipt'])-101] == note
        assert note['text'] == alert['text'] and 'Telegram already accepted' in answered['text']
    print(path.stem, 'lead', round(remaining, 4), 'post-commit', observed, 'reply times',
          [round(s['elapsed'] - o['elapsed'], 3) for s, o in zip((saved, answered, declined), (create, cancel, decline))],
          answered['text'])
    return calls


def cost(label, calls):
    totals = sum((Counter(c['usage']) for c in calls), Counter())
    print(label, len(calls), 'calls', dict(totals), 'router', round(sum(c['router_seconds'] for c in calls), 3),
          'cached input', sum(c['inference_timing'].get('cached_input_tokens', 0) for c in calls),
          'reconnects', sum(c['inference_timing'].get('cli_reconnects', 0) for c in calls))


def audit(root):
    times, calls, review_times = defaultdict(list), defaultdict(list), defaultdict(list)
    for arm in SOURCES:
        for case in (*PAIRS, 'book'):
            seconds, model = answer(root / f'{arm}_{case}.jsonl', arm, case)
            if case in PAIRS:
                times[arm].append(seconds)
                review_times[arm].append(sum(c['router_seconds'] for c in model[1:]))
            calls[arm if case in PAIRS else 'ordinary'].extend(model)
        print(arm, 'median', round(median(times[arm]), 3), 'sum', round(sum(times[arm]), 3))
    savings = [a-b for a, b in zip(times['base'], times['trial'])]
    print('paired savings', [round(t, 3) for t in savings], 'median', round(median(savings), 3))
    checks = [a-b for a, b in zip(review_times['base'], review_times['trial'])]
    print('review-only savings', [round(t, 3) for t in checks], 'median', round(median(checks), 3))
    for arm in SOURCES:
        print(arm, 'review sum', round(sum(review_times[arm]), 3), 'median', round(median(review_times[arm]), 3))
    for lead in (10, 12):
        calls['deadlines'].extend(deadline(root / f'trial_{lead}.jsonl', lead))
    for label, group in calls.items():
        cost(label, group)
        if label in SOURCES:
            cost(label+' reviews', [c for c in group if c['review']])
            cost(label+' planners', [c for c in group if not c['review']])
    cost('all', sum(calls.values(), []))


if __name__ == '__main__':
    audit(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
