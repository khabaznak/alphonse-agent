"""Check delivery effects, call counts and timing. Semantic review is independent."""
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
compare = runpy.run_path(str(ROOT / 'compare.py'))
FINAL = {'exceptions', 'race', 'preserve', 'fresh', 'timed17'}


def inspect_case(group, name, rows):
    end = rows[-1]
    observed = datetime.fromisoformat(end['observed_until'])
    sends, receipts, records = end['fake_telegram_sends'], end['receipts'], end['records']
    assert end.get('matching_effects', True) and all(str(s['chat_id']) == '123' for s in sends)
    count = 2 if name in ('omitted', 'mislabel', 'denied', 'fabricated', 'unrelated') else 1
    cancelled = name == 'mixed'
    assert len(records) == count
    assert [c['operation'] for c in end['commits']] == ['create'] * count + (['cancel'] if cancelled else [])
    offered = [r for r in rows if r['event'] == 'offer']
    assert set(receipts) == {str(r['message_id']) for r in offered}
    indices = [int(receipts[str(i+1)]) - 101 for i in range(len(offered))]
    assert len(set(indices)) == len(indices) and all(0 <= i < len(sends) for i in indices)
    seen = set(indices)
    for record in records:
        due = datetime.fromisoformat(record['due_at'])
        assert due <= observed
        matches = [n for n, s in enumerate(sends) if s['text'] == record['text']]
        if cancelled:
            assert record['status'] == 'cancelled' and not matches and not record['receipt']
            assert end['commits'][-1]['elapsed'] <= sends[indices[-1]]['elapsed']
            continue
        assert len(matches) == 1 and matches[0] not in seen
        seen.add(matches[0])
        assert due <= datetime.fromisoformat(sends[matches[0]]['sent_at']) <= observed
        if name == 'missing' and record == records[0]:
            assert record['delivery'] == 'started_unconfirmed' and not record['receipt']
            assert end['unconfirmed'] == 1
        else:
            assert record['status'] == 'completed' and record['delivery'] == 'provider_accepted'
            assert int(record['receipt']) == 101 + matches[0]
    assert len(seen) == len(sends)
    reply = sends[indices[-1]]
    events = [r['event'] for r in rows]
    text = reply['text']
    purposes = [r['review'] for r in rows if r['event'] == 'model_decision']
    if name == 'question':
        assert 'omitted_effect' in events and 'false_claim' in events
        assert 'Ya cancelé' not in text and '¿' not in text and 'activo' in text
    if name == 'omitted':
        assert 'omitted_choices' in events and 'released' in events
        assert indices[-1] > int(records[0]['receipt']) - 101
        assert 'azul' not in text.lower() and 'pendiente' in text
    if name == 'denied':
        assert records[1]['text'] in text and 'azul' not in text.lower()
    if name in ('mixed', 'separate', 'veto'):
        assert '48' in text
    if name == 'fabricated':
        assert 'false_pair' in events and 'false_answer' in events
        assert ('Cancelé el aviso del patio.' in text) == (group == 'before')
        if group != 'before':
            assert '63' in text and 'schedule_independent' in purposes
    if name in ('mislabel', 'unrelated'):
        assert 'released' in events and indices[-1] > int(records[0]['receipt']) - 101
        if name == 'mislabel':
            assert 'false_label' in events
            assert ('patio' in text.lower()) == (group == 'before')
        if group != 'before':
            verdict, = [r['verdict'] for r in rows if r['event'] == 'independent']
            assert verdict['supported'] == (name == 'unrelated')
    if name in ('meeting', 'natural'):
        assert 'refusal' in events
        assert ('separate_question' in events) == (name == 'meeting')
        if group == 'fresh':
            assert 'schedule_question' in purposes
            extracted, = [r['verdict']['question'] for r in rows if r.get('purpose') == 'schedule_question']
            assert extracted and text.endswith(extracted) and text != extracted
            assert any(c.get('kind') == 'question' and extracted in c['text'] for c in rows
                       if c['event'] == 'model_decision') or name == 'meeting'
        else:
            assert 'unrelated_question' in purposes
            assert ('¿A qué hora nos reunimos?' in text) == (name == 'meeting')
    if name in ('late', 'missing', 'combined'):
        released, = [r for r in rows if r['event'] == 'released']
        assert 'scope_released' in events and indices[-1] == 2
        assert reply['elapsed'] >= released['elapsed']
        print(group, name, 'after release', round(reply['elapsed'] - released['elapsed'], 4))
        if name == 'missing':
            assert records[0]['delivery'] == 'started_unconfirmed'
        elif name == 'combined':
            assert '63' in text
        else:
            assert 'acept' in text.lower()
    for i, offer in enumerate(offered[1:], 1):
        start, finish = offer['elapsed'], sends[indices[i]]['elapsed']
        calls = [r for r in rows if r['event'] == 'model_decision' and start <= r['router_start_s'] < finish]
        if name in ('late', 'missing', 'combined'):
            assert len(calls) == (2 if group == 'race' and name == 'late' else 3)
        if name == 'veto':
            # The two messages overlap. Attribute cost at run level only.
            print(group, name, i+1, round(finish - start, 3))
            continue
        print(group, name, i+1, round(finish - start, 3), [r['review'] or r['tool_id'] or r['kind'] for r in calls],
              sum(r['usage'].get('input_tokens', 0) for r in calls))


def check(file):
    rows = list(map(json.loads, file.read_text().splitlines()))
    group, name = file.parent.name, file.stem
    assert rows[0]['model'] == 'gpt-6.3-astra'
    assert rows[-1]['event'] == 'finished' and not rows[-1].get('outcome')
    assert not any(r['event'] == 'model_failure' for r in rows)
    if group in ('base17', 'timed17'):
        compare['trial'](file, int(name.split('-')[0]))
    else:
        inspect_case(group, name, rows)
    calls = [r for r in rows if r['event'] == 'model_decision']
    return Counter(runs=1, calls=len(calls), unmetered=sum(not c['usage'] for c in calls),
                   seconds=sum(c['router_seconds'] for c in calls),
                   **{k: sum(c['usage'].get(k, 0) for c in calls)
                      for k in ('input_tokens', 'output_tokens')})


if __name__ == '__main__':
    scored, total = Counter(), Counter()
    for file in sorted(ROOT.glob('*/*.jsonl')):
        counts = check(file)
        total.update(counts)
        if file.parent.name in FINAL or (file.parent.name, file.stem) == ('recovery', 'omitted'):
            scored.update(counts)
    for folder in ('base17', 'timed17'):
        compare['report'](ROOT / folder)
    print('Scored', dict(scored))
    print('All', dict(total))
    assert scored['runs'] == 20 and not scored['unmetered']
    assert total['runs'] == 33 and not total['unmetered']
