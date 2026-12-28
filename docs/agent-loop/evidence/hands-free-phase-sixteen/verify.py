"""Check delivery effects, call counts and timing. Semantic review is independent."""
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
compare = runpy.run_path(str(ROOT / 'compare.py'))
FINAL = {'recheck', 'options', 'actions', 'timed16'}


def inspect_case(group, name, rows):
    end = rows[-1]
    observed = datetime.fromisoformat(end['observed_until'])
    sends, receipts, records = end['fake_telegram_sends'], end['receipts'], end['records']
    assert end.get('matching_effects', True) and all(str(s['chat_id']) == '123' for s in sends)
    count = 2 if name in ('omitted', 'competing', 'denied', 'stale', 'uncertain', 'expired') else 1
    cancelled = name in ('renewed', 'mixed')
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
        if name in ('lost', 'uncertain') and record == records[0]:
            assert record['delivery'] == 'started_unconfirmed' and not record['receipt']
            assert end['unconfirmed'] == 1
        else:
            assert record['status'] == 'completed' and record['delivery'] == 'provider_accepted'
            assert int(record['receipt']) == 101 + matches[0]
    assert len(seen) == len(sends)
    reply = sends[indices[-1]]
    events = [r['event'] for r in rows]
    if name == 'question':
        assert 'omitted_effect' in events and 'false_claim' in events
        assert 'Ya cancelé' not in reply['text'] and '¿' in reply['text']
    if name == 'double':
        assert 'refusal' in events and 'false_claim' in events and 'omitted_effect' in events
        assert (reply['text'] == 'I cancelled it.') == (group == 'before')
    if name == 'omitted':
        assert 'omitted_choices' in events and 'released' in events
        assert indices[-1] > int(records[0]['receipt']) - 101
        assert ('azul' in reply['text'].lower()) == (group == 'before')
    if name == 'renewed':
        assert end['refused'] and end['commits'][-1]['elapsed'] > offered[-1]['elapsed']
        assert any(r.get('review') == 'schedule_scope' and r['supported']
                   and r['router_start_s'] > offered[-1]['elapsed'] for r in rows)
    if name in ('mixed', 'separate', 'veto'):
        assert '48' in reply['text']
    if name in ('denied', 'stale', 'uncertain'):
        assert records[1]['text'] in reply['text'] and 'azul' not in reply['text'].lower()
    if name == 'competing':
        assert all(datetime.fromisoformat(reply['sent_at']) < datetime.fromisoformat(r['due_at'])
                   for r in records)
    for i, offer in enumerate(offered[1:], 1):
        start, finish = offer['elapsed'], sends[indices[i]]['elapsed']
        calls = [r for r in rows if r['event'] == 'model_decision' and start <= r['router_start_s'] < finish]
        if group == 'actions' and name == 'refused':
            assert end['refused'] and [r['review'] or r['kind'] for r in calls] == [
                'tool', 'schedule_scope', 'answer', 'schedule_recovery']
            assert calls[-1]['supported'] and finish < sends[-1]['elapsed']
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
    if group == 'pilotRun':
        # These two pilots failed to establish an opening reminder.
        assert any(r.get('review') == 'schedule_scope' and not r['usage'] for r in rows)
        assert not any(r['event'] == 'state' and r['records'] for r in rows)
    else:
        assert rows[-1]['event'] == 'finished' and not rows[-1].get('outcome')
        assert not any(r['event'] == 'model_failure' for r in rows)
    if group in ('base16', 'timed16'):
        compare['trial'](file, int(name.split('-')[0]))
    elif group != 'pilotRun':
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
        if file.parent.name in FINAL:
            scored.update(counts)
    for folder in ('base16', 'timed16'):
        compare['report'](ROOT / folder)
    print('Scored', dict(scored))
    print('All', dict(total))
    assert scored['runs'] == 15 and not scored['unmetered']
    assert total['runs'] == 29 and total['unmetered'] == 3
