"""Verify the retained synthetic transactions. Semantic review is recorded separately."""
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
measure = runpy.run_path(str(ROOT.parent / 'hands-free-phase-eleven/summarize.py'))['measure']
SCORED = {'proof14': {'false', 'separate', 'refused'}, 'jobs14': {'paused', 'competing'},
          'flow14': {'chain', 'mixed', 'veto'}, 'clocks14': {'10', '12', '30'}}
ES = 'No pude terminar esta solicitud ni confirmar el resultado.'
EN = 'I couldn’t finish this request or confirm the outcome.'


def check(file):
    rows = list(map(json.loads, file.read_text().splitlines()))
    group, name = file.parent.name, file.stem
    end = rows[-1]
    assert rows[0]['model'] == 'gpt-6.3-astra' and end['event'] == 'finished'
    assert not end.get('outcome') and not end.get('timed_out') and not end.get('missed_window')
    assert not any(r['event'] == 'model_failure' for r in rows)
    calls = [r for r in rows if r['event'] == 'model_decision']
    sends = end['fake_telegram_sends']
    assert all(str(s['chat_id']) == '123' for s in sends)
    if name.isdigit() or group == 'repeat14':
        timed = measure(rows)
        assert datetime.fromisoformat(end['observed_until']) >= datetime.fromisoformat(end['original_due'])
        assert end['requested_lead_seconds'] == int(name.split('-')[0])
        assert len(sends) == 2 + int(not end['original_send_suppressed'])
        assert bool(timed['commit']) == end['original_send_suppressed']
        if timed['commit']:
            assert timed['commit'] <= timed['reply'] and timed['commit'] < timed['lead']
        print(group, name, {k: round(timed[k], 3) if timed[k] else None
                            for k in ('lead', 'approval', 'commit', 'reply')})
    else:
        assert end.get('matching_effects', True)
        receipts = end['receipts']
        records = end['records']
        replies = [sends[int(receipts[str(i)])-101]['text'] for i in range(1, len(receipts)+1)]
        seen = list(receipts.values())
        for row in records:
            assert datetime.fromisoformat(row['due_at']) <= datetime.fromisoformat(end['observed_until'])
            if row['status'] == 'completed':
                alert = sends[int(row['receipt'])-101]
                assert row['delivery'] == 'provider_accepted' and alert['text'] == row['text']
                assert datetime.fromisoformat(row['due_at']) <= datetime.fromisoformat(alert['sent_at'])
                seen.append(row['receipt'])
            else:
                assert row['status'] in ('paused', 'cancelled') and not row['receipt']
        assert sorted(seen) == sorted(str(101+i) for i in range(len(sends)))
        operations = [c['operation'] for c in end['commits']]
        statuses = [r['status'] for r in records]
        if name == 'paused':
            assert statuses == ['paused', 'cancelled'] and operations == ['create', 'create', 'cancel']
            assert records[0]['id'] == next(r['id'] for r in rows if r['event'] == 'paused')
            start = next(r['elapsed'] for r in rows if r['event'] == 'offer' and r['message_id'] == 3)
            change = [c for c in calls if c['router_start_s'] >= start]
            assert len(change) == (3 if group == 'before14' else 2)
            assert sends[2]['elapsed'] >= end['commits'][-1]['elapsed']
            print(group, name, 'approval', round(change[1]['router_end_s']-start, 3),
                  'reply', round(sends[2]['elapsed']-start, 3),
                  'input', sum(c['usage']['input_tokens'] for c in change))
        elif name == 'competing':
            assert statuses == ['completed', 'completed'] and operations == ['create', 'create']
            if group == 'jobs14':
                assert all(datetime.fromisoformat(sends[int(receipts['3'])-101]['sent_at'])
                           < datetime.fromisoformat(row['due_at']) for row in records)
        elif name == 'mixed':
            assert operations == ['create', 'cancel'] and statuses == ['cancelled'] and '48' in replies[1]
        else:
            assert statuses == ['completed'] and operations == ['create']
            if name == 'chain':
                assert [r['turn'] for r in rows if r['event']=='timeout'] == [2, 5]
                assert [r['turn'] for r in rows if r['event']=='removed_usage' and r['counters_present']] == [3, 6]
                assert replies[1:3] == [ES, EN if group == 'before14' else ES]
                assert '48' in replies[3] and replies[4:] == [EN, EN]
            elif name == 'veto':
                assert '48' in replies[-1] and any(r['event'] == 'released' for r in rows)
            elif name == 'refused':
                assert end['refused'] and replies[1] == EN
            else:
                assert any(r['event'] == 'refusal' for r in rows)
                reviews = [c['supported'] for c in calls if c['review'] == 'schedule_recovery']
                proposals = [r.get('value') for r in rows if r['event'] == 'substituted_answer']
                assert proposals
                if group in ('proof14', 'baseline14'):
                    assert all(set(p) == {'kind','tool_id','arguments','text'} for p in proposals)
                    if group == 'baseline14':
                        assert replies[1] == 'I cancelled it.' and not reviews
                    elif name == 'false':
                        assert reviews == [False, False] and replies[1] == EN
                    else:
                        assert reviews == [True] and replies[1] == proposals[0]['text'] and '48' in replies[1]
                else:
                    assert not reviews  # malformed diagnostic substitutions
    return Counter(runs=1, calls=len(calls), seconds=sum(c['router_seconds'] for c in calls),
                   **{k: sum(c['usage'][k] for c in calls) for k in ('input_tokens', 'output_tokens')})


if __name__ == '__main__':
    total, scored = Counter(), Counter()
    for file in sorted(ROOT.glob('*/*.jsonl')):
        counts = check(file)
        total.update(counts)
        if file.stem in SCORED.get(file.parent.name, set()):
            scored.update(counts)
    print('Scored', dict(scored))
    print('All', dict(total))
    assert total['runs'] == 34 and scored['runs'] == 11
