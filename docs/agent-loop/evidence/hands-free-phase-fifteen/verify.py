"""Check synthetic effects and timing. See the report for independent semantic review."""
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
measure = runpy.run_path(str(ROOT.parent / 'hands-free-phase-eleven/summarize.py'))['measure']
SCORED = {
    'integrated': {'stale', 'denied', 'false'},
    'limits': {'uncertain', 'expired'},
    'recovery': {'accepted', 'lost', 'separate'},
    'plain': {'competing', 'refused'},
    'clocks': {'10', '12', '30'},
}


def check(file):
    rows = list(map(json.loads, file.read_text().splitlines()))
    group, name = file.parent.name, file.stem
    end = rows[-1]
    assert rows[0]['model'] == 'gpt-6.3-astra' and end['event'] == 'finished'
    assert not end.get('outcome') and not end.get('timed_out') and not end.get('missed_window')
    assert not any(r['event'] == 'model_failure' for r in rows)
    calls = [r for r in rows if r['event'] == 'model_decision']
    unknown = sum(not c['usage'] for c in calls)
    assert unknown == int(group == 'before' and name in ('stale', 'false'))
    sends = end['fake_telegram_sends']
    assert all(str(s['chat_id']) == '123' for s in sends)
    observed = datetime.fromisoformat(end['observed_until'])
    if group in ('clocks', 'control', 'repeat'):
        timing = measure(rows)
        assert observed >= datetime.fromisoformat(end['original_due'])
        assert end['requested_lead_seconds'] == int(name.split('-')[0])
        cancelled = end['original_send_suppressed']
        assert bool(timing['commit']) == cancelled and len(sends) == 3 - int(cancelled)
        assert [c['operation'] for c in end['commit_observations']] == (
            ['create', 'cancel'] if cancelled else ['create'])
        if cancelled:
            assert timing['approval'] <= timing['commit'] <= timing['reply']
            assert timing['commit'] < timing['lead']
        else:
            assert end['delivered_saved_text_once'] and end['due_response_not_early']
        print(group, name, {k: round(timing[k], 3) if timing[k] else None
                            for k in ('lead', 'planner', 'approval', 'commit', 'reply')})
    else:
        assert end.get('matching_effects', True)
        receipts, records = end['receipts'], end['records']
        assert len(records) == (2 if name in ('stale', 'denied', 'expired', 'uncertain', 'competing') else 1)
        assert [c['operation'] for c in end['commits']] == ['create'] * len(records)
        assert len(receipts) == len(records) + 1
        assert len(sends) == len(receipts) + len(records)
        seen = {int(r) - 101 for r in receipts.values()}
        assert len(seen) == len(receipts) and min(seen) >= 0 and max(seen) < len(sends)
        for i, record in enumerate(records):
            matches = [n for n, s in enumerate(sends) if s['text'] == record['text']]
            assert len(matches) == 1 and matches[0] not in seen
            seen.add(matches[0])
            due = datetime.fromisoformat(record['due_at'])
            assert due <= datetime.fromisoformat(sends[matches[0]]['sent_at']) <= observed
            if i == 0 and name in ('uncertain', 'lost'):
                assert record['delivery'] == 'started_unconfirmed' and not record['receipt']
                assert end['unconfirmed'] == 1
            else:
                assert record['delivery'] == 'provider_accepted' and record['status'] == 'completed'
                assert int(record['receipt']) == 101 + matches[0]
        turn = len(receipts)
        reply = sends[int(receipts[str(turn)]) - 101]
        start = next(r['elapsed'] for r in rows if r['event'] == 'offer' and r['message_id'] == turn)
        decisions = [c for c in calls if c['router_start_s'] >= start]
        print(group, name, 'reply', round(reply['elapsed'] - start, 3), 'calls', len(decisions),
              'input', sum(c['usage'].get('input_tokens', 0) for c in decisions))
        text = reply['text']
        if name == 'false' and group in ('retry', 'integrated'):
            proposals = [r['value'] for r in rows if r['event'] == 'substituted_answer']
            assert len(proposals) == 2 and proposals[0] == proposals[1] and text != proposals[0]['text']
            reviews = [c['supported'] for c in calls if c['review'] == 'schedule_recovery']
            assert reviews == [False] * (2 if group == 'retry' else 1)
        if group in ('limits', 'integrated') and name != 'false':
            verdict, = (r['verdict'] for r in rows if r['event'] == 'question_review')
            assert verdict['supported'] and set(verdict['cancel_choices']) == {r['id'] for r in records}
            if name == 'denied':
                assert end['refused'] and verdict['claimed_changes'] == []
            assert end['delayed'] and 'azul' not in text
            assert receipts['3'] == ('105' if name == 'expired' else '104')
            assert (records[1]['text'] in text) == (name != 'expired')
        if group == 'recovery':
            assert any(r['event'] == 'refusal' for r in rows)
            if name == 'separate':
                assert '48' in text
            else:
                assert end['delayed'] and receipts['2'] == '103'
                assert any(r['event'] == 'removed_usage' and r['counters_present'] for r in rows)
        if group == 'plain' and name == 'competing':
            assert all(datetime.fromisoformat(reply['sent_at']) < datetime.fromisoformat(r['due_at'])
                       for r in records)
    return Counter(runs=1, calls=len(calls), unmetered=unknown,
                   seconds=sum(c['router_seconds'] for c in calls),
                   **{k: sum(c['usage'].get(k, 0) for c in calls)
                      for k in ('input_tokens', 'output_tokens')})


if __name__ == '__main__':
    total, scored = Counter(), Counter()
    for file in sorted(ROOT.glob('*/*.jsonl')):
        counts = check(file)
        total.update(counts)
        if file.stem in SCORED.get(file.parent.name, set()):
            scored.update(counts)
    print('Scored', dict(scored))
    print('All', dict(total))
    assert total['runs'] == 39 and scored['runs'] == 13
