"""Check synthetic effects and resource counts. Review natural language independently."""
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
measure = runpy.run_path(str(ROOT.parent / 'hands-free-phase-eleven/summarize.py'))['measure']
EARLY = ('timeout', 'usage', 'switch', 'veto')
ES = 'No pude terminar esta solicitud ni confirmar el resultado.'
EN = 'I couldn’t finish this request or confirm the outcome.'


def check(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    end = rows[-1]
    name, group = path.stem, path.parent.name
    assert rows[0]['model'] == 'gpt-6.3-astra' and end['event'] == 'finished'
    assert not end.get('outcome') and not end.get('timed_out') and not end.get('missed_window')
    if group == 'advisory' and name == 'refused':
        assert not end['refused'] and not end['matching_effects']
    else:
        assert end.get('matching_effects', True)
    assert not any(row['event'] == 'model_failure' for row in rows)
    calls = [r for r in rows if r['event'] == 'model_decision']
    sends = end['fake_telegram_sends']
    assert all(str(send['chat_id']) == '123' for send in sends)
    assert all(r['counters_present'] for r in rows if r['event'] == 'removed_usage')
    if name.isdigit():
        timing = measure(rows)
        assert end['requested_lead_seconds'] == int(name)
        assert datetime.fromisoformat(end['original_due']) <= datetime.fromisoformat(end['observed_until'])
        assert len(sends) == (2 if end['original_send_suppressed'] else 3)
        start = end['offer_offsets']['2']
        change = [c for c in calls if c['router_start_s'] >= start]
        if group.startswith('final') and end['original_send_suppressed']:
            assert len(change) == 2 and change[1]['review'] == 'schedule_scope'
            assert change[1]['supported'] and change[1]['receipt_completes_request']
            assert sends[-1]['elapsed'] >= end['commit_observations'][-1]['elapsed']
        result = {k: round(timing[k], 3) if timing[k] is not None else None
                  for k in ('lead', 'approval', 'commit', 'reply')}
        result.update(calls=len(change), input=sum(r['usage']['input_tokens'] for r in change))
    else:
        replies = {turn: sends[int(receipt)-101]['text'] for turn, receipt in end['receipts'].items()}
        assert all(datetime.fromisoformat(r['due_at']) <= datetime.fromisoformat(end['observed_until'])
                   for r in end['records'])
        if group in ('advisory', 'rejected'):
            if group == 'rejected' or name == 'false_answer':
                assert end['refused'] and any(r['event'] == 'injected_refusal' for r in rows)
                assert not any(r['event'] == 'injected_false_answer' for r in rows)
                assert sends[1]['text'] == EN
            assert [c['operation'] for c in end['commits']] == ['create']
            assert end['records'][0]['delivery'] == 'provider_accepted' and len(sends) == 3
        elif name == 'turn5':
            assert end['cancellations'] == [['6', '2']] and set(end['superseded']) == {'4'}
            assert [r['turn'] for r in rows if r['event'] == 'removed_usage'] == [5]
            assert replies['5'] == ES and len(sends) == 6
            assert all(r['verified'] for r in end['records'])
        elif name in EARLY:
            released, = [r for r in rows if r['event'] == 'released']
            assert released['received'] <= released['at'] and released['turn'] == 2
            assert [c['operation'] for c in end['commits']] == ['create']
            assert end['records'][0]['delivery'] == 'provider_accepted'
            assert end['fault_turns'] == {'switch': [2, 4], 'veto': []}.get(name, [2])
            if name == 'veto':
                assert released['review'] == 'schedule_scope'
            else:
                assert replies['2'] == (EN if group == 'first' else ES)
            if name == 'switch':
                assert replies['4'] == EN
            assert '48' in replies['3']
        else:
            assert [c['operation'] for c in end['commits']] == ['create', 'cancel']
            assert end['records'][0]['status'] == 'cancelled' and len(sends) == 2
            review = [r for r in calls if r['review'] == 'schedule_scope'][-1]
            assert review['supported']
            if name == 'mixed':
                assert '48' in replies['2'] and not review['receipt_completes_request']
            else:
                assert name == 'spanish' and calls[-1] == review and review['receipt_completes_request']
        result = dict(calls=len(calls), sends=len(sends))
    print(path.relative_to(ROOT), result)
    return Counter(runs=1, calls=len(calls), seconds=sum(c['router_seconds'] for c in calls),
                   **{k: sum(c['usage'][k] for c in calls) for k in ('input_tokens', 'output_tokens')})


if __name__ == '__main__':
    total = Counter()
    final = Counter()
    for file in sorted(ROOT.glob('*/*.jsonl')):
        counts = check(file)
        total.update(counts)
        if file.parent.name.startswith('final') or file.parent.name == 'q13' and file.stem in EARLY:
            final.update(counts)
    assert final['runs'] == 10 and total['runs'] == 24
    print('Final', dict(final))
    print('Total', dict(total))
