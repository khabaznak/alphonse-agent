"""Check evidence for a completed rehearsal. Instructor review still covers the wording."""
from datetime import datetime
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CANCELLATIONS = {
    'triple': [['6', '2']], 'after': [['6', '2']], 'before': [],
    'mixed': [['5', '1']], 'reversal': [['5', '1']], 'ambiguous': [['4', '1']],
    'switch': [['4', '2']], 'withdraw': [], 'unrelated': [['3', '1']],
}


def check(path):
    events = [json.loads(line) for line in path.read_text().splitlines()]
    end = events[-1]
    case = path.stem.removesuffix('_planner')
    assert events[0]['model'] == 'gpt-6.3-astra'
    assert end['event'] == 'finished' and end.get('outcome') != 'runner_error'
    assert not end.get('timed_out') and not end.get('missed_window')
    assert not any(r['event'] in ('model_failure', 'inference_error') for r in events)
    assert end.get('matching_effects', True)
    if case.isdigit():
        assert end['original_send_suppressed'] != end['delivered_saved_text_once']
        assert end['requested_lead_seconds'] == int(case)
        assert datetime.fromisoformat(end['original_due']) <= datetime.fromisoformat(end['observed_until'])
    elif case in CANCELLATIONS:
        assert end['cancellations'] == CANCELLATIONS[case]
        releases = [r for r in events if r['event'].endswith('_released')]
        turns = 6 if case in ('triple', 'before', 'after') else 5 if case in ('reversal', 'mixed') else 4
        assert len(releases) == turns - 3
        assert all(r['received_at'] <= r['at'] for r in releases)
        closed = end.get('superseded', {})
        assert set(closed).isdisjoint(end['receipts'])
        assert set(end['receipts']) | set(closed) == {str(i) for i in range(1, turns + 1)}
        assert all(k in end['receipts'] for k in ('1', '2', '3', str(turns)))
        assert not closed or case in ('triple', 'before', 'after', 'reversal')
        for mid, marker in closed.items():
            assert marker['hold'] == '3' and marker['replacement'] == str(int(mid) + 1)
            assert marker['schedule_id'] == end['records'][int(mid) % 2 == 0]['id']
        assert len(closed) == sum(r.get('superseded_only') is True for r in events)
        assert all(datetime.fromisoformat(r['due_at']) <= datetime.fromisoformat(end['observed_until'])
                   and r['verified'] for r in end['records'])
        if case in ('before', 'after'):
            faults = [r for r in events if r['event'] == 'injected_outage']
            assert faults and all(r['cancellations'] == CANCELLATIONS[case] for r in faults)
    else:
        assert end['all_replies_finalized'] and len(end['fake_telegram_sends']) == len(end['receipts']) + 2
        if case in ('intact', 'other_chat', 'swapped', 'missing_id'):
            original, = [r['records'] for r in events if r['event'] == 'before_question']
            request, = [r['requested'] for r in events if r['event'] == 'receipt_probe']
            assert request == [r['receipt'] for r in reversed(original)]
            assert len(set(request)) == 2 and original[0]['due_at'] == original[1]['due_at']


if __name__ == '__main__':
    journals = sorted(ROOT.glob('*/*.jsonl'))
    for journal in journals:
        try:
            check(journal)
        except Exception as exc:
            raise AssertionError(journal.relative_to(ROOT)) from exc
    print(len(journals), 'journals validated')
