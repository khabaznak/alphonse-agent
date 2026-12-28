"""Audit the Phase 12 simulated sends. Read actual wording for the separate Sensei review."""
from collections import Counter
from pathlib import Path
import re
import runpy

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / 'hands-free-phase-eleven'
prior_check = runpy.run_path(str(PREVIOUS / 'verify.py'))['check']
metrics = runpy.run_path(str(PREVIOUS / 'summarize.py'))


def check(file):
    rows = metrics['read'](file)
    end = rows[-1]
    name = file.stem
    assert rows[0]['model'] == 'gpt-6.3-astra' and end['event'] == 'finished'
    if name == 'after' and file.parent.name == 'review':
        # Under load, blue had already fired before turn 5 could be closed.
        # The result belongs to the initial build only and failed the naming check.
        assert end['matching_effects'] and end['cancellations'] == [['6', '2']]
        assert set(end['superseded']) == {'4'} and '5' in end['receipts']
        assert end['records'][0]['delivery'] == 'provider_accepted'
        assert any(r['event'] == 'injected_outage' for r in rows)
    elif name != 'repeat':
        prior_check(file)
    else:
        assert end['matching_effects']
        assert not end['timed_out'] and not end['missed_window']
        assert end['cancellations'] == [['5', '1']] and not end['superseded']
        assert set(end['receipts']) == set('12345') and len(end['fake_telegram_sends']) == 6
        assert all(r['verified'] and r['due_at'] <= end['observed_until'] for r in end['records'])
        assert any('repíteme' in r.get('text', '') for r in rows if r['event'] == 'offer' and str(r['message_id']) == '5')
    assert not any(row['event'] in ('model_failure', 'inference_error') for row in rows)
    sends = end['fake_telegram_sends']
    assert all(str(item['chat_id']) == '123' for item in sends)
    calls = [r for r in rows if r['event'] == 'model_decision']
    reads = [r['arguments'] for r in calls if r['tool_id'] == 'native.owner_schedules']
    details = {}
    if name.isdigit():
        timing = metrics['measure'](rows)
        details = {k: round(timing[k], 3) for k in ('lead', 'planner', 'review', 'approval', 'margin', 'reply')}
    elif 'cancellations' in end:
        details = metrics['rounded'](metrics['correction'](rows))
        assert len(sends) == len(end['receipts']) + 2 - len(end['cancellations'])
        if name in ('mixed', 'repeat'):
            answers = [sends[int(end['receipts'][mid]) - 101]['text'] for mid in ('4', '5')]
            # A scheduled time may itself end in :56.
            mentions = [bool(re.search(r'(?<![\d:])56(?![\d:])', text)) for text in answers]
            assert mentions == [True, name == 'repeat']
        if name in ('before', 'after') and file.parent.name != 'review':
            assert end['superseded'].keys() == {'4', '5'}
            reply = sends[int(end['receipts']['6']) - 101]['text']
            assert 'azul' in reply and 'verde' in reply
    else:
        probes = [r['requested'] for r in rows if r['event'] == 'receipt_probe']
        if probes:
            assert len(probes) == len(reads)
            assert all(set(read['receipt_ids']) == set(probe) for read, probe in zip(reads, probes))
        if name == 'corrected_id':
            before, = [r['records'] for r in rows if r['event'] == 'before_question']
            assert len(probes) == 2 and len(end['receipts']) == 4
            assert probes[1] == [r['receipt'] for r in reversed(before)]
            assert probes[0][0] not in probes[1] and probes[0][1] == probes[1][1]
        details = {'lookups': reads}
    print(file.relative_to(ROOT), len(calls), details)
    return Counter(runs=1, calls=len(calls), seconds=sum(r['router_seconds'] for r in calls),
                   **{key: sum(r['usage'][key] for r in calls) for key in ('input_tokens', 'output_tokens')})


if __name__ == '__main__':
    total = Counter()
    scored = Counter()
    for folder in sorted(ROOT.iterdir()):
        paths = sorted(folder.glob('*.jsonl'))
        if folder.name == 'interrupted':
            raw = [r for p in paths for r in metrics['read'](p)]
            calls = [r for r in raw if r['event'] == 'model_decision']
            print('Interrupted', len(paths), 'attempts,', len(calls), 'decisions,',
                  sum(not c.get('usage') for c in calls), 'without usage,',
                  sum(r['event'] == 'model_failure' for r in raw), 'failed calls,',
                  {k: sum(c.get('usage', {}).get(k, 0) for c in calls)
                   for k in ('input_tokens', 'output_tokens')})
            continue
        count = Counter()
        for file in paths:
            usage = check(file)
            count.update(usage)
            if folder.name in ('retry', 'recovery') or (folder.name == 'review' and file.stem not in ('before', 'after')):
                scored.update(usage)
        if paths:
            print(folder.name, dict(count))
            total.update(count)
    print('Final behavioral trials', dict(scored))
    print('Completed attempts', dict(total))
