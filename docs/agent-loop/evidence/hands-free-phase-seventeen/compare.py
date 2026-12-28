"""Audit the scheduled effects and timings. Review the actual reply text independently."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import re
import runpy
from statistics import median

ROOT = Path(__file__).resolve().parent
runner = runpy.run_path(str(ROOT / 'timing.py'))
measure = runpy.run_path(str(ROOT.parent / 'hands-free-phase-eleven/summarize.py'))['measure']


def trial(path, lead):
    rows = list(map(json.loads, path.read_text().splitlines()))
    end = rows[-1]
    assert rows[0]['model'] == runner['MODEL'] and rows[0]['variant'] == 'late_cancel'
    assert end['event'] == 'finished' and not end.get('outcome')
    assert not any(r['event'] == 'model_failure' for r in rows)
    assert end['requested_lead_seconds'] == lead and end['schedule_count'] == 1
    assert end['due_within_requested_window'] and end['structured_reminder']
    m = measure(rows)
    assert 0 < end['update_lead_seconds'] == m['lead'] <= lead
    start = end['offer_offsets']['2']
    calls = [r for r in rows if r['event'] == 'model_decision']
    changes = [r for r in calls if r['router_start_s'] >= start]
    m['turn_input'] = sum(r['usage']['input_tokens'] for r in changes)
    reviews = [r for r in changes if r['review'] == 'schedule_scope']
    assert len(reviews) == 1 and reviews[0]['supported'] is True
    assert m['planner'] <= reviews[0]['router_start_s'] - start
    m['outside'] = m['approval'] - sum(r['router_seconds'] for r in changes
                                     if r['router_end_s'] <= reviews[0]['router_end_s'])
    m['post_review'] = sum(c['router_seconds'] for c in changes
                           if c['router_start_s'] >= reviews[0]['router_end_s'])
    m['post_tokens'] = sum(c['usage']['input_tokens'] for c in changes
                           if c['router_start_s'] >= reviews[0]['router_end_s'])
    m['gate'] = m['commit'] - m['approval'] if m['commit'] else None
    m['dispatch_lag'] = end['due_delivery_lag_seconds']
    observed = datetime.fromisoformat(end['observed_until']) - datetime.fromisoformat(end['original_due'])
    sends = end['fake_telegram_sends']
    assert all(str(s['chat_id']) == '123' for s in sends)
    reply, = (s for s in sends if abs(s['elapsed'] - start - m['reply']) < .001)
    assert not end['missing_receipt_attempts'] and observed.total_seconds() >= 0
    ops = [c['operation'] for c in end['commit_observations']]
    if m['commit']:
        assert ops == ['create', 'cancel'] and len(sends) == 2
        assert m['approval'] <= m['commit'] <= m['reply']
        assert m['commit'] < m['lead'] and observed.total_seconds() >= 5
    else:
        assert ops == ['create'] and len(sends) == 3
        assert end['delivered_saved_text_once'] and end['due_response_not_early']
        assert end['records'][0]['delivery'] == 'provider_accepted'
        m['after_approval'] = m['reply'] - m['approval']
        m['after_send'] = reply['elapsed'] - sends[1]['elapsed']
        assert m['after_approval'] >= 0 and m['after_send'] >= 0
    counts = Counter(trials=1, calls=len(calls), router_seconds=sum(r['router_seconds'] for r in calls),
                     **{k: sum(r['usage'][k] for r in calls) for k in ('input_tokens', 'output_tokens')})
    return m, counts, reply['text']


def report(folder):
    counts = Counter()
    results = {}
    digests = set()
    for block, order in enumerate(runner['orders'](), 1):
        meta = json.loads((folder / f'block-{block}.json').read_text())
        assert meta['order'] == order and meta['seed'] == runner['SEED']
        assert meta['exit_codes'] == {str(n): 0 for n in order}
        digests.add(meta['source'])
        print(folder.name, block, order, 'median 1m load', median(meta['load_1m']))
        for lead in order:
            m, usage, reply = trial(folder / f'{lead}-{block}.jsonl', lead)
            results[lead, block] = m
            counts.update(usage)
            print(lead, block, {k: round(m[k], 3) if m[k] is not None else None
                                for k in ('lead', 'planner', 'review', 'approval', 'commit', 'reply',
                                          'dispatch_lag', 'pair_setup', 'outside', 'gate',
                                          'post_review', 'post_tokens')}, reply)
    assert len(digests) == 1
    print(digests.pop(), dict(counts))
    print('Median seconds', {k: round(median(m[k] for m in results.values() if m[k] is not None), 3)
                            for k in ('planner', 'review', 'approval', 'reply', 'outside', 'pair_setup')})
    print('Cancelled out of two', {lead: sum(bool(results[lead, block]['commit']) for block in (1, 2))
                                  for lead in (7, 10, 12)})
    return results


def retain(source):
    """Copy synthetic transaction events and load observations, excluding process logs."""
    if source.name not in ('base17', 'timed17'):
        raise ValueError('Use a base17 or timed17 directory')
    target = ROOT / source.name
    events = {'started', 'finished', 'progress', 'model_decision', 'model_failure',
              'early_update', 'missed_window'}
    files = {}
    for block, order in enumerate(runner['orders'](), 1):
        name = f'block-{block}.json'
        files[name] = (source / name).read_text()
        for lead in order:
            name = f'{lead}-{block}.jsonl'
            records = map(json.loads, (source / name).read_text().splitlines())
            files[name] = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records
                                  if r['event'] in events)
    for name, data in files.items():
        if re.search(r'/(?:Users|private/tmp)/|bot_token|Bearer |api_key', data):
            raise ValueError(f'Inspect {name} before retention')
    target.mkdir()
    for name, data in files.items():
        (target / name).write_text(data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--retain', type=Path, help='Import base17 or timed17 without process logs')
    args = parser.parse_args()
    if args.retain:
        retain(args.retain)
        raise SystemExit(0)
    control = report(ROOT / 'base17')
    candidate = report(ROOT / 'timed17')
    print('Median paired change in seconds', {
        k: round(median(candidate[key][k] - control[key][k] for key in control), 3)
        for k in ('planner', 'review', 'approval', 'reply')})
    missed = [k for k in control if not control[k]['commit'] and not candidate[k]['commit']]
    print('Pairs with an alert in both versions', missed)
    if missed:
        for group, trials in [('control', control), ('candidate', candidate)]:
            print(group, {k: round(median(trials[key][k] for key in missed), 4)
                          for k in ('reply', 'after_approval', 'after_send', 'calls', 'turn_input')})
