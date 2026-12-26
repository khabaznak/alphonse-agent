"""Recompute the serial measurements and read the observed effects from Phase 8."""
from pathlib import Path
import json
from statistics import median

ROOT = Path(__file__).resolve().parent
CASES = ('complete', 'partial', 'unchanged', 'unconfirmed', 'late_cancel')


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def measure(path):
    rows = read(path)
    if not rows or rows[-1]['event'] != 'finished':
        raise ValueError(path)
    end = rows[-1]
    assert end['save_only'] and not end['timed_out'] and not end['missed_window'], path
    assert end['schedule_count'] == 1 and end['schedule_status'] == 'active', path
    commit, = end['commit_observations']
    assert commit['operation'] == 'create' and end['due_within_requested_window'], path
    save = commit['elapsed'] - end['offer_offsets']['1']
    reply = end['turn_timings']['1']['response_seconds']
    assert 0 < save <= reply
    calls = [r for r in rows if r['event'] == 'model_decision']
    reviews = [r for r in calls if r.get('review') == 'schedule_scope']
    return dict(save=save, reply=reply, calls=len(calls), reviews=len(reviews),
                review_time=sum(r['router_seconds'] for r in reviews),
                first_review=reviews[0]['router_seconds'], first_proposal=calls[0]['router_seconds'],
                rejections=sum(r.get('wording_ok') is False for r in reviews),
                first_bytes=reviews[0]['prompt_bytes'],
                tokens=sum(r['usage']['input_tokens'] for r in calls),
                output=sum(r['usage']['output_tokens'] for r in calls))



def compare(prefix, cases):
    groups = {'control': [], 'short': []}
    for leg in ('ab', 'ba'):
        for name in cases:
            pair = []
            for variant, samples in groups.items():
                path = ROOT / f'{prefix}{leg}_{variant}' / f'{name}.jsonl'
                metric = measure(path)
                samples.append(metric)
                pair.append(metric)
            print(prefix + leg, name, *[tuple(round(m[k], 3) for k in
                                          ('save', 'reply', 'calls', 'rejections')) for m in pair])
    for variant, samples in groups.items():
        print(variant, len(samples), 'totals', {k: round(sum(m[k] for m in samples), 3) for k in samples[0]})
        print('medians', {k: round(median(m[k] for m in samples), 3)
                          for k in ('save', 'reply', 'first_review', 'first_proposal')})


def report():
    print('Paired time to save, time to reply, calls and wording rejections')
    compare('', CASES)
    compare('retune_', CASES[:2])
    for group in ('old_script', 'selected_script', 'full', 'gap', 'recheck', 'repeat', 'strict'):
        for path in sorted((ROOT / group).glob('*.jsonl')):
            end = read(path)[-1]
            assert end['event'] == 'finished', path
            replies = [round(t['response_seconds'], 2) for t in end.get('turn_timings', {}).values()]
            status = [(r.get('origin'), r.get('status')) for r in end.get('records', ())]
            print(group, path.stem, replies, end.get('cancellations'), status, end.get('matching_effects'))
    total = []
    for pattern in ('*_*/*.jsonl', 'full/*.jsonl', 'gap/*.jsonl', 'recheck/*.jsonl', 'repeat/*.jsonl', 'strict/*.jsonl'):
        calls = []
        for path in ROOT.glob(pattern):
            rows = read(path)
            if rows[0]['model'] != 'scripted':
                calls.extend(r for r in rows if r['event'] == 'model_decision')
        total.extend(calls)
        print(pattern, 'model calls', len(calls), {key: sum(r['usage'][key] for r in calls)
                                                  for key in ('input_tokens', 'output_tokens')})
    print('All calls', len(total), {key: sum(r['usage'][key] for r in total)
                                    for key in ('input_tokens', 'output_tokens')})


if __name__ == '__main__':
    report()
