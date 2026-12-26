"""Measure serial Phase 9 pairs from retained Telegram journals."""
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def rows(path):
    return [json.loads(row) for row in path.read_text(encoding='utf-8').splitlines()]


def measure(path):
    journal = rows(path)
    end = journal[-1]
    if end['event'] != 'finished':
        return None
    assert end['matching_effects'] and not end['timed_out'] and not end['missed_window'], path
    ((owner, target),) = end['cancellations']
    assert (owner, target) == (('4', '2') if path.stem == 'switch' else ('3', '1'))
    origin = end['offer_offsets'][owner]
    commit, = [event for event in end['commit_observations'] if event['operation'] == 'cancel']
    elapsed = commit['elapsed'] - origin
    reply = end['turn_timings'][owner]['response_seconds']
    assert 0 < elapsed <= reply
    release, = [r for r in journal if r['event'] == 'planner_released']
    assert release['received_at'] <= release['at']
    calls = [r for r in journal if r['event'] == 'model_decision']
    # Both opening creates were reviewed separately. Only time the first
    # cancellation review and optional veto before the response on turn 3.
    third = [r for r in calls if end['offer_offsets']['3'] <= r['router_start_s'] <
             end['fake_telegram_sends'][2]['elapsed']]
    reviews = [r for r in third if r.get('review') in ('schedule_scope', 'cancel_current')]
    assert reviews and reviews[0]['review'] == 'schedule_scope'
    return dict(commit=elapsed, reply=reply, calls=len(calls),
                review=sum(r['router_seconds'] for r in reviews),
                review_input=sum(r['usage']['input_tokens'] for r in reviews),
                input=sum(r['usage']['input_tokens'] for r in calls),
                output=sum(r['usage']['output_tokens'] for r in calls))


def report():
    samples = {'control': [], 'candidate': []}
    for name in ('unrelated', 'switch'):
        for order in ('ab', 'ba'):
            for variant in samples:
                path = ROOT / f'{order}_{variant}' / f'{name}.jsonl'
                if path.exists() and (item := measure(path)):
                    samples[variant].append(item)
                    print(order, variant, name, {k: round(v, 3) for k, v in item.items()})
    for variant, items in samples.items():
        if items:
            print(variant, len(items), 'total', {k: round(sum(i[k] for i in items), 3) for k in items[0]})
            print('median', {k: round(median(i[k] for i in items), 3) for k in ('commit', 'reply', 'review')})
    calls = []
    for path in sorted(ROOT.glob('*/*.jsonl')):
        journal = rows(path)
        if journal[-1]['event'] != 'finished':
            continue
        for i, row in enumerate(journal):
            if row['event'] != 'model_decision':
                continue
            if journal[0].get('planner') != 'scripted' or journal[i-1]['event'] == 'real_review':
                calls.append(row)
    print('Configured model calls', len(calls), {key: sum(r['usage'][key] for r in calls)
                                                for key in ('input_tokens', 'output_tokens')})


if __name__ == '__main__':
    report()
