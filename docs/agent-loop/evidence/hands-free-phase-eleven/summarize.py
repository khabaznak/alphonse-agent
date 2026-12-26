"""Compare offer, approval, commit and reply times in the retained Dojo journals."""
from datetime import datetime
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def measure(rows):
    end = rows[-1]
    assert not end['timed_out'] and not end['missed_window']
    offer = next(row for row in rows if row['event'] == 'early_update')
    lead = offer['lead_seconds']
    start = end['offer_offsets']['2']
    calls = [row for row in rows if row['event'] == 'model_decision' and row['router_start_s'] >= start]
    proposal = next(row for row in calls if (row.get('arguments') or {}).get('operation') == 'cancel')
    approval = next(row for row in calls if row.get('review') == 'schedule_scope')
    commit = next((c for c in end['commit_observations'] if c['operation'] == 'cancel'), None)
    assert bool(commit) == end['original_send_suppressed']
    assert bool(commit) != end['delivered_saved_text_once']
    timing = approval['inference_timing']
    startup = timing['turn_started_by_s']
    elapsed = approval['router_end_s'] - start
    stages = [call['inference_timing'] for call in (proposal, approval)]
    through_markers = sum(t['auth_s'] + t['spawn_s'] + t['turn_started_by_s'] for t in stages)
    return dict(pair_setup=through_markers, rest=elapsed-through_markers,
                planner_start=stages[0]['turn_started_by_s'], startup=startup, after_start=approval['router_seconds'] - startup,
                cached=timing.get('cached_input_tokens', 0), lead=lead,
                planner=proposal['router_end_s'] - start, review=approval['router_seconds'],
                approval=elapsed, margin=lead - elapsed, commit=commit['elapsed'] - start if commit else None,
                reply=end['turn_timings']['2']['response_seconds'], prompt_bytes=approval['prompt_bytes'],
                calls=len(calls), tokens=approval['usage']['input_tokens'])


def correction(rows):
    end = rows[-1]
    release = [r for r in rows if r['event'].endswith('_released')][-1]
    mid = str(release['message_id'])
    received = datetime.fromisoformat(release['received_at'])
    by_receipt = {str(101 + i): row for i, row in enumerate(end['fake_telegram_sends'])}
    response = by_receipt[end['receipts'][mid]]
    commit = next((c for c in end['commit_observations'] if c['operation'] == 'cancel'), None)
    return dict(last_ingress_to_commit=(datetime.fromisoformat(commit['at']) - received).total_seconds()
                if commit else None,
                last_ingress_to_reply=(datetime.fromisoformat(response['sent_at']) - received).total_seconds(),
                last_offer_to_reply=end['turn_timings'][mid]['response_seconds'])


def rounded(values):
    return {key: round(value, 3) if value is not None else '-' for key, value in values.items()}


def report():
    calls = []
    for group in sorted(ROOT.iterdir()):
        runs = []
        for path in sorted(group.glob('*.jsonl')):
            rows = read(path)
            assert rows[-1]['event'] == 'finished'
            if path.stem.isdigit():
                run = measure(rows)
                runs.append(run)
                print(group.name, path.stem, rounded(run))
            elif 'cancellations' in rows[-1] and 'offer_offsets' in rows[-1]:
                print(group.name, path.stem, rows[-1]['cancellations'], rounded(correction(rows)))
            for index, row in enumerate(rows):
                if row['event'] == 'model_decision' and (
                        rows[0].get('planner') != 'scripted' or rows[index - 1]['event'] == 'real_review'):
                    calls.append(row)
        if runs:
            metrics = ('planner_start', 'pair_setup', 'rest', 'planner', 'review', 'startup', 'after_start', 'approval', 'reply',
                       'prompt_bytes', 'tokens', 'cached')
            print(group.name, 'median', rounded({key: median(r[key] for r in runs) for key in metrics}))
    print('Configured calls', len(calls), {key: sum(row['usage'][key] for row in calls)
                                         for key in ('input_tokens', 'output_tokens')},
          'router seconds', round(sum(row['router_seconds'] for row in calls), 2))


if __name__ == '__main__':
    report()
