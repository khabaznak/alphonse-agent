"""Summarize retained, synthetic hands-free journals using Python's standard library."""
from pathlib import Path
import json
from statistics import median


ROOT = Path(__file__).parent


def read_journal(path):
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    assert rows[-1]['event'] in {'summary', 'finished'}
    desktop = rows[0]['event'] == 'fixture'
    calls = [row for row in rows if row['event'] in {'inference', 'model_decision', 'model_failure', 'inference_error'}]
    turns = ([r['timing'] for r in rows if r['event'] == 'ack'] if desktop
             else rows[-1]['turn_timings'].values())
    return calls, [t['response_seconds'] for t in turns]


def report(label, paths, followups=False):
    calls, replies = [], []
    for path in paths:
        observed, durations = read_journal(path)
        if followups:
            observed = [r for r in observed if r['phase'] != 'return']
            durations = durations[1:]
        calls.extend(observed)
        replies.extend(durations)
    if not replies:
        return
    print(label, len(replies), 'replies', round(sum(replies), 3), 'seconds summed, median',
          round(median(replies), 3), 'calls', len(calls))
    tools = [(r.get('decision') or r).get('tool_id') for r in calls]
    tokens = [sum((r.get('usage') or {}).get(key, 0) for r in calls) for key in ('input_tokens', 'output_tokens')]
    print('  searches', tools.count('native.search_memory'), 'reads', tools.count('native.read_memory_source'),
          'tokens', *tokens)
    # An update can overlap the preceding turn. Count each router invocation once.
    print('  router seconds', round(sum(r['router_seconds'] for r in calls), 3))
    for key in ('router_setup_s', 'wire_s', 'auth_s', 'spawn_s', 'process_s', 'turn_started_by_s', 'cached_input_tokens'):
        data = [r['inference_timing'][key] for r in calls if key in r.get('inference_timing', {})]
        if data:
            print(' ', key, 'count', len(data), 'sum', round(sum(data), 5), 'median', round(median(data), 6))


def journals(*groups):
    return [path for group in groups for path in sorted((ROOT / group).glob('*.jsonl'))]


if __name__ == '__main__':
    for group in ('baseTalk', 'talkA'):
        report(group, journals(group))
        report(group + ' follow-ups', journals(group), followups=True)
    report('Phase 4 reminder control', journals('baseTell'))
    report('Phase 5 matched reminders', [p for p in journals('trialD') if (ROOT / 'baseTell' / p.name).exists()])
    report('Desktop including correction', journals('talkA', 'talkB'))
    report('First Telegram build', journals('tellA', 'tellB'))
    report('Overlapping pilots', journals('trialA', 'trialB'))
    report('Final Telegram batch', journals('trialC', 'trialD'))
    report('Final evidence', journals('talkA', 'talkB', 'trialC', 'trialD'))
    report('All attempts', sorted(ROOT.glob('*/*.jsonl')))
