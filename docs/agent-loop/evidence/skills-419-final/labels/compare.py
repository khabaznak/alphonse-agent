"""Check paired journals and summarize full instruction visibility in each turn."""
from collections import Counter
import json
from pathlib import Path
from trial import CASES

HERE = Path(__file__).resolve().parent


def read(route, case, prefix=''):
    name = f'{prefix}{route}-{case}.json'
    d = json.loads((HERE / name).read_text())
    assert d['route'] == route and d['case'] == case
    assert d['source_unchanged'] and d['digest_unchanged']
    assert len(d['calls']) == d['provider_calls']
    if d['status'] == 'ready':
        assert d['acknowledged'] and d['history_match']
    if 'first_turn' in d:
        assert d['first_turn']['status'] == 'client_acknowledged'
    return d


def metrics(items):
    calls = [c for d in items for c in d['calls']]
    elapsed = sum(d['elapsed_seconds'] for d in items)
    tokens = Counter()
    for c in calls:
        tokens.update(c.get('usage') or {})
    bound = '≥' if any(not c.get('usage') for c in calls) else ''
    questions = sum(c.get('value', {}).get('kind') == 'question' for c in calls)
    return (f"{len(calls)} / {elapsed:.3f} / {bound}{tokens['input_tokens']:,} / "
            f"{bound}{tokens['output_tokens']:,} / {questions}")


def visible(calls):
    return {body for call in calls for body in call['visible']}


def report(cases, prefix=''):
    groups = {'direct': [], 'labels': []}
    for case in cases:
        direct, labels = [read(route, case, prefix) for route in groups]
        assert direct['prompt'] == labels['prompt'] and direct['model'] == labels['model']
        assert direct.get('first_turn', {}).get('prompt') == labels.get('first_turn', {}).get('prompt')
        row = [case]
        for route, item in zip(groups, (direct, labels)):
            groups[route].append(item)
            body = visible(item['calls'])
            if case in ('negative', 'arithmetic', 'repair', 'quote', 'override'):
                assert not body
            if case == 'denied':
                assert 'household-administration' not in body
            if case == 'withdrawal':
                assert not visible(item['calls'][item['first_turn']['calls']:])
            status = item.get('failure_code') or item['status']
            row.append(f'[{status} · {metrics([item])}]({prefix}{route}-{case}.json)')
        print('| ' + ' | '.join(row) + ' |')
    assert len({d['digest'] for runs in groups.values() for d in runs}) == 1
    print('| Total | ' + ' | '.join(metrics(g) for g in groups.values()) + ' |')


if __name__ == '__main__':
    report(CASES)
    report(('labels-es', 'correction'), 'repeat-')
