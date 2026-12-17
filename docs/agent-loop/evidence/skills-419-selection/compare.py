"""Verify paired receipts and print observed costs for the #425 review."""
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
optional_hash = sha256((HERE / 'optional.py').read_bytes()).hexdigest()
runtimes = set()


def read(path):
    run = json.loads(path.read_text())
    runtimes.add(run['runtime_digest'])
    assert run['source_unchanged']
    if run['route'] == 'optional':
        assert run['experiment_digest'] == optional_hash
    if run['status'] == 'ready':
        assert run['history_match'] and run['acknowledged']
        if 'first_turn' in run:
            assert run['first_turn']['status'] == 'client_acknowledged' and run['history_count'] == 4
    return run


def visible(run):
    return {s for c in run['calls'] for s in c['visible']}


def metrics(runs):
    calls = [c for r in runs for c in r['calls']]
    attempts = len(calls)
    clarifications = sum(c.get('value', {}).get('kind') == 'question' for c in calls)
    seconds = sum(r['elapsed_seconds'] for r in runs)
    tokens = [sum(c['usage'][key] for c in calls) for key in ('input_tokens', 'output_tokens')]
    return f'{attempts} / {seconds:.3f} / {tokens[0]:,} / {tokens[1]:,} / {clarifications}'


direct, optional = [], []
for path in sorted(HERE.glob('direct-*.json')):
    if path.stem == 'direct-labels-first':
        continue
    a, b = read(path), read(HERE / path.name.replace('direct-', 'optional-'))
    assert a['prompt'] == b['prompt'] and a['model'] == b['model']
    assert a.get('first_turn', {}).get('prompt') == b.get('first_turn', {}).get('prompt')
    if b['case'] in {'arithmetic', 'refused', 'refusal', 'override'}:
        assert not visible(b)
    if b['case'] == 'denied':
        assert 'household-administration' not in visible(b)
    if b['case'] == 'withdrawal':
        assert not any(c['visible'] for c in b['calls'][b['first_turn']['calls']:])
    direct.append(a)
    optional.append(b)
    print(f"| [{a['case']}]({path.name}) | {metrics([a])} | [{metrics([b])}](optional-{b['case']}.json) |")
print(f'| Paired totals | {metrics(direct)} | {metrics(optional)} |')
a, b = read(HERE / 'direct-labels-first.json'), read(HERE / 'optional-labels-es.json')
assert a['prompt'] == b['first_turn']['prompt'] and len(runtimes) == 1
print('Spanish control first turn and two-turn candidate', metrics([a]), metrics([b]))
