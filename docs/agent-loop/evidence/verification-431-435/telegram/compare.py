"""Compare loopback outcomes with #426, retaining no account or message identifiers."""
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parents[1] / 'skills-419-final' / 'telegram'
ROOT = HERE.parents[4]


def main(log):
    for line in (EVIDENCE / 'hashes.txt').read_text().splitlines():
        digest, path = line.split()
        assert sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
    previous = json.loads((EVIDENCE / 'receipts.json').read_text())['cases']
    lines = log.read_text().splitlines()
    assert lines[-1].startswith('40 passed in ')
    trials = [json.loads(s.lstrip('.')) for s in lines if s.lstrip('.').startswith('{"case"')]
    assert len(trials) == len(previous) == len({t['case'] for t in trials}) == 14
    summary = []
    for trial, reference in zip(trials, previous, strict=True):
        due = trial.pop('due')
        reference.pop('due')
        assert trial == reference, trial['case']
        summary.append(dict(case=trial['case'], synthetic_due_utc=due,
                            posts_after_confirmation=len(trial['sends']) - 1,
                            status=trial['receipt'][0] if trial['receipt'] else None,
                            agenda=trial['agenda'], history_recorded=bool(trial['scheduled_history']),
                            scripted_calls=trial['model_calls']))
    print(json.dumps({'tests': lines[-1], 'mode': 'loopback with controlled deadlines',
                      'same_outcomes_as_426': True, 'cases': summary}, indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
