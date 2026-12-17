"""Recheck the original goals on a clean seven-package owner installation."""
import argparse
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('time_trial', HERE.parent / 'skills-419-wave2/rehearse.py')
trial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trial)
runner = trial.runner
runner.CASES['beats-es'] = ('Inicia ahora un temporizador llamado Ritmo con diez avisos, '
                            'uno cada tres segundos.')


def run(case, model):
    receipts = []
    client = runner.gym.V2DaemonClient
    request = client.request

    def capture(self, action, **params):
        result = request(self, action, **params)
        if action == 'experimental_owner_ack_draft':
            receipts.append({key: request(self, key) for key in ('owner_timer_list', 'owner_reminder_list')})
        return result

    # Use the original runner's unmodified bundled root. The wider fingerprint
    # includes the experimental skill file solely to compare runtime versions.
    with patch.object(client, 'request', capture):
        result = runner.run(case, model)
    result['after_ack'] = receipts
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=runner.CASES)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', default='gpt-6.1-terra')
    args = parser.parse_args()
    result = run(args.case, args.model)
    with args.output.open('x') as out:
        print(json.dumps(result, indent=2, ensure_ascii=False), file=out)
    print(args.case, result['status'], result['elapsed_seconds'], result['source_unchanged'])
