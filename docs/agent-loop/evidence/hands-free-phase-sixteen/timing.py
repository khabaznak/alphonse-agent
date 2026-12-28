"""Run two seeded blocks of real-model cancellation trials in disposable households."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

MODEL = 'gpt-6.3-astra'
SEED = 160473


def orders():
    rng = random.Random(SEED)
    for _ in range(2):
        yield rng.sample([10, 12, 30], 3)


def revision(folder):
    digest = hashlib.sha256()
    for source in sorted((folder / 'alphonse/agent_v2').rglob('*.py')):
        digest.update(str(source.relative_to(folder)).encode() + b'\0' + source.read_bytes() + b'\0')
    return digest.hexdigest()


def run(source, output):
    source = source.resolve()
    output = output.resolve()
    output.mkdir(exist_ok=False)
    version = revision(source)
    print(version, flush=True)
    for number, leads in enumerate(orders(), 1):
        start = datetime.now(timezone.utc).isoformat()
        print(start, 'block', number, leads, flush=True)
        jobs = {}
        loads = []
        for i, lead in enumerate(leads):
            if i:
                time.sleep(1)
            name = f'{lead}-{number}'
            with (output / f'{name}.log').open('x') as log:
                jobs[lead] = subprocess.Popen(
                    [sys.executable, '-m', 'alphonse.agent_v2.evaluation.dojo_telegram_reminder',
                     '--case', 'late_cancel', '--lead-seconds', str(lead), '--model', MODEL,
                     '--journal', str(output / f'{name}.jsonl')],
                    cwd=source, env=dict(os.environ, PYTHONPATH='.'),
                    stdout=log, stderr=subprocess.STDOUT)
        while any(p.poll() is None for p in jobs.values()):
            loads.append(round(os.getloadavg()[0], 2))
            time.sleep(1)
        block = dict(seed=SEED, source=version, started=start, order=leads, load_1m=loads,
                     exit_codes={lead: job.returncode for lead, job in jobs.items()},
                     finished=datetime.now(timezone.utc).isoformat())
        with (output / f'block-{number}.json').open('x') as f:
            json.dump(block, f, indent=2)
            f.write('\n')
        print(block['finished'], block['exit_codes'], flush=True)
        if revision(source) != version:
            raise RuntimeError('Source changed during execution')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source', type=Path, help='Isolated snapshot of the repository')
    cli.add_argument('output', type=Path, help='New directory outside the source tree')
    args = cli.parse_args()
    run(args.source, args.output)
