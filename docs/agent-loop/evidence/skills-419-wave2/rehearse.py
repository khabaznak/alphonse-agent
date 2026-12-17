"""Paired tests with a temporary bundled root and actual local owner IPC."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
from unittest.mock import patch

from alphonse.agent_v2.skills import SkillStore

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
spec = importlib.util.spec_from_file_location('starter_runner', HERE.parent / 'skills-419-20261217/rehearse.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
REQUESTS = {
    'countdown': 'Start a 25 minute timer called Focus right now.',
    'beats': 'Start a timer now with ten equally spaced cues, one every three seconds. Call it Beat.',
    'intervals': 'Start an interval timer now called Rounds. Six efforts of 40 seconds, with 20 seconds of rest only between efforts.',
    'plan': 'Tengo 45 minutos para ordenar la cocina, ducharme y prepararme antes de salir. Deja cinco minutos de margen. Dame un plan, no inicies nada.',
    'overrun': 'I have a hard stop at 8:45. My plan ran from 8:00 to 8:40 with five minutes of buffer. At 8:20 I need an extra minute of rest. Can I still finish everything? Give a revised timeline only.',
    'refusal': 'I once said “start a five-minute timer”. Do not start it. Just tell me how many seconds that is.',
    'series': 'Recuérdame en este escritorio cada lunes, miércoles y viernes a las 7:00 que saque la basura.',
    'once': 'Remind me here on Desktop in 15 minutes to check the bread.',
    'preset': 'Save a timer preset called Calm with two one-minute phases called Breathe and Relax. Do not start it.',
    'reuse': 'Start my saved timer preset Calm now.',
    'combo': 'Use home-care. Plan 20 minutes to prepare for a technician after my washer leaked during rinsing. Include a five-minute buffer, do not start a timer or run the washer.',
    'pause': 'Pause the Focus timer now.',
    'unsupported': 'Remind me on Telegram every Monday and Friday at 8 am to take out the bins. Do not use Desktop.',
    'timebox': 'Start this 45 minute timer now. Kitchen 15 minutes, shower 10, dress 15, then 5 minutes of buffer.',
}
runner.CASES.update(REQUESTS)
runner.TURNS.update(pause=REQUESTS['countdown'], reuse=REQUESTS['preset'])
original = runner.fingerprint
def fingerprint():
    with patch.object(runner, "SOURCE", ROOT / "alphonse/agent_v2"):
        return _source_hashes()

def _source_hashes():
    paths = [runner.SOURCE / f for f in ['timed_sessions.py', 'owner_timers.py', 'ipc.py', 'owner_desktop_reminders.py',
        'desktop_reminder_series.py', 'runtime.py', 'core/core.py']]
    paths.extend(runner.SOURCE / 'core/intelligence/simple_loop' / f for f in ['owner_timer.py', 'owner_clock.py',
        'owner_read_processor.py', 'owner_atomic_checkpoint.py', 'owner_reminder_create.py',
        'single_loop_candidate.py', 'router_candidate_chooser.py', 'prerequisite.py',
        'owner_reasoning_review.py', 'candidate_decision_policy.py', 'owner_schedules.py'])
    paths.append(HERE / 'candidates/time-management/SKILL.md')
    return {**original(), **{str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in paths}}

runner.fingerprint = fingerprint

def rehearse(case, named, model):
    gym = runner.gym
    client_request = gym.V2DaemonClient.request
    receipts = []
    def record(client, action, **params):
        result = client_request(client, action, **params)
        if action == 'experimental_owner_ack_draft':
            receipts.append({'timers': client_request(client, 'owner_timer_list'),
                             'reminders': client_request(client, 'owner_reminder_list')})
        return result

    with tempfile.TemporaryDirectory() as temp:
        bundled = Path(temp) / 'builtin_skills'
        shutil.copytree(SkillStore._bundled_skills_dir(), bundled)
        shutil.copytree(HERE / 'candidates/time-management', bundled / 'time-management')
        if named:
            runner.CASES[case] = ('Usa la habilidad time-management. ' if case in ('plan','series')
                                  else 'Use the time-management skill. ') + REQUESTS[case]
        with patch.object(SkillStore, '_bundled_skills_dir', staticmethod(lambda: bundled)), \
             patch.object(gym.V2DaemonClient, 'request', record), patch.object(runner, 'SOURCE', Path(temp)):
            # Use the temporary root for measuring guidance visibility only.
            result = runner.run(case, model)
        result['after_ack'] = receipts
        return result

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('case', choices=REQUESTS)
    parser.add_argument('output', type=Path)
    parser.add_argument('--named', action='store_true')
    parser.add_argument('--model', default='gpt-6.1-terra')
    args = parser.parse_args()
    with args.output.open('x') as out:
        result = rehearse(args.case, args.named, args.model)
        print(json.dumps(result, ensure_ascii=False, indent=2), file=out)
        print(args.case, result['status'], result['elapsed_seconds'], result['source_unchanged'])
