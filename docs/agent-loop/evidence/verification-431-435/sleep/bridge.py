"""Disposable daemon. Read the clock independently of timer state, never change it."""
import json
import platform
import re
import subprocess
import sys
import time

from alphonse.agent_v2.evaluation.owner_gym_smoke import ScriptedProvider
from alphonse.agent_v2.evaluation.owner_timer_fixture import fixture


def sample():
    kernel = subprocess.check_output(['sysctl', 'kern.sleeptime', 'kern.waketime'], text=True)
    power = subprocess.check_output(['pmset', '-g', 'batt'], text=True).splitlines()[0]
    return {
        'macos': platform.mac_ver()[0],
        'power': power,
        'kernel': {name: int(sec) * 1000 + int(usec) // 1000 for name, sec, usec in
                   re.findall(r'kern\.(sleeptime|waketime): .*?sec = (\d+), usec = (\d+)', kernel)},
        'wall_ms': time.time_ns() // 1_000_000,
        'raw_ms': time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW) // 1_000_000,
        'uptime_ms': time.monotonic_ns() // 1_000_000,
    }


if __name__ == '__main__':
    provider = ScriptedProvider()
    with fixture(provider) as (client, _):
        for line in sys.stdin:
            try:
                data = json.loads(line)
                method = data['method']
                if method == 'sample':
                    result = dict(sample(), inference_calls=provider.calls)
                elif method.startswith(('owner_timer_', 'owner_reminder_')):
                    result = client.request(method, **data['params'])
                else:
                    raise ValueError('unknown fixture method')
                print(json.dumps({'result': result}), flush=True)
            except Exception as error:
                print(json.dumps({'error': type(error).__name__}), flush=True)
