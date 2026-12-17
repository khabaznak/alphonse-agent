"""Pause only a child fixture process while its local timer deadlines pass."""
import json
from multiprocessing import get_context
import os
from pathlib import Path
import signal
import sys
import time

from alphonse.agent_v2.evaluation.owner_gym_smoke import ScriptedProvider
from alphonse.agent_v2.evaluation.owner_timer_fixture import fixture
from alphonse.agent_v2.ipc import V2DaemonClient


def serve(pipe):
    provider = ScriptedProvider()
    with fixture(provider) as (client, _):
        pipe.send(str(client.socket_path))
        pipe.recv()
        pipe.send(provider.calls)


def measure(client, child):
    start = time.monotonic_ns()

    def milliseconds():
        return round((time.monotonic_ns() - start) / 1e6, 3)

    def create(name, repeats=1):
        return client.request('owner_timer_start', request_id=name, title=name, repeats=repeats,
                              phases=[dict(label=name, duration_ms=1000)])['session']['id']

    def inspect():
        return {k: client.request('owner_timer_get', session_id=v)['session'] for k, v in ids.items()}

    ids = {key: create(key) for key in ('ended', 'paused', 'cancelled')}
    for action, name in [('pause', 'paused'), ('stop', 'cancelled')]:
        client.request('owner_timer_control', request_id=action, session_id=ids[name], action=action)
    ids['beats'] = create('beats', 5)
    ack = milliseconds()
    before = inspect()
    assert len(client.request('owner_timer_list')['sessions']) == 3
    # Use a separate process for the fixture. Neither the host clock nor
    # any existing user process or daemon is stopped or modified.
    try:
        os.kill(child.pid, signal.SIGSTOP)
        pid, status = os.waitpid(child.pid, os.WUNTRACED)
        assert pid == child.pid and os.WIFSTOPPED(status)
        frozen = milliseconds()
        time.sleep(2.5)
    finally:
        os.kill(child.pid, signal.SIGCONT)
    resumed = milliseconds()
    polls = 0
    events = []
    while milliseconds() - ack < 5350:
        rows = client.request('owner_timer_list')
        polls += 1
        for cue in rows['cues']:
            events.append(dict(ms_since_start_ack=round(milliseconds() - ack, 3), cue=cue))
        time.sleep(.025)
    return dict(stopped_ms=frozen, resumed_ms=resumed, start_ack_ms=ack, before=before,
                events=events, polls=polls, after=inspect())


def main(output):
    context = get_context('spawn')
    parent, server = context.Pipe()
    child = context.Process(target=serve, args=(server,))
    child.start()
    server.close()
    try:
        assert parent.poll(25), 'fixture startup timed out'
        result = measure(V2DaemonClient(parent.recv()), child)
    finally:
        if child.is_alive():
            parent.send('exit')
        child.join(10)
        if child.is_alive():
            child.terminate()
            child.join()
    assert child.exitcode == 0
    result['inference_calls'] = parent.recv()
    with output.open('x') as f:
        print(json.dumps(result, indent=2), file=f)
    after = result['after']
    assert result['inference_calls'] == 0
    assert after['ended']['status'] == 'elapsed' and after['ended']['missed_cues'] == 1
    assert after['paused'] == result['before']['paused']
    assert after['cancelled'] == result['before']['cancelled']
    assert [(e['cue']['session_id'], e['cue']['sequence']) for e in result['events']] == [
        (after['beats']['id'], n) for n in (3, 4, 5)]
    assert after['beats']['status'] == 'elapsed' and after['beats']['missed_cues'] == 2
    assert after['beats']['issued_cues'] == 3 and after['beats']['uncertain_cues'] == 0
    print('Observed cue times after start acknowledgement', [e['ms_since_start_ack'] for e in result['events']])


if __name__ == '__main__':
    main(Path(sys.argv[1]))
