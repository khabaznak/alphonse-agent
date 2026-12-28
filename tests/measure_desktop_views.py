"""Opt-in Phase 2 daemon comparison. Run pytest -qs tests/measure_desktop_views.py."""
from contextlib import ExitStack
import sqlite3
import time

from alphonse.agent_v2 import reminder_watch
from alphonse.agent_v2.daemon import V2Daemon
from test_dojo_desktop_views import family, home, notice, ready, schedule, snapshot, task, VIEWS, watch


def test_idle_and_repair(family, monkeypatch):
    """Same four scopes for one 30s poll interval, then a lost membership notice."""
    schedule(family)
    task(family, 'Water plants', member=True, project=family.project)
    daemon = family.server.daemon
    daemon.household_overview = V2Daemon.household_overview.__get__(daemon)
    methods = dict(household='household_overview', work='work_dashboard', agenda='agenda')
    measured = []
    original = reminder_watch.workspace_snapshot

    def counted(*args):
        start = time.thread_time()
        result = original(*args)
        measured.append((args[3], time.thread_time() - start))
        return result

    monkeypatch.setattr(reminder_watch, 'workspace_snapshot', counted)

    def baseline():
        return [family.client.request(methods[name], actor_user_id=family.owner, **scope) for name, scope in VIEWS]

    assert all(baseline())
    cpu = time.process_time()
    time.sleep(30)
    assert all(baseline())
    time.sleep(1)
    print(f'poll idle 31s: 4 reads, {(time.process_time()-cpu)*1000:.2f} ms process CPU')

    with ExitStack() as stack:
        readers = [stack.enter_context(watch(family, *view)) for view in VIEWS]
        frames = [notice(reader, 'ready') for reader in readers]
        for frame, view in zip(frames, VIEWS):
            snapshot(family, frame, *view)
        assert len(measured) == 2 * len(readers)
        measured.clear()
        cpu = time.process_time()
        for _ in range(10):
            for reader, frame in zip(readers, frames):
                assert notice(reader, 'heartbeat') == dict(frame, kind='heartbeat')
        time.sleep(1)
        print(f'watch idle 31s: {len(measured)} reads, {(time.process_time()-cpu)*1000:.2f} ms process CPU')
        assert not measured

        send = reminder_watch._send
        dropped = []

        def lose(sock, **frame):
            if frame['kind'] == 'changed':
                dropped.append(frame['generation'])
                return
            send(sock, **frame)

        monkeypatch.setattr(reminder_watch, '_send', lose)
        with sqlite3.connect(family.queue.db_path) as conn:
            conn.execute('DELETE FROM v2_project_members WHERE user_id=?', (family.owner,))
        start = time.monotonic()
        for reader, view, frame in zip(readers, VIEWS, frames):
            repaired = notice(reader, 'heartbeat')
            assert repaired['revision'] == frame['revision'] + 1
            result = snapshot(family, repaired, *view)
            assert 'Garden' not in str(result) and 'Bring seeds' not in str(result)
            print(f'{view}: recovered in {time.monotonic() - start:.3f}s')
        assert sorted(dropped) == sorted(frame['generation'] for frame in frames)
        assert time.monotonic() - start < 6.5  # External writer AND lost frame, two heartbeat periods.
        print(f'repair: {len(measured)} projections, {sum(cost for _, cost in measured)*1000:.2f} ms projection CPU')
