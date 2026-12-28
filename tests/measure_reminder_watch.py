"""Opt-in Phase 1 cost comparison. Run pytest -qs tests/measure_reminder_watch.py."""
import time
from uuid import uuid4
from contextlib import nullcontext

import pytest

from alphonse.agent_v2 import owner_reminder_snapshot, reminder_watch
from test_dojo_reminder_watch import add, home, notice, read, ready, subscribe
from test_owner_reminder_snapshot import create


@pytest.fixture
def projections(monkeypatch):
    original = reminder_watch.reminder_snapshot
    projections = []

    def measured(*args, **kwargs):
        start = time.thread_time()
        result = original(*args, **kwargs)
        projections.append(time.thread_time() - start)
        return result

    monkeypatch.setattr(reminder_watch, 'reminder_snapshot', measured)
    monkeypatch.setattr(owner_reminder_snapshot, 'reminder_snapshot', measured)

    return projections


@pytest.mark.parametrize('mode', ['poll', 'watch'])
def test_cost(home, projections, mode):
    add(home)
    add(home, 'Check oven')

    def poll():
        return home.client.request('owner_reminder_snapshot', user=home.owner)

    with subscribe(home) if mode == 'watch' else nullcontext() as stream:
        start = notice(stream, 'ready') if stream else None
        initial = read(home, start) if stream else poll()
        assert len(initial['items']) == 2
        # Simulate writes to other records, independent of the snapshot path.
        for phase, writes, interval in [('quiet', 0, 0), ('burst', 30, 0.04), ('steady', 13, 0.8)]:
            projections.clear()
            cpu = time.process_time()
            baseline = time.monotonic()
            for index in range(writes):
                time.sleep(max(0, baseline + index * interval - time.monotonic()))
                with home.queue._connect() as conn:
                    conn.execute('UPDATE v2_users SET display_name=?', (f'{phase} {index}',))
                if mode == 'poll' and phase == 'steady' and index == 6:
                    poll()
            elapsed = 2 if phase == 'burst' else 10.5
            if mode == 'poll' and phase == 'quiet':
                time.sleep(max(0, baseline + 5 - time.monotonic()))
                poll()
            if mode == 'poll' and phase != 'burst':
                time.sleep(max(0, baseline + 10 - time.monotonic()))
                poll()
            time.sleep(max(0, baseline + elapsed - time.monotonic()))
            print(f'{mode} {phase} {elapsed}s, {len(projections)} projections, '
                  f'{sum(projections)*1000:.2f}ms projection CPU, {(time.process_time()-cpu)*1000:.2f}ms process CPU')
            if stream:
                # A reporting interval can straddle one extra heartbeat.
                limit = {'quiet': 0, 'burst': 1, 'steady': 4}[phase]
                assert len(projections) <= limit
        if stream:
            for _ in range(7):
                assert notice(stream, 'heartbeat')['revision'] == start['revision']


@pytest.mark.parametrize('source', ['profile', 'cursor', 'conversation'])
def test_cost_with_history(home, ready, projections, source):
    create(ready)
    for index in range(25):
        add(home, f'Kitchen task {index}', due=600 + index * 60)
    store = ready[2].conversation_store
    with subscribe(home) as stream:
        frame = notice(stream, 'ready')
        assert len(read(home, frame)['items']) == 26
        projections.clear()
        start = time.monotonic()
        cpu = time.process_time()
        for index in range(30):
            time.sleep(max(0, start + index * 0.075 - time.monotonic()))
            if source == 'profile':
                with home.queue._connect() as conn:
                    conn.execute('UPDATE v2_users SET display_name=? WHERE user_id=?', (f'Jo {index}', home.owner))
            elif source == 'cursor':
                store.mark_user_seen(owner_user_id=home.owner)
            else:
                assert store.record(owner_user_id=home.owner, role='user' if index % 2 == 0 else 'assistant',
                                    source='desktop', source_message_id='other:' + uuid4().hex,
                                    content=f'Garden note {index}')
        assert notice(stream, 'heartbeat')['revision'] == frame['revision']
        print(f'{source} {len(projections)} projections, {sum(projections)*1000:.2f}ms projection CPU, '
              f'{(time.process_time()-cpu)*1000:.2f}ms process CPU')
        if source != 'conversation':
            assert len(projections) == 1
