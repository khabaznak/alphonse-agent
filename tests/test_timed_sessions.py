"""Disposable timing service tests. No IPC, model, real sound or household state.

Measure real local dispatch under synthetic CPU load with
ALPHONSE_MEASURE_TIMERS=1 .venv/bin/python -m pytest -s tests/test_timed_sessions.py -k live_clock
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from threading import Event, Thread
import time

import pytest

from alphonse.agent_v2.timed_sessions import TimedSessions
from alphonse.agent_v2.users import V2UserStore


@pytest.fixture
def household(tmp_path):
    path = tmp_path / 'timing.sqlite'
    users = V2UserStore(path)
    owner = users.onboard(display_name='Fixture owner', users_root=tmp_path / 'users')
    return path, users, owner.user_id


def phase(label, ms):
    return {'label': label, 'duration_ms': ms}


@pytest.mark.skipif(os.getenv('ALPHONSE_MEASURE_TIMERS') != '1', reason='30-second local measurement')
def test_live_clock(household):
    path, _, owner = household
    samples = []
    done = Event()

    def record(cue):
        samples.append((time.monotonic_ns(), cue))
        if cue['kind'] == 'elapsed':
            done.set()
        return 'issued'

    def load():
        while not done.is_set():
            sum(i * i for i in range(10000))
            time.sleep(0.001)

    sessions = TimedSessions(path, emit=record)
    worker = Thread(target=sessions.run)
    busy = Thread(target=load)
    worker.start()
    busy.start()
    try:
        start = time.monotonic_ns()
        session = sessions.start(owner, 'test', title='Counter', phases=[phase('Beat', 3000)], repeats=10)
        done.wait(32)
        summary = sessions.get(owner, session['id'])
        drift = [round((at - start) / 1e6 - 3000 * c['sequence'], 3) for at, c in samples]
        print(json.dumps(dict(sequence=[c['sequence'] for _, c in samples], drift_ms=drift,
                              missed=summary['missed_cues'], issued=summary['issued_cues'],
                              uncertain=summary['uncertain_cues'], elapsed_ms=summary['elapsed_ms'])))
        assert [c['sequence'] for _, c in samples] == list(range(1, 11))
        assert all(0 <= delta <= 250 for delta in drift)
        assert summary['issued_cues'] == 10 and summary['status'] == 'elapsed'
    finally:
        done.set()
        sessions.close()
        worker.join(2)
        busy.join(2)
        assert not worker.is_alive() and not busy.is_alive()


@dataclass
class Clock:
    elapsed: int = 0
    utc: int = 1_800_000_000_000

    def wait(self, ms):
        self.elapsed += ms
        self.utc += ms


@pytest.fixture
def timing(household):
    path, users, owner = household
    clock, cues = Clock(), []

    def create(emit=None, epoch='first'):
        return TimedSessions(path, clock_ms=lambda: clock.elapsed, utc_ms=lambda: clock.utc,
                             epoch=epoch, emit=emit or (lambda cue: cues.append(cue) or 'issued'))

    return create(), owner, clock, cues, create, users


def test_elapsed_time_survives_pause_clock_change_and_restart(timing):
    engine, owner, clock, cues, create, _ = timing
    started = engine.start(owner, 'a', title='Write', phases=[phase('Focus', 25 * 60000)])
    session = started['id']
    clock.wait(10 * 60000)
    clock.utc += 3600000
    paused = engine.control(owner, session, 'b', action='pause')
    assert paused['remaining_ms'] == 15 * 60000
    assert paused['elapsed_ms'] == 10 * 60000
    assert paused['status'] == 'paused'
    clock.wait(1800000)
    assert engine.tick() is None
    engine.close()
    engine = create(epoch='second')
    assert engine.get(owner, session) == paused
    engine.control(owner, session, 'c', action='resume')
    clock.wait(15 * 60000 - 1)
    assert engine.tick() == clock.elapsed + 1
    assert not cues
    clock.wait(1)
    assert engine.tick() is None
    assert cues[0]['kind'] == 'elapsed'
    assert cues[0]['owner_id'] == owner
    assert cues[0]['session_id'] == session
    assert engine.get(owner, session)['status'] == 'elapsed'
    assert engine.list_active(owner) == []


@pytest.mark.parametrize('jump_ms', [61000, -61000])
def test_observed_wall_clock_adjustment_does_not_change_time_on_restart(timing, jump_ms):
    engine, owner, clock, cues, create, _ = timing
    session = engine.start(owner, 'a', title='Countdown', phases=[phase('Wait', 60000)])['id']
    clock.wait(10000)
    clock.utc += jump_ms
    engine.tick()
    assert engine.get(owner, session)['remaining_ms'] == 50000
    engine.close()
    clock.wait(1500)
    engine = create(epoch='restarted')
    engine.tick()
    after = engine.get(owner, session)
    assert after['status'] == 'running'
    assert after['remaining_ms'] == 48500
    assert after['missed_cues'] == 0 and not cues


def test_repeat_without_trailing_rest_and_no_drift(timing):
    engine, owner, clock, cues, *_ = timing
    session = engine.start(owner, 'a', title='Exercise', phases=[phase('Work', 40000), phase('Rest', 20000)],
                           repeats=6, omit_last=True)
    assert session['duration_ms'] == 340000
    assert session['next_label'] == 'Rest'
    for seq, second in enumerate([40, 60, 100, 120, 160, 180, 220, 240, 280, 300, 340], start=1):
        clock.wait(second * 1000 - clock.elapsed)
        assert engine.get(owner, session['id'])['elapsed_ms'] == second * 1000
        if seq < 11:
            clock.wait(17)
        engine.tick()
        assert len(cues) == seq
        assert cues[-1]['sequence'] == seq
        assert cues[-1]['round'] == (seq + 1) // 2
        assert cues[-1]['label'] == ('Work' if seq % 2 else 'Rest')
        assert cues[-1]['next_label'] == (None if seq == 11 else 'Rest' if seq % 2 else 'Work')
        assert cues[-1]['late_ms'] == (17 if seq < 11 else 0)
    assert engine.get(owner, session['id'])['issued_cues'] == 11
    assert cues[-1]['kind'] == 'elapsed'


def test_fixed_beat_first_and_last_boundary(timing):
    engine, owner, clock, cues, *_ = timing
    session = engine.start(owner, 'a', title='Ten', phases=[phase('Beat', 3000)], repeats=10)
    for i in range(10):
        clock.wait(2999)
        engine.tick()
        assert len(cues) == i
        clock.wait(1)
        engine.tick()
        engine.tick()
        assert len(cues) == i + 1
        assert cues[-1]['round'] == i + 1
    assert engine.get(owner, session['id'])['elapsed_ms'] == 30000


def test_skip_extend_retries_and_cancellation(timing):
    engine, owner, clock, cues, create, _ = timing
    plan = dict(title='Chores', phases=[phase('Kitchen', 120000), phase('Hall', 60000)], repeats=2)
    session = engine.start(owner, 'a', **plan)['id']
    clock.wait(24000)
    extend = dict(action='extend', extra_ms=60000, expected_revision=1)
    extended = engine.control(owner, session, 'b', **extend)
    assert extended['phase_remaining_ms'] == 156000
    assert extended['remaining_ms'] == 396000
    assert engine.control(owner, session, 'b', **extend) == extended
    with pytest.raises(ValueError, match='stale'):
        engine.control(owner, session, 'c', **extend)
    with pytest.raises(ValueError, match='conflict'):
        engine.control(owner, session, 'b', action='skip')
    with pytest.raises(ValueError, match='conflict'):
        engine.start(owner, 'a', **{**plan, 'repeats': 3})
    skipped = engine.control(owner, session, 'd', action='skip')
    assert skipped['phase_label'] == 'Hall' and skipped['remaining_ms'] == 240000
    clock.wait(60000)
    engine.tick()
    assert cues[0]['sequence'] == 2 and cues[0]['label'] == 'Hall'
    assert engine.get(owner, session)['phase_remaining_ms'] == 120000
    stopped = engine.control(owner, session, 'e', action='stop')
    assert stopped['status'] == 'cancelled'
    clock.wait(400000)
    engine = create()
    assert engine.tick() is None and len(cues) == 1
    assert engine.control(owner, session, 'd', action='skip') == stopped
    assert engine.start(owner, 'a', **plan) == stopped
    with pytest.raises(ValueError, match='inactive'):
        engine.control(owner, session, 'f', action='resume')


def test_concurrent_owners_and_revocation(timing):
    engine, owner, clock, cues, _, users = timing
    other = users.create_user(display_name='Fixture second member').user_id
    plan = dict(title='Private', phases=[phase('One', 1000)])
    first = engine.start(owner, 'start', **plan)
    second = engine.start(owner, 'other', **plan)
    private = engine.start(other, 'start', **plan)
    assert len(engine.list_active(owner)) == 2
    assert engine.list_active(other) == [private]
    with pytest.raises(PermissionError):
        engine.get(other, first['id'])
    with pytest.raises(PermissionError):
        engine.control(owner, private['id'], 'stop', action='stop')
    engine.control(owner, second['id'], 'stop', action='stop')
    users.update_user(other, is_active=False)
    with pytest.raises(PermissionError):
        engine.get(other, private['id'])
    clock.wait(1000)
    engine.tick()
    assert [c['session_id'] for c in cues] == [first['id']]
    users.update_user(other, is_active=True)
    assert engine.get(other, private['id'])['status'] == 'cancelled'


def test_racing_dispatch_and_duplicate_start(timing):
    engine, owner, clock, cues, create, _ = timing
    engines = [engine, create()]
    plan = dict(title='Quick', phases=[phase('Beat', 1000)])
    with ThreadPoolExecutor(max_workers=2) as pool:
        sessions = list(pool.map(lambda e: e.start(owner, 'start', **plan), engines))
        assert sessions[0] == sessions[1]
        clock.wait(1000)
        list(pool.map(lambda e: e.tick(), engines))
    assert len(cues) == 1 and engine.get(owner, sessions[0]['id'])['issued_cues'] == 1


@pytest.mark.parametrize('outcome', ['muted', 'unavailable', 'unknown', 'exception'])
def test_no_replay_after_output_issue(timing, outcome):
    _, owner, clock, cues, create, _ = timing

    def unavailable(cue):
        cues.append(cue)
        if outcome == 'exception':
            raise OSError()
        return outcome

    engine = create(emit=unavailable)
    session = engine.start(owner, 'start', title='Countdown', phases=[phase('Beat', 1000)])
    clock.wait(1000)
    engine.tick()
    engine = create(epoch='second')
    engine.tick()
    state = engine.get(owner, session['id'])
    assert state['issued_cues'] == 0 and len(cues) == 1
    if outcome in ('unknown', 'exception'):
        assert state['uncertain_cues'] == 1 and state['last_cue']['outcome'] == 'uncertain'
    else:
        assert state['missed_cues'] == 1 and state['last_cue']['outcome'] == outcome


def test_no_catchup_burst_after_suspend_or_closed_app(timing):
    engine, owner, clock, cues, create, _ = timing
    session = engine.start(owner, 'start', title='Count', phases=[phase('Beat', 3000)], repeats=10)
    clock.wait(22100)
    assert engine.tick() == 24000
    assert not cues
    state = engine.get(owner, session['id'])
    assert state['missed_cues'] == 7 and state['round'] == 8
    clock.wait(1900)
    engine.tick()
    assert len(cues) == 1 and cues[0]['sequence'] == 8
    engine.close()
    clock.wait(8000)
    clock.elapsed = 123
    engine = create(epoch='after reboot')
    engine.tick()
    state = engine.get(owner, session['id'])
    assert state['status'] == 'elapsed' and state['missed_cues'] == 9
    assert len(cues) == 1 and state['last_cue']['late_ms'] == 2000


def test_clock_rollback_on_process_change_requires_resume(timing):
    engine, owner, clock, cues, create, _ = timing
    session = engine.start(owner, 'start', title='Watch', phases=[phase('Beat', 3000)])
    clock.utc -= 5000
    engine = create(epoch='restart')
    engine.tick()
    current = engine.get(owner, session['id'])
    assert current['status'] == 'paused' and current['clock_uncertain']
    engine.control(owner, session['id'], 'resume', action='resume')
    clock.wait(3000)
    engine.tick()
    assert len(cues) == 1


@pytest.mark.parametrize('plan', [
    {'phases': []}, {'phases': [phase('One', True)]}, {'phases': [phase('One', -1)]},
    {'phases': [phase('', 10)]}, {'phases': [phase('One', 0)]},
    {'repeats': False}, {'repeats': 0}, {'repeats': 2**53}, {'omit_last': True},
])
def test_reject_invalid_or_unrepresentable_plan(timing, plan):
    engine, owner, *_ = timing
    with pytest.raises(ValueError):
        engine.start(owner, 'start', **{'title': 'Invalid', 'phases': [phase('One', 10)], **plan})
    assert engine.list_active(owner) == []


def test_projected_revision_does_not_edit_later_phase(timing):
    engine, owner, clock, cues, *_ = timing
    session = engine.start(owner, 'a', title='Routine', phases=[phase('Step', 1000)], repeats=5)
    clock.wait(1100)
    displayed = engine.get(owner, session['id'])
    clock.wait(1000)
    with pytest.raises(ValueError, match='stale'):
        engine.control(owner, session['id'], 'late', action='extend', extra_ms=1000,
                       expected_revision=displayed['revision'])
    engine.tick()
    assert len(cues) == 1 and cues[0]['sequence'] == 2
    observed = engine.get(owner, session['id'])
    assert observed['duration_ms'] == 5000 and observed['missed_cues'] == 1


def test_reservation_is_rechecked_before_dispatch(timing, monkeypatch):
    engine, owner, clock, cues, create, _ = timing
    session = engine.start(owner, 'a', title='Routine', phases=[phase('Step', 1000)], repeats=5)
    dispatch = engine._dispatch

    def interrupt(*args):
        create().control(owner, session['id'], 'b', action='stop')
        dispatch(*args)

    monkeypatch.setattr(engine, '_dispatch', interrupt)
    clock.wait(1000)
    engine.tick()
    clock.wait(10000)
    engine.tick()
    assert not cues
    assert engine.get(owner, session['id'])['status'] == 'cancelled'


def test_reserved_cue_never_reissued_after_crash(timing, monkeypatch):
    engine, owner, clock, cues, create, _ = timing
    session = engine.start(owner, 'a', title='Routine', phases=[phase('Step', 1000)], repeats=2)

    def interrupted(*args):
        raise RuntimeError('synthetic process loss')

    monkeypatch.setattr(engine, '_dispatch', interrupted)
    clock.wait(1000)
    with pytest.raises(RuntimeError, match='process loss'):
        engine.tick()
    engine = create(epoch='new')
    engine.tick()
    assert not cues
    assert engine.get(owner, session['id'])['uncertain_cues'] == 1
    clock.wait(1000)
    engine.tick()
    assert [c['sequence'] for c in cues] == [2]
    assert engine.get(owner, session['id'])['uncertain_cues'] == 1


def test_multiple_edited_timeboxes_retain_elapsed_time_and_deadline(timing):
    engine, owner, clock, cues, *_ = timing
    session = engine.start(owner, 'a', title='Routine',
                           phases=[phase('Kitchen', 15 * 60000), phase('Shower', 10 * 60000),
                                   phase('Get ready', 15 * 60000), phase('Buffer', 5 * 60000)])
    assert session['duration_ms'] == 45 * 60000
    clock.wait(8 * 60000)
    engine.control(owner, session['id'], 'pause', action='pause')
    extended = engine.control(owner, session['id'], 'extend', action='extend', extra_ms=60000)
    assert extended['duration_ms'] == 46 * 60000
    assert extended['phase_remaining_ms'] == 8 * 60000
    clock.wait(30000)
    assert engine.tick() is None
    engine.control(owner, session['id'], 'resume', action='resume')
    clock.wait(8 * 60000)
    engine.tick()
    clock.wait(9 * 60000)
    after = engine.control(owner, session['id'], 'skip', action='skip')
    assert after['elapsed_ms'] == 25 * 60000
    assert after['remaining_ms'] == 20 * 60000
    assert after['phase_label'] == 'Get ready'
    assert [c['label'] for c in cues] == ['Kitchen']
