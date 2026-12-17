"""Owner timer controls, durable conversation effects and private cue delivery."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import sqlite3
import threading
import time
from types import SimpleNamespace

import pytest

from alphonse.agent_v2.core.intelligence.simple_loop.owner_timer import _apply, prepare_timer
from alphonse.agent_v2.core.intelligence.simple_loop.prerequisite import ActionRejected
from alphonse.agent_v2.database import transaction
from alphonse.agent_v2.evaluation.owner_timer_fixture import fixture
from alphonse.agent_v2.core.inference.models import InferenceResult
from alphonse.agent_v2.owner_timers import OwnerTimers
from alphonse.agent_v2.users import V2UserStore

PLAN = dict(title='Focus', phases=[{'label': 'Focus', 'duration_ms': 60000}])


class Provider:
    supports_image_input = False

    def __init__(self):
        self.action = {'operation': 'start', **PLAN}
        self.accept = True
        self.calls = []
        self.wait = False
        self.entered = threading.Event()
        self.release = threading.Event()

    def generate_json(self, request):
        review = request.metadata.get('owner_reasoning_review')
        self.calls.append(review or 'planner')
        if self.wait:
            self.entered.set()
            assert self.release.wait(10)
        if review:
            value = {'supported': self.accept or review != 'timer'}
        elif not self.accept and 'timer' in self.calls:
            value = {'kind': 'answer', 'text': 'No timer started.', 'arguments': None, 'tool_id': None}
        else:
            value = {'kind': 'tool', 'tool_id': 'native.owner_timer', 'arguments': self.action, 'text': None}
        return InferenceResult(json_value=value, raw_response=json.dumps(value),
                               usage={'input_tokens': 100, 'output_tokens': 20})


def deliver(client, prompt, *, restore=None):
    mid = client.request('experimental_owner_ingress', prompt=prompt)['message_id']
    end = time.monotonic() + 8
    while time.monotonic() < end:
        state = client.request('experimental_owner_status', message_id=mid)['status']
        if state not in ('pending', 'processing'):
            break
        time.sleep(.02)
    assert state == 'ready'
    if restore:
        restore._owner_checkpoints.pop(mid)
        restore._owner_statuses.pop(mid)
        assert restore._restore_owner_ready(mid)
    draft = client.request('experimental_owner_take_draft', message_id=mid)
    client.request('experimental_owner_ack_draft', message_id=mid, acknowledgement_token=draft['acknowledgement_token'])
    return draft['message']


def test_conversation_recovery_control_and_refusal():
    provider = Provider()
    with fixture(provider) as (client, daemon):
        reply = deliver(client, 'Start a one minute Focus timer.', restore=daemon)
        assert 'Started' in reply and '00:01:00' in reply
        first, = client.request('owner_timer_list')['sessions']
        assert first['duration_ms'] == 60000
        provider.action = {'operation': 'pause', 'title': 'Focus'}
        assert 'paused' in deliver(client, 'Pause Focus.')
        paused, = client.request('owner_timer_list')['sessions']
        assert paused['id'] == first['id'] and paused['status'] == 'paused'
        assert provider.calls.count('timer') == 2
        provider.calls.clear()
        provider.action = {'operation': 'start', **PLAN}
        provider.accept = False
        assert deliver(client, 'Do not start a timer.') == 'No timer started.'
        assert client.request('owner_timer_list')['sessions'] == [paused]
    assert not daemon.owner_timers.worker.is_alive()


def test_presets_are_private_and_saving_does_not_start():
    provider = Provider()
    with fixture(provider) as (client, daemon):
        provider.action = {'operation': 'save_preset', **PLAN}
        assert 'Saved timer preset' in deliver(client, 'Save Focus, a one minute preset.')
        assert not client.request('owner_timer_list')['sessions']
        provider.action = {'operation': 'start_preset', 'title': 'Focus'}
        assert '00:01:00' in deliver(client, 'Start the saved Focus preset now.')
        owner = daemon.runtime.user_store.admin_user().user_id
        with sqlite3.connect(daemon.runtime.queue.db_path) as conn:
            assert conn.execute('SELECT owner_id,title FROM v2_timer_presets').fetchall() == [(owner, 'Focus')]


def test_direct_controls_during_blocked_inference_and_no_cue_replay():
    provider = Provider()
    provider.wait = True
    with fixture(provider) as (client, daemon):
        try:
            client.request('experimental_owner_ingress', prompt='Hold a synthetic inference call.')
            assert provider.entered.wait(5)
            payload = {'request_id': 'a'*32, **PLAN}
            with pytest.raises(RuntimeError):
                client.request('owner_timer_start', **payload, actor_user_id='forged')
            timer = client.request('owner_timer_start', **payload)['session']
            assert timer['id'] == client.request('owner_timer_start', **payload)['session']['id']
            other = client.request('owner_timer_start', title='Beat', request_id='b'*32,
                                   phases=[dict(label='Beat', duration_ms=350)])['session']
            stopped = client.request('owner_timer_control', request_id='c'*32, session_id=timer['id'], action='stop')
            assert stopped['session']['status'] == 'cancelled'
            end = time.monotonic() + 2
            while time.monotonic() < end:
                result = client.request('owner_timer_list')
                if result['cues']:
                    break
                time.sleep(.015)
            cue, = result['cues']
            assert cue['session_id'] == other['id'] and cue['kind'] == 'elapsed'
            assert 'owner_id' not in cue
            assert client.request('owner_timer_list') == {'sessions': [], 'cues': []}
            assert provider.calls == ['planner']
        finally:
            provider.release.set()


def test_expired_superseded_and_revoked_cues(tmp_path):
    users = V2UserStore(tmp_path / 'test.sqlite')
    owner = users.onboard(display_name='Owner', users_root=tmp_path / 'users').user_id
    other = users.create_user(display_name='Member').user_id
    now = 0
    offset = 0
    service = OwnerTimers(users.db_path, clock_ms=lambda: now, utc_ms=lambda: now + offset)
    engine = service.engine
    with pytest.raises(PermissionError):
        engine.start(other, 'a', **PLAN)
    session = engine.start(owner, 'a', **PLAN, repeats=3)
    now = 60000
    engine.tick()
    now += 251
    offset = -3000
    assert service.poll(owner)['cues'] == []
    now = 120000
    engine.tick()
    engine.control(owner, session['id'], 'b', action='stop')
    assert service.poll(owner) == {'sessions': [], 'cues': []}
    engine.start(owner, 'c', **PLAN)
    with sqlite3.connect(users.db_path) as conn:
        conn.execute("UPDATE v2_user_settings SET value=? WHERE key='admin_user_id'", (other,))
    now += 60000
    engine.tick()
    with pytest.raises(PermissionError):
        service.poll(owner)
    assert not service._pending


@pytest.mark.parametrize('action,manual,accepted', [
    ('pause', False, True), ('stop', False, True), ('extend', False, False), ('skip', False, False),
    ('pause', True, False), ('stop', True, False),
])
def test_control_review_across_a_boundary(tmp_path, action, manual, accepted):
    users = V2UserStore(tmp_path / 'test.sqlite')
    owner = users.onboard(display_name='Owner', users_root=tmp_path / 'users').user_id
    now = 0
    engine = OwnerTimers(users.db_path, clock_ms=lambda: now, utc_ms=lambda: now).engine
    session = engine.start(owner, 'a', title='Beat', phases=[dict(label='Beat', duration_ms=3000)], repeats=10)
    atomic = SimpleNamespace(task=SimpleNamespace(user=owner, message_id='synthetic'))
    args = dict(operation=action, title='Beat')
    if action == 'extend':
        args['extra_ms'] = 1000
    proposal = prepare_timer(atomic, engine, args)
    if manual:
        engine.control(owner, session['id'], 'b', action='skip')
    else:
        now = 3100
        engine.tick()
    if accepted:
        with transaction(users.db_path, immediate=True) as conn:
            _apply(conn, atomic, engine, proposal, args)
        assert engine.get(owner, session['id'])['status'] == ('paused' if action == 'pause' else 'cancelled')
    else:
        with pytest.raises(ActionRejected, match='owner_timer_target'), transaction(users.db_path, immediate=True) as conn:
            _apply(conn, atomic, engine, proposal, args)
        assert engine.get(owner, session['id'])['status'] == 'running'


def test_idle_listener_wakes_for_short_external_session():
    with fixture(Provider()) as (client, daemon), ThreadPoolExecutor(max_workers=1) as pool:
        listener = pool.submit(client.request, 'owner_timer_list', wait_if_idle=True)
        time.sleep(.05)
        assert not listener.done()
        session = client.request('owner_timer_start', title='Tea', request_id='b'*32,
                                 phases=[dict(label='Tea', duration_ms=1000)])['session']
        active, = listener.result(timeout=.8)['sessions']
        assert active['id'] == session['id']
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            cues = client.request('owner_timer_list')['cues']
            if cues:
                break
            time.sleep(.02)
        cue, = cues
        assert cue['session_id'] == active['id'] and cue['kind'] == 'elapsed'
        assert client.request('owner_timer_list') == {'sessions': [], 'cues': []}


def test_interval_receipt_from_committed_plan_and_language(tmp_path):
    users = V2UserStore(tmp_path / 'test.sqlite')
    owner = users.onboard(display_name='Owner', users_root=tmp_path / 'users').user_id
    engine = OwnerTimers(users.db_path).engine
    args = dict(operation='start', title='Intervalos', phases=[
        dict(label='Trabajo', duration_ms=40000), dict(label='Descanso', duration_ms=20000)],
        repeats=6, omit_last=True)
    for language, expected in [('en', 'First cue at 00:00:40 and last at 00:05:40'),
                               ('es-MX', 'Primer aviso a los 00:00:40 y último a los 00:05:40')]:
        atomic = SimpleNamespace(task=SimpleNamespace(user=owner, message_id=language))
        with transaction(users.db_path, immediate=True) as conn:
            reply = _apply(conn, atomic, engine, prepare_timer(atomic, engine, args), args, language)
        assert expected in reply
    assert [s['duration_ms'] for s in engine.list_active(owner)] == [340000, 340000]


def test_duplicate_preset_cannot_replace_other_title_or_read_other_owner(tmp_path):
    users = V2UserStore(tmp_path / 'test.sqlite')
    owner = users.onboard(display_name='Owner', users_root=tmp_path / 'users').user_id
    other = users.create_user(display_name='Member').user_id
    engine = OwnerTimers(users.db_path).engine
    atomic = SimpleNamespace(task=SimpleNamespace(user=owner, message_id='fixture'),
                             _transaction=lambda: transaction(users.db_path))
    args = dict(operation='save_preset', **PLAN)
    with transaction(users.db_path, immediate=True) as conn:
        for title in ('Focus', 'Focus short'):
            request = dict(args, title=title)
            _apply(conn, atomic, engine, prepare_timer(atomic, engine, request), request)
    changed = dict(args, phases=[dict(label='Changed', duration_ms=3)])
    with pytest.raises(ActionRejected, match='owner_timer_preset_exists'), transaction(users.db_path, immediate=True) as conn:
        _apply(conn, atomic, engine, prepare_timer(atomic, engine, changed), changed)
    request = dict(operation='start_preset', title='Focus')
    assert prepare_timer(atomic, engine, request)['plan']['phases'] == PLAN['phases']
    assert not engine.list_active(owner)
    atomic.task.user = other
    with pytest.raises(ActionRejected, match='owner_timer_target'):
        prepare_timer(atomic, engine, request)
