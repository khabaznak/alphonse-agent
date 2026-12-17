"""Local owner timer worker and single-consumer Desktop cue handoff."""

from __future__ import annotations

import threading

from .owner_desktop_reminders import OwnerDesktopReminders
from .timed_sessions import TimedSessions


class OwnerTimers:
    """One worker belongs to the locked owner daemon, independent of inference.

    Nothing is sent over the network. Desktop pulls an expiring cue once.
    An issued cue means queued for local pickup, never proof of playback.
    """

    def __init__(self, path, **clock):
        self._lock = threading.Lock()
        self._pending = {}
        self.changed = threading.Event()
        self.engine = TimedSessions(path, emit=self._enqueue, authorized=OwnerDesktopReminders._owner, **clock)
        self.worker = threading.Thread(target=self.engine.run, name='alphonse-owner-timers', daemon=True)

    def _enqueue(self, cue):
        # Never retain a backlog of stale exercise beats while Desktop is away.
        with self._lock:
            now = self.engine.clock_ms()
            self._pending = {key: item for key, item in self._pending.items()
                             if item[0] >= now}
            ttl = cue['expires_at_ms'] - self.engine.utc_ms()
            self._pending[cue['session_id']] = (now + min(ttl, self.engine.grace_ms), cue)
            self.changed.set()
        return 'issued'

    def poll(self, owner):
        with self._lock:
            pending, self._pending = self._pending, {}
        active = self.engine.list_active(owner)
        cues = []
        for session_id, (expiry, cue) in pending.items():
            if cue['owner_id'] != owner or expiry < self.engine.clock_ms():
                continue
            current = self.engine.get(owner, session_id)
            remaining = expiry - self.engine.clock_ms()
            if (current['revision'] == cue['revision'] and current['status'] in ('running', 'elapsed')
                    and remaining >= 0):
                cues.append({**{key: value for key, value in cue.items() if key != 'owner_id'},
                             'expires_at_ms': self.engine.utc_ms() + remaining})
        return {'sessions': active, 'cues': cues}

    def request(self, owner, method, params):
        if not isinstance(params, dict) or not self.worker.is_alive():
            raise ValueError('owner_timer_unavailable')
        if method == 'owner_timer_list' and not params:
            return self.poll(owner)
        if method == 'owner_timer_list' and params == {'wait_if_idle': True}:
            # A short conversation-started timer can fit entirely between idle
            # polls. Wait on the worker signal outside any database transaction.
            self.changed.clear()
            result = self.poll(owner)
            if not result['cues'] and not any(s['status'] == 'running' for s in result['sessions']):
                self.changed.wait(1)
                result = self.poll(owner)
            return {**result, 'listening': True}
        if method == 'owner_timer_get' and set(params) == {'session_id'}:
            return {'session': self.engine.get(owner, params['session_id'])}
        if method == 'owner_timer_start' and (
                {'request_id', 'title', 'phases'} <= params.keys()
                <= {'request_id', 'title', 'phases', 'repeats', 'omit_last'}):
            session = self.engine.start(owner, **params)
            self.changed.set()
            return {'session': session}
        if method == 'owner_timer_control' and (
                {'request_id', 'session_id', 'action'} <= params.keys()
                <= {'request_id', 'session_id', 'action', 'extra_ms', 'expected_revision'}):
            session = self.engine.control(owner, **params)
            self.changed.set()
            return {'session': session}
        raise ValueError('owner_timer_payload_denied')
