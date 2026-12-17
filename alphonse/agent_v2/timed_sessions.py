"""Local elapsed-time sessions. The daemon owns one worker and its cue sink.

The caller authenticates the actor. Commands recheck active membership and
session ownership. Reads project elapsed time without claiming a cue. Closing
the worker leaves running sessions advancing silently. On restart, reconcile
the gap, suppress stale alerts and report misses. No wall-clock scheduling,
completion inference, or model calls are involved.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import asdict, dataclass
from itertools import accumulate
import json
import logging
import sqlite3
import sys
import threading
import time
from typing import Callable
from uuid import uuid4

from alphonse.agent_v2.database import transaction


_PROCESS = uuid4().hex
_LOG = logging.getLogger(__name__)
# JSON integer precision on Desktop.
_MAX_MS = (1 << 53) - 1


def _elapsed_ms() -> int:
    # Count system sleep on macOS and Linux. On other platforms follow the
    # host monotonic clock's suspend policy. Avoid UTC adjustments while live.
    if sys.platform == 'darwin':
        return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW) // 1_000_000
    if hasattr(time, 'CLOCK_BOOTTIME'):
        return time.clock_gettime_ns(time.CLOCK_BOOTTIME) // 1_000_000
    return time.monotonic_ns() // 1_000_000


def _utc_ms() -> int:
    return time.time_ns() // 1_000_000


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('timed_session_invalid')
    return value


def _active(conn, owner):
    return conn.execute('SELECT 1 FROM v2_users WHERE user_id=? AND is_active=1',
                        (_text(owner),)).fetchone() is not None


@dataclass
class _Session:
    id: str
    owner_id: str
    title: str
    phases: list[dict]
    repeats: int
    omit_last: bool
    epoch: str
    anchor_ms: int
    utc_ms: int
    status: str = 'running'
    elapsed_ms: int = 0
    index: int = 0
    adjustment_ms: int = 0
    revision: int = 1
    control_revision: int = 1
    missed_cues: int = 0
    issued_cues: int = 0
    uncertain_cues: int = 0
    last_cue: dict | None = None
    clock_uncertain: bool = False

    def __post_init__(self):
        # Store a single cycle even for long fixed-beat sessions.
        self.ends = list(accumulate(p['duration_ms'] for p in self.phases))
        self.count = len(self.phases) * self.repeats - self.omit_last
        if self.end(self.count - 1) > _MAX_MS:
            raise ValueError('timed_session_duration_out_of_range')

    def end(self, index):
        cycle, phase = divmod(index, len(self.phases))
        return self.ends[-1] * cycle + self.ends[phase] + self.adjustment_ms

    def label(self, index):
        return self.phases[index % len(self.phases)]['label'] if index < self.count else None

    def advance(self, now, utc, epoch):
        if self.status != 'running':
            return 0
        # Elapsed-clock origins can change across boots. Only use UTC for
        # the gap between processes. Require explicit resume on clock rollback.
        delta = now - self.anchor_ms if self.epoch == epoch else utc - self.utc_ms
        self.anchor_ms, self.utc_ms, self.epoch = now, utc, epoch
        if delta < 0:
            self.status = 'paused'
            self.clock_uncertain = True
            self.revision += 1
            self.control_revision += 1
            return 0
        elapsed = self.elapsed_ms + delta
        self.elapsed_ms = min(elapsed, self.end(self.count - 1))
        if self.elapsed_ms < self.end(self.index):
            return 0
        # Apply edits to the current deadline and every later boundary.
        # Locate the next phase directly, even after a long absence.
        cycle, within = divmod(self.elapsed_ms - self.adjustment_ms, self.ends[-1])
        previous = self.index
        self.index = min(self.count, cycle * len(self.phases) + bisect_right(self.ends, within))
        if self.index == self.count:
            self.status = 'elapsed'
        self.boundary_late_ms = elapsed - self.end(self.index - 1)
        # A read can project several boundaries before the worker wakes.
        # Its revision must still identify exactly the phase the owner saw.
        self.revision += self.index - previous
        return self.index - previous

    def change(self, action, extra_ms):
        if self.status not in ('running', 'paused'):
            raise ValueError('timed_session_inactive')
        if action == 'pause' and self.status == 'running':
            self.status = 'paused'
        elif action == 'resume' and self.status == 'paused':
            self.status = 'running'
            self.clock_uncertain = False
        elif action == 'extend':
            if self.end(self.count - 1) + extra_ms > _MAX_MS:
                raise ValueError('timed_session_duration_out_of_range')
            self.adjustment_ms += extra_ms
        elif action == 'skip' and self.index + 1 < self.count:
            self.adjustment_ms -= self.end(self.index) - self.elapsed_ms
            self.index += 1
        elif action in ('stop', 'skip'):
            self.status = 'cancelled'
        else:
            raise ValueError('timed_session_invalid_transition')
        self.revision += 1
        self.control_revision += 1

    def view(self):
        duration = self.end(self.count - 1)
        current = min(self.index, self.count - 1)
        return dict(id=self.id, title=self.title, status=self.status, revision=self.revision,
                    control_revision=self.control_revision,
                    round=current // len(self.phases) + 1, repeats=self.repeats,
                    phase_index=current % len(self.phases), phase_label=self.label(self.index),
                    next_label=self.label(self.index + 1), elapsed_ms=self.elapsed_ms,
                    phase_remaining_ms=self.end(current) - self.elapsed_ms,
                    duration_ms=duration, remaining_ms=duration - self.elapsed_ms,
                    missed_cues=self.missed_cues, issued_cues=self.issued_cues,
                    uncertain_cues=self.uncertain_cues, last_cue=self.last_cue,
                    clock_uncertain=self.clock_uncertain)


class TimedSessions:
    """One local service per household database. Run run() in a dedicated thread.

    emit(cue) must be a nonblocking enqueue to an owner-scoped local destination.
    It returns 'issued', 'muted' or 'unavailable'. A queue must discard expired
    or superseded cues before presentation. 'issued' does not prove audibility.
    A quarter-second grace tolerates local scheduling jitter but drops late
    exercise cues. The host can tune this for its measured output latency.
    """

    def __init__(self, path, *, emit: Callable[[dict], str], clock_ms=_elapsed_ms,
                 utc_ms=_utc_ms, epoch=_PROCESS, grace_ms=250, authorized=_active):
        if not path or str(path) == ':memory:' or not callable(emit):
            raise ValueError('timed_session_configuration_invalid')
        if type(grace_ms) is not int or grace_ms < 0:
            raise ValueError('timed_session_grace_invalid')
        self.path, self.emit, self.grace_ms = path, emit, grace_ms
        self.clock_ms, self.utc_ms, self.epoch = clock_ms, utc_ms, epoch
        self.authorized = authorized
        self._wake = threading.Event()
        self._closed = threading.Event()
        with transaction(path, immediate=True) as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS v2_timed_sessions (
                id TEXT PRIMARY KEY, owner_id TEXT NOT NULL REFERENCES v2_users(user_id) ON DELETE CASCADE,
                status TEXT NOT NULL, payload TEXT NOT NULL) STRICT""")
            conn.execute('CREATE INDEX IF NOT EXISTS timed_session_status ON v2_timed_sessions(status,owner_id)')
            conn.execute("""CREATE TABLE IF NOT EXISTS v2_timer_presets (
                owner_id TEXT NOT NULL REFERENCES v2_users(user_id) ON DELETE CASCADE,
                title TEXT NOT NULL, plan TEXT NOT NULL, PRIMARY KEY(owner_id,title)) STRICT""")
            conn.execute("""CREATE TABLE IF NOT EXISTS v2_timed_commands (
                owner_id TEXT NOT NULL, request_id TEXT NOT NULL, command TEXT NOT NULL,
                session_id TEXT NOT NULL REFERENCES v2_timed_sessions(id) ON DELETE CASCADE,
                PRIMARY KEY(owner_id,request_id)) STRICT""")

    @staticmethod
    def _save(conn, s):
        conn.execute("""INSERT INTO v2_timed_sessions(id,owner_id,status,payload) VALUES (?,?,?,?)
                        ON CONFLICT(id) DO UPDATE SET status=excluded.status,payload=excluded.payload""",
                     (s.id, s.owner_id, s.status, json.dumps(asdict(s))))

    @staticmethod
    def _read(conn, owner, session_id):
        row = conn.execute('SELECT payload FROM v2_timed_sessions WHERE owner_id=? AND id=?',
                           (owner, session_id)).fetchone()
        if not row:
            raise PermissionError('timed_session_unavailable')
        return _Session(**json.loads(row[0]))

    def start(self, owner, request_id, *, title, phases, repeats=1, omit_last=False):
        """Repeat the phase list. omit_last removes only the very last phase."""
        plan = self.plan(title=title, phases=phases, repeats=repeats, omit_last=omit_last)
        return self._command(owner, request_id, None, plan)

    @staticmethod
    def plan(*, title, phases, repeats=1, omit_last=False):
        if (not isinstance(phases, list) or not phases or type(repeats) is not int or repeats < 1
                or type(omit_last) is not bool or (omit_last and len(phases) < 2)):
            raise ValueError('timed_session_plan_invalid')
        for phase in phases:
            if (not isinstance(phase, dict) or set(phase) != {'label', 'duration_ms'}
                    or type(phase['duration_ms']) is not int or phase['duration_ms'] <= 0):
                raise ValueError('timed_session_phase_invalid')
            _text(phase['label'])
        return dict(title=_text(title), phases=phases, repeats=repeats, omit_last=omit_last)

    def control(self, owner, session_id, request_id, *, action, extra_ms=0, expected_revision=None):
        if (action not in ('pause', 'resume', 'extend', 'skip', 'stop') or type(extra_ms) is not int
                or (extra_ms <= 0 if action == 'extend' else extra_ms != 0)
                or (expected_revision is not None and type(expected_revision) is not int)):
            raise ValueError('timed_session_control_invalid')
        return self._command(owner, request_id, _text(session_id),
                             dict(action=action, extra_ms=extra_ms), expected_revision)

    def _command(self, owner, request_id, session_id, args, expected_revision=None):
        with transaction(self.path, immediate=True) as conn:
            view = self.command_locked(conn, owner, request_id, session_id, args, expected_revision)
        self.wake()
        return view

    def wake(self):
        self._wake.set()

    def command_locked(self, conn, owner, request_id, session_id, args, expected_revision=None):
        """Use the caller's transaction for an atomic owner turn. Wake after commit."""
        command = json.dumps([session_id, args, expected_revision], sort_keys=True)
        if self._closed.is_set() or not self.authorized(conn, owner):
            raise PermissionError('timed_session_unavailable')
        prior = conn.execute('SELECT command,session_id FROM v2_timed_commands WHERE owner_id=? AND request_id=?',
                             (owner, _text(request_id))).fetchone()
        now, utc = self.clock_ms(), self.utc_ms()
        if prior:
            if prior[0] != command:
                raise ValueError('timed_session_request_conflict')
            s = self._read(conn, owner, prior[1])
            s.advance(now, utc, self.epoch)
            return s.view()
        if session_id is None:
            s = _Session(uuid4().hex, owner, **args, epoch=self.epoch, anchor_ms=now, utc_ms=utc)
        else:
            s = self._read(conn, owner, session_id)
            s.missed_cues += s.advance(now, utc, self.epoch)
            if expected_revision is not None and expected_revision != s.revision:
                raise ValueError('timed_session_stale')
            s.anchor_ms, s.utc_ms, s.epoch = now, utc, self.epoch
            s.change(**args)
        self._save(conn, s)
        conn.execute('INSERT INTO v2_timed_commands VALUES (?,?,?,?)', (owner, request_id, command, s.id))
        return s.view()

    def get(self, owner, session_id):
        with transaction(self.path) as conn:
            if not self.authorized(conn, owner):
                raise PermissionError('timed_session_unavailable')
            s = self._read(conn, owner, _text(session_id))
            s.advance(self.clock_ms(), self.utc_ms(), self.epoch)
            return s.view()

    def list_active(self, owner):
        with transaction(self.path) as conn:
            return self.list_active_locked(conn, owner)

    def list_active_locked(self, conn, owner):
        if not self.authorized(conn, owner):
            raise PermissionError('timed_session_unavailable')
        rows = conn.execute("""SELECT payload FROM v2_timed_sessions WHERE owner_id=?
                               AND status IN ('running','paused')""", (owner,))
        now, utc = self.clock_ms(), self.utc_ms()
        result = []
        for row in rows:
            s = _Session(**json.loads(row[0]))
            s.advance(now, utc, self.epoch)
            if s.status != 'elapsed':
                result.append(s.view())
        return result

    def tick(self):
        """Advance due sessions and return the next elapsed-clock deadline, if any."""
        if self._closed.is_set():
            return None
        deadline = None
        pending = []
        with transaction(self.path, immediate=True) as conn:
            rows = conn.execute("SELECT payload FROM v2_timed_sessions WHERE status='running'").fetchall()
            for row in rows:
                s = _Session(**json.loads(row[0]))
                if not self.authorized(conn, s.owner_id):
                    s.change('stop', 0)
                    self._save(conn, s)
                    continue
                now, utc = self.clock_ms(), self.utc_ms()
                recovered = s.epoch != self.epoch
                # Save a new recovery anchor if a wall-clock correction was
                # observed before a phase boundary. The two clocks are read
                # separately and truncated to milliseconds, so allow 1 ms.
                clock_shifted = abs((utc - s.utc_ms) - (now - s.anchor_ms)) > 1
                crossed = s.advance(now, utc, self.epoch)
                if crossed:
                    # Commit a reservation before any local output. A crash
                    # leaves it uncertain, never eligible for redelivery.
                    s.missed_cues += crossed - 1
                    s.uncertain_cues += 1
                    s.last_cue = dict(sequence=s.index, outcome='uncertain', late_ms=s.boundary_late_ms)
                    pending.append((s.owner_id, s.id, s.revision))
                if recovered or crossed or s.clock_uncertain or clock_shifted:
                    self._save(conn, s)
                if s.status == 'running':
                    due = now + s.end(s.index) - s.elapsed_ms
                    deadline = due if deadline is None else min(deadline, due)
        for args in pending:
            self._dispatch(*args)
        return deadline

    def _dispatch(self, owner, session_id, revision):
        with transaction(self.path, immediate=True) as conn:
            if not self.authorized(conn, owner):
                return
            s = self._read(conn, owner, session_id)
            if s.revision != revision or s.last_cue['outcome'] != 'uncertain':
                return
            # Serialize final authorization and enqueue with stop, pause and
            # account revocation. A failing sink cannot replay the reservation.
            now = self.clock_ms()
            late = now - s.anchor_ms + s.last_cue['late_ms']
            allowance = self.grace_ms
            if s.status == 'running':
                allowance = min(allowance, s.end(s.index) - s.end(s.index - 1) - 1)
            outcome = 'missed'
            if not self._closed.is_set() and 0 <= late <= allowance:
                cue = dict(owner_id=owner, session_id=s.id, title=s.title, sequence=s.index,
                           revision=s.revision, label=s.label(s.index - 1), next_label=s.label(s.index),
                           kind='elapsed' if s.status == 'elapsed' else 'phase',
                           round=(s.index - 1) // len(s.phases) + 1, late_ms=late,
                           expires_at_ms=self.utc_ms() + allowance - late)
                try:
                    outcome = self.emit(cue)
                except Exception:
                    outcome = 'uncertain'
                if outcome not in ('issued', 'muted', 'unavailable'):
                    outcome = 'uncertain'
            s.last_cue.update(outcome=outcome, late_ms=late)
            s.uncertain_cues -= int(outcome != 'uncertain')
            s.issued_cues += int(outcome == 'issued')
            s.missed_cues += int(outcome in ('missed', 'muted', 'unavailable'))
            self._save(conn, s)

    def run(self):
        """Wait on session deadlines or control changes. No model or network."""
        while not self._closed.is_set():
            self._wake.clear()
            try:
                due = self.tick()
                # A platform wait may exclude sleep. Reconcile soon after wake.
                delay = None if due is None else min(1, max(0, due - self.clock_ms()) / 1000)
            except sqlite3.OperationalError:
                _LOG.exception('Timed session storage unavailable')
                delay = 1
            if not self._closed.is_set():
                self._wake.wait(delay)

    def close(self):
        self._closed.set()
        self._wake.set()
