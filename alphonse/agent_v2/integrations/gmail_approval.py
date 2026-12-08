"""Private handoff between a live Gmail read and the local owner’s Desktop."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from threading import Condition
from time import monotonic
from uuid import uuid4

from alphonse.agent_v2.services.project_check_worker import CheckStopped


@dataclass
class _Pending:
    actor: str
    approval_id: str
    tool: str
    choices: tuple[str, ...]
    expires: float
    choice: str | None = None


class GmailApprovalBroker:
    """Keep only sanitized fields in the handoff. Provider state stays in the caller."""

    def __init__(self):
        self._changed = Condition()
        self._pending: _Pending | None = None

    def list(self, actor):
        with self._changed:
            pending = self._available(actor)
            return [] if pending is None else [dict(approval_id=pending.approval_id,
                tool=pending.tool, choices=list(pending.choices))]

    def choose(self, actor, approval_id, choice):
        with self._changed:
            pending = self._available(actor)
            if pending is None or approval_id != pending.approval_id or choice not in pending.choices:
                raise ValueError('owner_gmail_approval_unavailable')
            pending.choice = choice
            self._changed.notify_all()

    def _available(self, actor):
        pending = self._pending
        if pending is not None and pending.actor == actor and pending.choice is None and monotonic() < pending.expires:
            return pending
        return None

    def ask(self, actor, tool, choices, *, guard, wait_seconds):
        guard()
        if tool not in ('search', 'read', 'labels') or not choices or any(
                value not in ('ALLOW_ONCE', 'ALLOW_TOOL_ALWAYS', 'DENY_ONCE') for value in choices):
            raise CheckStopped('partial', 'gmail_provider_approval_required')
        if wait_seconds <= 0:
            raise CheckStopped('partial', 'gmail_provider_approval_expired')
        pending = _Pending(actor, uuid4().hex, tool, choices, monotonic() + wait_seconds)
        with self._changed:
            if self._pending is not None:
                raise CheckStopped('partial', 'gmail_provider_approval_required')
            self._pending = pending
        try:
            while True:
                guard()
                with self._changed:
                    remaining = pending.expires - monotonic()
                    if remaining <= 0:
                        raise CheckStopped('partial', 'gmail_provider_approval_expired')
                    if pending.choice is not None:
                        return pending.choice
                    self._changed.wait(min(remaining, 0.5))
        finally:
            with self._changed:
                self._pending = None


class GmailApprovalSession:
    """Exclude a bounded amount of owner wait from the Gmail transport deadline."""

    def __init__(self, broker, actor, guard, deadline, *, stop_at):
        self._broker, self._actor, self._guard = broker, actor, guard
        self._deadline, self._stop_at = deadline, stop_at
        self._waited = 0.0

    def deadline(self) -> datetime:
        deadline = self._deadline + timedelta(seconds=self._waited)
        return min(deadline, self._stop_at) if self._stop_at is not None else deadline

    def ask(self, tool, choices):
        remaining = 60 - self._waited
        if self._stop_at is not None:
            remaining = min(remaining, (self._stop_at - datetime.now(timezone.utc)).total_seconds())
        start = monotonic()
        try:
            return self._broker.ask(self._actor, tool, choices, guard=self._guard, wait_seconds=remaining)
        finally:
            self._waited += monotonic() - start
