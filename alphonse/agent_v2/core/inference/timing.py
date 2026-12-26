"""Opt-in, per-call measurements. No prompts, identities or provider diagnostics."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic

_active: ContextVar[dict[str, float | int] | None] = ContextVar('inference_timing', default=None)


@contextmanager
def capture_inference_timing():
    """Wrap one router call, including failure. Independent from telemetry and usage."""
    values = {}
    token = _active.set(values)
    try:
        yield values
    finally:
        _active.reset(token)


@contextmanager
def phase(name: str):
    values = _active.get()
    if values is None:
        yield
        return
    start = monotonic()
    try:
        yield
    finally:
        values[name] = monotonic() - start


def measurements():
    return _active.get()
