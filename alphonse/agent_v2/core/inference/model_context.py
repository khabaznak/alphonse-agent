"""Per-turn context admission. Provider token usage settles the separate task ledger."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha1, sha256
import json
import os
from pathlib import Path
import tempfile

# Existing decision output forecast, also used for the final reporting lane.
DECISION_OUTPUT_TOKENS = 16_384
_VOCAB = 'https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken'
_VOCAB_SHA256 = '446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d'


@lru_cache(maxsize=1)
def _offline_encoding():
    """The sidecar bundles this vocabulary. Never initiate a runtime download."""
    root = os.environ.get('TIKTOKEN_CACHE_DIR', os.environ.get('DATA_GYM_CACHE_DIR',
                          str(Path(tempfile.gettempdir()) / 'data-gym-cache')))
    if not root:
        return None
    try:
        path = Path(root) / sha1(_VOCAB.encode()).hexdigest()
        if sha256(path.read_bytes()).hexdigest() != _VOCAB_SHA256:
            return None
        import tiktoken
        return tiktoken.get_encoding('o200k_base')
    except (ImportError, OSError, ValueError):
        return None


def catalog_context(catalog: dict, model: str) -> dict:
    """Use the selected CLI default window, never an opt-in maximum or a different slug."""
    rows = catalog.get('models')
    if not model or not isinstance(rows, list):
        return {}
    matches = [r for r in rows if isinstance(r, dict) and r.get('slug') == model]
    if len(matches) != 1:
        return {}
    return {key: matches[0][key] for key in ('context_window', 'effective_context_window_percent',
            'max_context_window') if key in matches[0]}


@dataclass
class ModelContext:
    """One decision at a time. Never share mutable preflight state across tasks."""
    window_tokens: int | None
    encoding: object | None = None
    request_tokens: int = 0
    decision_tokens: int = 0

    @classmethod
    def for_router(cls, router):
        profile = getattr(router, 'default_profile', None)
        data = getattr(profile, 'metadata', None)
        data = data if isinstance(data, dict) else {}
        window = data.get('context_window')
        percent = data.get('effective_context_window_percent', 100)
        maximum = data.get('max_context_window', window)
        if (type(window) is int and type(maximum) is int and 0 < window <= maximum
                and type(percent) is int and 0 < percent <= 100):
            effective = window * percent // 100
        else:
            effective = None
        # Unadvertised capacity belongs to the provider. Never invent a window.
        encoding = _offline_encoding() if getattr(profile, 'provider', None) == 'openai_codex' else None
        return cls(effective, encoding)

    @property
    def output_tokens(self):
        # On small windows leave at least half available for input.
        return (DECISION_OUTPUT_TOKENS if self.window_tokens is None else
                min(DECISION_OUTPUT_TOKENS, max(1, self.window_tokens // 2)))

    @property
    def input_tokens(self):
        return None if self.window_tokens is None else max(0, self.window_tokens - self.output_tokens)

    def count(self, text: str) -> int:
        # o200k is an estimate for Codex, whose internal framing isn't exposed.
        # A byte per token is a conservative upper bound for byte-level BPE.
        if self.encoding is None:
            return len(text.encode('utf-8'))
        return len(self.encoding.encode_ordinary(text))

    def measure(self, envelope: str, schema: dict | None) -> int:
        # The CLI receives its schema separately. It also consumes context.
        return self.count(envelope) + (self.count(json.dumps(schema)) if schema else 0)

    def fits(self, text: str) -> bool:
        return self.input_tokens is None or self.count(text) <= self.input_tokens
