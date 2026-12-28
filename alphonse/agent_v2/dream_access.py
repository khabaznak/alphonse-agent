"""Release policy for scheduled reads. Interactive integrations are independent."""
from hashlib import sha256
import os
from pathlib import Path

from . import dream_sources

HOME = 'home_assistant'


def qualified_session():
    """Pin the exact file-backed session reviewed by the operator.

    Even credential refresh requires requalification. Do not parse, copy, log
    or return credentials. The CLI separately verifies a ChatGPT sign-in.
    """
    home = Path(os.environ.get('CODEX_HOME') or Path.home() / '.codex')
    if not home.is_absolute():
        return None
    try:
        approval = (home / 'alphonse-dream-lights.sha256').read_text().strip()
        if len(approval) != 64:
            return None
        digest = sha256((home / 'auth.json').read_bytes()).hexdigest()
    except (OSError, UnicodeError):
        return None
    return digest if approval == digest else None


def reasons(catalog):
    email = 'Scheduled email reviews are unavailable pending provider review.'
    result = dict(gmail=email, outlook=email,
                  calendar='Scheduled calendar reviews are unavailable pending provider review.')
    if HOME not in catalog:
        result[HOME] = ('Connect one approved read-only Home Assistant source.'
                        if qualified_session() else
                        'Home Assistant requires a verified Codex account and permission for scheduled processing.')
    return result


def _key(session, grant):
    return sha256(f'lights-v1:{session}:{grant}'.encode()).hexdigest()


def catalog(runtime, owner, *, connection):
    session = qualified_session()
    if not session:
        return {}
    grant = dream_sources.catalog(runtime, owner, connection=connection).get(HOME)
    return {HOME: _key(session, grant)} if grant else {}


def read(runtime, owner, source, binding, start, finish, query, allowed):
    session = qualified_session()
    if source != HOME or not session or not allowed():
        raise ValueError('dream_cancelled')
    grant = dream_sources.catalog(runtime, owner).get(HOME)
    if not grant or _key(session, grant) != binding:
        raise ValueError('dream_cancelled')
    return dream_sources.read(runtime, owner, source, grant, start, finish, query, allowed)
