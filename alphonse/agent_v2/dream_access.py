"""Release policy for scheduled reads. Interactive integrations are independent."""
from hashlib import sha256
import os
from pathlib import Path

from . import dream_sources

HOME = 'home_assistant'
GOOGLE = frozenset({'gmail', 'calendar'})


def _file_session(*, lights=False):
    """Pin the exact file-backed session reviewed by the operator.

    Even credential refresh requires requalification. Do not parse, copy, log
    or return credentials. The CLI separately verifies a ChatGPT sign-in.
    """
    home = Path(os.environ.get('CODEX_HOME') or Path.home() / '.codex')
    if not home.is_absolute():
        return None
    try:
        if not lights:
            return sha256((home / 'auth.json').read_bytes()).hexdigest()
        approval = (home / 'alphonse-dream-lights.sha256').read_text().strip()
        if len(approval) != 64:
            return None
        digest = sha256((home / 'auth.json').read_bytes()).hexdigest()
    except (OSError, UnicodeError):
        return None
    return digest if approval == digest else None


def qualified_session():
    return _file_session(lights=True)


def reasons(catalog):
    result = dict(outlook='Scheduled Outlook reviews are unavailable pending provider review.')
    for source, resource in [('gmail', 'Gmail Inbox'), ('calendar', 'one Google Calendar')]:
        if source not in catalog:
            result[source] = (f'Allow private read access to {resource} in Integrations.'
                              if _file_session() else 'Sign in to Codex with a file-backed session.')
    if HOME not in catalog:
        result[HOME] = ('Connect one approved read-only Home Assistant source.'
                        if qualified_session() else
                        'Home Assistant requires a verified Codex account and permission for scheduled processing.')
    return result


def _key(source, grant):
    if source == HOME:
        session = qualified_session()
        prefix = 'lights-v1'
    elif source in GOOGLE:
        # Only the ordinary Desktop evidence goes to inference. The Home
        # Assistant operator attestation never authorizes a Google read.
        session = _file_session()
        prefix = f'{source}-local-count-v1'
    else:
        return None
    if session and grant:
        return sha256(f'{prefix}:{session}:{grant}'.encode()).hexdigest()
    return None


def catalog(runtime, owner, *, connection):
    grants = dream_sources.catalog(runtime, owner, connection=connection)
    return {source: key for source, grant in grants.items() if (key := _key(source, grant))}


def read(runtime, owner, source, binding, start, finish, query, allowed):
    if not binding or not allowed():
        raise ValueError('dream_cancelled')
    grant = dream_sources.catalog(runtime, owner).get(source)
    if _key(source, grant) != binding:
        raise ValueError('dream_cancelled')
    return dream_sources.read(runtime, owner, source, grant, start, finish, query, allowed)


def review(runtime, owner, source, binding, start, finish, allowed):
    if source not in GOOGLE or not binding or not allowed():
        raise ValueError('dream_cancelled')
    grant = dream_sources.catalog(runtime, owner).get(source)
    if _key(source, grant) != binding:
        raise ValueError('dream_cancelled')
    return dream_sources.review_rows(runtime, owner, source, grant, start, finish, allowed)
