"""Device-only review. No model router, tools, persistent outputs or network fallback."""
from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
import json
import platform
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

# A repeated structured reference can connect records even without a prior
# conversation. Do not treat a bare date, amount or name as an identifier.
_REFERENCE = re.compile(r'(?<!\w)[A-Za-z]{2,}[-_]?[0-9]{3,}(?!\w)')
_PRICE = re.compile(r'(?<![-\d])\$\s*((?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]{2})?)\s+([A-Z]{3})\b')


def _helper():
    base = (Path(sys.executable).parent if getattr(sys, 'frozen', False)
            else Path(__file__).resolve().parents[2] / 'desktop/scripts')
    return base / 'alphonse-private-review'


def available():
    if sys.platform != 'darwin' or int(platform.mac_ver()[0].split('.')[0] or 0) < 26:
        return False
    try:
        return subprocess.run([_helper(), '--available'], stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              timeout=2).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _review(prompt, allowed):
    if not allowed():
        raise ValueError('dream_cancelled')
    with subprocess.Popen([_helper()], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL) as process:
        try:
            deadline = time.monotonic() + 60
            payload = prompt.encode()
            while True:
                try:
                    output, _ = process.communicate(payload, timeout=.4)
                    break
                except subprocess.TimeoutExpired:
                    payload = None
                    if not allowed():
                        raise ValueError('dream_cancelled')
                    if time.monotonic() >= deadline:
                        raise TimeoutError
            if process.returncode:
                raise OSError('local_review_unavailable')
            return json.loads(output)
        finally:
            if process.poll() is None:
                process.kill()


def _comparison(group):
    # Only compare two unambiguous single amounts with the same explicit
    # currency. These are differences in the excerpts, not inferred savings.
    monetary = [re.sub(r'\$0\.00(?!\d)', '', item['text']) for item in group]
    monetary = [t for t in monetary if '$' in t]
    if len(monetary) != 2 or any(t.count('$') != 1 for t in monetary):
        return ''
    a, b = [_PRICE.search(t) for t in monetary]
    if not a or not b or a[2] != b[2]:
        return ''
    old, new = (Decimal(m[1].replace(',', '')) for m in (a, b))
    if not old or new == old:
        return ''
    delta = new - old
    return f'{a[2]} {old:,.2f} → {new:,.2f} ({delta:+,.2f}, {delta / old:+.1%}). '


def _groups(rows, context):
    refs = defaultdict(list)
    ordered = sorted(rows, key=lambda row: row['date'])
    for row in ordered:
        for key in sorted(set(_REFERENCE.findall(row['text']))):
            refs[key].append(row)
    seen = set()
    groups = [group for group in refs.values() if len(group) > 1]
    for query in context:
        if query.strip():
            groups.append([r for r in ordered if query.casefold() in r['text'].casefold()])
    for group in groups:
        if group and not any(r['id'] in seen for r in group):
            seen.update(r['id'] for r in group)
            yield group


def analyze(rows, now, context, allowed):
    results = []
    for group in _groups(rows, context):
        if not allowed():
            raise ValueError('dream_cancelled')
        records = [f"{i}. {row['date'][:10]} {row['text']}" for i, row in enumerate(group, 1)]
        prompt = f'Today {now.date().isoformat()}.\n' + '\n'.join(records)
        value = _review(prompt, allowed)
        if not isinstance(value, dict) or value.get('needsDecision') is not True:
            continue
        reason = value.get('latestStatus')
        invitation = value.get('invitation')
        if not all(isinstance(s, str) and s.strip() and s.isprintable() and '://' not in s
                   for s in (reason, invitation)):
            continue
        # No invented figures in the narrative.
        if any(n not in prompt for n in re.findall(r'\d+(?:[.,]\d+)*', reason + invitation)):
            continue
        shared = set.intersection(*(set(_REFERENCE.findall(r['text'])) for r in group))
        summary = _comparison(group) if shared else ''
        sources = [dict(source='Gmail' if r['role'] == 'gmail' else 'Google Calendar',
                        date=r['date'][:10], text='Review the original record on this date.') for r in group]
        results.append(dict(id='private-' + uuid.uuid4().hex, private_only=True, title=invitation,
                            reason='Unverified · ' + summary + reason, sources=sources))
    return results
