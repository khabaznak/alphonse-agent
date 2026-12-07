"""A request-bound HTTPS check and a conservative record of its coverage."""

from dataclasses import dataclass
import re
from urllib.parse import urlsplit

from .owner_atomic_checkpoint import observation_digest
from .owner_calendar import OWNER_CALENDAR_TOOL_ID
from .owner_gmail import OWNER_GMAIL_TOOL_ID
from .owner_integration_inventory import INVENTORY_TOOL_ID
from .single_loop_checkpoint import STATE_KEY
from .task_budget import TaskBudget

_HTTPS_URL = re.compile(r'https://[^\s<>"\x27]+', re.IGNORECASE)
_HOST = re.compile(r'(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z][a-z0-9-]{0,62}')
# The owner read paths for these tools cannot run the native HTTPS check
# selected for this target. An opaque or alternate route makes coverage unknown.
_CLOSED_CHECK_TOOLS = {INVENTORY_TOOL_ID, OWNER_GMAIL_TOOL_ID, OWNER_CALENDAR_TOOL_ID}


@dataclass(frozen=True)
class OwnerEndpointCheck:
    id: str
    hostname: str
    url: str


def owner_endpoint_check(goal):
    """Read the single explicit HTTPS destination from a verified owner turn."""
    if not isinstance(goal, str):
        return None
    urls = {match.group().rstrip('.,;!)]}') for match in _HTTPS_URL.finditer(goal)}
    if len(urls) != 1:
        return None
    url, = urls
    try:
        parts = urlsplit(url)
        host = parts.hostname
        # Do not use an address, port, path, credentials, or URL parameters
        # as a label. Parsing is data extraction and performs no DNS or I/O.
        if (not host or not _HOST.fullmatch(host) or parts.netloc.lower() != host
                or '?' in url or '#' in url):
            return None
        return OwnerEndpointCheck('endpoint:' + observation_digest({'url': url}), host, url)
    except ValueError:
        return None


def unattempted_endpoint_proof(raw, state):
    """Prove complete owner-tool coverage before describing a check as not run."""
    target = owner_endpoint_check(raw['goal'])
    if target is None:
        return None
    metadata = raw['metadata']
    budget = TaskBudget.from_dict(metadata[STATE_KEY]['budget'])
    bindings = metadata.get('owner_read_observations')
    tools = {key: item for key, item in budget.to_dict()['reservations'].items() if item['kind'] == 'tool'}
    if (not isinstance(bindings, dict) or set(bindings) != set(state.evidence_sources)
            or len(bindings) != len(tools)
            or any(item['status'] != 'settled' for item in tools.values())
            or (metadata.get('owner_read_pending_action') or {}).get('kind') == 'tool'):
        return None
    if any(not isinstance(binding, dict) or binding.get('actor') != state.actor
           or binding.get('tool_id') not in _CLOSED_CHECK_TOOLS
           for binding in bindings.values()):
        return None
    # Atomic settlement pairs a charged tool action with one of these
    # bindings. Store the exact closed coverage witness, not just a boolean.
    return {'target_id': target.id, 'coverage_sha256': observation_digest({'tools': tools, 'bindings': bindings})}
