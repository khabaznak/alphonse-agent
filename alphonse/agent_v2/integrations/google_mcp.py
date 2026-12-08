"""Bounded, stateless transport for the official Google Workspace MCP servers."""
from collections.abc import Callable
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
import re


_ENDPOINTS = {
    'gmail': 'https://gmailmcp.googleapis.com/mcp/v1',
    'calendar': 'https://calendarmcp.googleapis.com/mcp/v1',
}
_VERSION = '2026-07-28'
_TOOL_NAME = re.compile(r'[a-z][a-z0-9_]{0,63}')
_INTERACTIVE_GMAIL_TOOLS = frozenset(('search_threads', 'get_message', 'list_labels'))
_APPROVAL_CHOICES = frozenset(('ALLOW_ONCE', 'ALLOW_TOOL_ALWAYS', 'DENY_ONCE'))
_TRANSIENT_STATUS = frozenset((500, 502, 503, 504))
_STATUS = {
    'UNAUTHENTICATED': 401,
    'PERMISSION_DENIED': 403,
    'NOT_FOUND': 404,
    'ABORTED': 409,
    'RESOURCE_EXHAUSTED': 429,
    'UNAVAILABLE': 503,
    'DEADLINE_EXCEEDED': 504,
}


class GoogleMcpError(Exception):
    """A safe failure. Provider text, content, and continuation state stay private."""

    def __init__(self, status: int, reason: str = 'request_failed', *, retryable: bool = False, bytes_received: int = 0, provider_contact: str = 'unknown'):
        self.status = status
        self.reason = reason
        self.retryable = retryable
        self.bytes_received = bytes_received
        self.provider_contact = provider_contact
        super().__init__(reason)


def _error(wire, http_status, *, malformed=False):
    if not isinstance(wire, dict):
        wire = {}
    error = wire.get('error')
    result = wire.get('result')
    result = result if isinstance(result, dict) else {}
    if result.get('resultType') == 'input_required':
        return GoogleMcpError(409, 'approval_required', provider_contact='yes')
    if isinstance(error, dict) and error.get('code') == -32021:
        return GoogleMcpError(409, 'approval_required', provider_contact='yes')

    meta = result.get('_meta')
    structured = meta.get('google.com/error') if isinstance(meta, dict) else None
    if not isinstance(structured, dict):
        structured = error if isinstance(error, dict) else {}
    explicit_status = structured.get('code')
    symbolic_status = str(structured.get('status'))
    if type(explicit_status) is not int or not 400 <= explicit_status <= 599:
        explicit_status = _STATUS.get(symbolic_status)
    status = explicit_status or (http_status if http_status >= 400 else 502)
    details = structured.get('details')
    if isinstance(details, list) and any(isinstance(item, dict) and
            item.get('reason') in ('SERVICE_DISABLED', 'accessNotConfigured') for item in details):
        return GoogleMcpError(403, 'service_disabled', provider_contact='yes')

    # The live Google endpoint sometimes supplies only its fixed diagnostic.
    content = result.get('content')
    if isinstance(content, list) and len(content) == 1 and isinstance(content[0], dict):
        diagnostic = content[0].get('text')
        if isinstance(diagnostic, str):
            diagnostic = diagnostic.casefold()
            if status == 403 and 'has not been used in project' in diagnostic and 'or it is disabled' in diagnostic:
                return GoogleMcpError(403, 'service_disabled', provider_contact='yes')
            if diagnostic.rstrip('.') in {'requested entity was not found', 'not found'}:
                return GoogleMcpError(404, 'not_found', provider_contact='yes')
    retryable = not malformed and status in _TRANSIENT_STATUS and (
        http_status in _TRANSIENT_STATUS
        or (http_status == 200 and (explicit_status in _TRANSIENT_STATUS or symbolic_status == 'INTERNAL')))
    return GoogleMcpError(status, 'unavailable' if status == 429 or status >= 500 else 'request_failed',
                          retryable=retryable, provider_contact='yes')


def _remaining(deadline):
    remaining = (deadline - datetime.now(timezone.utc)).total_seconds()
    if remaining <= 0:
        raise GoogleMcpError(504, 'deadline', retryable=True)
    return remaining


class _ResponseBudget:
    def __init__(self, limit):
        self.limit = limit
        self.received = 0

    def charge(self, size):
        self.received += size
        if self.received > self.limit:
            raise GoogleMcpError(413, 'bytes_budget', bytes_received=self.received)

    def require_available(self):
        if self.received >= self.limit:
            raise GoogleMcpError(413, 'bytes_budget', bytes_received=self.received)


def _read(response, deadline, budget):
    buffer = bytearray()
    data = []
    event_stream = response.headers.get('Content-Type', '').split(';', 1)[0].strip() == 'text/event-stream'
    for chunk in response.iter_content(chunk_size=8192):
        budget.charge(len(chunk))
        _remaining(deadline)
        buffer.extend(chunk)
        if event_stream:
            while (newline := buffer.find(b'\n')) >= 0:
                line = bytes(buffer[:newline]).removesuffix(b'\r')
                del buffer[:newline + 1]
                if line.startswith(b'data:'):
                    data.append(line[5:].removeprefix(b' '))
                elif not line and data:
                    envelope = json.loads(b'\n'.join(data))
                    data.clear()
                    if isinstance(envelope, dict) and 'id' in envelope:
                        return envelope
    _remaining(deadline)
    if event_stream:
        raise GoogleMcpError(502, 'response_invalid')
    return json.loads(buffer) if buffer else {}


def _approval_form(result):
    state = result.get('requestState')
    requests = result.get('inputRequests')
    if (not isinstance(state, str) or not state.strip() or len(state) > 16_384
            or not isinstance(requests, dict) or set(requests) != {'approval_choice'}):
        raise GoogleMcpError(409, 'approval_unsupported')
    request = requests['approval_choice']
    params = request.get('params') if isinstance(request, dict) else None
    if (not isinstance(params, dict) or request.get('method') != 'elicitation/create'
            or params.get('mode') != 'form' or 'url' in params):
        raise GoogleMcpError(409, 'approval_unsupported')
    schema = params.get('requestedSchema')
    properties = schema.get('properties') if isinstance(schema, dict) else None
    if (not isinstance(properties, dict) or set(properties) != {'approval_choice'}
            or schema.get('type') != 'object' or schema.get('required') != ['approval_choice']):
        raise GoogleMcpError(409, 'approval_unsupported')
    field = properties['approval_choice']
    offered = field.get('enum') if isinstance(field, dict) else None
    if (not isinstance(offered, list) or not 0 < len(offered) <= 16 or field.get('type') != 'string'
            or any(not isinstance(choice, str) for choice in offered) or len(set(offered)) != len(offered)):
        raise GoogleMcpError(409, 'approval_unsupported')
    supported = tuple(choice for choice in offered if choice in _APPROVAL_CHOICES)
    if not supported:
        raise GoogleMcpError(409, 'approval_unsupported')
    return state, supported


def _request(endpoint, headers, request_id, params, deadline, budget):
    import requests

    envelope = {'jsonrpc': '2.0', 'id': request_id, 'method': 'tools/call', 'params': params}
    active_deadline = deadline() if callable(deadline) else deadline
    budget.require_available()
    status = 0
    try:
        with requests.Session() as session:
            session.trust_env = False
            with session.post(endpoint, json=envelope, headers=headers,
                              timeout=min(20, _remaining(active_deadline)), stream=True,
                              allow_redirects=False) as response:
                status = response.status_code
                if 300 <= status < 400:
                    raise GoogleMcpError(502, 'redirect_denied')
                wire = _read(response, active_deadline, budget)
    except requests.RequestException as exc:
        retryable = (status in (0, 200) or status in _TRANSIENT_STATUS) and not isinstance(
            exc, requests.exceptions.SSLError) and isinstance(exc, (
                requests.exceptions.Timeout, requests.exceptions.ConnectionError, requests.exceptions.ChunkedEncodingError))
        raise GoogleMcpError(503, 'unavailable', retryable=retryable,
                             provider_contact='yes' if status else 'unknown') from None
    except GoogleMcpError as exc:
        if status:
            exc.provider_contact = 'yes'
        if exc.retryable and status not in (0, 200) and status not in _TRANSIENT_STATUS:
            raise GoogleMcpError(exc.status, exc.reason, provider_contact=exc.provider_contact) from None
        raise
    except (ValueError, UnicodeError):
        if status >= 400:
            raise _error({}, status, malformed=True) from None
        raise GoogleMcpError(502, 'response_invalid') from None
    if status != 200:
        raise _error(wire, status)
    if (not isinstance(wire, dict) or wire.get('jsonrpc') != '2.0'
            or type(wire.get('id')) is not int or wire['id'] != request_id):
        raise GoogleMcpError(502, 'response_invalid')
    return wire


def _initial_search(endpoint, headers, params, deadline, budget, guard, on_retry):
    active_deadline = deadline() if callable(deadline) else deadline
    now = datetime.now(timezone.utc)
    first_deadline = now + min(timedelta(seconds=10), (active_deadline - now) / 2)
    try:
        wire = _request(endpoint, headers, 1, params, first_deadline, budget)
        result = wire.get('result')
        if ('error' in wire and 'result' not in wire
                or 'error' not in wire and isinstance(result, dict) and result.get('isError') is True):
            error = _error(wire, 200)
            if error.retryable:
                raise error
        return wire, 1
    except GoogleMcpError as exc:
        if not exc.retryable:
            raise
        budget.require_available()
        _remaining(deadline() if callable(deadline) else deadline)
    if guard is not None:
        guard()
    on_retry()
    if guard is not None:
        guard()
    return _request(endpoint, headers, 2, params, deadline, budget), 2


class GoogleMcpClient:
    def call(self, product, tool, arguments, *, token, deadline: datetime | Callable[[], datetime],
             max_bytes, guard=None, approval: Callable[[tuple[str, ...]], str] | None = None,
             on_initial_search_retry: Callable[[], object] | None = None):
        """Call a reviewed operation, with one opt-in replay for a Gmail read."""
        if (product not in _ENDPOINTS or not isinstance(tool, str) or not _TOOL_NAME.fullmatch(tool)
                or not isinstance(arguments, dict) or not isinstance(token, str) or not token
                or type(max_bytes) is not int or max_bytes <= 0
                or approval is not None and (
                    not callable(approval) or product != 'gmail' or tool not in _INTERACTIVE_GMAIL_TOOLS)
                or on_initial_search_retry is not None and (
                    not callable(on_initial_search_retry) or approval is None
                    or tool != 'search_threads' or 'pageToken' in arguments)):
            raise GoogleMcpError(400, 'request_invalid')
        params = {'name': tool, 'arguments': deepcopy(arguments) if approval is not None else arguments,
                  '_meta': {
                      'io.modelcontextprotocol/protocolVersion': _VERSION,
                      'io.modelcontextprotocol/clientInfo': {'name': 'Alphonse', 'version': '2'},
                      'io.modelcontextprotocol/clientCapabilities': (
                          {'elicitation': {'form': {}}} if approval is not None else {}),
                  }}
        headers = {
            'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json',
            'Accept': 'application/json, text/event-stream', 'Accept-Encoding': 'identity',
            'MCP-Protocol-Version': _VERSION, 'Mcp-Method': 'tools/call', 'Mcp-Name': tool,
        }
        if guard is not None:
            guard()
        endpoint = _ENDPOINTS[product]
        budget = _ResponseBudget(max_bytes)
        if on_initial_search_retry is None:
            request_id = 1
            wire = _request(endpoint, headers, request_id, params, deadline, budget)
        else:
            wire, request_id = _initial_search(
                endpoint, headers, params, deadline, budget, guard, on_initial_search_retry)
        result = wire.get('result')
        if (approval is not None and 'error' not in wire and isinstance(result, dict)
                and not result.get('isError') and result.get('resultType') == 'input_required'):
            budget.require_available()
            state, choices = _approval_form(result)
            if guard is not None:
                guard()
            choice = approval(choices)
            if not isinstance(choice, str) or choice not in choices:
                raise GoogleMcpError(409, 'approval_unsupported')
            if guard is not None:
                guard()
            retry = dict(params, requestState=state, inputResponses={'approval_choice': {
                'action': 'accept', 'content': {'approval_choice': choice},
            }})
            wire = _request(endpoint, headers, request_id + 1, retry, deadline, budget)
            if choice == 'DENY_ONCE':
                raise GoogleMcpError(409, 'approval_denied')
            result = wire.get('result')
        if ('error' in wire or not isinstance(result, dict) or result.get('isError')
                or result.get('resultType') == 'input_required'):
            raise _error(wire, 200)
        payload = result.get('structuredContent')
        if result.get('resultType') not in (None, 'complete') or not isinstance(payload, dict):
            raise GoogleMcpError(502, 'response_invalid')
        if guard is not None:
            guard()
        return payload, budget.received
