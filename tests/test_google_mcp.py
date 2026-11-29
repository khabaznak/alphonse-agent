from datetime import datetime, timedelta, timezone
import json

import pytest
import requests

from alphonse.agent_v2.integrations.google_mcp import GoogleMcpClient, GoogleMcpError


class Response:
    def __init__(self, content, *, status=200, content_type='application/json'):
        self.content = content
        self.status_code = status
        self.headers = {'Content-Type': content_type}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def iter_content(self, chunk_size):
        for offset in range(0, len(self.content), 17):
            yield self.content[offset:offset + 17]


class Session:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def post(self, url, **kwargs):
        assert self.trust_env is False
        self.calls.append((url, kwargs))
        return self.response


def call(monkeypatch, response, *, budget=1024, guard=None, deadline=None):
    session = Session(response)
    monkeypatch.setattr(requests, 'Session', lambda: session)
    payload = GoogleMcpClient().call('calendar', 'list_events', {'calendarId': 'exact'},
        token='disposable', deadline=deadline or datetime.now(timezone.utc) + timedelta(seconds=5),
        max_bytes=budget, guard=guard)
    return payload, session.calls


def envelope(result, *, request_id=1):
    return json.dumps({'jsonrpc': '2.0', 'id': request_id, 'result': result}).encode()


@pytest.mark.parametrize('stream', [False, True])
def test_fixed_origin_bearer_headers_and_bounded_stream(monkeypatch, stream):
    wire = envelope({'structuredContent': {'events': []}})
    if stream:
        wire = b': ping\r\n\r\nevent: message\r\ndata: ' + wire + b'\r\n\r\n'
    events = []
    (value, size), calls = call(monkeypatch, Response(wire,
        content_type='text/event-stream; charset=UTF-8' if stream else 'application/json'),
        guard=lambda: events.append('authorized'))
    assert value == {'events': []} and size == len(wire)
    assert events == ['authorized', 'authorized']
    assert len(calls) == 1
    url, request = calls[0]
    assert url == 'https://calendarmcp.googleapis.com/mcp/v1'
    assert request['allow_redirects'] is False and request['stream'] is True
    assert request['headers']['Authorization'] == 'Bearer disposable'
    assert request['json']['params']['_meta']['io.modelcontextprotocol/clientCapabilities'] == {}


@pytest.mark.parametrize(('response', 'budget', 'status', 'reason'), [
    (Response(b'', status=302), 1024, 502, 'redirect_denied'),
    (Response(b'{}'), 1, 413, 'bytes_budget'),
    (Response(envelope({'resultType': 'input_required', 'requestState': 'private'})),
     1024, 409, 'approval_required'),
    (Response(envelope({'resultType': 'complete', 'isError': True,
                       'content': [{'text': 'Requested entity was not found.'}]})), 1024, 404, 'not_found'),
    (Response(b'{"jsonrpc":"2.0","id":7,"result":{"structuredContent":{}}}'),
     1024, 502, 'response_invalid'),
])
def test_transport_returns_bounded_typed_errors(monkeypatch, response, budget, status, reason):
    with pytest.raises(GoogleMcpError) as stopped:
        call(monkeypatch, response, budget=budget)
    assert stopped.value.status == status and stopped.value.reason == reason
    assert 'private' not in str(stopped.value)


def approval_result(*, mode='form', choices=None):
    return {'resultType': 'input_required', 'requestState': '  private-binding  ',
            'inputRequests': {'approval_choice': {'method': 'elicitation/create', 'params': {
                'mode': mode, 'message': 'Private provider preview',
                'requestedSchema': {'type': 'object', 'required': ['approval_choice'], 'properties': {
                    'approval_choice': {'type': 'string', 'enum': choices if choices is not None else [
                        'ALLOW_ONCE', 'ALLOW_TOOL_ALWAYS', 'ALLOW_AGENT_ALWAYS', 'DENY_ONCE']},
                }},
            }}}}


class ScriptedSession(Session):
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    def post(self, url, **kwargs):
        assert self.trust_env is False
        self.calls.append((url, kwargs))
        return next(self.responses)


def read_gmail(session, monkeypatch, *, approval, budget=4096, deadline=None, guard=None, arguments=None):
    monkeypatch.setattr(requests, 'Session', lambda: session)
    return GoogleMcpClient().call('gmail', 'search_threads', {'query': 'synthetic'} if arguments is None else arguments,
        token='disposable', deadline=deadline or datetime.now(timezone.utc) + timedelta(seconds=5),
        max_bytes=budget, guard=guard, approval=approval)


@pytest.mark.parametrize('choice', ['ALLOW_ONCE', 'ALLOW_TOOL_ALWAYS'])
def test_gmail_approval_replays_one_exact_bound_call_and_shares_budget(monkeypatch, choice):
    challenge = envelope(approval_result())
    complete = envelope({'resultType': 'complete', 'structuredContent': {'threads': []}}, request_id=2)
    session = ScriptedSession(Response(challenge), Response(complete))
    arguments = {'query': 'synthetic'}
    deadline = [datetime.now(timezone.utc) + timedelta(seconds=2)]
    events = []

    def approve(choices):
        events.append(choices)
        arguments['query'] = 'changed elsewhere during the wait'
        deadline[0] += timedelta(seconds=10)
        return choice

    assert read_gmail(session, monkeypatch, approval=approve, deadline=lambda: deadline[0],
                      budget=len(challenge) + len(complete), guard=lambda: events.append('guard'),
                      arguments=arguments) == ({'threads': []}, len(challenge) + len(complete))
    assert events == ['guard', 'guard', ('ALLOW_ONCE', 'ALLOW_TOOL_ALWAYS', 'DENY_ONCE'), 'guard', 'guard']
    first, second = [kwargs for _, kwargs in session.calls]
    assert all(url == 'https://gmailmcp.googleapis.com/mcp/v1' for url, _ in session.calls)
    assert first['json']['params']['arguments'] == second['json']['params']['arguments'] == {'query': 'synthetic'}
    assert first['json']['id'] == 1 and second['json']['id'] == 2
    assert first['json']['params']['_meta']['io.modelcontextprotocol/clientCapabilities'] == {'elicitation': {'form': {}}}
    assert second['json']['params'] == {**first['json']['params'], 'requestState': '  private-binding  ',
        'inputResponses': {'approval_choice': {'action': 'accept', 'content': {'approval_choice': choice}}}}
    assert second['timeout'] > first['timeout'] + 5


@pytest.mark.parametrize(('choice', 'followup', 'reason'), [
    ('DENY_ONCE', {'resultType': 'complete', 'isError': True, 'content': [{'text': 'private error'}]},
     'approval_denied'),
    ('ALLOW_ONCE', approval_result(), 'approval_required'),
])
def test_gmail_approval_denial_and_repeat_stop_after_one_replay(monkeypatch, choice, followup, reason):
    session = ScriptedSession(Response(envelope(approval_result())), Response(envelope(followup, request_id=2)))
    callbacks = []

    def approve(choices):
        callbacks.append(choices)
        return choice

    with pytest.raises(GoogleMcpError, match=reason) as stopped:
        read_gmail(session, monkeypatch, approval=approve)
    assert 'private' not in str(stopped.value)
    assert len(callbacks) == 1 and len(session.calls) == 2
    assert session.calls[1][1]['json']['params']['inputResponses']['approval_choice']['content'] == {'approval_choice': choice}


@pytest.mark.parametrize(('response', 'selection', 'callback_expected'), [
    (approval_result(mode='url'), 'ALLOW_ONCE', False),
    (approval_result(choices=['ALLOW_AGENT_ALWAYS']), 'ALLOW_AGENT_ALWAYS', False),
    (approval_result(choices=['ALLOW_ONCE', 'ALLOW_ONCE']), 'ALLOW_ONCE', False),
    (approval_result(choices=['ALLOW_ONCE']), 'ALLOW_TOOL_ALWAYS', True),
])
def test_gmail_approval_rejects_unsupported_forms_or_unoffered_choice(monkeypatch, response, selection, callback_expected):
    session = ScriptedSession(Response(envelope(response)))
    callbacks = []

    def approve(choices):
        callbacks.append(choices)
        return selection

    with pytest.raises(GoogleMcpError, match='approval_unsupported'):
        read_gmail(session, monkeypatch, approval=approve)
    assert bool(callbacks) == callback_expected and len(session.calls) == 1


def test_gmail_approval_checks_revocation_before_replay(monkeypatch):
    session = ScriptedSession(Response(envelope(approval_result())))
    revoked = False

    def approve(_):
        nonlocal revoked
        revoked = True
        return 'ALLOW_ONCE'

    def guard():
        if revoked:
            raise PermissionError('revoked during approval')

    with pytest.raises(PermissionError, match='revoked during approval'):
        read_gmail(session, monkeypatch, approval=approve, guard=guard)
    assert len(session.calls) == 1


def test_gmail_approval_challenge_counts_towards_response_budget(monkeypatch):
    challenge = envelope(approval_result())
    complete = envelope({'structuredContent': {'threads': []}}, request_id=2)
    session = ScriptedSession(Response(challenge), Response(complete))
    with pytest.raises(GoogleMcpError, match='bytes_budget'):
        read_gmail(session, monkeypatch, approval=lambda _: 'ALLOW_ONCE',
                   budget=len(challenge) + len(complete) - 1)
    assert len(session.calls) == 2
