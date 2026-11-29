from datetime import datetime, timedelta, timezone
import json

import pytest
import requests

from alphonse.agent_v2.integrations import google_mcp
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
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


def read_gmail(session, monkeypatch, *, approval, budget=4096, deadline=None, guard=None, arguments=None,
               on_initial_search_retry=None):
    monkeypatch.setattr(requests, 'Session', lambda: session)
    return GoogleMcpClient().call('gmail', 'search_threads', {'query': 'synthetic'} if arguments is None else arguments,
        token='disposable', deadline=deadline or datetime.now(timezone.utc) + timedelta(seconds=5),
        max_bytes=budget, guard=guard, approval=approval, on_initial_search_retry=on_initial_search_retry)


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


@pytest.mark.parametrize('first', [
    Response(b'{}', status=503),
    Response(envelope({'isError': True, '_meta': {'google.com/error': {'status': 'UNAVAILABLE'}}})),
    requests.exceptions.ConnectTimeout(),
])
def test_gmail_initial_search_retries_only_once_using_original_arguments(monkeypatch, first):
    completion = envelope({'structuredContent': {'threads': []}}, request_id=2)
    session = ScriptedSession(first, Response(completion))
    events = []
    arguments = {'query': 'in:inbox after:2026/11/29'}

    def retrying():
        events.append('retrying')
        arguments['query'] = 'must not be replayed'

    assert read_gmail(session, monkeypatch, approval=lambda _: pytest.fail('unexpected approval'),
                      guard=lambda: events.append('guard'), arguments=arguments,
                      on_initial_search_retry=retrying) == (
                          {'threads': []}, len(completion) + (len(first.content) if isinstance(first, Response) else 0))
    assert events == ['guard', 'guard', 'retrying', 'guard', 'guard']
    original, retry = [kwargs['json'] for _, kwargs in session.calls]
    assert original['params'] == retry['params']
    assert original['params']['arguments'] == {'query': 'in:inbox after:2026/11/29'}
    assert original['id'] == 1 and retry['id'] == 2


@pytest.mark.parametrize(('remaining', 'first_timeout'), [(8, 4), (40, 10)])
def test_gmail_initial_search_stops_slow_stream_early_and_keeps_overall_time(monkeypatch, remaining, first_timeout):
    clock = [datetime(2026, 11, 29, 12, tzinfo=timezone.utc)]
    deadline = clock[0] + timedelta(seconds=remaining)
    failed_bytes = b': one\n\n: two\n\n'

    class TestClock:
        @staticmethod
        def now(_):
            return clock[0]

    class SlowSse(Response):
        def iter_content(self, chunk_size):
            yield b': one\n\n'
            clock[0] += timedelta(seconds=first_timeout)
            yield b': two\n\n'

    monkeypatch.setattr(google_mcp, 'datetime', TestClock)
    completion = envelope({'structuredContent': {'threads': []}}, request_id=2)
    session = ScriptedSession(SlowSse(b'', content_type='text/event-stream'), Response(completion))
    assert read_gmail(session, monkeypatch, approval=lambda _: pytest.fail('unexpected approval'),
                      deadline=deadline, budget=len(failed_bytes) + len(completion),
                      on_initial_search_retry=lambda: None) == ({'threads': []}, len(failed_bytes) + len(completion))
    first, second = [kwargs for _, kwargs in session.calls]
    assert first['timeout'] == first_timeout and second['timeout'] == min(20, remaining - first_timeout)


def test_gmail_initial_search_shares_budget_with_failed_stream_and_approval_rounds(monkeypatch):
    class BrokenSse(Response):
        def iter_content(self, chunk_size):
            yield from super().iter_content(chunk_size)
            raise requests.exceptions.ChunkedEncodingError()

    broken = b': partial heartbeat\n\n'
    challenge = envelope(approval_result(), request_id=2)
    complete = envelope({'structuredContent': {'threads': []}}, request_id=3)
    exact_budget = len(broken) + len(challenge) + len(complete)
    for budget in (exact_budget, exact_budget - 1):
        session = ScriptedSession(BrokenSse(broken, content_type='text/event-stream'),
                                  Response(challenge), Response(complete))
        if budget == exact_budget:
            assert read_gmail(session, monkeypatch, approval=lambda _: 'ALLOW_ONCE',
                              budget=budget, on_initial_search_retry=lambda: None) == ({'threads': []}, exact_budget)
        else:
            with pytest.raises(GoogleMcpError, match='bytes_budget'):
                read_gmail(session, monkeypatch, approval=lambda _: 'ALLOW_ONCE',
                          budget=budget, on_initial_search_retry=lambda: None)
        assert [kwargs['json']['id'] for _, kwargs in session.calls] == [1, 2, 3]


@pytest.mark.parametrize(('first', 'budget', 'reason'), [
    (Response(b'{}', status=429), 4096, 'unavailable'),
    (Response(b'{}', status=403), 4096, 'request_failed'),
    (Response(b'Malformed proxy response', status=503), 4096, 'unavailable'),
    (Response(b'{"jsonrpc":"2.0","id":1,"error":{"code":-32603}}'), 4096, 'unavailable'),
    (Response(b'not JSON'), 4096, 'response_invalid'),
    (Response(b'{}', status=503), 1, 'bytes_budget'),
    (Response(b'{}', status=503), 2, 'bytes_budget'),
])
def test_gmail_initial_search_refuses_nonretryable_failures(monkeypatch, first, budget, reason):
    session = ScriptedSession(first)
    with pytest.raises(GoogleMcpError, match=reason):
        read_gmail(session, monkeypatch, approval=lambda _: pytest.fail('unexpected approval'), budget=budget,
                   on_initial_search_retry=lambda: pytest.fail('unexpected retry'))
    assert len(session.calls) == 1


def test_gmail_initial_search_has_no_retry_after_an_approval_choice(monkeypatch):
    session = ScriptedSession(Response(envelope(approval_result())), Response(b'{}', status=503))
    with pytest.raises(GoogleMcpError, match='unavailable'):
        read_gmail(session, monkeypatch, approval=lambda _: 'ALLOW_ONCE',
                   on_initial_search_retry=lambda: pytest.fail('must not retry an approval replay'))
    assert len(session.calls) == 2


def test_gmail_initial_search_rechecks_authority_before_retrying(monkeypatch):
    session = ScriptedSession(Response(b'{}', status=503))

    def guard():
        if session.calls:
            raise PermissionError('revoked after initial page')

    with pytest.raises(PermissionError, match='revoked after initial page'):
        read_gmail(session, monkeypatch, approval=lambda _: pytest.fail('unexpected approval'), guard=guard,
                   on_initial_search_retry=lambda: pytest.fail('must not signal retry after revocation'))
    assert len(session.calls) == 1


@pytest.mark.parametrize(('product', 'tool', 'arguments', 'approval'), [
    ('gmail', 'search_threads', {'pageToken': 'unused'}, lambda _: 'ALLOW_ONCE'),
    ('gmail', 'search_threads', {}, None),
    ('gmail', 'get_message', {}, lambda _: 'ALLOW_ONCE'),
    ('gmail', 'send_message', {}, None),
    ('calendar', 'list_events', {}, None),
])
def test_initial_search_retry_is_opt_in_for_gmail_first_page_only(monkeypatch, product, tool, arguments, approval):
    monkeypatch.setattr(requests, 'Session', lambda: pytest.fail('unexpected network call'))
    with pytest.raises(GoogleMcpError, match='request_invalid'):
        GoogleMcpClient().call(product, tool, arguments, token='disposable', approval=approval,
             deadline=datetime.now(timezone.utc) + timedelta(seconds=8), max_bytes=4096,
             on_initial_search_retry=lambda: pytest.fail('unexpected retry'))
