"""Disposable private owner IPC. Only simulated Google clients and scripted decisions."""
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlencode
from urllib.request import build_opener, ProxyHandler

from alphonse.agent_v2.core.projects import ProjectStore
from alphonse.agent_v2.integrations.oauth import ClientConfig, OAuthService, SCOPES
from alphonse.agent_v2.integrations.calendar_edits import CalendarEditService
from test_oauth_lifecycle import FakeProvider
from test_owner_gmail import f
from test_owner_calendar import (GOAL, CALENDAR_ID, TITLE, WINDOW, PAGE, ScriptedProvider, Wire,
                                 calendar_worker, worker_status)
from test_calendar_mcp_edits import CalendarWire, EVENT_ID


class Script:
    supports_image_input = False

    def generate_json(self, request):
        result = self.current.generate_json(request)
        if '--baseline' not in sys.argv and len(self.current.requests) == 1:
            # Match the language metadata observed in the three live Spanish requests.
            value = dict(result.json_value, reply_language='es')
            return replace(result, json_value=value, raw_response=json.dumps(value))
        return result


class ReadOnly(CalendarWire):
    def call(self, product, tool, arguments, **kwargs):
        assert tool == 'get_event'
        return super().call(product, tool, arguments, **kwargs)


def session(root):
    fixture = f.__wrapped__(root)
    fixture.accounts.users.set_timezone('America/Mexico_City', 'owner')
    with closing(socket.socket()) as sock:
        sock.bind(('127.0.0.1', 0))
        callback = f'http://127.0.0.1:{sock.getsockname()[1]}/callback'
    config = ClientConfig('google', 'test-client', callback)
    fixture.service = OAuthService(fixture.accounts, [config], client_factory=FakeProvider)
    wire, edit, provider = Wire(PAGE), ReadOnly(), Script()
    service = CalendarEditService(fixture.accounts, lambda _: fixture.service, mcp=edit)
    actions = []

    def configure(runtime):
        # The unit helper uses an in-memory store accessible only on its main thread.
        runtime.project_checks.projects = ProjectStore(fixture.store.db_path)
        runtime.integration_management.calendar_edits = service

    with calendar_worker(fixture, root, wire, provider, socket=True,
                         configure_runtime=configure) as (daemon, _, history, client):
        daemon._optional_account_service = fixture.service

        def manage(action, **values):
            return client.request('optional_management', action=action, values=values)

        def ask(expected):
            before = len(wire.calls)
            provider.current = ScriptedProvider()
            mid = client.request('experimental_owner_ingress', prompt=GOAL)['message_id']
            status = worker_status(lambda: client.request('experimental_owner_status', message_id=mid)['status'])
            assert status == 'ready', status
            draft = client.request('experimental_owner_take_draft', message_id=mid)
            answer = draft['message']
            assert bool(draft.get('private_calendar')) == expected
            assert (TITLE in answer) == expected
            assert not any(k in answer for k in ['CANCELLED_EVENT_MARKER', 'PRIVATE_DESCRIPTION_MARKER'])
            calls = wire.calls[before:]
            assert len(calls) == int(expected)
            if expected:
                assert '09:15:00-06:00' in answer and calls[0][0] == 'list_events'
                if '--baseline' not in sys.argv:
                    assert 'Agenda del' in json.dumps(draft['private_a2ui'])
                    assert 'todo el día' in answer
                assert calls[0][1]['params']['calendarId'] == CALENDAR_ID
                params = calls[0][1]['params']
                assert (params['startTime'], params['endTime']) == (WINDOW['time_min'], WINDOW['time_max'])
            elif '--baseline' in sys.argv:
                assert 'grant' in answer.lower() or 'connect' in answer.lower(), answer
            else:
                assert 'No pude consultar' in answer and 'Manage access' in answer
            ack = client.request('experimental_owner_ack_draft', message_id=mid,
                                 acknowledgement_token=draft['acknowledgement_token'])
            assert ack['status'] == 'client_acknowledged'
            requests = provider.current.requests
            assert all(TITLE not in r.prompt for r in requests)
            assert all(TITLE not in event.content for event in history.list(owner_user_id='owner'))
            return dict(status=ack['status'], window=WINDOW, private=expected,
                        mcp=[tool for tool, _ in calls], scripted_calls=len(requests),
                        title_in_history=False, title_in_prompts=False, answer=answer)

        def handle(method, values):
            if method == 'desktop_conversation_history':
                assert values['user'] == 'owner'
                return client.request(method, **values)
            if method == 'optional_management':
                action, payload = values['action'], values.get('values', {})
                assert action in ('catalog', 'begin', 'save_grant', 'calendar_edit_cancel',
                                  'calendar_edit_reviews', 'calendar_edit_receipts'), action
                if action == 'begin':
                    assert payload['provider'] == 'google'
                    assert payload['capabilities'] in (['calendar_read'], ['calendar_write'])
                if action == 'save_grant':
                    assert payload['resources'] == [CALENDAR_ID] and payload['expires_at']
                reply = manage(action, **payload)
                if action == 'begin':
                    oauth = fixture.service.clients['google']
                    capability, = payload['capabilities']
                    assert set(oauth.scopes) == {'openid', SCOPES['google'][capability]}
                    actions.append(dict(action=action, operation=capability))
                if action == 'save_grant':
                    actions.append(dict(action=action, operation=payload['operations'][0]))
                return reply
            if method == 'consent':
                oauth = fixture.service.clients['google']
                assert values['url'] == 'https://provider.invalid/auth?' + urlencode({'state': oauth.state})
                url = callback + '?' + urlencode({'state': oauth.state, 'code': 'disposable-code'})
                with build_opener(ProxyHandler({})).open(url, timeout=3) as response:
                    assert response.status == 200
                    actions.append(dict(action='simulated_callback', http=response.status))
                return None
            if method == 'ask':
                return ask(values['authorized'])
            if method == 'deny_edit':
                grant, = [g for g in manage('catalog')['grants'] if g['operations'] == ['calendar_read']]
                try:
                    manage('calendar_edit_propose', connection_id=grant['connection_id'],
                           grant_id=grant['grant_id'], event_id=EVENT_ID, calendar_id=CALENDAR_ID,
                           fields={'location': 'Workshop B'})
                except RuntimeError as exc:
                    assert str(exc).startswith('PermissionError:'), str(exc)
                    assert not edit.calls and not manage('calendar_edit_reviews')['reviews']
                    return dict(denied=True, mcp_calls=0, reviews=0)
                raise AssertionError('read grant produced an editing proposal')
            if method == 'review':
                grants = manage('catalog')['grants']
                grant, = [g for g in grants if g['operations'] == ['calendar_write']]
                assert grant['resources'] == [CALENDAR_ID]
                proposal = manage('calendar_edit_propose', connection_id=grant['connection_id'],
                                  grant_id=grant['grant_id'], event_id=EVENT_ID,
                                  calendar_id=CALENDAR_ID, fields={'location': 'Workshop B'})
                review, = manage('calendar_edit_reviews')['reviews']
                assert proposal == review and not service.reviews(fixture.other)['reviews']
                assert [tool for tool, _ in edit.calls] == ['get_event']
                assert edit.event['location'] == 'Workshop A'
                return dict(before=review['before'], proposed=review['after'], other_owner_reviews=0,
                            writes=0)
            if method == 'revoke':
                grant, = [g for g in manage('catalog')['grants'] if g['operations'] == [values['operation']]]
                assert manage('revoke_grant', grant_id=grant['grant_id'], expected_revision=grant['revision'])['revoked']
                actions.append(dict(action='revoke_grant', operation=values['operation']))
                return True
            if method == 'summary':
                assert not manage('calendar_edit_reviews')['reviews']
                assert len(wire.calls) == len(edit.calls) == 1
                return dict(actions=actions, reads=[t for t, _ in wire.calls], proposals=[t for t, _ in edit.calls])
            raise ValueError('unsupported fixture action')

        for line in sys.stdin:
            command = json.loads(line)
            try:
                print(json.dumps({'result': handle(**command)}), flush=True)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                print(json.dumps({'error': type(exc).__name__}), flush=True)


if __name__ == '__main__':
    with TemporaryDirectory(prefix='calendar-dojo-') as root:
        session(Path(root))
