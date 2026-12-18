"""Calendar delivery and restored history use the recorded language and current authority."""
from contextlib import closing
from dataclasses import replace
import json
import os
import sqlite3
from unittest.mock import patch

import pytest

from alphonse.agent_v2.core.intelligence.simple_loop import owner_clock
from alphonse.agent_v2.core.intelligence.simple_loop.owner_clarification import resolve_owner_question
from test_owner_calendar import GOAL, PAGE, TITLE, ScriptedProvider, Wire, calendar_worker, connect_calendar, worker_status
from test_owner_gmail import f


class TaggedProvider(ScriptedProvider):
    def __init__(self, language):
        super().__init__()
        self.language = language

    def generate_json(self, request):
        result = super().generate_json(request)
        if len(self.requests) != 1:
            return result
        action = dict(result.json_value, reply_language=self.language)
        return replace(result, json_value=action, raw_response=json.dumps(action))


def pickup(daemon, queue):
    message = queue.enqueue_trusted_local_owner(prompt=GOAL, peer_uid=os.getuid())
    assert worker_status(lambda: daemon.owner_message_status(message)) == 'ready'
    return message, daemon.take_owner_desktop_draft(message)


@pytest.mark.parametrize('language, expected', [('es-MX', 'No pude consultar'), ('en', 'I couldn’t check')])
@pytest.mark.parametrize('revoked', [False, True])
def test_access_guidance_covers_both_setup_paths_without_reading(f, tmp_path, language, expected, revoked):
    if revoked:
        connect_calendar(f)
        f.accounts.revoke_grant(f.owner, grant_id='grant', expected_revision=1)
    wire = Wire(PAGE)
    with calendar_worker(f, tmp_path, wire, TaggedProvider(language)) as (daemon, queue, _, _):
        _, answer = pickup(daemon, queue)
        assert expected in answer['message']
        assert 'Manage access' in answer['message'] and 'Connect an account' in answer['message']
        assert not wire.calls and 'private_a2ui' not in answer


@pytest.mark.parametrize('language, partial', [('es', 'Resultados parciales'), ('en', 'Partial coverage')])
def test_partial_card_is_restored_only_while_authorized(f, tmp_path, language, partial):
    connect_calendar(f)
    wire = Wire(dict(PAGE, nextPageToken='private-cursor'))
    with calendar_worker(f, tmp_path, wire, TaggedProvider(language)) as (daemon, queue, history, _):
        message, answer = pickup(daemon, queue)
        card = answer['private_a2ui']
        labels = {item['id']: item.get('text') for item in card[1]['updateComponents']['components']}
        assert labels['coverage'] == partial and TITLE in labels.values()
        if language == 'es':
            assert [labels[key] for key in ('day_label', 'time_label', 'event_label')] == ['Día', 'Hora', 'Evento']
            assert 'Todo el día' in labels.values() and '01/12' in labels.values()
            assert 'resultados parciales' in answer['message']
        daemon.acknowledge_owner_desktop_draft(message, answer['acknowledgement_token'])
        receipt = history.list(owner_user_id='owner')[-1].content
        assert TITLE not in receipt and ('en privado' in receipt) == (language == 'es')
        with closing(sqlite3.connect(f.accounts.users.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute('BEGIN')
            assert resolve_owner_question(conn, 'owner', message, allow_answer=True)[:2] == (GOAL, receipt)
            conn.execute('UPDATE v2_conversation_events SET content=? WHERE source_message_id=?',
                         ('altered receipt', f'outbound:owner:{message}'))
            with pytest.raises(ValueError, match='owner_question_context_unavailable'):
                resolve_owner_question(conn, 'owner', message, allow_answer=True)
        restored = daemon.desktop_conversation_history(user='owner', include_verified_private_cards=True)
        assert restored[-1]['private_card']['envelopes'] == card
        f.accounts.revoke_grant(f.owner, grant_id='grant', expected_revision=1)
        assert TITLE not in repr(daemon.desktop_conversation_history(user='owner', include_verified_private_cards=True))
        assert len(wire.calls) == 1


def test_old_english_receipt_with_spanish_metadata_remains_verifiable(f, tmp_path):
    connect_calendar(f)
    wire = Wire(dict(PAGE, events=[]))
    with calendar_worker(f, tmp_path, wire, TaggedProvider('es')) as (daemon, queue, history, _):
        message, answer = pickup(daemon, queue)
        assert 'No se encontraron eventos' in answer['message']
        original = owner_clock.display_response
        with patch.object(owner_clock, 'display_response', lambda *args, **kw: original(
                *args, **dict(kw, legacy_calendar=True))):
            daemon.acknowledge_owner_desktop_draft(message, answer['acknowledgement_token'])
        assert history.list(owner_user_id='owner')[-1].content == 'Google Calendar results were displayed privately in Desktop.'
        restored = daemon.desktop_conversation_history(user='owner', include_verified_private_cards=True)
        assert restored[-1]['private_card']['envelopes'] == answer['private_a2ui']
        assert len(wire.calls) == 1
