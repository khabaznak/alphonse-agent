"""Read-only Phase 3 owner views with real disposable SQLite and no online services."""
from contextlib import closing
from datetime import datetime, timezone
import os
from types import SimpleNamespace

import pytest

from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.io.outbox import SQLiteOutboundStore
from alphonse.agent_v2.core.questions import SQLiteQuestionStore
from alphonse.agent_v2.runtime import build_runtime_host
from alphonse.agent_v2.daemon import V2Daemon
from alphonse.agent_v2.desktop_owner_views import owner_view
from alphonse.agent_v2.desktop_views import read_connection
from alphonse.agent_v2.owner_composer_drafts import OwnerComposerDrafts
from alphonse.agent_v2.users import V2UserStore
from test_dojo_evidence_scoped_recovery import run_fixture
from test_dojo_desktop_views import notice, snapshot, watch
from test_owner_followups import held
from test_owner_steering import reserved, send


def service(queue):
    db = queue.db_path
    runtime = build_runtime_host(user_store=V2UserStore(db), messages=queue,
        question_store=SQLiteQuestionStore(db), conversation_store=SQLiteConversationStore(db),
        outbox=SQLiteOutboundStore(db), experimental_owner_read=True, owner_selected_draft_sink=lambda *_: None)
    return V2Daemon(runtime, daemon_id='fixture', experimental_owner_only=True)


def project(daemon, owner, name='owner_work'):
    with closing(read_connection(daemon.runtime.queue.db_path)) as conn, conn:
        conn.execute('BEGIN')
        observed = owner_view(daemon, conn, owner, name, monitor=True)
        snapshot = owner_view(daemon, conn, owner, name, monitor=False)
        assert observed[0] == snapshot[0]
        assert conn.in_transaction and conn.total_changes == 0
        return snapshot


def test_empty_does_not_install_tables_or_resolve_a_receipt(held):
    queue, owner, active, _ = held
    daemon = service(queue)
    empty = dict(drafts=[], followups=[], steering=[])
    assert project(daemon, owner.user_id) == (empty, None)
    assert project(daemon, owner.user_id, 'questions') == ({'questions': []}, None)
    with queue._connect() as conn:
        names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert not names.intersection({'v2_owner_steering', 'v2_owner_composer_drafts', 'v2_owner_held_followups'})
    drafts = OwnerComposerDrafts(queue, owner.user_id, os.getuid())
    key = '7' * 32
    drafts.save(key, active, 'Add the blue note')
    result, next_check = project(daemon, owner.user_id)
    assert next_check is None and result['drafts'][0]['resolution'] == 'unresolved'
    with pytest.raises(ValueError, match='owner_draft_unresolved'):
        drafts.delete_draft(key)
    assert drafts.add(active, 'Add the blue note', key)['status'] == 'queued'
    data, next_check = project(daemon, owner.user_id)
    assert next_check > datetime.now(timezone.utc)
    assert data['drafts'][0]['resolution'] == 'submitted'
    assert [item['status'] for item in data['followups']] == ['queued']
    with queue._connect() as conn:
        assert conn.execute('SELECT resolution FROM v2_owner_composer_drafts').fetchone()[0] == 'unresolved'
        assert conn.execute('SELECT count(*) FROM v2_inbound_messages').fetchone()[0] == 1
    assert drafts.delete_draft(key)['status'] == 'deleted'
    assert project(daemon, owner.user_id)[0]['drafts'] == []


def test_steering_uses_only_the_current_claim_and_verified_draft(reserved, monkeypatch):
    queue, owner, active, atomic = reserved
    daemon = service(queue)
    monkeypatch.setattr(daemon, 'owner_message_status', lambda *_: pytest.fail('status command on a passive view'))
    atomic.reserve(expected_version=atomic.version, reservation_id='model-view', kind='model',
                   amounts={'actions': 0, 'model_calls': 1, 'input_tokens': 100, 'output_tokens': 50}, now_ms=101)
    key = 'a' * 32
    drafts = OwnerComposerDrafts(queue, owner.user_id, os.getuid())
    drafts.save(key, active, 'Use the blue note')
    assert send(reserved)['status'] == 'accepted'
    data, next_check = project(daemon, owner.user_id)
    assert next_check and data['drafts'][0]['resolution'] == 'submitted'
    assert data['steering'][0]['request_status'] == 'pending'
    assert data['steering'][0]['status'] == 'accepted'
    assert not any(field in str(data) for field in ('claim_digest', 'content_digest', 'reservation_id', 'peer_uid'))
    with daemon._owner_status_lock:
        daemon._owner_statuses[active] = 'failed'
    assert project(daemon, owner.user_id)[0]['steering'][0]['status'] == 'needs_attention'
    with queue._connect() as conn:
        conn.execute("UPDATE v2_owner_steering SET content_digest='mismatch'")
    data, _ = project(daemon, owner.user_id)
    assert data['drafts'][0]['resolution'] == 'unresolved' and not data['steering'][0]['prompt']
    with pytest.raises(ValueError, match='owner_draft_unresolved'):
        drafts.delete_draft(key)


@pytest.mark.parametrize('name', ['questions', 'owner_work'])
def test_deny_scope_or_inactive_owner(held, name):
    queue, owner, _, _ = held
    daemon = service(queue)
    with pytest.raises(PermissionError):
        project(daemon, 'other', name)
    daemon.experimental_owner_only = False
    with pytest.raises(PermissionError):
        project(daemon, owner.user_id, name)
    daemon.experimental_owner_only = True
    with queue._connect() as conn:
        conn.execute('UPDATE v2_users SET is_active=0 WHERE user_id=?', (owner.user_id,))
    with pytest.raises(PermissionError):
        project(daemon, owner.user_id, name)


def test_submitted_drafts_never_consume_all_capacity_between_watched_reads(held):
    queue, owner, active, _ = held
    daemon = service(queue)
    drafts = OwnerComposerDrafts(queue, owner.user_id, os.getuid())
    for index in range(100):
        drafts.save(f'{index:032x}', active, 'Blue note')
    drafts.add(active, 'Blue note', '0' * 32)
    assert project(daemon, owner.user_id)[0]['drafts'][0]['resolution'] == 'submitted'
    assert drafts.save('e' * 32, active, 'Another note')['status'] == 'saved'


def test_only_confirmed_actionable_question_before_dismissal(tmp_path, monkeypatch):
    question = 'Which date and time should I use for the pantry stock check?'

    def inspect(client, daemon, owner, message, raw):
        family = SimpleNamespace(client=client, path=str(client.socket_path) + '.watch', owner=owner)
        before, deadline = project(daemon, owner, 'questions')
        assert before == client.request('experimental_owner_questions')
        assert before['questions'] == [{'message_id': message, 'question': question, 'waiting_for_reply': True}]
        assert deadline is None
        with watch(family, 'questions', {}) as stream:
            initial = notice(stream, 'ready')
            assert snapshot(family, initial, 'questions', {}) == before
            assert client.request('experimental_owner_dismiss_question', message_id=message)['status'] == 'dismissed'
            changed = notice(stream, 'changed')
            assert changed['revision'] == initial['revision'] + 1
            assert snapshot(family, changed, 'questions', {}) == {'questions': []}
        assert project(daemon, owner, 'questions')[0]['questions'] == []
        with pytest.raises(RuntimeError, match='owner_question_context_unavailable'):
            client.request('experimental_owner_ingress', prompt='Morning.', reply_to_message_id=message)

    run_fixture(tmp_path, monkeypatch, goal='Schedule a one-time check of the fictional pantry card B-271.',
                plan=[{'kind': 'question', 'tool_id': None, 'arguments': None, 'text': question}, {'supported': True}],
                inspect=inspect)
