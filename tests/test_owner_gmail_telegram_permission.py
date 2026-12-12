from itertools import count
from types import SimpleNamespace
import os

import pytest

from alphonse.agent_v2.conversations import SQLiteConversationStore
from alphonse.agent_v2.core.intelligence.simple_loop.owner_telegram_ingress import enqueue_telegram_owner
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail_telegram_permission import (
    telegram_gmail_delivery_allowed_locked,
)
from alphonse.agent_v2.core.projects import ProjectStore
from alphonse.agent_v2.integration_management import IntegrationManagement
from alphonse.agent_v2.ipc import PROTOCOL_VERSION, V2DaemonServer
from alphonse.agent_v2.project_checks import ProjectCheckService
from alphonse.agent_v2.skill_bindings import SkillBindings
from alphonse.agent_v2.skills import SkillStore
from test_owner_gmail import f
from test_owner_gmail_search_conversation import seed_mail


def test_desktop_opt_in_is_bound_to_exact_link_and_grant_revision(f, tmp_path):
    seed_mail(f)
    users = f.accounts.users
    skills = SkillStore(tmp_path / 'skills')
    policies = ProjectCheckService(ProjectStore(tmp_path / 'projects.sqlite'), SkillBindings(f.store, users, skills))
    runtime = SimpleNamespace(project_checks=policies, user_store=users, skill_store=skills, integration_store=f.store)
    runtime.integration_management = management = IntegrationManagement(runtime, oauth=f.service)
    daemon = SimpleNamespace(runtime=runtime, experimental_owner_only=True, optional_accounts=lambda _: f.service)
    server = V2DaemonServer(daemon)
    peer = SimpleNamespace(getpeereid=lambda: (os.getuid(), 0))

    def request(action, values=None, *, request_peer=peer):
        return server._optional_management(request_peer, {'version': PROTOCOL_VERSION,
            'params': {'action': action, 'values': values or {}}})

    catalog = request('catalog')
    assert catalog['gmail_telegram_delivery_target'] is None
    assert catalog['grants'][0]['telegram_delivery_enabled'] is False

    f.store.upsert(integration_id='tg', provider_key='telegram', display_name='Telegram', enabled=True)
    address = users.bind_address(user_id='owner', integration_id='tg', provider_key='telegram', provider_user_id='123')
    queue = SQLiteMessageQueue(f.store.db_path, experimental_claim_fencing=True)
    SQLiteConversationStore(f.store.db_path)
    update_ids = count(1)

    def ingress(provider_user_id=123):
        update = next(update_ids)
        message_id = enqueue_telegram_owner(queue, integration_id='tg', update={'update_id': update,
            'message': {'message_id': update, 'text': 'Find the lesson notice.', 'from': {'id': provider_user_id},
                        'chat': {'id': provider_user_id, 'type': 'private'}}})
        return {'message_id': message_id, 'owner_id': 'owner', 'integration_id': 'tg',
                'provider_user_id': str(provider_user_id), 'chat_id': str(provider_user_id)}

    def allowed(origin, revision=1, **scope):
        with f.store._connect() as conn:
            return telegram_gmail_delivery_allowed_locked(conn, {**origin, **scope}, 'content', revision)

    def desktop_grant():
        with f.store._connect() as conn:
            return tuple(conn.execute('SELECT revision, definition FROM v2_account_grants WHERE grant_id=?',
                                      ('content',)).fetchone())

    before = desktop_grant()
    old = ingress()
    assert allowed(old) is False
    target = request('catalog')['gmail_telegram_delivery_target']
    assert target is not None
    update = dict(grant_id='content', expected_revision=1, expected_delivery_revision=0, target=target)
    with pytest.raises(PermissionError, match='requires_desktop'):
        management.request(f.owner, 'set_gmail_telegram_delivery', update, channel='task:fixture')
    with pytest.raises(PermissionError):
        request('set_gmail_telegram_delivery', update, request_peer=SimpleNamespace(getpeereid=lambda: (os.getuid() + 1, 0)))
    with pytest.raises(PermissionError, match='target_changed'):
        request('set_gmail_telegram_delivery', {**update, 'target': '0' * 64})

    enabled = request('set_gmail_telegram_delivery', update)
    assert enabled['telegram_delivery_enabled'] is True and enabled['telegram_delivery_revision'] == 1
    assert enabled['revision'] == 1 and desktop_grant() == before
    assert 'target' not in enabled
    catalog = request('catalog')
    assert catalog['grants'][0]['telegram_delivery_enabled'] is True
    assert catalog['grants'][0]['telegram_delivery_revision'] == 1
    assert 'target' not in catalog['grants'][0]
    assert 'gmail_telegram_delivery_target' not in management.catalog(f.owner)
    current = ingress()
    assert allowed(old) is False and allowed(current) is True
    assert allowed(current, 2) is False
    assert allowed(current, chat_id='456') is False and allowed(current, owner_id='other') is False
    with pytest.raises(ValueError, match='revision_conflict'):
        request('set_gmail_telegram_delivery', update)

    disabled = request('set_gmail_telegram_delivery', {**update, 'expected_delivery_revision': 1, 'target': None})
    assert disabled['telegram_delivery_enabled'] is False and disabled['telegram_delivery_revision'] == 2
    assert desktop_grant() == before and allowed(current) is False
    request('set_gmail_telegram_delivery', {**update, 'expected_delivery_revision': 2})
    latest = ingress()
    assert allowed(current) is False and allowed(latest) is True

    users.remove_address(address.address_id)
    users.bind_address(user_id='owner', integration_id='tg', provider_key='telegram', provider_user_id='456')
    remapped = request('catalog')
    assert remapped['gmail_telegram_delivery_target'] != target
    assert remapped['grants'][0]['telegram_delivery_enabled'] is False
    new_chat = ingress(456)
    assert allowed(latest) is False and allowed(new_chat) is False
    with pytest.raises(PermissionError, match='target_changed'):
        request('set_gmail_telegram_delivery', {**update, 'expected_delivery_revision': 3})
    request('set_gmail_telegram_delivery', {**update, 'expected_delivery_revision': 3,
        'target': remapped['gmail_telegram_delivery_target']})
    assert allowed(new_chat) is False and allowed(ingress(456)) is True
    assert desktop_grant() == before
