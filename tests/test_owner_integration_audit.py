"""Verify per-connection coverage without provider or filesystem effects."""

import json

from alphonse.agent_v2.core.intelligence.simple_loop import owner_mcp
from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail import (
    OWNER_GMAIL_TOOL_ID, OwnerGmailService,
)
from alphonse.agent_v2.core.intelligence.simple_loop.owner_integration_audit import (
    audit_probe_candidates, audit_probe_projection, render_inventory_audit,
)
from alphonse.agent_v2.core.intelligence.simple_loop.owner_integration_inventory import (
    detailed_inventory, inventory_arguments, inventory_locked,
)
from alphonse.agent_v2.integrations.mcp_management import McpManagement
from test_gmail_adapter import Wire
from test_gmail_unread import grant
from test_oauth_lifecycle import connect
from test_owner_gmail import f  # noqa: F401


def test_audit_keeps_same_named_connections_separate_and_rechecks_live_scope(f):
    connect(f, connection='gmail-private-id')
    grant(f, 'gmail-private-id', 'grant')
    name = f.store.get('gmail-private-id').display_name
    f.accounts.create_connection(f.owner, connection_id='another-private-id', provider_key='google',
                                 provider_subject='another-subject', display_name=name)
    f.accounts.save_connection(f.owner, connection_id='another-private-id', expected_revision=1,
                               provider_subject='another-subject', capabilities=['mail_read'],
                               granted_scopes=[], status='reauth_required', health_code='consent_required')
    f.accounts.create_connection(f.other, connection_id='foreign-private-id', provider_key='google',
                                 provider_subject='foreign-subject', display_name='Foreign mailbox')
    f.store.upsert(integration_id='old', provider_key='telegram', display_name='Old alerts', enabled=True,
                   config={'endpoint': 'https://endpoint-canary.invalid'}, secrets={'token': 'private-token-canary'})
    f.store.upsert(integration_id='disabled', provider_key='discord', display_name='Disabled alerts')
    with f.store._connect() as conn:
        saved = inventory_locked(conn, 'owner', include_health_checks=True)
        legacy = inventory_locked(conn, 'owner')
    assert detailed_inventory(saved)
    assert audit_probe_candidates(saved) == {OWNER_GMAIL_TOOL_ID}
    assert legacy == {key: value for key, value in saved.items() if key != 'connections'}
    assert len({item['ref'] for item in saved['connections']}) == 3
    for canary in ('private-id', 'Foreign mailbox', 'Disabled alerts', 'private-token', 'endpoint-canary'):
        assert canary not in str(saved)

    wire = Wire({'id': 'INBOX', 'messagesUnread': 7391})
    service = OwnerGmailService(f.accounts, lambda _: f.service, transport=wire)
    receipt = service.observe('owner', guard=lambda: None)
    assert receipt['authority']['connection_id'] == 'gmail-private-id'
    assert audit_probe_projection(OWNER_GMAIL_TOOL_ID, receipt) == {'status': 'complete', 'disposition': 'verified'}
    observations = [(OWNER_GMAIL_TOOL_ID, {}, receipt)]

    f.store.set_enabled('old', False)
    f.store.upsert(integration_id='new', provider_key='telegram', display_name='New alerts', enabled=True)
    with f.store._connect() as conn:
        report = render_inventory_audit(conn, 'owner', saved, observations)
    assert report.startswith('Integration audit — 3 enabled connections')
    assert '1 entered scope, 1 left scope' in report
    gmail_rows = [line for line in report.splitlines() if line.startswith(f'- {name} #')]
    assert len(gmail_rows) == 2
    assert sum(' — Green.' in line for line in gmail_rows) == 1
    assert sum(' — Yellow.' in line for line in gmail_rows) == 1
    assert '- New alerts (telegram) — Yellow.' in report
    assert 'Old alerts' not in report and '7391' not in report

    f.accounts.revoke_grant(f.owner, grant_id='grant', expected_revision=1)
    with f.store._connect() as conn:
        report = render_inventory_audit(conn, 'owner', saved, observations, language='es-MX')
    assert report.startswith('Auditoría de integraciones — 3 conexiones habilitadas')
    assert report.count(' — Amarillo.') == 3


def test_inventory_detail_requires_an_explicit_health_request_option():
    assert inventory_arguments({})
    assert inventory_arguments({'include_health_checks': True})
    assert not inventory_arguments({'include_health_checks': 1})
    assert not inventory_arguments({'include_health_checks': False})
    assert not inventory_arguments({'include_health_checks': True, 'actor': 'somebody-else'})


def test_mcp_read_evidence_is_content_free_and_bound_to_the_live_grant(f):
    service = McpManagement(f.store, f.accounts.users)
    server_id = 'e' * 32
    tools = [{'name': 'get_status', 'read_only': True, 'input_schema': {'type': 'object'}}]
    with service._connection() as conn:
        conn.execute("""INSERT INTO v2_mcp_servers
            (server_id, owner, endpoint, name, auth, status, revision, tools_json, enabled_json,
             credential_ref, credential_generation)
            VALUES (?, 'owner', 'https://endpoint-canary.invalid', 'Workshop', 'none', 'connected',
                    1, ?, '["get_status"]', '', 0)""", (server_id, json.dumps(tools)))
    arguments = {'server_id': server_id, 'revision': 1, 'tool_name': 'get_status', 'arguments': {}}
    observations = [(owner_mcp.READ_TOOL, arguments, {'status': 'complete', 'text': ['MCP contents canary']})]
    with service._connection() as conn:
        conn.execute('BEGIN')
        saved = inventory_locked(conn, 'owner', include_health_checks=True)
        report = render_inventory_audit(conn, 'owner', saved, observations, mcp_service=service)
    assert audit_probe_candidates(saved) == {owner_mcp.READ_TOOL}
    assert 'Workshop (mcp) — Green. MCP read.' in report
    assert 'MCP contents canary' not in report and 'endpoint-canary' not in report

    with service._connection() as conn:
        conn.execute("UPDATE v2_mcp_servers SET enabled_json='[]', revision=2 WHERE server_id=?", (server_id,))
        report = render_inventory_audit(conn, 'owner', saved, observations, mcp_service=service, interruption='budget')
    assert 'Workshop (mcp) — Yellow.' in report and 'Green' not in report
    assert 'reached its work limit' in report
