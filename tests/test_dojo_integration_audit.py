"""Exercise the owner-verified integration audit on disposable Desktop IPC."""

import pytest

from alphonse.agent_v2.core.intelligence.simple_loop.owner_mcp import CONNECTION_TOOL, READ_TOOL
from alphonse.agent_v2.core.intelligence.simple_loop.owner_calendar import OWNER_CALENDAR_TOOL_ID
from alphonse.agent_v2.core.intelligence.simple_loop.owner_clock import OWNER_CLOCK_TOOL_ID
from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail import OWNER_GMAIL_TOOL_ID
from alphonse.agent_v2.core.intelligence.simple_loop.owner_integration_inventory import INVENTORY_TOOL_ID
from alphonse.agent_v2.core.intelligence.simple_loop.prerequisite import READ_NOT_DISPATCHED
from alphonse.agent_v2.evaluation.dojo_integration_audit import (
    FIXTURE_NAMES, MCP_DISCOVERY_NAME, MCP_DOWN_NAME, MCP_FIXTURE_NAME, MCP_READ_ARGS, run, scripted_router,
)


def test_dojo_reports_every_enabled_connection_after_provider_rejection():
    receipt = run(scripted_router(), timeout=20)

    assert receipt['ipc_status'] == 'ready', receipt
    assert receipt['delivery_error'] is None, receipt
    assert receipt['kind'] == 'answer'
    assert receipt['client_acknowledgement'] == 'client_acknowledged'
    assert receipt['report_persisted']
    assert receipt['checkpoint']['status'] == 'completed'
    assert receipt['checkpoint']['observations'] == [INVENTORY_TOOL_ID, OWNER_CALENDAR_TOOL_ID, OWNER_GMAIL_TOOL_ID]
    assert receipt['fake_calendar_calls'] == [{'tool': 'list_events', 'result': 'service_disabled'}]
    assert receipt['fake_gmail_calls'] == [{'path': 'labels/INBOX', 'params': {}, 'token_matches': True}]
    assert receipt['fake_oauth_calls'] == [] and receipt['credentials_unchanged']
    assert receipt['private_markers_absent']

    lines = receipt['answer'].splitlines()
    assert sum('3 enabled connections' in line for line in lines) == 1
    for name, expected in zip(FIXTURE_NAMES, ('green', 'red', 'yellow')):
        row, = (line for line in lines if name in line)
        assert expected in row.casefold(), row


def test_dojo_withholds_revoked_inbox_and_still_delivers_other_findings():
    receipt = run(scripted_router(), case='revoke_inbox_at_delivery',
                  history_pairs=16, checkpoint_count=4, timeout=15)

    assert receipt['client_acknowledgement'] == 'client_acknowledged', receipt
    assert receipt['report_persisted'] and receipt['private_markers_absent']
    assert receipt['checkpoint']['withheld_observations'] == [OWNER_GMAIL_TOOL_ID]
    assert len(receipt['fake_gmail_calls']) == len(receipt['fake_calendar_calls']) == 1
    lines = receipt['answer'].splitlines()
    assert sum('3 enabled connections' in line for line in lines) == 1
    gmail, = (line for line in lines if FIXTURE_NAMES[0] in line)
    calendar, = (line for line in lines if FIXTURE_NAMES[1] in line)
    sensors, = (line for line in lines if FIXTURE_NAMES[2] in line)
    assert 'Yellow' in gmail and 'Green' not in gmail
    assert 'Red' in calendar
    assert 'Yellow' in sensors


def test_dojo_accounts_for_connections_added_and_removed_before_pickup():
    receipt = run(scripted_router(), case='scope_changes_at_delivery',
                  history_pairs=16, checkpoint_count=4, timeout=15)

    assert receipt['client_acknowledgement'] == 'client_acknowledged', receipt
    assert receipt['report_persisted'] and receipt['private_markers_absent']
    lines = receipt['answer'].splitlines()
    assert sum('3 enabled connections' in line for line in lines) == 1
    assert '1 entered scope, 1 left scope' in receipt['answer']
    assert FIXTURE_NAMES[2] not in receipt['answer']
    for name, color in zip(receipt['fixture_enabled_connections'], ('Green', 'Red', 'Yellow')):
        row, = (line for line in lines if name in line)
        assert color in row
    assert len(receipt['fake_gmail_calls']) == len(receipt['fake_calendar_calls']) == 1


def test_dojo_inventory_survives_incidental_history_change_after_clock():
    receipt = run(scripted_router(clock_first=True), case='history_changes_after_inventory_choice',
                  history_pairs=16, checkpoint_count=4, timeout=15)

    assert receipt['client_acknowledgement'] == 'client_acknowledged', receipt
    assert receipt['report_persisted'] and receipt['private_markers_absent']
    assert receipt['incidental_history_removed_after_selection']
    assert receipt['checkpoint']['observations'] == [
        OWNER_CLOCK_TOOL_ID, INVENTORY_TOOL_ID, OWNER_CALENDAR_TOOL_ID, OWNER_GMAIL_TOOL_ID,
    ]
    decisions = receipt['decisions']
    assert decisions[1]['tool_id'] == INVENTORY_TOOL_ID and decisions[1]['incidental_history_visible']
    assert decisions[2]['tool_id'] == OWNER_CALENDAR_TOOL_ID and not decisions[2]['incidental_history_visible']
    lines = receipt['answer'].splitlines()
    assert sum('3 enabled connections' in line for line in lines) == 1
    for name, color in zip(FIXTURE_NAMES, ('Green', 'Red', 'Yellow')):
        row, = (line for line in lines if name in line)
        assert color in row



def test_dojo_delivers_verified_rows_when_the_owner_action_limit_is_reached():
    receipt = run(scripted_router(), case='action_limit', history_pairs=16, checkpoint_count=4, timeout=15)

    assert receipt['client_acknowledgement'] == 'client_acknowledged', receipt
    assert receipt['report_persisted'] and receipt['private_markers_absent']
    assert receipt['checkpoint']['audit_interruption'] == 'budget'
    assert receipt['checkpoint']['observations'] == [INVENTORY_TOOL_ID, OWNER_CALENDAR_TOOL_ID]
    assert receipt['fake_gmail_calls'] == []
    assert receipt['fake_calendar_calls'] == [{'tool': 'list_events', 'result': 'service_disabled'}]
    lines = receipt['answer'].splitlines()
    assert sum('3 enabled connections' in line for line in lines) == 1
    for name, color in zip(FIXTURE_NAMES, ('Yellow', 'Red', 'Yellow')):
        row, = (line for line in lines if name in line)
        assert color in row


def test_dojo_acknowledges_report_as_delivered_when_unrelated_scope_expands():
    receipt = run(scripted_router(), case='allow_scope_addition_after_pickup',
                  history_pairs=16, checkpoint_count=4, timeout=15)

    assert receipt['client_acknowledgement'] == 'client_acknowledged', receipt
    assert receipt['delivery_error'] is None and receipt['report_persisted']
    assert receipt['private_markers_absent'] and receipt['credentials_unchanged']
    assert receipt['fixture_enabled_connections'] == [*FIXTURE_NAMES, 'Garden weather station']
    assert len(receipt['fake_gmail_calls']) == len(receipt['fake_calendar_calls']) == 1
    lines = receipt['answer'].splitlines()
    assert sum('3 enabled connections' in line for line in lines) == 1
    assert 'Garden weather station' not in receipt['answer']
    for name, color in zip(FIXTURE_NAMES, ('Green', 'Red', 'Yellow')):
        row, = (line for line in lines if name in line)
        assert color in row


def test_dojo_reports_connectivity_when_an_approved_mcp_read_times_out():
    receipt = run(scripted_router(mcp_times_out=True), case='mcp_read_unavailable',
                  history_pairs=16, checkpoint_count=4, timeout=15)

    assert receipt['client_acknowledgement'] == 'client_acknowledged', receipt
    assert receipt['delivery_error'] is None and receipt['report_persisted']
    assert receipt['private_markers_absent'] and receipt['credentials_unchanged']
    assert receipt['checkpoint']['observations'] == [
        INVENTORY_TOOL_ID, OWNER_CALENDAR_TOOL_ID, READ_TOOL, CONNECTION_TOOL, OWNER_GMAIL_TOOL_ID,
    ]
    assert receipt['fake_mcp_calls'] == [{'operation': MCP_READ_ARGS['tool_name'], 'result': 'timeout'}]
    assert len(receipt['fake_gmail_calls']) == len(receipt['fake_calendar_calls']) == 1
    lines = receipt['answer'].splitlines()
    assert sum('4 enabled connections' in line for line in lines) == 1
    for name, color in zip((*FIXTURE_NAMES, MCP_FIXTURE_NAME), ('Green', 'Red', 'Yellow', 'Yellow')):
        row, = (line for line in lines if name in line)
        assert color in row
    assert 'responded and returned its tool catalog' in row
    assert 'attempted read could not be verified' in row


@pytest.mark.parametrize(('language', 'case'), (
    ('en', 'mcp_connection_mix'),
    ('en', 'mcp_connection_changed_before_dispatch'),
    ('en', 'mcp_connection_revoked_at_delivery'),
    ('es', 'mcp_connection_mix'),
))
def test_dojo_reports_each_saved_mcp_server_and_preserves_independent_evidence(language, case):
    receipt = run(scripted_router(mcp_connections=True, language=language), case=case, language=language,
                  history_pairs=16, checkpoint_count=4, timeout=20)

    assert receipt['client_acknowledgement'] == 'client_acknowledged', receipt
    assert receipt['delivery_error'] is None and receipt['report_persisted']
    assert receipt['private_markers_absent'] and receipt['credentials_unchanged']
    assert receipt['checkpoint']['audit_interruption'] is None
    before_dispatch = case == 'mcp_connection_changed_before_dispatch'
    before_delivery = case == 'mcp_connection_revoked_at_delivery'
    assert receipt['mcp_revision_changed_before_dispatch'] is before_dispatch
    stale_probe = {'tool': CONNECTION_TOOL, 'reason': READ_NOT_DISPATCHED}
    assert (stale_probe in receipt['checkpoint']['action_refusals']) is before_dispatch
    assert receipt['checkpoint']['observations'] == [
        INVENTORY_TOOL_ID, OWNER_CALENDAR_TOOL_ID, *([CONNECTION_TOOL] if not before_dispatch else []),
        CONNECTION_TOOL, READ_TOOL, OWNER_GMAIL_TOOL_ID,
    ]
    assert receipt['checkpoint']['withheld_observations'] == ([CONNECTION_TOOL] if before_delivery else [])
    assert receipt['fake_mcp_calls'] == [{'operation': MCP_READ_ARGS['tool_name'], 'result': 'complete'}]
    discovery = [MCP_DOWN_NAME] if not before_dispatch else []
    discovery.extend([MCP_DISCOVERY_NAME, MCP_FIXTURE_NAME])
    assert [entry['server'] for entry in receipt['fake_mcp_rpc'] if entry['method'] == 'server/discover'] == discovery
    assert len(receipt['fake_gmail_calls']) == len(receipt['fake_calendar_calls']) == 1

    rows = {name: next(line for line in receipt['answer'].splitlines() if line.startswith(f'- {name} ('))
            for name in (*FIXTURE_NAMES, MCP_DOWN_NAME, MCP_DISCOVERY_NAME, MCP_FIXTURE_NAME)}
    assert '6 enabled connections' in receipt['answer'] or '6 conexiones habilitadas' in receipt['answer']
    assert 'MCP connection' not in rows[MCP_FIXTURE_NAME] and 'Conexión MCP' not in rows[MCP_FIXTURE_NAME]
    if language == 'es':
        assert 'no pudo comunicarse' in rows[MCP_DOWN_NAME]
        assert 'respondió y devolvió su catálogo' in rows[MCP_DISCOVERY_NAME]
        assert 'No se verificó ninguna lectura' in rows[MCP_DISCOVERY_NAME]
        assert 'Verde. Lectura MCP.' in rows[MCP_FIXTURE_NAME]
        assert 'demás capacidades quedan sin verificar' in rows[MCP_FIXTURE_NAME]
    else:
        assert ('was not verified by discovery' if before_dispatch else 'could not reach') in rows[MCP_DOWN_NAME]
        assert ('was not verified by discovery' if before_delivery else 'responded and returned') in rows[MCP_DISCOVERY_NAME]
        assert 'No MCP capability read was verified' in rows[MCP_DISCOVERY_NAME]
        assert 'Green. MCP read.' in rows[MCP_FIXTURE_NAME]
        assert 'Other capabilities remain unverified' in rows[MCP_FIXTURE_NAME]
        assert ' — Red.' in rows[FIXTURE_NAMES[1]] and ' — Green.' in rows[FIXTURE_NAMES[0]]


def test_dojo_accounts_for_unattempted_mcp_connections_at_the_action_limit():
    receipt = run(scripted_router(mcp_connections=True), case='mcp_connection_action_limit',
                  history_pairs=16, checkpoint_count=4, timeout=20)

    assert receipt['client_acknowledgement'] == 'client_acknowledged', receipt
    assert receipt['report_persisted'] and receipt['private_markers_absent']
    assert receipt['checkpoint']['audit_interruption'] == 'budget'
    assert receipt['checkpoint']['observations'] == [INVENTORY_TOOL_ID, OWNER_CALENDAR_TOOL_ID, CONNECTION_TOOL]
    assert receipt['fake_mcp_rpc'] == [{'server': MCP_DOWN_NAME, 'method': 'server/discover'}]
    assert not receipt['fake_mcp_calls'] and not receipt['fake_gmail_calls']
    rows = receipt['answer'].splitlines()
    assert any(MCP_DOWN_NAME in row and 'could not reach' in row for row in rows)
    assert any(MCP_DISCOVERY_NAME in row and 'was not verified by discovery' in row for row in rows)
