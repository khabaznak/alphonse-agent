"""Exercise the owner-verified integration audit on disposable Desktop IPC."""

from alphonse.agent_v2.core.intelligence.simple_loop.owner_mcp import READ_TOOL
from alphonse.agent_v2.core.intelligence.simple_loop.owner_calendar import OWNER_CALENDAR_TOOL_ID
from alphonse.agent_v2.core.intelligence.simple_loop.owner_clock import OWNER_CLOCK_TOOL_ID
from alphonse.agent_v2.core.intelligence.simple_loop.owner_gmail import OWNER_GMAIL_TOOL_ID
from alphonse.agent_v2.core.intelligence.simple_loop.owner_integration_inventory import INVENTORY_TOOL_ID
from alphonse.agent_v2.evaluation.dojo_integration_audit import (
    FIXTURE_NAMES, MCP_FIXTURE_NAME, MCP_READ_ARGS, run, scripted_router,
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


def test_dojo_delivers_other_findings_after_an_approved_mcp_read_times_out():
    receipt = run(scripted_router(mcp_times_out=True), case='mcp_read_unavailable',
                  history_pairs=16, checkpoint_count=4, timeout=15)

    assert receipt['client_acknowledgement'] == 'client_acknowledged', receipt
    assert receipt['delivery_error'] is None and receipt['report_persisted']
    assert receipt['private_markers_absent'] and receipt['credentials_unchanged']
    assert receipt['checkpoint']['observations'] == [
        INVENTORY_TOOL_ID, OWNER_CALENDAR_TOOL_ID, READ_TOOL, OWNER_GMAIL_TOOL_ID,
    ]
    assert receipt['fake_mcp_calls'] == [{'operation': MCP_READ_ARGS['tool_name'], 'result': 'timeout'}]
    assert len(receipt['fake_gmail_calls']) == len(receipt['fake_calendar_calls']) == 1
    lines = receipt['answer'].splitlines()
    assert sum('4 enabled connections' in line for line in lines) == 1
    for name, color in zip((*FIXTURE_NAMES, MCP_FIXTURE_NAME), ('Green', 'Red', 'Yellow', 'Yellow')):
        row, = (line for line in lines if name in line)
        assert color in row
