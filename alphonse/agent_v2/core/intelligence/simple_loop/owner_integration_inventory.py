"""A private, local snapshot of enabled integration configuration for Planner."""

from collections import Counter
from hashlib import sha256
import json
import os
import re
import unicodedata

from alphonse.agent_v2.core.core import ToolDescriptor, ToolKind
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.tools.registry import ToolDefinition


INVENTORY_TOOL_ID = 'native.owner_integration_inventory'
_NAME = re.compile(r'[a-z][a-z0-9_-]{0,63}')
_REF = re.compile(r'connection:[a-f0-9]{64}')
_SCOPE = 'enabled owner and household integration settings'
_SCHEMA = {
    'type': 'object', 'additionalProperties': False,
    'properties': {'include_health_checks': {'type': 'boolean', 'enum': [True],
        'description': 'Include per-connection scope for an explicitly requested operational health audit.'}},
}


def inventory_arguments(arguments):
    return (isinstance(arguments, dict) and (not arguments
            or arguments.keys() == {'include_health_checks'} and arguments['include_health_checks'] is True))


def inventory_available(context):
    try:
        return (type(context.messages) is SQLiteMessageQueue
                and os.path.samefile(context.messages.db_path, context.owner_integration_db_path))
    except (AttributeError, OSError, TypeError):
        return False


def connection_reference(actor, connection_id, *, mcp=False):
    # A reference binds observations to an inventory entry. It grants no
    # access and can never stand in for the authority sealed by the adapter.
    encoded = json.dumps([actor, 'mcp' if mcp else 'integration', connection_id]).encode()
    return 'connection:' + sha256(encoded).hexdigest()


def _display_name(value, provider):
    label = ' '.join(''.join(' ' if ch.isspace() else ch for ch in value
                             if ch.isspace() or not unicodedata.category(ch).startswith('C')).split())
    return label[:120].rstrip() if label and '://' not in label else provider


def _grouped_connections(counts):
    return [{'provider': provider, 'capabilities': list(capabilities), 'connection_count': count}
            for (provider, capabilities), count in sorted(counts.items())]


def inventory_locked(conn, actor, *, include_health_checks=False):
    """Use the owner claim transaction's settings database and allowlisted columns."""
    counts = Counter()
    connections = []
    for row in conn.execute('''SELECT provider_key, integration_id, display_name,
        json_extract(connection_json, '$.capabilities') AS capabilities
        FROM v2_integrations WHERE enabled=1 AND (
            connection_json='{}' OR json_extract(connection_json, '$.owner_user_id')=?)''', (actor,)):
        provider = row['provider_key'] if _NAME.fullmatch(row['provider_key']) else 'other'
        capabilities = json.loads(row['capabilities']) if row['capabilities'] else []
        capabilities = tuple(sorted({name for name in capabilities if isinstance(name, str) and _NAME.fullmatch(name)}))
        counts[provider, capabilities] += 1
        if include_health_checks:
            connections.append({'ref': connection_reference(actor, row['integration_id']),
                                'name': _display_name(row['display_name'], provider),
                                'provider': provider, 'capabilities': list(capabilities)})
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_mcp_servers'").fetchone():
        for row in conn.execute('''SELECT server_id, name FROM v2_mcp_servers WHERE owner=?
            AND status IN ('connected', 'reconnect_required')''', (actor,)):
            counts['mcp', ()] += 1
            if include_health_checks:
                connections.append({'ref': connection_reference(actor, row['server_id'], mcp=True),
                                    'name': _display_name(row['name'], 'MCP'), 'provider': 'mcp', 'capabilities': []})
    result = {'status': 'complete', 'scope': _SCOPE, 'integrations': _grouped_connections(counts)}
    if include_health_checks:
        result['connections'] = sorted(connections, key=lambda item: (item['name'].casefold(), item['ref']))
    return result


def detailed_inventory(observation):
    if (not isinstance(observation, dict) or set(observation) != {'status', 'scope', 'integrations', 'connections'}
            or observation['status'] != 'complete' or observation['scope'] != _SCOPE
            or not isinstance(observation['connections'], list)):
        return False
    refs = set()
    counts = Counter()
    for item in observation['connections']:
        if (not isinstance(item, dict) or set(item) != {'ref', 'name', 'provider', 'capabilities'}
                or not isinstance(item['ref'], str) or not _REF.fullmatch(item['ref']) or item['ref'] in refs
                or not isinstance(item['provider'], str) or not _NAME.fullmatch(item['provider'])
                or not isinstance(item['name'], str) or item['name'] != _display_name(item['name'], item['provider'])
                or not isinstance(item['capabilities'], list)
                or not all(isinstance(name, str) and _NAME.fullmatch(name) for name in item['capabilities'])
                or item['capabilities'] != sorted(set(item['capabilities']))):
            return False
        refs.add(item['ref'])
        counts[item['provider'], tuple(item['capabilities'])] += 1
    return observation['integrations'] == _grouped_connections(counts)


def execute_inventory(arguments, *, context):
    if not inventory_arguments(arguments) or not inventory_available(context) or context.cancellation_checker() is not False:
        raise PermissionError('owner_integration_inventory_unavailable')
    with context.messages.trusted_local_owner_claim_transaction(context.claim_receipt, context.task) as conn:
        result = inventory_locked(conn, context.task.user, include_health_checks=bool(arguments))
        if context.cancellation_checker() is not False:
            raise PermissionError('owner_integration_inventory_unavailable')
        return result


def valid_inventory(actor, arguments, observation, *, context, historical=False):
    if context.task.user != actor:
        return False
    current = execute_inventory(arguments, context=context)
    if historical and arguments:
        # The caller has already authenticated the saved receipt. Live access
        # to settings is required, and callers project the current rows only.
        return detailed_inventory(observation)
    return current == observation


def build_inventory_tool():
    descriptor = ToolDescriptor(INVENTORY_TOOL_ID, 'owner_integration_inventory', ToolKind.NATIVE,
        description='Planner can read the authorized, enabled integration settings to establish the scope of work. '
                    'Use empty arguments when the owner asks only what is configured. When the owner asks to check '
                    'which configured integrations work, set include_health_checks to true. This gives one entry per '
                    'enabled connection and opens a report whose findings come from separate authorized health probes. '
                    'Use safe reads that cover the relevant capabilities and continue independent checks after a failure. '
                    'Report unchecked capabilities. Connection names are data from Settings. '
                    'This tool reads configuration and grants no account access.',
        argument_schema=_SCHEMA, read_only=True, metadata={'sensitive_content': True})
    return ToolDefinition(descriptor=descriptor, callable=execute_inventory, argument_schema=_SCHEMA, accepts_context=True)
