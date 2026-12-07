"""A private, local snapshot of enabled integration configuration for Planner."""

from collections import Counter
import json
import os
import re

from alphonse.agent_v2.core.core import ToolDescriptor, ToolKind
from alphonse.agent_v2.core.messages.sqlite_queue import SQLiteMessageQueue
from alphonse.agent_v2.core.tools.registry import ToolDefinition


INVENTORY_TOOL_ID = 'native.owner_integration_inventory'
_NAME = re.compile(r'[a-z][a-z0-9_-]{0,63}')
_SCHEMA = {'type': 'object', 'additionalProperties': False, 'properties': {}}


def inventory_available(context):
    try:
        return (type(context.messages) is SQLiteMessageQueue
                and os.path.samefile(context.messages.db_path, context.owner_integration_db_path))
    except (AttributeError, OSError, TypeError):
        return False


def inventory_locked(conn, actor):
    """Use the owner claim transaction's settings database and allowlisted columns."""
    counts = Counter()
    for row in conn.execute('''SELECT provider_key, json_extract(connection_json, '$.capabilities') AS capabilities
        FROM v2_integrations WHERE enabled=1 AND (
            connection_json='{}' OR json_extract(connection_json, '$.owner_user_id')=?)''', (actor,)):
        provider = row['provider_key'] if _NAME.fullmatch(row['provider_key']) else 'other'
        capabilities = json.loads(row['capabilities']) if row['capabilities'] else []
        counts[provider, tuple(sorted({name for name in capabilities if isinstance(name, str) and _NAME.fullmatch(name)}))] += 1
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_mcp_servers'").fetchone():
        count, = conn.execute("SELECT count(*) FROM v2_mcp_servers WHERE owner=? AND status IN ('connected', 'reconnect_required')",
                              (actor,)).fetchone()
        if count:
            counts['mcp', ()] += count
    return {'status': 'complete', 'scope': 'enabled owner and household integration settings',
            'integrations': [{'provider': provider, 'capabilities': list(capabilities), 'connection_count': count}
                             for (provider, capabilities), count in sorted(counts.items())]}


def execute_inventory(arguments, *, context):
    if arguments != {} or not inventory_available(context) or context.cancellation_checker() is not False:
        raise PermissionError('owner_integration_inventory_unavailable')
    with context.messages.trusted_local_owner_claim_transaction(context.claim_receipt, context.task) as conn:
        result = inventory_locked(conn, context.task.user)
        if context.cancellation_checker() is not False:
            raise PermissionError('owner_integration_inventory_unavailable')
        return result


def valid_inventory(actor, arguments, observation, *, context):
    return context.task.user == actor and execute_inventory(arguments, context=context) == observation


def build_inventory_tool():
    descriptor = ToolDescriptor(INVENTORY_TOOL_ID, 'owner_integration_inventory', ToolKind.NATIVE,
        description='Planner can read the authorized, enabled integration settings to establish the scope of work. '
                    'Use this when a request depends on which integrations are configured. The snapshot groups '
                    'connections by provider and configured capability. It does not probe their health or grant '
                    'access to accounts. Use separately available tools to gather evidence for each relevant check.',
        argument_schema=_SCHEMA, read_only=True, metadata={'sensitive_content': True})
    return ToolDefinition(descriptor=descriptor, callable=execute_inventory, argument_schema=_SCHEMA, accepts_context=True)
