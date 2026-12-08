"""A bounded owner Settings check after a verified Home Assistant power change."""
from collections import Counter

from . import owner_mcp
from .owner_integration_inventory import INVENTORY_TOOL_ID
from .owner_tool_outcome import is_tool_outcome

POST_WRITE_CHECK = 'post_write_check'
ENABLED_INTEGRATIONS = 'enabled_integrations'


def verified_power_result(observation):
    if not isinstance(observation, dict) or set(observation) != {'status', 'verification'}:
        return False
    readback = observation['verification']
    return (observation['status'] == 'acknowledged' and isinstance(readback, dict)
            and readback.get('status') == 'observed' and readback.get('state') in {'on', 'off'}
            and readback['state'] == readback.get('expected'))


def write_followup(bindings):
    writes = [item for item in bindings.values() if item.get(POST_WRITE_CHECK) == ENABLED_INTEGRATIONS
              and item.get('tool_id') == owner_mcp.WRITE_TOOL
              and verified_power_result(item.get('mcp_observation'))]
    return writes[0] if len(writes) == 1 else None


def inventory_followup(bindings):
    return next((item for item in reversed(tuple(bindings.values()))
                 if item.get('tool_id') == INVENTORY_TOOL_ID), None)


def compound_write_reply(bindings):
    write = write_followup(bindings)
    inventory = inventory_followup(bindings)
    if write is None or inventory is None:
        return None
    if is_tool_outcome(inventory.get('tool_outcome')):
        settings = 'I couldn’t verify which integrations are enabled in Settings.'
    else:
        payload = inventory['inventory_observation']
        counts = Counter()
        for item in payload['integrations']:
            counts[item['provider']] += item['connection_count']
        if counts:
            summary = ', '.join(f'{provider} ({count})' for provider, count in sorted(counts.items()))
            settings = f'Enabled integrations in Settings: {summary}.'
        else:
            settings = 'No integrations were enabled in Settings.'
    return owner_mcp.write_response(write['mcp_observation']) + '\n\n' + settings
