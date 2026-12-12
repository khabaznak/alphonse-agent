"""Retain possible MCP effects independently of a turn's delivery lifecycle."""

import json
from hashlib import sha256

from alphonse.agent_v2.integrations.mcp_management import McpManagement

from . import owner_mcp
from .owner_atomic_checkpoint import _decision_digest, observation_digest
from .owner_tool_outcome import is_tool_outcome
from .single_loop_checkpoint import CheckpointConflict


class UnreconciledMcpEffect(PermissionError):
    """The current proposal was refused before its mutation could dispatch."""


_TABLE = 'v2_owner_mcp_effect_fences'


def _exists(conn, table=_TABLE):
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone() is not None


def _install(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS v2_owner_mcp_effect_fences (
        reservation_id TEXT PRIMARY KEY,
        owner_id TEXT NOT NULL REFERENCES v2_users(user_id) ON DELETE CASCADE,
        server_id TEXT NOT NULL,
        endpoint_sha256 TEXT NOT NULL,
        message_id TEXT NOT NULL,
        arguments_sha256 TEXT NOT NULL,
        power_selector TEXT,
        resolution TEXT CHECK(resolution IN ('acknowledged','on','off')),
        reconciled_by TEXT
    ) STRICT""")
    conn.execute("""CREATE INDEX IF NOT EXISTS idx_owner_mcp_unresolved_effect
        ON v2_owner_mcp_effect_fences(owner_id, server_id, endpoint_sha256) WHERE resolution IS NULL""")
    conn.execute("""CREATE INDEX IF NOT EXISTS idx_owner_mcp_reconciled_effect
        ON v2_owner_mcp_effect_fences(reconciled_by) WHERE reconciled_by IS NOT NULL""")


def _power_selector(arguments):
    target = (owner_mcp.power_target(arguments['arguments'])
              if owner_mcp.expected_power_state(arguments['tool_name']) else None)
    return json.dumps((target[0], target[1], sorted(target[2]))) if target is not None else None


def _legacy_effect_arguments(binding, actor):
    arguments = binding.get('arguments')
    if (binding.get('actor') != actor or binding.get('tool_id') != owner_mcp.WRITE_TOOL
            or not owner_mcp._valid_argument_keys(arguments)
            or not isinstance(arguments['tool_name'], str) or owner_mcp.is_live_context(arguments['tool_name'])):
        return None
    outcome = binding.get('tool_outcome')
    if is_tool_outcome(outcome):
        if outcome['status'] == 'unconfirmed' and observation_digest(outcome) == binding.get('observation_sha256'):
            return arguments
        return None
    observation = binding.get('mcp_observation')
    if (owner_mcp.valid_tool_result(owner_mcp.WRITE_TOOL, observation, arguments=arguments)
            and observation_digest(observation) == binding.get('observation_sha256')
            and (observation.get('verification') or {}).get('status') != 'observed'
            and (observation['status'] == 'unconfirmed' or owner_mcp.expected_power_state(arguments['tool_name']))):
        return arguments
    return None


def _import_legacy_effect(conn, actor, task_id, reservation_id, arguments):
    server_id = arguments['server_id']
    endpoint = conn.execute('SELECT endpoint FROM v2_mcp_servers WHERE owner=? AND server_id=?',
                            (actor, server_id)).fetchone()
    if endpoint is not None:
        conn.execute("""INSERT INTO v2_owner_mcp_effect_fences
            (reservation_id, owner_id, server_id, endpoint_sha256, message_id, arguments_sha256, power_selector)
            VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(reservation_id) DO NOTHING""",
            (reservation_id, actor, server_id, sha256(endpoint['endpoint'].encode()).hexdigest(),
             task_id, _decision_digest(arguments), _power_selector(arguments)))


def migrate_legacy_effects(conn, actor):
    """Inspect unmatched checkpoints, including turns whose delivery is still changing."""
    from .owner_mcp_legacy_evidence import legacy_effect_evidence

    if not _exists(conn):
        _install(conn)
    if not _exists(conn, 'v2_trusted_owner_ingress'):
        return
    conn.execute("""CREATE INDEX IF NOT EXISTS idx_owner_mcp_effect_message
        ON v2_owner_mcp_effect_fences(owner_id, message_id)""")
    candidates = conn.execute("""SELECT c.task_id,c.owner_id,c.status,c.version,c.task_state_json
        FROM v2_task_checkpoints c JOIN v2_trusted_owner_ingress o
            ON o.message_id=c.task_id AND o.owner_id=c.owner_id
        WHERE c.owner_id=? AND c.task_state_json LIKE '%"native.owner_mcp_write"%'
        AND (c.task_state_json LIKE '%"unconfirmed"%' OR c.task_state_json LIKE '%"verification"%'
             OR c.task_state_json LIKE '%"owner_mcp_write_decision"%')
        AND NOT EXISTS (
            SELECT 1 FROM v2_owner_mcp_effect_fences f WHERE f.owner_id=c.owner_id AND f.message_id=c.task_id
        )""", (actor,))
    for row in candidates:
        try:
            observations, pending = legacy_effect_evidence(conn, row, actor)
            if pending is not None:
                reservation_id, arguments = pending
                _import_legacy_effect(conn, actor, row['task_id'], reservation_id, arguments)
            for reservation_id, binding in observations:
                arguments = _legacy_effect_arguments(binding, actor)
                if arguments is not None:
                    _import_legacy_effect(conn, actor, row['task_id'], reservation_id, arguments)
        except (AttributeError, CheckpointConflict, IndexError, KeyError, TypeError, ValueError):
            # An unverified record cannot give this worker data or authority.
            continue


def managed_write(service, arguments):
    return isinstance(service, McpManagement) and owner_mcp._valid_argument_keys(arguments)


def _endpoint(conn, service, actor, arguments, *, read_only):
    return service.effect_endpoint_digest_locked(conn, actor, server_id=arguments['server_id'],
        revision=arguments['revision'], tool_name=arguments['tool_name'], read_only=read_only)


def _overlapping_effect(conn, actor, server_id, endpoint_digest, *, task_id=None):
    return conn.execute("""SELECT power_selector FROM v2_owner_mcp_effect_fences
        WHERE owner_id=? AND (resolution IS NULL OR reconciled_by=?) AND (server_id=? OR endpoint_sha256=?)
        ORDER BY power_selector IS NULL LIMIT 1""", (actor, task_id, server_id, endpoint_digest)).fetchone()


def current_blocker(conn, service, actor, arguments, *, task_id=None):
    """Check a current grant and keep reconciliation turns read-only on that connection."""
    if not managed_write(service, arguments) or not _exists(conn):
        return None
    endpoint = _endpoint(conn, service, actor, arguments, read_only=False)
    if endpoint:
        return _overlapping_effect(conn, actor, arguments['server_id'], endpoint, task_id=task_id)
    return None


def recorded_unconfirmed_write(conn, actor, task_id, arguments, budget):
    """Check the matching durable dispatch before carrying uncertainty across a wake."""
    if not owner_mcp._valid_argument_keys(arguments) or not _exists(conn):
        return False
    table = conn.execute("""
        SELECT reservation_id FROM v2_owner_mcp_effect_fences
        WHERE owner_id=? AND message_id=? AND server_id=? AND arguments_sha256=? AND resolution IS NULL
    """, (actor, task_id, arguments['server_id'], _decision_digest(arguments)))
    reservations = budget.to_dict()['reservations']
    for row in table:
        settlement = reservations.get(row['reservation_id'], {})
        if (settlement.get('kind') == 'tool' and settlement.get('status') == 'settled'
                and settlement.get('outcome') == 'failure'):
            return True
    return False


def unresolved_write_for_turn(conn, actor, task_id):
    return _exists(conn) and conn.execute("""SELECT 1 FROM v2_owner_mcp_effect_fences
        WHERE owner_id=? AND message_id=? AND resolution IS NULL LIMIT 1
        """, (actor, task_id)).fetchone() is not None


def before_write(conn, service, actor, task_id, reservation_id, arguments):
    """Insert once before wire dispatch; claim and exact reservation belong to the caller."""
    endpoint = _endpoint(conn, service, actor, arguments, read_only=False)
    if not endpoint:
        raise PermissionError('mcp_write_authority_unavailable')
    migrate_legacy_effects(conn, actor)
    if _overlapping_effect(conn, actor, arguments['server_id'], endpoint, task_id=task_id) is not None:
        raise UnreconciledMcpEffect('owner_mcp_effect_needs_reconciliation')
    if owner_mcp.is_live_context(arguments['tool_name']):
        # Preserve compatibility for an existing write-shaped lookup, while
        # requiring a read-only grant to inspect a connection with open effects.
        return
    conn.execute("""INSERT INTO v2_owner_mcp_effect_fences (
        reservation_id, owner_id, server_id, endpoint_sha256, message_id, arguments_sha256, power_selector)
        VALUES (?, ?, ?, ?, ?, ?, ?)""", (reservation_id, actor, arguments['server_id'], endpoint, task_id,
                                          _decision_digest(arguments), _power_selector(arguments)))


def settle_write(conn, actor, task_id, reservation_id, arguments, observation):
    """Retire known effects only at validated owner settlement."""
    if not _exists(conn) or owner_mcp.is_live_context(arguments['tool_name']):
        return
    verification = observation.get('verification') or {}
    if verification.get('status') == 'observed':
        resolution = verification['state']
    elif observation['status'] == 'acknowledged' and not owner_mcp.expected_power_state(arguments['tool_name']):
        # A generic adapter acknowledgement resolves dispatch uncertainty. It
        # still does not establish the resulting external state.
        resolution = 'acknowledged'
    else:
        return
    conn.execute("""UPDATE v2_owner_mcp_effect_fences
        SET resolution=?, power_selector=NULL
        WHERE reservation_id=? AND owner_id=? AND message_id=? AND server_id=?
        AND arguments_sha256=? AND resolution IS NULL""",
        (resolution, reservation_id, actor, task_id, arguments['server_id'], _decision_digest(arguments)))


def _readback_endpoint(conn, service, actor, arguments):
    if (not isinstance(service, McpManagement)
            or not owner_mcp._valid_argument_keys(arguments)
            or not owner_mcp.is_live_context(arguments['tool_name']) or arguments['arguments'] != {}):
        return None
    return _endpoint(conn, service, actor, arguments, read_only=True)


def readback_target(conn, service, actor, arguments, *, now, lease_owner):
    """Bind a read to an existing attempt before asking the provider for state."""
    endpoint = _readback_endpoint(conn, service, actor, arguments)
    if not endpoint:
        return None
    if not isinstance(arguments.get('query'), str) or not arguments['query'].strip():
        return None
    migrate_legacy_effects(conn, actor)
    pending = conn.execute("""SELECT f.reservation_id FROM v2_owner_mcp_effect_fences f
        WHERE f.owner_id=? AND f.server_id=? AND f.endpoint_sha256=?
        AND f.resolution IS NULL AND f.power_selector IS NOT NULL
        AND NOT EXISTS (
            SELECT 1 FROM v2_task_checkpoints c JOIN v2_inbound_messages q
                ON q.message_id=c.task_id AND q.user_id=c.owner_id
            WHERE c.task_id=f.message_id AND c.owner_id=f.owner_id AND q.status='processing'
            AND json_extract(c.task_state_json, '$.metadata.single_loop_checkpoint.state.inflight')=f.reservation_id
            AND (q.lease_owner=? OR q.lease_expires_at>?)
        ) ORDER BY f.rowid LIMIT 1""",
        (actor, arguments['server_id'], endpoint, lease_owner, now)).fetchone()
    return pending['reservation_id'] if pending is not None else None


def settle_readback(conn, service, actor, task_id, arguments, readback):
    """Resolve only the attempt selected before this separately approved read."""
    endpoint = _readback_endpoint(conn, service, actor, arguments)
    if not endpoint:
        raise CheckpointConflict('owner_mcp_readback_authority_unavailable')
    reservation_id, snapshot = readback
    pending = conn.execute("""SELECT power_selector FROM v2_owner_mcp_effect_fences
        WHERE reservation_id=? AND owner_id=? AND server_id=? AND endpoint_sha256=?
        AND resolution IS NULL AND power_selector IS NOT NULL""",
        (reservation_id, actor, arguments['server_id'], endpoint)).fetchone()
    if pending is None:
        return
    name, area, domains = json.loads(pending['power_selector'])
    observed = owner_mcp.observe_power_state(snapshot, (name, area, set(domains)), query=arguments['query'])
    if observed.get('status') != 'observed':
        return
    conn.execute("""UPDATE v2_owner_mcp_effect_fences
        SET resolution=?, reconciled_by=?, power_selector=NULL
        WHERE reservation_id=? AND owner_id=? AND resolution IS NULL""",
        (observed['state'], task_id, reservation_id, actor))
