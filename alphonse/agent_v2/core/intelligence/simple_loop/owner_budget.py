"""Resource policy for trusted owner tasks and recovered owner checkpoints."""

from .task_budget import DIMENSIONS, TOKEN_DIMENSIONS, BudgetLimits, TaskBudget, _MAX_COUNTER

ACTION_LIMIT_KEY = 'max_tool_actions'
HOST_ACTION_LIMIT_KEY = 'owner_host_action_limit'
HOST_TOKEN_LIMITS_KEY = 'owner_host_token_limits'
_OWNER_TOTAL = dict.fromkeys(DIMENSIONS)
# The final lane funds one bounded failure report or MCP localization.
_OWNER_FINAL_RESERVE = dict(zip(DIMENSIONS, (0, 1, 16_384, 2_048)))
_LEGACY_FINAL_RESERVE = dict(zip(DIMENSIONS, (0, 1, 65536, 16384)))

# Persisted owner checkpoints from older builds carry the values rather than
# a policy name. The old daemon used these exact initial resource bundles.
_LEGACY_OWNER_LIMITS = {
    (165000, (10, None, 786432, 196608)),
    (165000, (10, 12, 786432, 196608)),
    (120000, (5, 8, 524288, 131072)),
}


def owner_task_budget(now_ms: int) -> TaskBudget:
    limits = BudgetLimits(_OWNER_TOTAL, _OWNER_FINAL_RESERVE, None, 0)
    return TaskBudget(limits, started_at_ms=now_ms)


def validate_owner_action_limit(value: object) -> int:
    if type(value) is not int or not 0 <= value <= _MAX_COUNTER:
        raise ValueError('owner_action_limit_invalid')
    return value


def explicit_owner_action_limit(metadata: dict) -> int | None:
    return validate_owner_action_limit(metadata[ACTION_LIMIT_KEY]) if ACTION_LIMIT_KEY in metadata else None


def owner_action_ceiling(ingress_metadata: dict, checkpoint_metadata: dict) -> int | None:
    owner_cap = explicit_owner_action_limit(ingress_metadata)
    if HOST_ACTION_LIMIT_KEY not in checkpoint_metadata:
        return owner_cap
    host_cap = validate_owner_action_limit(checkpoint_metadata[HOST_ACTION_LIMIT_KEY])
    return host_cap if owner_cap is None else min(owner_cap, host_cap)


def apply_owner_action_limit(budget: TaskBudget, cap: int) -> TaskBudget:
    """Bind the requested ceiling to a fresh budget without raising a host cap."""
    if budget.revision != 0:
        raise ValueError('owner_action_limit_requires_new_budget')
    current = budget.limits.total['actions']
    if current is not None and current <= cap:
        return budget
    limits = budget.limits
    total = {**limits.total, 'actions': cap}
    return TaskBudget(BudgetLimits(total, limits.final_reserve, limits.elapsed_ms, limits.final_reserve_ms),
                      started_at_ms=budget.started_at_ms)


def respects_owner_action_limit(budget: TaskBudget, cap: int | None) -> bool:
    if cap is None:
        return True
    current = budget.limits.total['actions']
    return current is not None and budget.usage()['charged']['actions'] <= current <= cap


def host_token_limits(metadata):
    limits = metadata.get(HOST_TOKEN_LIMITS_KEY, {})
    if (not isinstance(limits, dict) or set(limits) - set(TOKEN_DIMENSIONS)
            or any(type(value) is not int or not 0 <= value <= _MAX_COUNTER for value in limits.values())):
        raise ValueError('owner_host_token_limits_invalid')
    return limits


def respects_owner_budget_limits(budget, ingress_metadata, checkpoint_metadata):
    if not respects_owner_action_limit(budget, owner_action_ceiling(ingress_metadata, checkpoint_metadata)):
        return False
    # Provider usage can exceed a forecast. Keep the real settlement in the
    # ledger, and require the original ceiling for admission and recovery.
    return all(budget.limits.total[key] == value
               for key, value in host_token_limits(checkpoint_metadata).items())


def retire_legacy_owner_budget(budget: TaskBudget, *, explicit_action_limit: int | None = None,
                              explicit_token_limits: dict | None = None) -> bool:
    """Upgrade only the old built-in policy on an already authorized owner path.

    The caller verifies the original checkpoint and any paused-work grants
    before saving the upgrade in its existing claim-bound transaction.
    """
    limits = budget.limits
    if limits.final_reserve != _LEGACY_FINAL_RESERVE:
        return False
    total = dict(limits.total)
    windows = budget.to_dict().get('continuation_windows', ())
    initial_elapsed = None
    if limits.elapsed_ms is not None:
        if limits.final_reserve_ms != 5000:
            return False
        initial_elapsed = limits.elapsed_ms - sum(window['elapsed_increment_ms'] for window in windows)
    initial_total = []
    for key in DIMENSIONS:
        ceiling = limits.total[key]
        added = sum(window['increment'][key] for window in windows)
        initial_total.append(None if ceiling is None else ceiling - added)
    legacy_bundle = any(tuple(initial_total) == prior and initial_elapsed in (None, elapsed)
                        for elapsed, prior in _LEGACY_OWNER_LIMITS)
    if legacy_bundle and explicit_action_limit is None:
        total['actions'] = None
    # #316 checkpoints have no default action ceiling. An explicit action
    # ceiling does not turn the old token defaults into selected token limits.
    legacy_tokens = legacy_bundle or (initial_elapsed is None and initial_total[1:] == [None, 786432, 196608])
    if legacy_tokens:
        for key in TOKEN_DIMENSIONS:
            if key not in (explicit_token_limits or {}):
                total[key] = None
    elapsed_retired = legacy_bundle and explicit_action_limit is None
    elapsed = None if elapsed_retired else limits.elapsed_ms
    reserve_ms = 0 if elapsed_retired else limits.final_reserve_ms
    new_limits = BudgetLimits(total, limits.final_reserve, elapsed, reserve_ms)
    if new_limits == limits:
        return False
    budget.limits = new_limits
    budget.revision += 1
    return True
