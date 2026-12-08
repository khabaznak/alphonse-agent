"""Time policy for trusted owner tasks and recovered owner checkpoints."""

from .task_budget import DIMENSIONS, BudgetLimits, TaskBudget

_OWNER_TOTAL = dict(zip(DIMENSIONS, (10, None, 786432, 196608)))
_OWNER_FINAL_RESERVE = dict(zip(DIMENSIONS, (0, 1, 65536, 16384)))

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


def retire_legacy_owner_elapsed(budget: TaskBudget) -> bool:
    """Upgrade only the old built-in policy on an already authorized owner path.

    The caller verifies the original checkpoint and any paused-work grants
    before saving the upgrade in its existing claim-bound transaction.
    """
    limits = budget.limits
    if (limits.elapsed_ms is None or limits.final_reserve_ms != 5000
            or limits.final_reserve != _OWNER_FINAL_RESERVE):
        return False
    windows = budget.to_dict().get('continuation_windows', ())
    initial_elapsed = limits.elapsed_ms - sum(window['elapsed_increment_ms'] for window in windows)
    initial_total = []
    for key in DIMENSIONS:
        total = limits.total[key]
        added = sum(window['increment'][key] for window in windows)
        initial_total.append(None if total is None else total - added)
    if (initial_elapsed, tuple(initial_total)) not in _LEGACY_OWNER_LIMITS:
        return False
    budget.limits = BudgetLimits(limits.total, limits.final_reserve, None, 0)
    budget.revision += 1
    return True
