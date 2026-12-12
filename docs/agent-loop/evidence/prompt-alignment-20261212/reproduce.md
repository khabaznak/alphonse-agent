# Reproduce the December 12 candidate checks

Run from the repository root on a machine with local Unix sockets. Use a short temporary directory on macOS. The scripts below leave the saved evidence intact.

## Scripted checks

```sh
audit=docs/agent-loop/evidence/prompt-audit-20261212
out=$(mktemp -d /tmp/pa.XXXXXX)
export PYTHONPATH=.
unset ALPHONSE_DOJO_ACTION_MODEL ALPHONSE_DOJO_STUDY_MODEL ALPHONSE_HA_DOJO_MODEL ALPHONSE_DREAM_DOJO_MODEL ALPHONSE_NAMED_SKILL_DOJO_MODEL
sed "s/named_skill_parser=/literal_skill_name_match=/;s/owner_named_skill.explicit_requested_name(s)/owner_named_skill.exact_skill_name(s, 'skill:home-care')/" "$audit/inventory.py" | .venv/bin/python - > "$out/inventory.json"

.venv/bin/python -m pytest -q --tb=short --basetemp="$out/core" \
  tests/test_router_candidate_chooser.py \
  tests/test_agent_v2_openai_codex_provider.py \
  tests/test_agent_v2_tool_registry.py \
  tests/test_owner_read_processor.py \
  tests/test_dojo_home_assistant_sensor_reconciliation.py \
  tests/test_dojo_study_progress.py \
  tests/test_dojo_owner_action_accounting.py \
  tests/test_codex_candidate_chooser.py \
  tests/test_calendar_mcp_edits.py \
  tests/test_dojo_private_gmail_web.py \
  tests/test_owner_atomic_checkpoint.py \
  tests/test_owner_read_recovery.py

cp "$audit/catalogs.py" "$out/catalogs.py"
.venv/bin/python "$out/catalogs.py" -q --tb=short --basetemp="$out/menus" \
  tests/test_owner_calendar.py \
  tests/test_owner_gmail_search_conversation.py \
  tests/test_owner_named_skill.py \
  tests/test_owner_mcp_conversation.py \
  tests/test_owner_telegram_reminders.py \
  tests/test_owner_conversational_reminder.py \
  tests/test_owner_private_read_compound.py \
  tests/test_dojo_owner_monitor.py \
  tests/test_dojo_owner_schedule_clarification.py \
  tests/test_dream_study.py \
  tests/test_owner_failure_recovery.py \
  tests/test_owner_integration_audit.py \
  tests/test_owner_disposable_handoff.py \
  tests/test_owner_host_bash_conversation.py \
  tests/test_owner_schedule_creation.py \
  tests/test_owner_outlook.py \
  tests/test_owner_gmail.py \
  tests/test_owner_knowledge_disclosure.py

.venv/bin/python -m pytest -q --tb=short --basetemp="$out/reg" \
  tests/test_decision_context_manifests.py \
  tests/test_owner_steering.py \
  tests/test_owner_read_recovery.py \
  tests/test_owner_atomic_checkpoint.py \
  tests/test_dojo_conversation_coverage.py \
  tests/test_dojo_conversation_overflow.py \
  tests/test_dojo_owner_elapsed_deadline.py \
  tests/test_dojo_systems_check.py

.venv/bin/python -m pytest -q --tb=short --basetemp="$out/status" \
  tests/test_dojo_systems_check.py::test_study_keeps_task_scope_after_status_batch \
  tests/test_owner_tool_contracts.py tests/test_decision_context_manifests.py
```

The inventory reuses the [audit script](../prompt-audit-20261212/inventory.py) with a literal package-name check in place of the deleted English intent parser. This test establishes the name alone. The [configured skill tests](skills.md) independently check intent. The [menu collector](../prompt-audit-20261212/catalogs.py) counts prepared requests and excludes dedicated Study. It omits zero-valued counters. Its snapshot covers fixtures, including synthetic retries, and omits actual owner traffic.

The last observed outcomes for these four groups covered **780 distinct passes and 13 opt-in skips** out of 793 collected cases. The core group passed 270 with six skips. The menu group passed 430 with seven skips. The regression group initially passed 147 of 150. All three failures passed in overlapping reruns. The last command passed 15 of 15. These are combined results across runs. The focused [contract](contracts.md), [calendar](calendar.md) and [skill](skills.md) checks overlap these groups and have separate totals.

Two of the regression failures also reproduced in an isolated archive of the unchanged commit. The recovery fixture now answers the separate scope review using the actual uncovered search. The revocation test checks the denial at pickup and the absence of a pickup marker. The third fixture had expected a serialized empty tool catalog. It now checks that the Inbox-only turn has no action menu or Study invitation. During integration the broad suite also exposed seven old recovery fixture failures and one Gmail repair assertion. The recovery fixtures now cover both the normal private partial report and the optional composed fallback. Gmail repair checks that the rejected private question is absent and that the next request can only answer.

## Configured probes

The following checks use a signed-in Codex subscription and synthetic evidence. They incur real inference usage. No calendar, email, device or Telegram service is contacted. See the [skill-specific command](skills.md#reproduce) for the owner queue checks.

```sh
export ALPHONSE_V2_CODEX_CLI_BIN=/opt/homebrew/bin/codex
PYTHONPATH=".:$audit" .venv/bin/python - <<'PY' > "$out"/calendar.jsonl
import calendar_probe as c, json
for i, (case,goal,days) in enumerate(c.CASES):
    for model in c.MODELS[::(-1 if i%2 else 1)]:
        try:
            row=c.run(model,goal,days,'')
        except Exception as exc:
            row=dict(outcome='error',error=type(exc).__name__)
        print(json.dumps(dict(model=model,case=case,goal=goal,**row),ensure_ascii=False),flush=True)
PY

sed 's/timeout=145, scenario=scenario/timeout=600, scenario=scenario/' \
  tests/test_dojo_study_progress.py > "$out/test_dojo_study_progress.py"
for model in gpt-6.2-sol gpt-6.3-astra; do
  ALPHONSE_DOJO_STUDY_MODEL="$model" .venv/bin/python -m pytest -q -s --tb=short \
    "$out/test_dojo_study_progress.py" -k model_selected --basetemp="$out/$model-pantry" \
    > "$out/$model-study.log" 2>&1
done
for model in gpt-6.3-astra gpt-6.2-sol; do
  ALPHONSE_HA_DOJO_MODEL="$model" ALPHONSE_HA_DOJO_OUTPUT="$out/$model-summary.json" \
    .venv/bin/python -m pytest -q --tb=short --basetemp="$out/$model-ha" \
    tests/test_dojo_home_assistant_sensor_reconciliation.py -k configured
done
```

The pantry JSON files contain the two printed scenario records per model, in order, with pytest progress characters removed. The change in the temporary pantry copy affects how long the observer waits. It leaves the production budget unchanged. The final sensor output files end in `-summary.json`. Files ending in `-ha.json` preserve the intermediate comparison before the restricted summary schema was selected for successful device reads.
