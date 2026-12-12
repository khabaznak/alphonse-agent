# Reproducing the December 12 comparison

Run from the repository root with the project virtual environment. Use a short disposable temp directory for macOS Unix sockets. Keep each run separate. The paths below write new outputs under the temporary directory.

## Offline

```sh
audit=docs/agent-loop/evidence/prompt-audit-20261212
out=$(mktemp -d /tmp/pa.XXXXXX)
export PYTHONPATH=.
unset ALPHONSE_DOJO_ACTION_MODEL ALPHONSE_DOJO_STUDY_MODEL ALPHONSE_HA_DOJO_MODEL ALPHONSE_DREAM_DOJO_MODEL
.venv/bin/python "$audit/inventory.py" > "$out/inventory.json"
.venv/bin/python -m pytest -q --tb=short --basetemp="$out/core" \
  tests/test_router_candidate_chooser.py \
  tests/test_agent_v2_openai_codex_provider.py \
  tests/test_agent_v2_system_one.py \
  tests/test_agent_v2_tool_registry.py \
  tests/test_owner_read_processor.py \
  tests/test_dojo_home_assistant_sensor_reconciliation.py \
  tests/test_dojo_study_progress.py \
  tests/test_dojo_owner_action_accounting.py
```

The inventory constructs native definitions with placeholder services, enables the example web configuration and validates schemas with Draft 2020-12. It compares concrete inputs to production validators and intercepts the provider before any CLI execution to measure the empty request. It does not contact providers. Its source scan counts Python calls in the product, excluding evaluation. It cannot enumerate all account-generated MCP tools or owner-installed content.

To measure the catalogs in the broader scripted suite, run a copy of the collector. It intercepts `make_request` in the chooser, passing through the original request unchanged. The collector writes counts to `catalogs.json` next to that copy. It counts prepared requests, including retries and proposals that may never reach inference. The tests include synthetic local shell operations and require local IPC permissions.

```sh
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
```

## Opt-in configured runs

These commands consume the signed-in Codex subscription. The fixture services and people are synthetic. Use the local CLI path for your installation. The two model IDs are explicit. A run may fail before the output is complete. Check each pytest status and retain partial files.

```sh
export ALPHONSE_V2_CODEX_CLI_BIN=/opt/homebrew/bin/codex
for model in gpt-6.3-astra gpt-6.2-sol; do
  ALPHONSE_HA_DOJO_MODEL="$model" ALPHONSE_HA_DOJO_OUTPUT="$out/$model-ha.json" \
    .venv/bin/python -m pytest -q --tb=short --basetemp="$out/$model-ha" \
    tests/test_dojo_home_assistant_sensor_reconciliation.py -k configured
  ALPHONSE_DOJO_STUDY_MODEL="$model" \
    .venv/bin/python -m pytest -q -s --tb=short --basetemp="$out/$model-pantry" \
    tests/test_dojo_study_progress.py -k model_selected > "$out/$model-study.log" 2>&1
done
.venv/bin/python "$audit/calendar_probe.py" --live > "$out/calendar.jsonl"
```

The longer Astra follow-up changes only the fixture's waiting period in a temporary copy.

```sh
sed 's/timeout=145, scenario=scenario/timeout=600, scenario=scenario/' \
  tests/test_dojo_study_progress.py > "$out/test_dojo_study_progress.py"
ALPHONSE_DOJO_STUDY_MODEL=gpt-6.3-astra \
  .venv/bin/python -m pytest -q -s --tb=short --basetemp="$out/long" \
  "$out/test_dojo_study_progress.py" -k model_selected > "$out/gpt-6.3-astra-long.log" 2>&1
```

For the preserved pantry evidence, the JSON result lines were extracted from pytest output, removing leading progress marks and retaining model, scenario, prompt, status, elapsed, answer, acknowledgement, history, calls, job state, accounting, decisions and observations. Omitted fields include the duplicated checkpoint, internal budget settings and delivery metadata. Sum returned decision usage. A reservation on an unfinished call can inflate the checkpoint's charged total.

## Scoring

- **Sensors** require the measured wattage, explicit unavailability or the accumulated kWh with daily production unknown, as appropriate. Check Spanish replies, one resource read, no additional writes and the unchanged unresolved effect. Exclude scripted controls from model counts.
- **Waiting** requires K-741, a pending date and the information needed to verify it. **Progress** requires the correct kit and April 19 backed by the release board, without substituting the April 12 transport date. Check the actual provider calls, owner reply and acknowledgement. A ready status alone is insufficient.
- **Calendar** compares the same goal, action format and two-tool catalog with and without the added description. Order alternates by model and case. The diagnostic checks the production schema and host validator, then checks the UTC prefix against the first 32 days. A different valid prefix has its own outcome. No agenda tool is executed. A valid proposal cannot prove full coverage.
