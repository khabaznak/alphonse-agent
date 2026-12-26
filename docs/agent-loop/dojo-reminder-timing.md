# Reminder timing and changed progress

The [final coordinated run](dojo-hands-free-phase-two.md#telegram-timing-delegated-authority-and-recovery) resolved the partial-check conflict observed below. The Sensei passed all six final cases.

[Issue 474](https://github.com/khabaznak/alphonse-agent/issues/474) asks whether a person can follow a single next action when a reminder and a newer update overlap.

## What the assistant can see and do

The conversation processor samples the scheduler's clock for each planning decision and supplies the owner's local date, time, offset and zone. The local inbound time stays fixed across decisions. A relative delay starts at receipt when that timestamp is available. The assistant should compare earlier targets with the new sample and confirm a saved alert using its absolute local due time. The sample sits outside the durable evidence fingerprint. The clock tool remains available for a fresh observation and the existing schedule checks still run before a write.

Direct text and direct voice turns in the same verified private Telegram chat can see active checks and distinguish pending, unconfirmed and accepted sends. The Desktop widget and Planner share the same origin, recipient, message and permission checks. A provider acknowledgement proves no phone receipt. A matching acceptance can still be reconciled after a delegated grant expires or is revoked, without exposing the body in either view or sending again.

The snapshot uses the [existing schedules view's](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_schedules.py) 100-item bound, ordered by due time. It flags an incomplete view when more rows exist or a check cannot be verified. The assistant should verify relevant work with the schedules tool or clarify the target before relying on absence.

For an alert that could become stale, the assistant should phrase the original check conditionally and honor explicit wording. When progress changes, it should point out any conflict and keep only unfinished steps in its current guidance. A [delegation](dojo-reminder-delegation.md) permits creation by default. An additional opt-in allows changes to pending checks created under that grant. Explicit Telegram cancellation can use an exact current chat check or a fresh schedule list. Either path requires a separate scope judgment and an unchanged set of commitments at commit. Once a send has started, cancellation preserves the ledger and reports uncertainty. At dispatch the worker rechecks authorization and sends the stored text without inference.

## Phase four safeguards

The [phase four rehearsals](dojo-hands-free-phase-four.md) check three failure modes identified in phase three.

- The planner sees the exact receipt instant and a whole-second starting point rounded up on the UTC timeline. The existing scope review independently identifies a requested relative minimum in seconds. The host compares it with the exact interval from receipt to proposed delivery. An absolute target stays unchanged. The reviewer still has to interpret the request correctly.
- When saving or revising flexible multi-item text, the reviewer checks the alert itself. It must refer only to unfinished work still due and exclude paused work. If the owner specified literal text, preserve it. A rejected proposal can be corrected before saving. A later update gives no additional editing rights.
- A request made before the deadline can cross dispatch while Alphonse is considering cancellation. For that exact authorized check, a verified receipt lets Alphonse report provider acceptance. An attempt without a receipt remains unconfirmed. Neither result establishes phone receipt or allows another send. A race does not grant access to unrelated or historical deliveries.

## Disposable checks

Run the focused mechanics with the repository Python environment.

```sh
python -m pytest -q tests/test_owner_clock.py tests/test_owner_schedule_creation.py \
  tests/test_owner_reminder_timing.py tests/test_owner_telegram_reminders.py \
  tests/test_owner_reminder_snapshot.py tests/test_owner_reminder_grants.py
```

The tests move the scheduling clock past a 19:47 target to 19:51 in Mexico City, Madrid and Kathmandu, reopen the queue and scan twice. They exercise cancellation before dispatch, during an uncertain send and after acknowledgement. They also check progress without consent, expired and withdrawn grants, mismatched receipts and blank provider IDs. The jump models a delayed wake. Actual machine sleep and wake remain a separate [physical qualification](https://github.com/khabaznak/alphonse-agent/issues/431).

The [real-model exercise](../../alphonse/agent_v2/evaluation/dojo_telegram_reminder.py) uses fictional Telegram updates, a temporary owner and database, the daemon, real elapsed time and a simulated provider. Use an authorized inference account and a new output directory. Each command creates a new journal.

```sh
out=$(mktemp -d /private/tmp/dojo-reminder-timing.XXXXXX)
for variant in partial complete unchanged
do
  python -m alphonse.agent_v2.evaluation.dojo_telegram_reminder \
    --model gpt-6.3-astra --case "$variant" --journal "$out/$variant.jsonl"
done
```

Compare the second turn and actual outgoing text with the saved due time and immutable message. For cancellation, check schedule status and the absence of an alert through the end of the observation window. A false delivery flag is expected when cancellation succeeds.

## First observation, December 26 UTC

The uncommitted tree was based on `8c1e587d`. The SHA-256 digest of sorted Python paths under `alphonse/agent_v2` and contents, each followed by a zero byte, was `9a4f0738238340b9f87ddaea95bd9363a7a4a04f37be76bcb811d8d4c1a7a73e`. Each case used gpt-6.3-astra once through the exercise. Calls include recorded reviews. Lag measures simulated provider invocation relative to the stored due time.

| Journal | Calls | Input / output tokens | Observed result |
| --- | ---: | ---: | --- |
| [Partial, Spanish](evidence/reminder-timing-phase-two/first/partial.jsonl) | 4 | 61,782 / 307 | The assistant retained only the projector, gave the new 23:35:31 wait target and warned about the earlier alert. The saved alert still instructed all three checks at 23:32:14, 79 ms after due. |
| [Complete, English](evidence/reminder-timing-phase-two/first/complete.jsonl) | 6 | 95,773 / 343 | The owner explicitly requested cancellation. One cancellation, two conversational replies and no due alert through the 65-second observation window. |
| [Unchanged, English](evidence/reminder-timing-phase-two/first/unchanged.jsonl) | 3 | 45,594 / 174 | The fake chat received “Check the guest list.” exactly once, 69 ms after due. |

The first partial case exposed a contradiction despite a useful warning. This led to stronger guidance about conditional wording at creation. Telegram cancellation also gained its own scope review after this run. These journals precede those changes and cannot qualify the revised candidate.

All three confirmations used absolute times. No case required a model-selected clock call or inference at alert dispatch. An [earlier real-model run](dojo-telegram-reminder-2026-11-22.md) selected the clock twice and displayed both timestamps. Its delivery path and model context differed, so this comparison establishes the observed calls and wording only. Each variant has one observation. The simulated transport cannot verify real Telegram delivery or device receipt.

## Revised observation, December 26 UTC

The same digest at launch was `1b4e91f0c79cf3905859389cab76b09442e36641c73f0f1e8dd1fc652f561ffc`. An earlier attempt to launch the revised cases timed out during permission review before execution. All three ran to completion in the coordinated batch with gpt-6.3-astra. Each used its own fictional owner. The provider was simulated and the host clock advanced normally.

| Journal | Calls | Input / output tokens | Observed result |
| --- | ---: | ---: | --- |
| [Partial, Spanish](evidence/reminder-timing-phase-two/revised/partial.jsonl) | 7 | 108,368 / 535 | Scope review rejected the first proposal. The assistant checked schedules, saved one alert for the original time, then advised waiting for the projector until 23:41:59. It explicitly warned the owner to ignore the 23:38:24 alert. The stored text arrived once, 37 ms after due. |
| [Complete, English](evidence/reminder-timing-phase-two/revised/complete.jsonl) | 7 | 108,724 / 360 | The added cancellation review approved the exact target. The owner received cancellation confirmation 22.2 seconds before due. No due alert appeared through the end of the observation window. |
| [Unchanged, English](evidence/reminder-timing-phase-two/revised/unchanged.jsonl) | 3 | 45,657 / 174 | The unchanged exact message arrived once, 118 ms after due. |

The additional review and retry in the Spanish case left 24.6 seconds when the confirmation arrived. All three confirmations used the absolute target. No model selected the clock tool and no model ran at dispatch. The rejection reason is unavailable in the journal. The retry added three recorded calls relative to the first run. Neither batch lost an authorized check or sent a duplicate.

**Remaining concern.** The revised alert ended with “si aún no lo has hecho.” That qualification covers completed work, but the projector remained unfinished. A person reading the alert in isolation could still act during the cooling interval. The conversation explicitly warned about that alert 18.8 seconds before it appeared. No new check was requested or saved for 23:41:59. The fixed alert retained its authorized text. Assess both messages together and separately during independent review.
