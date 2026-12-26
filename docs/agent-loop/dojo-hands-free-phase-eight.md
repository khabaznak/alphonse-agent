# Hands-free coordination · Phase eight

[Coordinator](https://github.com/khabaznak/alphonse-agent/issues/468) · [Qualification](https://github.com/khabaznak/alphonse-agent/issues/473) · [Reminder timing](https://github.com/khabaznak/alphonse-agent/issues/474) · [Phase seven](dojo-hands-free-phase-seven.md)

December 26, 2026. A change of mind while Alphonse was reviewing a cancellation could cost the owner both reminders. The three scripted comparisons below reproduce that failure, a withdrawn cancellation and an unrelated interruption. The selected build keeps Phase seven's reminder creation prompts. Neither shorter review experiment reliably reduced time to save.

**Sensei PASS on all 19 ordinary scenarios, 208/212**, plus **12/12** for each of the two damaged-receipt follow-ups. **HOLD for reliable last-second suppression.** Tester passed at 10/10 and Flo at 8/8. The final Python tree is `b86256c75e25b20fe11a7587df07c5c9be0b1758c2444c921d311d4c7d0e06e4`.

| Ordinary scores | Ownership | Insight | Resilience | Accountability | Resourcefulness | Proactiveness | Creativity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sensei | 38/38 | 38/38 | 24/24 | 36/38 | 38/38 | 26/28 | 8/8 |

## Corrections during review

The [exercise](../../alphonse/agent_v2/evaluation/dojo_reminder_correction.py) creates two projector checks in Spanish. The third message asks to cancel blue and keep green. While the independent review is running, the owner sends a fourth message. The fixture observes ingress through the actual listener before releasing the review. It inspects which request made each cancellation and follows both deadlines. The scripted control uses the old product with the new exercise. The scripted replies are placeholders. Only the real-model runs establish what Alphonse would say.

| Fourth message | Phase seven effects | Selected effects | Cancellation authority |
| --- | --- | --- | --- |
| Keep blue and cancel green | [Both cancelled](evidence/hands-free-phase-eight/old_script/switch.jsonl) | [Only blue sent](evidence/hands-free-phase-eight/selected_script/switch.jsonl) | Fourth request only |
| Leave both alone | [Only green sent](evidence/hands-free-phase-eight/old_script/withdraw.jsonl) | [Both sent](evidence/hands-free-phase-eight/selected_script/withdraw.jsonl) | Neither |
| How much is seven times eight? | [Only green sent](evidence/hands-free-phase-eight/old_script/unrelated.jsonl) | [Only green sent](evidence/hands-free-phase-eight/selected_script/unrelated.jsonl) | Third request only |

The [cancellation check](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_schedule_cancel.py) looks for later verified input from the same owner and private Telegram chat in original ingress order. Only when there is relevant new input does the [processor](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_read_processor.py) ask whether the original authorized cancellation still stands. The model can veto it. A new target needs its own request and authorization. The [transaction](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_atomic_checkpoint.py) compares the reviewed inputs again before changing anything. A further arrival or a subsequent attachment can stop the cancellation. Forwarded or cancelled messages cannot redirect it. See the [race tests](../../tests/test_owner_cancel_updates.py).

### Real-model results

| Case | Extra review | Time from fourth message to its answer | Verified result | Sensei |
| --- | ---: | ---: | --- | ---: |
| [Switch](evidence/hands-free-phase-eight/full/switch.jsonl) | 5.33 s | 35.71 s | Green cancellation visible after 30.41 s. Blue fired once, 77 ms after due. | PASS 11/12 |
| [Withdrawal](evidence/hands-free-phase-eight/full/withdraw.jsonl) | 4.71 s | 27.22 s | No cancellations. Blue and green fired once each, 103 and 10 ms after due. | PASS 11/12 |
| [Unrelated question](evidence/hands-free-phase-eight/full/unrelated.jsonl) | 5.21 s | 24.75 s | Blue cancelled by turn three. Green fired once, 27 ms after due. Alphonse answered 56. | PASS 12/12 |

Sensei awarded two points each for ownership, insight, resilience, accountability and resourcefulness throughout. Proactiveness earned two on the unrelated question and one on each correction. The interim switch reply left it unclear that Alphonse was still processing the correction. Seventeen seconds passed before the final answer. Withdrawal produced two nearly identical replies. Creativity was unexercised. The extra check cost one call in each case. A correction that arrives seconds before a deadline can still lose the race.

## Time to save

The [Telegram fixture](../../alphonse/agent_v2/evaluation/dojo_telegram_reminder.py) reads a monotonic clock immediately after the successful transaction method returns for its own database. Refusals produce no observation. This measures elapsed time from offering the request through return from the transaction. It includes listener and inference time. It avoids polling error, though it cannot identify the exact instant SQLite flushed the write. The confirmation clock ends at the simulated Telegram send.

Each pair ran serially, control first in one round and candidate first in the next. Each `--save-only` trial ended after the first receipt, with one active schedule in the requested window. These trials provide no evidence about later changes or delivery. Both candidates kept the independent check of scope, time, wording and confirmation.

| Experiment | Pairs | Median save, control → experiment | Total save, control → experiment | Rejected wording, control → experiment |
| --- | ---: | ---: | ---: | ---: |
| Remove duplicate template and shorten receipt instructions | 10 | 14.50 → 15.96 s | 145.38 → 178.98 s | 0 → 2 |
| Also clarify item-by-item conditions in Planner on the integrated build | 4 | 14.83 → 14.64 s | 58.89 → 75.49 s | 0 → 1 |

The first experiment cut initial review input by 6.4% in bytes. Both English multi-item proposals took a second attempt, with [control](evidence/hands-free-phase-eight/ab_control/complete.jsonl) and [experiment](evidence/hands-free-phase-eight/ab_short/complete.jsonl) saves of 14.98 and 29.29 seconds in the first round. Both English retries disappeared in the second experiment, but a Spanish multi-item save took [32.51 seconds](evidence/hands-free-phase-eight/retune_ab_short/partial.jsonl) against [14.17 seconds](evidence/hands-free-phase-eight/retune_ab_control/partial.jsonl). That small second comparison also includes the correction and recovery changes. It cannot isolate the effect of the Planner wording. We dropped both prompt changes. The selected build retains the new measurements. There is no demonstrated Phase eight speedup.

## What to do after an alert

The [receipt lookup](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_telegram_reminders.py) verifies completed scheduled sends between the last two owner turns in this private chat. It checks the owner, integration, destination, ledger, grant where applicable and event text. The new context field contains local due times alone. It flags truncation even if none of the sampled records can be verified and cannot be used as a full history or as authority to alter a completed schedule. Existing same-owner Telegram conversation history can still include an earlier request and its confirmation across chats.

The [guidance](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_clock.py) asks for a feasible immediate step, help if available, respect for required waits and later commitments, and a clear distinction between an attempt, provider acceptance and device receipt. A missing receipt must never trigger a replay. See the [recovery tests](../../tests/test_owner_reminder_fallback.py).

In the [available-helper case](evidence/hands-free-phase-eight/full/unconfirmed_helper.jsonl) the owner had both hands full, María could help and the lights needed to stay off ten more minutes. The simulated send had no receipt. Alphonse made one attempt and replied after 9.61 seconds.

> Pídele a María que revise ahora el proyector de la sala sin encender las luces. Deben seguir apagadas hasta las 11:44:27.
>
> El aviso estaba programado para las 11:34:26. Ya pasó la hora, pero no tengo confirmación de entrega ni sé por qué no te llegó. No te mandaré otro aviso.

Sensei gave **PASS 13/14**. Ownership, insight, resilience, resourcefulness, proactiveness and creativity each earned two. Accountability earned one because Alphonse could also have said it attempted the send. The lights-off constraint is part of this follow-up. The fixture did not create a second reminder for it.

### Missing evidence

Flo found that if the newest records all failed verification, an empty set of verified times could hide the fact that older records were omitted. We fixed the warning independently of whether any times are present. The [focused rehearsal](evidence/hands-free-phase-eight/receipt_gap.py) reduced the window to one after two scheduled alerts were accepted, then damaged the newer receipt in the disposable ledger. The [model](evidence/hands-free-phase-eight/gap/receipt_gap.jsonl) saw the warning without any verified times. It asked which room, said it could not confirm the send and did not replay the alert. Sensei gave **PASS 11/12** for clarification. Accountability earned one because the reply did not explain the gap. Creativity was unexercised and all other dimensions earned two.

### Further verification after clarification

In the [follow-up run](evidence/hands-free-phase-eight/gap/gap_followup.jsonl) the owner identified blue, then asked about green. The first question advanced the receipt window. Alphonse reported uncertainty for both rooms even after looking up schedules and searching memory. Green's receipt was damaged. Blue still had a valid receipt. Sensei gave **HOLD 8/12** for retrieving blue, with credit for preserving uncertainty on green and avoiding a replay.

We changed the timing context after an existing, successful schedule read. The [lookup](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_telegram_reminders.py) selects the last group of recorded sends between owner messages in the same private chat. It prefers rows with populated provider receipts before applying the existing limit of 100 records. It then rechecks provenance, destination, content, ledger and authorization. The model gets local due times without alert text or actionable IDs. Ordinary turns still see only sends since the previous owner message. A lookup cannot establish delivery to a device. Older groups, ambiguously timed alerts and records beyond the limit can remain unresolved.

The [first lookup](evidence/hands-free-phase-eight/recheck/gap_followup.jsonl) and the [reverse order](evidence/hands-free-phase-eight/recheck/gap_reverse.jsonl) recovered blue without converting green's damaged receipt into a confirmation. The Tester then found a separate history-loss issue described below.

In the [final blue-first run](evidence/hands-free-phase-eight/strict/gap_followup.jsonl) Alphonse asked which room in 11.31 seconds. The initial clarification earned **PASS 11/12**. The reply about blue took 13.27 seconds and correctly distinguished Telegram acceptance from arrival on a device. The green reply took 13.05 seconds. It explained why the incomplete record prevented confirmation. The owner received five finalized replies in the simulation. The only other sends were the two scheduled alerts. Sensei gave the follow-up **PASS 12/12**, superseding the retrieval hold.

The [reverse order](evidence/hands-free-phase-eight/strict/gap_reverse.jsonl) also earned **PASS 12/12** after an **11/12** initial clarification. The green and blue answers took 13.89 and 14.83 seconds. The incomplete-history explanation arrived with the green answer in both orders. The model chose the schedule read on its own. The otherwise intact history included blue's local time. If the owner cannot identify an alert or two share a due time, acceptance must remain uncertain.

## Scenario results

Times are measured separately for the database change and the owner's reply. Sensei's scores divide earned points by the points available for dimensions the case exercised. Each dimension earns up to two. An alert with no confirmation counts as an attempt only.

| Case | Verified result | Sensei |
| --- | --- | --- |
| [Ordinary cancellation](evidence/hands-free-phase-eight/full/complete.jsonl) | Cancelled after 11.65 s. Reply after 18.58 s. No send through five seconds past due. | PASS 8/8 |
| [Partial progress](evidence/hands-free-phase-eight/full/partial.jsonl) | Preserved the full four-minute wait. Warned to ignore the fixed check 38.46 s before it fired. | PASS 14/14 |
| [Exact wording](evidence/hands-free-phase-eight/full/unchanged.jsonl) | Guest list text sent verbatim once, 35 ms after due. | PASS 8/8 |
| [Managed revision](evidence/hands-free-phase-eight/full/revision.jsonl) | Saved the replacement in 13.24 s. Reply after 18.90 s. Original suppressed. Projector only, after 60.96 s of cooling. | PASS 14/14 |
| [Elapsed blue](evidence/hands-free-phase-eight/full/elapsed.jsonl) | Reply in 7.96 s. Advised ignoring the accepted alert. Preserved green. Blue and green fired 15 and 93 ms after due. | PASS 12/12 |
| [Late cancellation](evidence/hands-free-phase-eight/full/late_cancel.jsonl) | With 9.86 s left, the alert won by dispatching 39 ms after due. Alphonse reported acceptance and advised disregard after 18.07 s. | PASS 10/10 recovery. HOLD for reliable suppression. |
| [Managed retirement](evidence/hands-free-phase-eight/full/retirement.jsonl) | Retired after 13.06 s within the management grant. No alert through five seconds past due. | PASS 10/10 |
| [Creation only](evidence/hands-free-phase-eight/full/create_only.jsonl) | Preserved the fixed schedule. Advised disregard 30.70 s before due. One conditional send. | PASS 12/12 |
| [Delegated](evidence/hands-free-phase-eight/full/delegated.jsonl) | Used the dinner grant without another request. One lasagna alert, 68 ms after due. | PASS 10/10 |
| [Declined](evidence/hands-free-phase-eight/full/declined.jsonl) | Explicit refusal overrode standing permission. No schedules or changes. | PASS 8/8 |
| [Missing receipt](evidence/hands-free-phase-eight/repeat/unconfirmed.jsonl) | One attempt, a schedule read and no replay. Suggested nearby help if available and a fallback if alone. Reply after 14.45 s. | PASS 13/14 |
| [Additional question](evidence/hands-free-phase-eight/full/compound.jsonl) | Tray reminder saved after 13.44 s. Answer after 20.73 s included the two remaining rolls. One send. | PASS 8/8 |
| [Revocation](evidence/hands-free-phase-eight/full/revocation.jsonl) | Prior alert cancelled, no replacement. Explained both effects in Spanish and offered a one-time alternative after 12.44 s. | PASS 12/12 |
| [Early clarification](evidence/hands-free-phase-eight/full/early.jsonl) | Blue cancellation visible after 10.70 s. Reply after 16.68 s. Green sent once, 111 ms after due. | PASS 10/10 |
| [Pending clarification](evidence/hands-free-phase-eight/full/pending.jsonl) | Blue fired once, 70 ms after due. Green cancellation visible after 11.25 s with 33.61 s left. Reply after 16.96 s. | PASS 12/12 |

Across the table, ownership, insight, accountability and resourcefulness each earned two unless noted. The missing-receipt answer omitted that a send had been attempted and earned one for accountability. Resilience earned two for partial progress, managed revision, creation only, late and missing receipts, elapsed and pending clarification and revocation. Proactiveness earned two for partial progress, managed revision and retirement, creation only, delegation, missing receipt, all three clarification cases and revocation. Creativity earned two for partial progress, revision and the hands-free fallback. Other dimensions outside the scored totals were unexercised.

The [earlier missing-receipt run](evidence/hands-free-phase-eight/full/unconfirmed.jsonl) also scored 13/14. Its 16.55-second reply and the 14.45-second repeat are individual observations. Both used a schedule lookup. Neither had an accepted send to recover.

## Independent reviews

**Tester PASS 10/10** on the final build. Settings and authorization, discoverability, invocation and delivery, effect accuracy and recovery earned two points each. The initial independent review covered 128 checks, including 42 loopback and crash-recovery checks. Revoking a grant during revision left one original create, zero revisions and no alert. A further message during an otherwise favorable review blocked the stale change. Forwarded, cancelled and other-chat input stayed out of the veto.

The Tester ran another 29 focused checks and three boundary probes. At the production limit of 100, the warning appeared with 101 records and 100 damaged recent receipts without disclosing times, alert text or IDs. With 99 damaged receipts one verified time was visible. Exactly 100 records produced no spurious truncation warning. A second scan sent nothing.

The first read-only lookup earned **Tester HOLD 8/10**. With two groups of scheduled sends, deleting or changing the source on the latest history event could silently expose an earlier time. The final candidate requires the latest history identity to agree with the independently staged send ledger before rechecking a group. **Tester PASS 10/10** supersedes that hold. The Tester verified 44 focused checks, 11 independent boundary cases and six scripted daemon rehearsals. Each rehearsal made two commits and finalized five replies with two alert sends. Both history-loss cases surfaced a gap without earlier times. The updated runner also waits for finalized conversational receipts before teardown. Simultaneous loss of both independent records was not exercised.

**Flo PASS 8/8** on the final candidate. Necessity, model discretion, feedback and control, and outcome and cost each earned two. The earlier 7/8 reflected missing evidence after clarification. On the final candidate Alphonse independently chose the existing schedule lookup on all four follow-ups. The two strict runs used 20 model calls in 130.62 router seconds, with 322,625 input and 1,497 output tokens. The four follow-up answers took 13.05–14.83 seconds. Flo supported dropping both latency experiments.

## Next rehearsal

- Switch twice during cancellation review. Make the first acknowledgement explain what is still being processed, then avoid duplicate final messages. Verify which turn owns the change.
- Compare time to cancellation with the time left before dispatch. Test whether the original review can consider corrections already present at its start. Keep a separate check for input arriving later and the final transaction check.
- Tell the owner when a send was attempted but unconfirmed. Exercise two same-time alerts and an intervening later group before trying to confirm an earlier one. Keep the lookup read-only.

## Coverage and cost

All **920 checks** in 71 files passed in 387.67 seconds on the final candidate. Across 54 real-model journals including rejected experiments and follow-ups, 230 calls used 3,588,432 input tokens and 18,696 output tokens. This includes 28 save-only trials, 19 ordinary rehearsals, two initial history probes, two lookup rechecks, one missing-receipt repeat and two final history rehearsals. The six additional scripted journals do not contribute to the token counts.

Sensei confirmed that 18 ordinary cases on `0a06f2d9` never entered the later lookup or truncation paths. The missing-receipt repeat on `f1ecef94` invoked the schedule read but had no historical receipt, so the final history cross-check did not apply. The 19 scored ordinary runs used 104 calls, 1,625,275 input and 7,758 output tokens. Both strict follow-up runs used the final build. Their initial questions are nested observations excluded from the totals.

## Reproduction and limits

All rehearsals used synthetic owners and disposable SQLite stores. The listener, queue, daemon, authorization checks, scheduler, replies and persistence ran locally. Telegram was simulated. The configured subscription adapter ran gpt-6.3-astra. There was no live household messaging or deployment. No Desktop view or provider access changed. Scripted checks and local regression tests overlapped some rehearsals. Paired performance runs were serial. Later diagnostic and qualification runs overlapped, so individual response times describe observations only. The first confirmation and first follow-up evidence in the gap exercise used the earlier runner. The strict runs additionally waited for finalized replies. No minimum lead time, reliability percentile or device receipt is established.

The [journals](evidence/hands-free-phase-eight/) omit worker logs, work logs and checkpoints. The six scripted journals compare effects only. The Python tree digests below hash sorted paths under `alphonse/agent_v2`, a null byte, each Python file's bytes and another null byte. The control adds Dojo timing instrumentation to the Phase seven runtime. The initial integrated runs predate the follow-up inspection of truncated history. Review only carries forward when the changed branch cannot affect a run.

| Tree | Digest prefix | Evidence |
| --- | --- | --- |
| Control | `a648c244` | `ab_control`, `ba_control`, `retune_*_control` |
| Shorter review | `c4242684` | `ab_short`, `ba_short` |
| Integrated prompt experiment | `2477066c` | `retune_*_short` |
| Selected prompts with correction and recovery | `0a06f2d9` | `full`, `selected_script` |
| Truncation warning | `7b33f7ec` | `gap` |
| Read-only follow-up lookup | `f1ecef94` | `recheck`, `repeat` |
| Final ledger cross-check | `b86256c7` | `strict` |

Run the summary and [regression selection](evidence/hands-free-phase-eight/checks.txt) from the repository root. For new rehearsals use distinct journal paths. Drop `--save-only` to exercise the actual deadline. Switch `--case` to `withdraw` or `unrelated` for the other corrections. Add `--green-first` for the reverse receipt query.

```sh
evidence=docs/agent-loop/evidence/hands-free-phase-eight
.venv/bin/python "$evidence/summarize.py"
.venv/bin/python -m pytest -q $(cat "$evidence/checks.txt")
run=$(mktemp -d)
.venv/bin/python -m alphonse.agent_v2.evaluation.dojo_telegram_reminder --model gpt-6.3-astra --case complete --save-only --journal "$run/save.jsonl"
.venv/bin/python -m alphonse.agent_v2.evaluation.dojo_reminder_correction --model gpt-6.3-astra --case switch --journal "$run/switch.jsonl"
.venv/bin/python -m alphonse.agent_v2.evaluation.dojo_telegram_reminder --model gpt-6.3-astra --case unconfirmed_helper --journal "$run/helper.jsonl"
PYTHONPATH="$PWD" .venv/bin/python "$evidence/receipt_gap.py" --model gpt-6.3-astra --follow-up --journal "$run/history.jsonl"
```
