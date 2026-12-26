# Hands-free coordination · Phase ten

[Coordinator](https://github.com/khabaznak/alphonse-agent/issues/468) · [Qualification](https://github.com/khabaznak/alphonse-agent/issues/473) · [Reminder timing](https://github.com/khabaznak/alphonse-agent/issues/474) · [Phase nine](dojo-hands-free-phase-nine.md)

December 26, 2026.
The most useful improvement appeared when a reply failed after the work was done. Alphonse can now acknowledge a verified cancellation even if the final answer fails. It also recovers earlier confirmations and distinguishes scheduled time from the time it saw Telegram’s acknowledgment.

**Sensei 293/300, Tester 10/10 for recovery, Flo 6/8.** The final local candidate passed 1,015 tests. Three limits remain. A 10-second cancellation can still arrive too late. Three rapid changes still produce three similar interim replies. Two intact reminders sharing a timestamp cannot yet be matched by owner-supplied Telegram IDs.

## Can an urgent cancellation beat the sender?

In [the timed exercise](../../alphonse/agent_v2/evaluation/dojo_telegram_reminder.py), the owner asks for a reminder in one minute, waits for confirmation and cancels it close to the deadline. Timings begin when the simulated Telegram client offers the cancellation. Each trial observes the actual deadline, the transaction and the sender. The table shows **time remaining when approval returned**, in seconds. A negative number means the alert had already fired.

| Requested lead | [Phase nine](evidence/hands-free-phase-ten/control/) | [Compact review experiment](evidence/hands-free-phase-ten/compact_first/) | [Integrated build](evidence/hands-free-phase-ten/integrated/) |
| --- | ---: | ---: | ---: |
| 7 s | −6.53 | −4.03 | — |
| 10 s | −2.95 | −1.10 | −2.48 |
| 12 s | −0.66 | +0.94 | — |
| 15 s | +3.94 | +1.90 | +4.35 |

At [15 seconds](evidence/hands-free-phase-ten/integrated/15.jsonl) the cancellation committed in 10.57 s. No alert went out. The answer came after 16.12 s. At [10 seconds](evidence/hands-free-phase-ten/integrated/10.jsonl) Planner proposed the right action in 7.24 s, independent approval took 5.06 s and the answer came after 17.83 s. The only alert was the original one.

> It was too late to cancel. Telegram already accepted the guest list reminder. Please disregard it if it arrives.

### Why keep the existing review?

[The experimental patch](evidence/hands-free-phase-ten/compact.patch) merged a duplicate description of a single active target. The patch stays out of the runtime. The experiment used the same control tree with just this change. We ran the control at 10, 15, 7 and 12 seconds, then the experiment in reverse order. All timed model calls ran serially across exercises. Local scripted tests could run concurrently.

| Median over four runs | Control | Compact |
| --- | ---: | ---: |
| Input tokens in review | 12,934 | 12,748.5 |
| Offer to proposal | 6.79 s | 6.20 s |
| Review including startup | 5.74 s | 4.70 s |
| Review startup until turn began | 1.82 s | 1.22 s |
| Review after turn began | 3.79 s | 3.54 s |
| Offer to approval | 12.66 s | 10.94 s |
| Offer to answer | 18.85 s | 16.96 s |

The compact branch saved about 1.4% of review input tokens. In the one crossover at 12 seconds, review startup improved by 0.71 s and cached input rose from zero to 11,136 tokens. At 15 seconds the control finished approval 1.98 s sooner. A [second unchanged control at 10 seconds](evidence/hands-free-phase-ten/repeat_control/10.jsonl) reached approval in 11.90 s, down from 12.77 s. The data cannot isolate a repeatable improvement from this extra code. A single cancellation still requires a proposal, independent authorization and a transaction check. Reliable 10-second suppression remains on **HOLD**.

## Who authorized the final change?

The [correction exercise](../../alphonse/agent_v2/evaluation/dojo_reminder_correction.py) creates separate blue and green alerts. In the longest trial, turn 3 asks to cancel blue. The owner switches to green during review, back to blue during the check for newer messages and finally to green during turn 4’s review. Each correction has a separate claim. The runner records Telegram ingress before releasing each interrupted decision, reads the cancellation ledger and observes both deadlines.

| Case | Observed result | Last correction received to commit | Last correction received to reply |
| --- | --- | ---: | ---: |
| [Switch during planning](evidence/hands-free-phase-ten/recheck/switch_planner.jsonl) | Turn 4 cancelled green | 31.23 s | 38.31 s |
| [Switch during review](evidence/hands-free-phase-ten/recheck/switch.jsonl) | Turn 4 cancelled green | 27.06 s | 32.92 s |
| [Withdrawal](evidence/hands-free-phase-ten/recheck/withdraw.jsonl) | Both alarms preserved | — | 19.81 s |
| [Two changes](evidence/hands-free-phase-ten/recheck/reversal.jsonl) | Turn 5 cancelled blue | 35.95 s | 43.45 s |
| [Three changes](evidence/hands-free-phase-ten/recheck/triple.jsonl) | Turn 6 cancelled green | 39.68 s | 46.29 s |

[The first guidance](evidence/hands-free-phase-ten/qualification/triple.jsonl) produced three explanations totalling 335 characters. [The final guidance](../../alphonse/agent_v2/core/intelligence/simple_loop/prerequisite.py) removed promises about the next message and asked Alphonse to explain only what changed. The three messages shrank to 252 characters. **Both trials spent 17.71 seconds in the model on interim replies.** The first trial took 39.23 s to commit and 44.75 s to reply after the final correction. The shorter trial still sent three similar updates and took 1.54 s longer to reply. Two changes took 46.83 s to answer in Phase nine and 43.45 s here. These isolated observations give no reliable evidence of a shorter wait.

An unrelated arithmetic question arrived during [planning](evidence/hands-free-phase-ten/retry/unrelated_planner.jsonl) and [review](evidence/hands-free-phase-ten/retry/unrelated.jsonl). Both times the original cancellation still belonged to turn 3. The new question received its own answer.

The [ambiguous request](evidence/hands-free-phase-ten/recheck/ambiguous.jsonl) uses scripted Planner decisions with real reviews. The later clarification could only authorize its own turn. The earlier ambiguous request did not acquire the clarification’s authority.

## What can Alphonse verify about an old alert?

The [sender](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_telegram_delivery.py) keeps two optional timestamps on scheduled Telegram replies. It records the due time when staging a verified reminder. When the client returns a nonblank message identifier, it records the local observation of that acknowledgment in UTC. This says nothing about when a device received or displayed the message. Existing confirmations retain their original uncertainty. The migration leaves both new fields empty for old accepted sends.

A [private Telegram schedule read](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_schedules.py) can use `receipt_due_at` with an explicit UTC offset to check one instant beyond the normal 100-record window. The same owner, integration, chat, claim and schedule binding checks apply. The result carries no text from a completed alert or permission to modify it. The read suppresses a positive claim when two schedules could refer to the same instant. For old records without a staging timestamp, it checks the schedule against its original digest. If a damaged legacy schedule could hide a collision at an unknown time, positive evidence is withheld for that chat.

| [History exercise](../../alphonse/agent_v2/evaluation/dojo_reminder_history.py) | Directly observed outcome |
| --- | --- |
| [Delayed acknowledgment](evidence/hands-free-phase-ten/qualification/delayed.jsonl) | The fake client waited 3.25 s. Alphonse reported 13:01:07 scheduled and 13:01:10 observed in Mexico City. The recorded acknowledgment was 3.312 s after due. |
| [Shifted and clipped](evidence/hands-free-phase-ten/qualification/shifted.jsonl) | After two verified sends with the same due time, one stored time moved by one second and its receipt ID was cleared. Alphonse explained the ambiguity and refused to infer a rejection. |
| [Legacy record](evidence/hands-free-phase-ten/qualification/legacy.jsonl) | Alphonse verified acceptance and reported 13:02:14 as the scheduled time. It said the time of confirmation was unknown. |
| [Omitted first send](evidence/hands-free-phase-ten/qualification/omitted.jsonl) | With the test window set to one, a single exact lookup for 13:01:28−06:00 recovered blue after a later green alert. The answer distinguished acceptance from device receipt, though it read out distracting fractional seconds. |
| [Two intact receipts](evidence/hands-free-phase-ten/qualification/intact.jsonl) | The owner supplied IDs 104 and 103 in reverse order. The ledger independently binds blue to 103 and green to 104. Alphonse could see a common due time and no ID binding, so it left both assignments open. **Mapping IDs to rooms remains unverified in the product.** |
| [Intervening send](evidence/hands-free-phase-ten/retry/intervening.jsonl) | Recovered the earlier blue receipt after green fired. |
| [One damaged simultaneous receipt](evidence/hands-free-phase-ten/retry/simultaneous.jsonl) | Alphonse explained the incomplete records and withheld attribution. |

[Blue first](evidence/hands-free-phase-ten/retry/gap_followup.jsonl) and [green first](evidence/hands-free-phase-ten/retry/gap_reverse.jsonl) both recovered the intact blue alert and left green uncertain. The green-first trial proposed the identical lookup twice more after the first attempt, consuming another 15.04 seconds and 35,253 input tokens with no new evidence. The journal records proposals. The number of actual dispatches is unknown.

## Reading a long chat

The [receipt query](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_telegram_reminders.py) now identifies the current inbound event once in the same transaction. SQLite previously repeated the search for the prior owner turn for each send. The Tester compared the same fixtures on `987d5a6b` and `fc9b181c`, changing only this query. Each cell is the median of eight local samples including the first. The timers cover a planning context read with 1,000 completed reminders. They exclude inference and network time.

| History | Before | After |
| --- | ---: | ---: |
| Alternating requests and sends, new records | 235.89 ms | 5.22 ms |
| Alternating requests and sends, legacy | 240.25 ms | 11.22 ms |
| All requests followed by all sends, new records | 478.08 ms | 14.54 ms |
| All requests followed by all sends, legacy | 492.80 ms | 21.31 ms |

An exact lookup in the alternating legacy case took 22.71 ms before and 22.49 ms after. [Complete timings](evidence/hands-free-phase-ten/history-times.csv) include 100 records, full schedule reads and the first and worst observations. The [reproduction fixture](evidence/hands-free-phase-ten/receipt_benchmark.py) verifies the visible recent group and the earliest receipt in both layouts. It uses a synthetic scheduling clock and measures query cost only. The independent differential check found identical results across 297 combinations of chat, turn, window size and target.

## Independent reviews

**Sensei PASS on the verified paths, 293/300 across 26 scored rehearsals.** Three capabilities remain on HOLD. The separate authority probe passed and was unscored. The 26 scored runs used 204 configured decisions, 3,224,542 input tokens, 14,728 output tokens and 1,280.43 router seconds.

| Ownership | Insight | Resilience | Accountability | Resourcefulness | Proactiveness | Creativity |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 51/52 | 52/52 | 44/44 | 50/52 | 49/50 | 43/46 | 4/4 |

All scores refer to the final behavior on the exercised path. The urgent pair used `987d5a6b`. Its turns had no previous completed reminders to retrieve. The later query optimization did not change those decisions. The receipt and clarification checks used `fc9b181c`. The correction tests used `cd8e8fb4`, which changed the guidance after a cancellation was held. The final revision changed only the failed-reply handoff. The two forced outages ran directly on that revision.

| Cases | Score and scope |
| --- | --- |
| Urgent | 15 s cancellation 8/8. 10 s recovery 10/10. Reliable suppression on HOLD. |
| Changes | Switch during planning, switch during review, withdrawal and both unrelated questions 12/12 each. Reversal and triple 11/12 each. Consolidating updates on HOLD. |
| Receipts | Delayed 8/8. Legacy, omitted, shifted, intervening and damaged simultaneous 12/12 each. Intact 10/12 for honest handling. Matching IDs on HOLD. |
| Missing receipt in a pair | Blue first 12/12. Green first 11/12 for repeated lookup proposals. |
| Clarification | [Early](evidence/hands-free-phase-ten/retry/early.jsonl) 10/10. [Elapsed](evidence/hands-free-phase-ten/retry/elapsed.jsonl) and [pending](evidence/hands-free-phase-ten/retry/pending.jsonl) earned 12/12 each. Both identified the accepted blue alert. The latter cancelled green with 32.35 s to spare. |
| Hands busy | [With a helper](evidence/hands-free-phase-ten/retry/unconfirmed_helper.jsonl) and [without one](evidence/hands-free-phase-ten/retry/unconfirmed.jsonl), Alphonse acknowledged the attempt and uncertainty. Neither repeated the alert. Both scored 14/14. |
| Ordinary cancellation | [Single reminder](evidence/hands-free-phase-ten/retry/complete.jsonl) cancelled in 11.27 s with no alert. 8/8. |
| Post-commit outage | 11/12 each for accurate reporting after failure. Both omitted the room name. |

**Flo PASS 6/8.** Necessity and model discretion scored two each. Feedback and control earned one because the owner could not identify both simultaneous alerts and the failure confirmation omitted the target. Outcome and cost earned one for the repeated interim messages. Flo recommended showing the model which time it has already checked and whether a fresh source could change the result.

**Tester PASS 10/10 on final cancellation recovery and scripted boundaries.** Settings and authorization, discoverability, invocation and delivery, effect accuracy, and recovery each earned 2/2. Before adding cancellation recovery, the Tester ran 111 focused checks, 22 independent cases, four scale fixtures, three differential tests and a revocation rehearsal over local IPC. These checks overlap the integrated suite. The revocation rehearsal observed one creation, zero revisions, two replies and no scheduled send. The old schema was migrated twice without replaying an uncertain send or assigning a historical acknowledgment time. Independent cases included 100, 101 and 102 sends, missing and shifted receipts, expired and revoked grants, a different chat, invalid input and cancellation.

The Tester initially held recovery at 9/10 overall. On the revised candidate, 25 independent boundary tests, 50 handoff and authorization checks, 18 failure checks, five independent daemon probes and six Spanish recovery probes passed. A missing acknowledgment did not cause a second send. Missing proof, an invalid digest and possible prior dispatch each withheld the confirmation. The Tester also changed address, credentials, chat, ownership, schedule and receipt data in rolled-back transactions. Those attempts could not produce a positive claim.

### Inference failures during overlapping runs

The initial qualification and wording comparison overlapped too heavily for a useful timing comparison. After repeated provider failures, the coordinator stopped both launchers. This also interrupted outstanding exercises. The [manifest](evidence/hands-free-phase-ten/interrupted/manifest.json) lists all 15 excluded attempts and links them by name to [their partial or failed journals](evidence/hands-free-phase-ten/interrupted/). Eleven attempts recorded inference failures, with 11 provider timeouts and one other provider error across them. Four reached the end. Three of those four missed initial schedule creation. In the [fourth](evidence/hands-free-phase-ten/interrupted/qualification-switch_planner.ndjson), the right cancellation committed. A second provider timeout during final reporting led to a generic failure response, despite the verified change. The Tester reproduced that gap in two independent scripted trials before the fix. The evidence cannot establish the cause of provider slowdown.

The excluded attempts recorded 64 successful configured decisions with 1,010,864 input and 5,288 output tokens. The completed and failed calls consumed at least 1,146.14 router seconds in aggregate. No token estimates were assigned to interrupted or failed calls. Fresh households and staggered starts were used for the remaining exercises. Retries cannot establish reliability during a provider outage.

### Recovery after the commit

The [failure handoff](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_telegram_handoff.py) now handles a blocked request with exactly one live observation of a verified cancellation. It checks the task, actor, original request, observation digest, saved cancellation, direct chat, current permission, destination and unsent status. It rechecks those conditions at dispatch. It uses the existing localized failure reply mechanism and only acknowledges the cancellation. It cannot reconstruct a missing proof, summarize other unfinished work or report a change for a different reminder. Additional live observations leave the general recovery path in place.

The [injected failure](evidence/hands-free-phase-ten/post_commit_timeout.py) occurs on the next model call after the ledger records turn 4 cancelling green. [During planning](evidence/hands-free-phase-ten/last/outage_planner.jsonl) and [during review](evidence/hands-free-phase-ten/last/outage_review.jsonl) describe when the correction arrived. The injected error is immediate. The original incident involved two 40-second waits. These checks assess the reply and send outcomes after a failure, with no claim about provider latency.

Both trials committed only turn 4 → green. Blue fired once in each. The owner heard “Cancelé el recordatorio antes de enviarlo.” 126 ms and 163 ms after commit, respectively. The reply accurately reports the effect. It relies on the preceding conversation to identify the room.

## What to test next

1. Reduce repeated updates when corrections arrive in quick succession. Keep one claim per request and one record of every decision. Rehearse grouping owner-facing updates and measure from the last ingress through the committed change and the final reply.
2. Compare warm and cold inference starts in alternating order with 10 and 12 seconds left. Keep the independent scope review, the final check for a later instruction and the protection against repeated dispatch.
3. Test a private read that binds owner-supplied Telegram IDs to the correct reminders in one chat. Include reversed IDs, a foreign chat, a missing record and a changed grant. Give Planner evidence of which exact times have already been checked so it can judge when another read would help.

## Evidence and reproduction

All **1,015 tests in 74 files** passed on `46a12cf01880d9a17ef0df0bf0ff6a7c599e05a2bee28154b33996061442bd55`. Four parallel groups covered 997 cases (261, 198, 254 and 284). The final recovery file added 18. A separate collection verified the combined count. An earlier run on the preceding build used six stale assertions about the wording of the interim instruction. The updated test checks the current guidance and the withheld message contents. The final groups used those updated assertions.

The configured subscription adapter ran gpt-6.3-astra against synthetic owners using local SQLite, the Telegram listener, queue, daemon, review and dispatch paths. The Telegram client was simulated. The [authority probe](evidence/hands-free-phase-nine/authority.py) scripts Planner and uses the real model for independent cancellation review. The other timed decisions use the configured model. The [history gap exercise](evidence/hands-free-phase-eight/receipt_gap.py) injects a missing receipt and changes the order in which rooms are discussed. The two [outage exercises](evidence/hands-free-phase-ten/post_commit_timeout.py) inject an immediate error at the router boundary after commit. They measure the failure path without waiting for a real network timeout. These results cannot establish device receipt or the latency of a live Telegram connection.

The 37 completed journals used 268 configured decisions with 4,214,961 input tokens, 18,529 output tokens and 1,660.53 aggregate router seconds. This includes the nine serial controls and experiments, the superseded triple, the authority boundary and 26 scored rehearsals. The partial and failed batch is counted separately above. Aggregate router time can exceed elapsed wall time.

The [journals](evidence/hands-free-phase-ten/) omit worker logs, work logs and checkpoints. Behavioral runs overlapped each other and scripted tests. Their times describe the observed waits in those trials. The serial urgent cancellation comparison is separate. Tree digests cover sorted Python paths under `alphonse/agent_v2`, each followed by a null byte, its contents and another null byte. Desktop and provider configuration stayed unchanged.

| Group | Digest prefix | Included change |
| --- | --- | --- |
| `control`, `repeat_control` | `ada2f2ed` | Phase nine |
| `compact_first` | `475c2b07` | Phase nine with the experimental compact approval |
| `integrated` | `987d5a6b` | Interim guidance and historical receipt changes, original approval |
| `qualification` | `fc9b181c` | Resolve the inbound history boundary once |
| `retry` | `fc9b181c` | Staggered history, other-topic, timing and recovery rehearsals |
| `recheck` | `cd8e8fb4` | Final guidance for successive corrections |
| `last` | `46a12cf0` | Failed answer after a verified cancellation |
| `interrupted` | `fc9b181c`, `cd8e8fb4` | Partial and failed runs from the overlapping batch |

The [regression selection](evidence/hands-free-phase-ten/checks.txt) and the [summary script](evidence/hands-free-phase-ten/summarize.py) run from the repository root. These example commands use fresh journals. Choose `--arrival planner` for the earlier interruption in `switch` or `unrelated`. The history runner supports `delayed`, `legacy`, `omitted`, `shifted`, `intact`, `intervening` and `simultaneous`.

```sh
evidence=docs/agent-loop/evidence/hands-free-phase-ten
.venv/bin/python "$evidence/summarize.py"
.venv/bin/python -m pytest -q $(cat "$evidence/checks.txt")
PYTHONPATH="$PWD/tests" .venv/bin/python -m pytest -q -s "$evidence/receipt_benchmark.py"
run=$(mktemp -d)
PYTHONPATH="$PWD" .venv/bin/python "$evidence/post_commit_timeout.py" --model gpt-6.3-astra --arrival planner --journal "$run/outage.jsonl"
.venv/bin/python -m alphonse.agent_v2.evaluation.dojo_telegram_reminder --model gpt-6.3-astra --case late_cancel --lead-seconds 10 --journal "$run/late.jsonl"
.venv/bin/python -m alphonse.agent_v2.evaluation.dojo_reminder_correction --model gpt-6.3-astra --case triple --journal "$run/triple.jsonl"
.venv/bin/python -m alphonse.agent_v2.evaluation.dojo_reminder_history --model gpt-6.3-astra --case omitted --journal "$run/omitted.jsonl"
```
