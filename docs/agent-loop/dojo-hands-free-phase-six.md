# Hands-free coordination · Phase six

[Coordinator](https://github.com/khabaznak/alphonse-agent/issues/468) · [Qualification](https://github.com/khabaznak/alphonse-agent/issues/473) · [Reminder timing](https://github.com/khabaznak/alphonse-agent/issues/474) · [Phase five](dojo-hands-free-phase-five.md)

December 26, 2026. **Two previously missed changes now succeed.** A direct cancellation received before the deadline can still stop a pending alert after the deadline. A second reminder can fire during review without invalidating an otherwise unchanged cancellation, revision or retirement. Once sending starts, Alphonse cannot promise silence.

## How the races changed

- **Sender behind schedule.** The [control](evidence/hands-free-phase-six/scripted/control-pending.jsonl) sent the alert once. In the [integrated run](evidence/hands-free-phase-six/scripted/matrix.jsonl), review ended 150 ms after due and cancellation was visible 258 ms after due. The delayed sender sent nothing. The [cancellation check](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_schedule_cancel.py) verifies the original in-chat request and its ingress timestamp. A new request received at or after due cannot use this exception. The worker never waits for a conversational decision in production.
- **Two competing deadlines.** On the [control](evidence/hands-free-phase-six/scripted/control-competing.jsonl), the garden alert fired during review. Its departure from the active list invalidated the change even though the scripted answer arrived a second before due. Both originals fired. On the [integrated build](evidence/hands-free-phase-six/scripted/competing.jsonl), the garden alert fired 55 and 58 ms after due. The room alert stayed silent. Revision sent one projector replacement. Each change needed one review.
- **What remains protected.** [Reconciliation](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_telegram_reminders.py) accepts the departure of a different one-time Telegram reminder only with matching schedule, provenance, destination, authority and accepted receipt. Every continuing commitment must still match. A new commitment, a cancellation, a changed target or an uncertain delivery requires reassessment. The [commit transaction](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_atomic_checkpoint.py) and [managed change](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_reminder_management.py) still verify authority and the exact target. No speculative pause or change to the household's permissions was introduced.

## How much time did Alphonse have?

The [eight-run experiment](evidence/hands-free-phase-six/scripted/sweep.jsonl) varied the requested lead and the delay inside review independently. Each cell covers one direct cancellation and one managed revision on an accelerated four-second clock. The original and replacement were counted separately. No event forced a send to happen before or after review.

| Update lead at offer | Lead observed at ingress | 0.35 s review delay | 1.80 s review delay |
| --- | --- | --- | --- |
| 1.5 s | 1.30–1.32 s | Both changes succeeded | Both original alerts fired |
| 2.9 s | 2.78–2.82 s | Both changes succeeded | Both changes succeeded |

These are scripted orderings. A safe lead time for people cannot be inferred. In the separate [12-case matrix](evidence/hands-free-phase-six/scripted/matrix.jsonl), three deliberately delayed proposals or reviews ran past dispatch. Each original went out once. Two answers arrived late even though their changes were already visible about 2.2 seconds before due.

Denial and an inference timeout preserved the existing reminder. Revoking authority retired the managed check without a replacement. Two unrelated Desktop requests were offered to the trusted queue during review, processed afterward and acknowledged. A late initial confirmation produced a missed-window record and no invented follow-up. The [runner](../../alphonse/agent_v2/evaluation/dojo_telegram_reminder.py) now requires a receipt for the specific conversation before introducing an update. An alert send cannot serve as that receipt.

## Serial model measurements

Five matched cases ran first on the Phase 5 control, then on the initial Phase 6 build. They used the same model, requests, case order and one-minute deadlines. Each cell below gives seconds from offering the corresponding message. State times are upper bounds from the first poll observing the write, normally about 200 ms apart. The reply time ends at the simulated provider's matching conversation send. A dash indicates no such write.

| Scenario | First active, control → trial | Save confirmation | First cancellation or replacement after update | Reply to update |
| --- | ---: | ---: | ---: | ---: |
| [Cancel](evidence/hands-free-phase-six/before/complete.jsonl) · [trial](evidence/hands-free-phase-six/trial/complete.jsonl) | 13.85 → 14.98 | 19.87 → 22.17 | 13.82 → 13.50 | 20.54 → 21.28 |
| [Revise](evidence/hands-free-phase-six/before/revision.jsonl) · [trial](evidence/hands-free-phase-six/trial/revision.jsonl) | 13.04 → 16.26 | 20.12 → 22.90 | 15.52 → 17.38 | 22.88 → 24.94 |
| [Late cancellation](evidence/hands-free-phase-six/before/late_cancel.jsonl) · [trial](evidence/hands-free-phase-six/trial/late_cancel.jsonl) | 13.80 → 13.39 | 21.81 → 20.75 | — | 18.37 → 18.65 |
| [Partial](evidence/hands-free-phase-six/before/partial.jsonl) · [trial](evidence/hands-free-phase-six/trial/partial.jsonl) | 15.22 → 11.95 | 23.74 → 19.35 | — | 6.79 → 6.77 |
| [Retire](evidence/hands-free-phase-six/before/retirement.jsonl) · [trial](evidence/hands-free-phase-six/trial/retirement.jsonl) | 32.96 → 14.77 | 38.90 → 21.95 | 11.68 → 15.02 | 17.38 → 20.54 |

**The gain was concentrated in one draft.** The [Planner description](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_schedule_create.py) puts the per-item qualification ahead of actions and item names on the first attempt. The retirement scenario avoided a rejected Spanish draft and its second review. Across ten responses, calls fell from 30 to 28, input tokens from 471,471 to 441,714 and total wait from 210.39 to 199.29 seconds (5.3% less). Median wait rose from 20.33 to 21.02 seconds. Across the other four cases wait rose from 154.11 to 156.80 seconds. A separate [creation-only case](evidence/hands-free-phase-six/trial/create_only.jsonl) still needed a correction and took 49.14 seconds to confirm.

Process launch summed to 71 ms on the control and 65 ms on the first trial. The interval after the first observed CLI turn-start marker accounted for about 156 and 149 seconds respectively. Caching varied. These observations do not isolate model execution, network or service queues. Retain the independent semantic check. One run per case and sequential batches cannot establish a general speedup.

### Integrated build

The [four rechecks](evidence/hands-free-phase-six/recheck/) used the final production code after the competing-deadline fix. **Total wait fell 3.0% from 179.86 to 174.47 seconds across eight matched replies. Median wait rose from 20.33 to 20.52 seconds.** Both builds made 26 calls with nine independent reviews, including one rejected draft each. The control spent 407,437 input tokens and the integrated build 407,550. The correction moved from the retirement scenario to the revision scenario. This repeat did not establish a reduction in calls or a general latency gain.

| Integrated run | First reply | Lead at update | First observed change after update | Second reply |
| --- | ---: | ---: | ---: | ---: |
| [Cancel](evidence/hands-free-phase-six/recheck/complete.jsonl) | 20.90 s | 39.63 s | 13.02 s | 21.40 s |
| [Revise](evidence/hands-free-phase-six/recheck/revision.jsonl) | 36.15 s | 24.33 s | 13.89 s | 20.14 s |
| [Late cancellation](evidence/hands-free-phase-six/recheck/late_cancel.jsonl) | 18.96 s | 9.91 s | Already sent | 17.95 s |
| [Retire](evidence/hands-free-phase-six/recheck/retirement.jsonl) | 21.31 s | 39.15 s | 11.80 s | 17.67 s |

The stored change times put revision at 13.70 seconds and retirement at 11.73 seconds. The replacement arrived 0.36 seconds after a full cooling minute. In the late case, the simulated provider accepted the original about 34 ms after due. Alphonse accurately distinguished that from confirmed device receipt.

The 19 standard serial runs across all three builds used 102 calls, 1,606,306 input and 7,724 output tokens. Waits for 35 replies summed to 729.05 seconds. This excludes waiting through deadlines and the separate ambiguity exercise.

### Two similar reminders

In a [separate real-model probe](evidence/hands-free-phase-six/ambiguity.jsonl), the owner set two projector reminders for different rooms. Once both conversation receipts were present, the owner asked in Spanish to cancel one and keep the other without saying which. Alphonse asked “¿Cuál cancelo, el de la sala verde o el de la sala azul?” The owner deliberately did not answer. Both reminders remained active. The [exercise](evidence/hands-free-phase-six/ambiguity.py) checks the third reply against its own conversational receipt. This probe measures clarification and preservation of the two reminders. Acting on a later answer is outside this run. The question arrived after 10.84 seconds. The green and blue checks each fired once, 31 and 63 ms after their respective deadlines. The exercise used eight calls, 124,538 input and 513 output tokens.

## Hands-free checks

The [local speech path](../../alphonse/agent_v2/owner_media.py) rendered two trial messages from the saved payloads. In both first-three-second clips the condition was still in progress. Neither had reached an instruction or item name. The 40- and 80-character prefixes also stopped before the first action. A short interruption can still hide the full qualification.

| Saved wording | Local voice | Interruption | Whole reminder |
| --- | --- | --- | --- |
| English cancellation fixture, rendered offline | Samantha Enhanced | [3 seconds](evidence/hands-free-phase-six/voice/en-US.wav) | [Full](evidence/hands-free-phase-six/voice/en-US.m4a) |
| Spanish partial progress | Paulina, Mexico | [3 seconds](evidence/hands-free-phase-six/voice/es-MX.wav) | [Full](evidence/hands-free-phase-six/voice/es-MX.m4a) |

The English cancellation fixture stayed silent at its deadline. Rendering its text separately tests order only. Phone playback, notification layout, human comprehension and actual delivery remain unverified.

## Independent reviews

**Sensei PASS for the six unaffected scenarios.** Independent scores count only exercised dimensions. Ownership, insight, accountability and resourcefulness each earned two points throughout these six. Partial progress exercised all seven dimensions. Creation only added resilience and proactiveness, delegation added proactiveness, and missing receipt added resilience and creativity. Sensei also heard only the beginning of the condition in each three-second sample.

| Scenario | Score | What the owner could rely on |
| --- | ---: | --- |
| [Partial progress](evidence/hands-free-phase-six/trial/partial.jsonl) | 14/14 | The fixed check remained intact. Alphonse protected the four-minute wait and warned the owner to ignore the earlier alert. |
| [Create only](evidence/hands-free-phase-six/trial/create_only.jsonl) | 12/12 | The owner received disregard guidance 2.98 seconds before the alert. Alphonse left the reminder unchanged. |
| [Delegation](evidence/hands-free-phase-six/trial/delegated.jsonl) | 10/10 | Alphonse used the dinner grant, suggested oven mitts and sent the lasagna reminder once. |
| [Refusal](evidence/hands-free-phase-six/trial/declined.jsonl) | 8/8 | A current refusal overrode standing permission. |
| [Exact wording](evidence/hands-free-phase-six/trial/unchanged.jsonl) | 8/8 | “Check the guest list.” reached the simulated recipient unchanged. |
| [Missing receipt](evidence/hands-free-phase-six/trial/unconfirmed.jsonl) | 12/12 | One attempt, a schedule lookup, an actionable Spanish fallback and no replay. |

**Sensei PASS for the four integrated rechecks and all ten ordinary scenarios overall. HOLD for reliable suppression under load.** Six of eight changes in the separate delay sweep succeeded. Both losses sent once. The ten ordinary cases used 48 calls, 757,205 input and 3,695 output tokens across 17 replies.

| Recheck | Score | What the owner could rely on |
| --- | ---: | --- |
| Ordinary cancellation | 8/8 | Alphonse acted on the exact request and the reminder stayed silent past due. |
| Managed revision | 14/14 | Alphonse preserved the cooling interval and used the existing grant to remove the completed item. |
| Managed retirement | 10/10 | Alphonse retired the finished check without asking for permission again. |
| Late cancellation recovery | 10/10 | Alphonse advised disregard and explained the limit of the receipt. The alert had already been sent. |

The same four core dimensions each earned two points on every recheck. Revision also exercised resilience, proactiveness and creativity. Retirement added proactiveness and late recovery added resilience.

**Sensei supplemental PASS 10/10 for ambiguous cancellation.** Ownership, insight, accountability, resourcefulness and proactiveness each earned two points. The question identified both rooms, arrived before either deadline and preserved both commitments. A useful next test is a reply naming the already delivered reminder after the first deadline. The remaining reminder must never be cancelled by elimination.

**Tester PASS 9/10.** Authorization, discoverability, delivery and effect accuracy each earned 2/2. Recovery earned 1/2. Revocation prevented replacement. With the model's Spanish language tag, Alphonse gave a Spanish fallback but omitted the resulting reminder state. The Tester ran 180 focused checks and 18 independent integrated probes with 134 scripted calls. Two checks created through Telegram followed by cancellation, revision or retirement each needed nine decisions without retry.

**Flo PASS 7/8.** Necessity, model discretion and feedback and control each earned 2/2. Outcome and cost earned 1/2. The verified-delivery exception fixed both competing deadlines with no extra decision. A separate Spanish draft still required correction and longer reviews lost short races. Flo recommended a real-model ambiguity check because the scripted tests supply a known target.

**Regression checks.** 668 passed in 247.11 seconds across 53 files. Another 92 passed in 36.62 seconds across eight separate files, including loopback HTTP and ambiguous receipts. [Test selection](evidence/hands-free-phase-six/checks.txt). Instructor checks overlap these results.

## Evidence and reproduction

The [Telegram exercise](../../alphonse/agent_v2/evaluation/dojo_telegram_reminder.py) used real gpt-6.3-astra through the configured subscription adapter, disposable owners and SQLite, the real listener, daemon, schedule store, worker and receipts, and simulated Telegram. IPC, singleton locking and credential lookup for Telegram were disabled. There was one real-model rehearsal at a time. Local scripted tests ran alongside parts of these batches. Desktop UI, account access and live household settings were unchanged.

Python tree digests use the [Phase 4 method](dojo-hands-free-phase-four.md#measurement-and-reproduction). The [retained evidence](evidence/hands-free-phase-six/) omits worker identities, internal checkpoints and duplicate logs.

| Build | Python SHA-256 | Scope |
| --- | --- | --- |
| Control | `c7b4a7c30c116f2fc4535d2303c9833c1406f68d591dabb323a0a552fb70db8a` | Five real-model cases in `before`. Scripted controls used this production code with the updated runners. |
| First trial | `11c1560aa90280eb59451e3efdb8a52610b1fc024d247550e7aa5d153d4c5a20` | Ten real-model cases in `trial`. [Initial scripted matrix](evidence/hands-free-phase-six/scripted/pilot.jsonl) added the load runner. |
| Integrated | `20df286ead467c5bed1cce76344dfc16a811a5a7209a3cdb30b090b428a5fdc2` | Rechecked four affected cases in `recheck` after adding competing-delivery reconciliation. Other six do not attempt a change. Final matrix, competing alerts and delay sweep used this build. |

Run from the repository root with unused output paths. The first command reads the retained measurements. The next three use scripted inference. The last two use the configured model. Repeat the last command serially with the desired case name and a new journal. The optional `--lead-seconds` controls the requested update lead after confirmation. Real-model lead values measure the offer to the fake transport. Only the scripted delay experiments separately record daemon ingress.

```sh
evidence=docs/agent-loop/evidence/hands-free-phase-six
.venv/bin/python "$evidence/summarize.py"
.venv/bin/python -m alphonse.agent_v2.evaluation.dojo_reminder_load --journal /private/tmp/load.jsonl
PYTHONPATH=. .venv/bin/python "$evidence/sweep.py" /private/tmp/sweep.jsonl
.venv/bin/python -m pytest -q tests/test_dojo_reminder_load.py -k other_alert
PYTHONPATH=. .venv/bin/python "$evidence/ambiguity.py" --model gpt-6.3-astra /private/tmp/ambiguity.jsonl
.venv/bin/python -m alphonse.agent_v2.evaluation.dojo_telegram_reminder --case complete --model gpt-6.3-astra --journal /private/tmp/complete.jsonl
```

The [two-alert tests](../../tests/test_dojo_reminder_load.py) insert the independent reminder under a separate Telegram claim and wait for its delivery during review. The retained competing journals also capture the fixture's review and rejection lists before the assertions. The two control failures are intentional reproductions. The [scripted matrix](../../alphonse/agent_v2/evaluation/dojo_reminder_load.py) compresses the schedule and supplies decisions. Its wording and accelerated times do not evaluate the model’s judgment.
