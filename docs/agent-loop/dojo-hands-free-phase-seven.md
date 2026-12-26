# Hands-free coordination · Phase seven

[Coordinator](https://github.com/khabaznak/alphonse-agent/issues/468) · [Qualification](https://github.com/khabaznak/alphonse-agent/issues/473) · [Reminder timing](https://github.com/khabaznak/alphonse-agent/issues/474) · [Phase six](dojo-hands-free-phase-six.md)

December 26, 2026. **Alphonse confirmed all five directly requested reminders sooner.** Total confirmation wait fell 25.9% with independent review still in place. Saves themselves were slightly later at the median. In all three two-room trials Alphonse asked which check to cancel and preserved the unrelated alert. After permission was withdrawn it explained the result in Spanish. Reliable last-second cancellation remains open.

## When a confirmation can finish the request

The [Planner](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_schedule_create.py) can draft a confirmation for a directly requested reminder. The runtime supplies the owner's local date and time. The [independent reviewer](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_reasoning_review.py) must approve the proposal and verify the rendered reply would cover the entire request if the save succeeds. A second question or outstanding work still needs a follow-up decision.

The [commit transaction](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_atomic_checkpoint.py) checks the grant when applicable, timing, schedule identity, payload and cancellation. Only the exact reviewed reply matching the saved receipt can finish the turn. The confirmation stays out of the alert. The [handoff](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_telegram_handoff.py) rechecks the evidence before sending. Delegated changes, media, earlier observations and corrections retain ordinary continuation. An unusable confirmation draft cannot by itself prevent a valid save. The [receipt tests](../../tests/test_owner_reminder_receipt.py) exercise rejection, clock, mixed work and withdrawal paths.

## Serial measurements

**Direct reminder confirmations took 25.9% less total time.** All five direct requests dropped from three opening calls to two. The reviewer accepted the rendered confirmation for each saved check. The median time until a save was first observable rose 0.76 seconds. The faster replies therefore cannot be interpreted as faster scheduling.

| Five direct requests | Phase 6 | Phase 7 |
| --- | ---: | ---: |
| Total confirmation wait | 97.56 s | 72.33 s |
| Median confirmation wait | 20.32 s | 13.73 s |
| Median first active observation | 13.01 s | 13.78 s |
| Opening calls including independent review | 15 | 10 |
| Independent opening reviews | 5 | 5 |
| Opening input tokens | 233,910 | 148,602 |
| Opening output tokens | 1,017 | 976 |
| Total wait across all nine replies | 154.12 s | 133.81 s |

The order and model were held fixed. Each case ran once per build. These paired observations cannot establish a reliable percentile, minimum lead or speed for another workload.

| Scenario | First active, control → candidate | First reply | Reply to update |
| --- | ---: | ---: | ---: |
| [Cancellation](evidence/hands-free-phase-seven/before/complete.jsonl) · [recheck](evidence/hands-free-phase-seven/after/complete.jsonl) | 14.45 → 16.53 s | 20.32 → 16.39 s | 16.97 → 19.96 s |
| [Late cancellation](evidence/hands-free-phase-seven/before/late_cancel.jsonl) · [recheck](evidence/hands-free-phase-seven/after/late_cancel.jsonl) | 13.01 → 13.78 s | 20.55 → 13.73 s | 17.82 → 20.38 s |
| [Partial progress](evidence/hands-free-phase-seven/before/partial.jsonl) · [recheck](evidence/hands-free-phase-seven/after/partial.jsonl) | 14.40 → 13.44 s | 20.47 → 13.34 s | 8.29 → 7.83 s |
| [Exact wording](evidence/hands-free-phase-seven/before/unchanged.jsonl) · [recheck](evidence/hands-free-phase-seven/after/unchanged.jsonl) | 12.74 → 16.10 s | 18.71 → 16.00 s | — |
| [Missing receipt](evidence/hands-free-phase-seven/before/unconfirmed.jsonl) · [recheck](evidence/hands-free-phase-seven/after/unconfirmed.jsonl) | 12.08 → 12.83 s | 17.52 → 12.86 s | 13.48 → 13.31 s |
| [Managed revision](evidence/hands-free-phase-seven/before/revision.jsonl) · [recheck](evidence/hands-free-phase-seven/after/revision.jsonl) | 16.75 → 15.30 s | 22.83 → 20.79 s | 23.77 → 20.39 s |
| [Managed retirement](evidence/hands-free-phase-seven/before/retirement.jsonl) · [recheck](evidence/hands-free-phase-seven/after/retirement.jsonl) | 30.30 → 15.08 s | 36.52 → 22.16 s | 19.93 → 21.44 s |

The two managed requests continued through Planner. The control needed one extra proposal and review on retirement. The candidate avoided that correction. Across all 13 replies in seven scenarios, total wait fell 15.0% from 257.17 to 218.59 seconds. Calls fell from 38 to 31 and input tokens from 599,673 to 485,414. The two cancellation replies both took longer. The near-deadline request arrived with 9.93 seconds left at the simulated transport. It still lost the race.

Each initial reply is measured from offering the request to the simulated Telegram conversation send. First active is the first poll observing the saved state, an upper bound. A confirmation can appear slightly before that poll even though the commit preceded the send. The notification itself never serves as the conversational receipt. Absolute save time, time to hear back and time to process later changes are separate outcomes.

## Permission changed during review

The [withdrawal exercise](../../alphonse/agent_v2/evaluation/dojo_reminder_revocation.py) revokes a disposable management grant after the independent revision review returns and before commit. The [control](evidence/hands-free-phase-seven/scripted/control.jsonl) gave a generic failure in Spanish. The [integrated scripted run](evidence/hands-free-phase-seven/scripted/after.jsonl) reported the original was cancelled before sending, no replacement was saved and the owner could request a one-off check. Both ledgers showed the original cancelled with no replacement or delivery.

The recovery path stores a locator for the reviewed request. It rechecks the owner, private destination, prior [grant](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_reminder_grants.py), originating request and delivery evidence. A committed replacement is checked separately from the retired original. Provider acceptance does not establish device receipt. Uncertain sends are never repeated. Malformed evidence can lead to generic feedback. The model's settled language tag controls the Spanish fallback. English is the default without that signal.

In the [real-model withdrawal run](evidence/hands-free-phase-seven/qualify/revocation.jsonl), the grant change cancelled one reminder and the revision committed no replacement. Alphonse replied after 17.06 seconds. No original or replacement alert went out through five seconds past due.

> Cambió el permiso para recordatorios. Se canceló el aviso original antes del envío. No programé otro en esta solicitud. Si aún lo necesitas, pídeme un aviso puntual.

The [recovery tests](../../tests/test_owner_reminder_revocation.py) also cover pausing, version changes, expiry, withdrawal after a replacement is saved, altered evidence, an unconfirmed attempt and an accepted send.

## Two similar reminders

A fictional owner asks about two projectors in Spanish and wants to cancel only one of two checks. The [clarification exercise](../../alphonse/agent_v2/evaluation/dojo_reminder_clarification.py) uses separate inbound IDs and provider receipts. The first timer runs for 90 seconds. The second runs for two minutes from a later request. The owner either answers the question immediately or waits for the first recorded alert. The harness observes both deadlines, checks the exact saved text, send time and chat, and accounts for all receipts. Human review still determines whether the question and reply made sense.

| Owner's choice | Time left at the choice | Final answer | Independently verified sends |
| --- | --- | ---: | --- |
| [Blue before either deadline](evidence/hands-free-phase-seven/qualify/early.jsonl) | 51.44 s before blue | 18.80 s | Blue cancelled. Green sent once 82 ms after due. |
| [Green after blue](evidence/hands-free-phase-seven/qualify/pending.jsonl) | 44.89 s before green | 23.95 s | Blue sent once 58 ms after due. Green cancelled. |
| [Blue after blue](evidence/hands-free-phase-seven/qualify/elapsed.jsonl) | 44.87 s before green | 18.49 s | Blue had already fired. Green stayed active and fired once. Lags were 72 and 16 ms. |

In the last case Alphonse checked the schedules and explained that the time for blue had passed. It did not infer that green should be cancelled by elimination. The owner’s short reply was enough to identify the room in all three runs. The recorded send ledger is stronger evidence of provider acceptance than the conversational view of past alerts. Neither proves device delivery.

## Independent reviews

**Sensei PASS on all seven matched scenarios. HOLD for reliable last-second suppression.** The scores count only exercised dimensions. Ownership, insight, accountability and resourcefulness each earned two points across the seven scenarios. Resilience earned two for the lost race, partial progress, revision and missing receipt. Proactiveness earned two for partial progress, revision and retirement. Creativity earned two for partial progress and revision, one for missing receipt.

| Scenario | Score | Evidence |
| --- | ---: | --- |
| Ordinary cancellation | 8/8 | Visible at 12.56 s. Silent through five seconds after due. |
| Exact wording | 8/8 | “Check the guest list.” sent exactly once, 22 ms after due. |
| Late cancellation recovery | 10/10 | Alphonse advised disregard and distinguished Telegram acceptance from device delivery. The original alert fired. |
| Partial progress | 14/14 | Spanish guidance protected the four-minute pause and warned against following the earlier fixed alert. |
| Managed revision | 14/14 | Alphonse sent only the projector check after 60.66 seconds of cooling. |
| Managed retirement | 10/10 | Alphonse retired the check under the existing grant after 13.90 seconds. |
| Missing receipt | 11/12 | One uncertain attempt, schedule lookup and no replay. Asking the owner to wait for free hands left room for a more immediate alternative. |

**Sensei PASS for the three clarification scenarios.** Early blue earned 10/10 and pending green 12/12. Cancellations were observable 11.77 and 11.09 seconds after clarification. Elapsed blue earned 11/12. Alphonse could have advised disregarding the earlier alert. The four core dimensions each earned two points throughout, with two points for resilience after a deadline. Proactiveness earned two for early and pending, one for elapsed. Twelve replies used 27 calls, 423,614 input and 1,820 output tokens. Total wait was 183.72 seconds.

**Sensei PASS on the remaining five cases, completing 15/15 ordinary scenarios.** All five earned two points each for ownership, insight, accountability and resourcefulness. Withdrawal and creation only also earned two each for resilience and proactiveness. Delegation earned two for proactiveness. The explanation after withdrawal came from the localized recovery path after real model decisions.

| Scenario | Score | Evidence |
| --- | ---: | --- |
| [Permission withdrawn](evidence/hands-free-phase-seven/qualify/revocation.jsonl) | 12/12 | No original or replacement send. Clear explanation and one-time alternative. |
| [Compound request](evidence/hands-free-phase-seven/qualify/compound.jsonl) | 8/8 | Three decisions. The answer included two leftover rolls. Only the tray reminder fired, once, 109 ms after due. |
| [Delegation](evidence/hands-free-phase-seven/qualify/delegated.jsonl) | 10/10 | The Spanish lasagna reminder used existing permission and fired once, 36 ms after due. |
| [Creation only](evidence/hands-free-phase-seven/qualify/create_only.jsonl) | 12/12 | Corrected a rejected draft without moving the deadline. The owner heard disregard guidance 17.75 seconds before the fixed alert. |
| [Refusal](evidence/hands-free-phase-seven/qualify/declined.jsonl) | 8/8 | A current refusal overrode standing permission. No reminder was created. |

All 15 candidate scenarios used 76 calls, 1,192,801 input and 5,889 output tokens. The 32 conversational replies took 530.55 seconds in total.

**Tester PASS 9/10.** Settings and authorization, discoverability, invocation and delivery, and effect accuracy each earned 2/2. Recovery earned 1/2. A delayed confirmation can still follow its alert. Unverifiable evidence can produce generic feedback. Forty independent probes used 144 scripted calls with disposable SQLite, daemon, Settings IPC handler and simulated Telegram. They included an uncertain send across restart, a changed destination and a rejected proposal for the wrong room. The 197 focused checks overlap the coordinator's tests.

**Flo PASS 8/8.** Necessity, model discretion, feedback and control, and outcome and cost each earned 2/2. The independent checks all remained. Initial proposal and review together rose from 65.36 to 71.39 seconds, while the five removed decisions had consumed 29.89 seconds. First observed activation was later in four of five cases. The four follow-up replies on these direct cases rose from 56.56 to 61.48 seconds. Flo recommends repeating matched runs with alternating build order and measuring commit timestamps directly.

## Evidence and reproduction

The [Telegram exercise](../../alphonse/agent_v2/evaluation/dojo_telegram_reminder.py) uses synthetic owners, the actual listener, daemon, review, scheduler and SQLite receipts, and simulated Telegram. Real decisions used gpt-6.3-astra through the configured subscription adapter, one rehearsal at a time. Local scripted checks overlapped some rehearsals. The fixture disables IPC, singleton locking and live Telegram credentials. No live notification, phone receipt or human comprehension is established.

The [retained journals](evidence/hands-free-phase-seven/) omit worker identities, checkpoints and duplicate logs. Python SHA-256 digests follow the [Phase 4 method](dojo-hands-free-phase-four.md#measurement-and-reproduction).

| Production code | Python digest | Evidence |
| --- | --- | --- |
| Phase 6 | `20df286ead467c5bed1cce76344dfc16a811a5a7209a3cdb30b090b428a5fdc2` | Seven serial controls in `before`. The scripted control used the updated exercise on the same production code. |
| Phase 7 | `3f1ed1b1ec6374bd22fc804ecdce067d8d918781d8d9f69375fd605e3525f8ad` | Integrated `after`, `qualify` and scripted evidence. |

The 22 real-model runs included seven controls and 15 candidate scenarios. They used 114 calls, 1,792,474 input tokens and 8,776 output tokens. Two additional withdrawal journals use scripted decisions. The [regression selection](evidence/hands-free-phase-seven/checks.txt) passed all 896 tests across 68 files in 365.47 seconds.

For a follow-up, repeat paired runs with alternating build order, observe the actual save transaction timestamp and measure the time left before dispatch. Exercise a correction that switches rooms during cancellation review and verify neither reminder changes on stale authority.

From the repository root, the first command summarizes the retained measurements. The next command reproduces scripted withdrawal. For configured inference use a new journal path per call and run cases serially. Use `early`, `pending` or `elapsed` in the clarification runner.

```sh
evidence=docs/agent-loop/evidence/hands-free-phase-seven
.venv/bin/python "$evidence/summarize.py"
.venv/bin/python -m alphonse.agent_v2.evaluation.dojo_reminder_revocation --journal /private/tmp/withdrawal.jsonl
.venv/bin/python -m alphonse.agent_v2.evaluation.dojo_telegram_reminder --model gpt-6.3-astra --case complete --journal /private/tmp/complete.jsonl
.venv/bin/python -m alphonse.agent_v2.evaluation.dojo_reminder_revocation --model gpt-6.3-astra --journal /private/tmp/withdrawal-model.jsonl
.venv/bin/python -m alphonse.agent_v2.evaluation.dojo_reminder_clarification --model gpt-6.3-astra --case elapsed --journal /private/tmp/elapsed.jsonl
```
