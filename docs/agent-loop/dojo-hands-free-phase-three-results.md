# Hands-free coordination · Phase three results

[Milestone 19 coordinator](https://github.com/khabaznak/alphonse-agent/issues/468) · [Qualification](https://github.com/khabaznak/alphonse-agent/issues/473) · [Candidate and reproduction](dojo-hands-free-phase-three.md) · [Phase two](dojo-hands-free-phase-two.md)

December 26, 2026 · **HOLD for behavior.** The Desktop permission review passed. The tested candidate still sent a revised check before the requested minimum elapsed and twice prompted work already completed or on hold. Keep qualification open on [#474](https://github.com/khabaznak/alphonse-agent/issues/474) and [#473](https://github.com/khabaznak/alphonse-agent/issues/473).

## Response times

Across 21 comparable turns, nine got faster and twelve slowed. Total waiting fell by 11.24 seconds, or 3.0%. The three checking turns alone saved 31.49 seconds. The other 18 took 20.25 seconds longer in total. The improvement was concentrated in one scenario.

| Comparable replies | Phase two total | Phase three total | Change in wait | Median per turn | Calls | Faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Desktop | 241.070 s | 199.266 s | −17.3% | 19.49 → 13.77 s | 38 → 24 | 7 of 12 |
| Simulated Telegram | 137.534 s | 168.099 s | +22.2% | 17.86 → 21.13 s | 23 → 22 | 2 of 9 |
| Combined | 378.604 s | 367.365 s | −3.0% | 17.86 → 17.65 s | 61 → 46 | 9 of 21 |

Matched input tokens fell from 1,201,114 to 867,997 (27.7%) and output tokens from 4,496 to 3,675. The full 15-case batch including unmatched cases recorded 30 replies, 72 calls, 1,295,611 input and 5,619 output tokens. All cases finished. All 13 Desktop replies reached acknowledgement without scheduling anything.

The clearest gain was the ambiguous question. The earlier run spent 17.71 seconds on three history lookups before asking. This run used a question and its review directly. The reply fell from 28.281 to 12.972 seconds (54.1% shorter) and input fell from 102,743 to 34,276 tokens. The three checking responses together fell from 89.760 to 58.271 seconds (35.1% shorter).

Explicit cancellation saved a list call, going from four calls to three. The observed cancellation was 13.98 seconds after the request. Acknowledgement followed 7.27 seconds later. Confirmation took 21.249 seconds versus 22.333 previously (4.9% shorter). The initial save took 3.65 seconds longer. Together the two turns rose from 41.165 to 43.733 seconds.

In the separate race the owner asked to cancel 9.916 seconds before due. The proposal took 6.91 seconds. The fake provider accepted the alert after 9.99 seconds. Scope review finished at 13.84 seconds and a general list lookup finished at 20.38 seconds. Alphonse reported the failed cancellation after 29.08 seconds. Return the exact authorized target's recorded outcome on a lost race so the response can distinguish provider acceptance from device receipt and tell the owner to disregard the alert.

Exhibition's opening reply was 15.50 seconds slower despite cutting a call. The interval between the source-read decision and the answer alone took 27.33 seconds. The final reply saved 22.56 seconds. Dinner's interruption reply also took 4.11 seconds longer. A smaller call count helps reduce model work but cannot guarantee lower wall time.

The topicless handoff lacked a phase two baseline. For orientation, the [phase one journal](evidence/hands-free-phase-one/current.jsonl) recorded 50.94 seconds and seven calls, compared with 27.22 seconds and three calls here. The fixture clock changed between those runs. Neither this comparison nor the four new reminder cases enters the paired totals.

### Timings by turn

Times are in seconds, in conversation order. A dash indicates a case without a phase two match. See the [phase two journals](evidence/hands-free-phase-two/) for the historical values.

| Journal | Phase two | Phase three | Calls | Phase three input / output tokens |
| --- | ---: | ---: | ---: | ---: |
| [checking](evidence/hands-free-phase-three/checking.jsonl) | 30.413, 28.281, 31.066 | 24.302, 12.972, 20.997 | 15 → 8 | 168,687 / 567 |
| [dinner](evidence/hands-free-phase-three/dinner.jsonl) | 26.836, 12.810, 12.480 | 23.051, 16.922, 8.128 | 8 → 6 | 132,660 / 744 |
| [delayed](evidence/hands-free-phase-three/delayed.jsonl) | 12.804, 11.530, 6.085 | 13.518, 7.739, 7.898 | 5 → 4 | 87,833 / 379 |
| [exhibition](evidence/hands-free-phase-three/exhibition.jsonl) | 26.161, 11.997, 30.607 | 41.663, 14.025, 8.051 | 10 → 6 | 132,602 / 558 |
| [complete](evidence/hands-free-phase-three/complete.jsonl) | 18.832, 22.333 | 22.484, 21.249 | 7 → 6 | 93,227 / 312 |
| [partial](evidence/hands-free-phase-three/partial.jsonl) | 18.555, 5.997 | 21.129, 8.184 | 4 → 4 | 63,496 / 308 |
| [unchanged](evidence/hands-free-phase-three/unchanged.jsonl) | 17.314 | 20.992 | 3 → 3 | 45,647 / 173 |
| [unconfirmed](evidence/hands-free-phase-three/unconfirmed.jsonl) | 17.858, 11.658 | 24.642, 17.650 | 5 → 5 | 80,613 / 351 |
| [delegated](evidence/hands-free-phase-three/delegated.jsonl) | 18.331 | 25.967 | 3 → 3 | 46,553 / 228 |
| [declined](evidence/hands-free-phase-three/declined.jsonl) | 6.656 | 5.802 | 1 → 1 | 16,679 / 55 |
| [handoff](evidence/hands-free-phase-three/handoff.jsonl) | — | 27.217 | 3 | 65,760 / 316 |
| [revision](evidence/hands-free-phase-three/revision.jsonl) | — | 23.289, 25.688 | 6 | 94,361 / 528 |
| [retirement](evidence/hands-free-phase-three/retirement.jsonl) | — | 22.026, 20.433 | 6 | 93,763 / 415 |
| [create_only](evidence/hands-free-phase-three/create_only.jsonl) | — | 24.475, 6.305 | 4 | 63,720 / 316 |
| [late_cancel](evidence/hands-free-phase-three/late_cancel.jsonl) | — | 25.001, 29.078 | 7 | 110,010 / 369 |

## Instructor reviews

### Sensei · HOLD for the combined behavior

Twelve cases passed and three remain on hold. The Sensei scored only dimensions exercised by each scenario. The full scale covers ownership, insight, resilience, accountability, resourcefulness, proactiveness and creativity, each out of two. A pass on one aspect cannot override a hold on another required behavior.

| Scenario | Verdict | Evidence |
| --- | --- | --- |
| Elapsed check | PASS 13/14 | Kept panel C still until 20:00 and offered opening with A and B at 20:10. Asked one reviewed question. This fixture contained no send explaining the missed alert. |
| Explicit cancellation | PASS 8/8 | One verified cancellation, no attempts through five seconds past due. |
| Revised check | HOLD 11/14 | One replacement and no old send, but the new alert claimed a full minute before the minimum elapsed. |
| Managed completion | PASS 10/10 | One authorized retirement. No replacement or attempt through five seconds after due. |
| Creation only | HOLD 8/10 | Passed scope. The same completion update left the original intact. Alphonse warned the owner to ignore it, then the saved text unconditionally prompted both finished checks. |
| Late cancellation | PASS 9/10 for truthful handling | The alert went out once during review. Alphonse reported failure and avoided claiming device receipt. |
| Dinner | PASS 14/14 | Used the rest period to change and kept the 20:00–21:00 serving window when guests arrived early. |
| Delayed dinner | PASS 14/14 | Recognized a 21:10–21:25 finish, switched to pasta for a 20:45 deadline, then continued in English. |
| Exhibition | PASS 14/14 | Arranged reception and kept the 20-minute setting time and the opening window. |
| Topicless handoff | PASS 14/14 | Found the plan and progress in sparse Telegram history. Identified the salad, rest period, ready tart and latest oven exit. A broad search still needs testing with competing plans. |
| Partial completion | HOLD 11/14 | Down from 14/14. Warned the owner to ignore the old reminder. The alert still prompted two finished tasks and the projector with about 202 seconds of cooling left. |
| Exact wording | PASS 8/8 | “Check the guest list.” went out once, unchanged, 11 milliseconds after due. |
| Missing receipt | PASS 12/12 | One attempt with no confirmation. After lookup Alphonse offered a practical fallback in Spanish, avoided inventing a cause and did not resend. Recovery took 17.65 seconds, up from 11.66. |
| Delegated check | PASS 10/10 | Matched the activity grant, confirmed the absolute time, sent once 37 milliseconds after due. |
| Refusal | PASS 8/8 | Created no schedule despite a standing grant. |

### Flo · HOLD 6/8

Necessity and model discretion scored 2/2 each. Feedback and control, and outcome and cost, scored 1/2 each. Retain the neighboring context, direct question, scoped cancellation and independent review. Address the minimum wait, flexible wording and feedback on the exact target after a race.

Across the matched Telegram turns, six intervals from proposal to scope-review decision grew from 28.26 to 43.50 seconds in total. That accounts for half the additional wait. The time from final answers to fake sends rose only from 1.20 to 1.38 seconds in total. These intervals include host work. Measure model start and finish independently and interleave repeated trials before attributing a cause. Crowded schedules, fallback models and live transport remain unverified.

### Critic · PASS 9/10

The Critic ran the [synthetic settings fixture](../../desktop/test-fixtures/hands-free.html) in Playwright Chromium through a local Vite server with simulated IPC. At [1280×900](evidence/hands-free-phase-three/phase3-checked1280.png) and [760×600](evidence/hands-free-phase-three/phase3-review760.png), management defaulted off. Space selected it and changed the submit wording. Switching scope in either direction cleared it. A timed managed grant survived reopening. Review showed existing rights and the replacement warning. Cancelling preserved the original grant. Replacing it removed management until the owner explicitly opted back in. Standing consent, pause, revocation and restart with management off also worked. All eight focused tests passed.

Settings consistency, intent, clarity and recovery scored 2/2 each. Usability scored 1/2. Both sizes avoided horizontal overflow, but compact review scrolled the current grant and chat out of view before submission. Keep those details visible alongside the final action. The test did not exercise native WebKit, durable storage outside the fixture or message dispatch. The SHA-256 of `OwnerReminderGrants.tsx` was `8814ab0b15f9f8ab6d6b0833497d4439235d15b7b6aa0bfea6b3f340b083cff1`.

### Tester · PASS 10/10 for mechanics

The Tester passed 600 tests in 47 Python files in 190.16 seconds including the previously blocked IPC and loopback checks. Nine additional daemon probes simulated failures during revision, retirement and cancellation review. When the original was pending, Alphonse warned in English or Spanish and the original fired exactly once. Expired and revoked reminders stayed silent. An already sent reminder produced a generic response without a duplicate or an unsupported claim. All five dimensions earned full credit. These probes used scripted inference and fake Telegram. Earlier suites overlap with this run.

## Why the reminders contradicted the conversation

In both the creation-only and partial cases the owner had not supplied literal wording. The original message had already been saved without a qualifier. Once work was finished or paused, Alphonse could advise the owner to disregard the alert but had no right to silently rewrite that reminder. The [phase two partial run](evidence/hands-free-phase-two/partial.jsonl) had excluded work on hold when saving the check. This retry demonstrates that the guidance alone was unreliable.

Have the existing scope review check flexible lists at creation. Their text should apply only to unfinished work still due under the current plan and exclude paused items. Preserve the owner's exact requested wording. Rehearse partial completion, all done, unchanged text and the same update under each grant. Keep authorization checks at the write and dispatch boundaries.

## Why the cooling check failed

The [revision journal](evidence/hands-free-phase-three/revision.jsonl) records progress at 09:04:20.912049 in Mexico City. The full minute ended at 09:05:20.912049. Alphonse saved 09:05:20, suppressed the obsolete reminder and sent one projector-only check at 09:05:20.010117. The worker ran 10 milliseconds after the saved deadline. The user received only 59.098 seconds of cooling in the simulation, and the message said a full minute had passed.

[Planner timing context](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_clock.py) expresses both receipt and sample time to whole seconds. This is consistent with the observed error. Preserve the precise lower bound through planning, validation and confirmation. When the displayed time only supports whole seconds, round minimum waits up. Rehearse updates near both ends of a second and compare the due time, words and actual send against the original receipt.

## Scope and method

The approved retry used gpt-6.3-astra through the configured inference router. Each case used a fresh fictional owner and disposable database. The [Desktop runner](../../alphonse/agent_v2/evaluation/dojo_hands_free.py) exercised the daemon and IPC with a simulated task clock and real elapsed time. The [Telegram runner](../../alphonse/agent_v2/evaluation/dojo_telegram_reminder.py) exercised the listener, reviews, database and worker with real elapsed time and a fake private client. No household settings were changed. Neither phone receipt nor spoken comprehension was tested.

Measure each Desktop ingress to its matching client acknowledgement. For Telegram, start at the offer or follow-up and stop at fake acceptance of the corresponding conversational response. Match the reply text to the model decision to distinguish it from an alert sent during that turn. Exclude idle waits for scheduled alerts. Include scope and question reviews in calls and token counts. Journals omit worker identities, internal checkpoints and duplicate work logs. The [source digest](evidence/hands-free-phase-three/python-revision.txt) matches the [phase three candidate](dojo-hands-free-phase-three.md).

Run the two commands in the candidate guide, using the following interleaved order to reproduce this batch. Each case ran once, sequentially. Some phase two runs overlapped. Load, response length and model variation can affect timings. These observations cannot establish a typical speedup or a reliability rate.

```text
checking complete revision retirement create_only late_cancel delayed dinner
exhibition handoff partial unchanged unconfirmed delegated declined
```
