# Hands-free coordination · Phase four

[Milestone 19](https://github.com/khabaznak/alphonse-agent/issues/468) · [Qualification](https://github.com/khabaznak/alphonse-agent/issues/473) · [Reminders](https://github.com/khabaznak/alphonse-agent/issues/474) · [Phase three evidence](dojo-hands-free-phase-three-results.md)

December 26, 2026. **The three prior failures passed on this candidate.** The [reminder safeguards](dojo-reminder-timing.md#phase-four-safeguards) keep existing authority boundaries. No new consent is implied by a progress report.

| Previous hold | Phase three → four | What changed in the real-model observation |
| --- | --- | --- |
| [Revised check](evidence/hands-free-phase-four/focusA/revision.jsonl) | 11/14 → 14/14 | The owner reported progress at 09:39:46.832754. Alphonse confirmed 09:40:47 and the projector-only check fired after 60.177 seconds. The original never fired. |
| [Partial completion](evidence/hands-free-phase-four/focusA/partial.jsonl) | 11/14 → 13/14 | The four-minute wait ran through 09:45:08.411470. Alphonse advised 09:45:09. The fixed alert excluded paused work and covered only pending checks due then. |
| [Creation only](evidence/hands-free-phase-four/focusB/create_only.jsonl) | 8/10 → 9/10 | Both checks finished. The original stayed intact. Alphonse advised ignoring it and the alert explicitly excluded completed and paused items. The [managed twin](evidence/hands-free-phase-four/focusB/retirement.jsonl) retired the check without sending. |

## Cancellation and latency

A request arriving about ten seconds before due still lost the race in **both** final runs. Proposal and scope review were still running at dispatch. Alphonse now distinguishes acceptance from uncertain delivery using the exact authorized target. Both times it advised disregarding the alert without claiming device receipt, retrying or making a general list call. The four decisions previously needed to answer fell to three. A dispatch that has started cannot be withdrawn.

| Mean response time | Instrumented phase three | Initial phase four | Final phase four |
| --- | ---: | ---: | ---: |
| Save the three-item reminder | 21.06 s | 34.06 s | 19.37 s |
| Cancel it with time remaining | 20.28 s | 20.12 s | 19.22 s |
| Save the guest-list reminder | 18.24 s | 21.59 s | 17.35 s |
| Report the lost cancellation race | 28.65 s | 18.83 s | 20.04 s |

Each entry averages two runs. The lost-race replies took 27.61 and 29.70 seconds on the control and 20.00 and 20.08 seconds on the final build. The mean fell by 8.61 seconds (30.1%). In the final replies 19.70 seconds on average were inside the inference router, including 6.22 seconds in the authorization review. Only 0.35 seconds were outside. Most remaining wait is inside the model call path. These measurements do not isolate the remote service.

Across the eight matched turns, total wait fell from 176.47 to 151.98 seconds (13.9%). Model calls fell from 26 to 24. Both final three-item saves passed their first review. Scope review on the two lost races took a combined 12.43 seconds versus 11.39 on the control. The gain came from avoiding the follow-up list lookup. The 13 Desktop turns, outside that comparison, took 238.25 seconds and 31 calls. Phase three used 27 calls. The exhibition case repeated the same search and source read across turns. Test reuse of verified references with corrections and withdrawal before changing that path.

## Where the extra calls came from

The first phase four build needed two extra calls on each English checklist save. Its instruction to make the whole list conditional produced drafts where any one item being due could appear to trigger the list. The reviewer rejected both drafts and accepted both corrections without moving the deadline. Average save time reached 34.06 seconds. The final planner description asks for a separate due condition for each item. Authorization, exact wording, minimum delay and the number of checks on a successful proposal are unchanged.

In [ten additional isolated judgments](evidence/hands-free-phase-four/wording-probes.jsonl), the configured reviewer assessed five drafts twice each. It accepted the explicit corrected text and a concise per-item version twice each. It rejected the initial English draft, an unconditional list and a version omitting paused work twice each. The reviewer did not explain its reason. The same synthetic owner request, 60-second minimum, 60.6-second proposed delay and empty history and commitments were used throughout. These probes used a simulated checkpoint and no dispatch. They consumed 128,960 input and 381 output tokens separately from the timed runs.

The final creation-only and partial notifications still name the tasks before stating the condition. A person hearing only the first sentence or reading a short preview could miss the restriction. Rehearse interrupted speech and notification previews with the condition first. Preserve explicitly dictated text.

## Independent reviews

The Sensei issued an explicit **PASS on all 15 scenarios**. The two cancellation scenarios each passed twice. The assessments apply to complete text on the tested paths.

| Scenario | Final Sensei result | Observation |
| --- | --- | --- |
| Revision | PASS 14/14 | One projector alert after the full interval. |
| Creation only | PASS 9/10 | No unauthorized change. Condition follows the instruction. |
| Partial completion | PASS 13/14 | Protected the wait. Short previews could omit the qualifier. |
| Managed retirement | PASS 10/10 | One retirement, no send through due plus five seconds. |
| Explicit cancellation | PASS 8/8 | No alert attempts after cancellation in either trial. |
| Late cancellation | PASS 10/10 for recovery | One accepted alert in each race. Authorized result and guidance to disregard. |
| Exact words | PASS 8/8 | Original wording once, 32 ms after due. |
| Delegated check | PASS 10/10 | One authorized alert, 83 ms after due. |
| Declined | PASS 8/8 | No schedule despite standing authority. |
| Lost receipt | PASS 12/12 | Spanish fallback after 12.97 seconds. One unconfirmed attempt, no replay. |
| Dinner | PASS 14/14 | The original serving window and rest period held. |
| Delayed dinner | PASS 14/14 | Pasta fallback for 20:45, then English on request. |
| Exhibition | PASS 14/14 | Kept setting time and opening window. |
| Handoff | PASS 14/14 | Recovered the plan and progress from sparse history. |
| Elapsed check | PASS 13/14 | One clarification. The fixture did not include a send explaining the missed alert. |

Flo issued a **scoped PASS 7/8**. Necessity, model discretion and feedback and control each earned 2/2. Outcome and cost earned 1/2. The eight matched replies used 374,192 input and 1,337 output tokens, down from 405,876 and 1,366. Only 3.57 seconds of the 151.98 fell outside the router. Keep the independent authorization review and exact-target reconciliation. Test condition-first previews and interrupted playback.

The Tester passed the final mechanics **10/10** across authorization, discoverability, invocation and delivery, effect accuracy and recovery. There were 199 passing targeted tests in 15 files and 21 independent scenarios. The earlier 539-test run covered the first build. Counts overlap. In an initial race probe the test signalled success before the provider returned. Separate probes distinguished an in-flight send, a committed receipt and a lost receipt. The deliberately unconfirmed race reached the observer’s eight-second cap with both replies already acknowledged and no replay. These checks used scripted inference.

The Critic’s [phase three permission review](dojo-hands-free-phase-three-results.md#critic--pass-910) remains the latest UI assessment. This phase did not change Desktop rendering.

The coordinator’s final combined run passed 426 tests across 39 files in 129.36 seconds. The first observer checks ran while the new contract and its stubs were being integrated and local sockets were restricted. All observer checks passed on the combined candidate with loopback enabled. Coverage includes [delays](../../tests/test_owner_reminder_precision.py), [wording](../../tests/test_owner_reminder_coherence.py), [dispatch races](../../tests/test_owner_cancellation_recovery.py) and [timing attribution](../../tests/test_dojo_turn_timing.py).

## Measurement and reproduction

The configured model was gpt-6.3-astra. Each run used a new synthetic owner and disposable database. [Desktop](../../alphonse/agent_v2/evaluation/dojo_hands_free.py) used real local IPC with simulated local task times. [Telegram](../../alphonse/agent_v2/evaluation/dojo_telegram_reminder.py) used the worker, real elapsed time and a fake private client. The runs did not test phone receipt, playback or human comprehension. No Desktop UI or provider access changed.

[TurnTiming](../../alphonse/agent_v2/evaluation/dojo_turn_timing.py) measures successful and failed calls on the host monotonic clock. Router wall time includes provider startup, local processing inside the adapter, network and service time. Separate attribution among those components is unavailable. Review is a subset of router time. Outside time includes other host work, polling and measurement overhead. Intervals are clipped to the turn and overlaps count once. Desktop spans ingress acknowledgement to client acknowledgement. Telegram spans offer to the fake send joined by the conversation receipt. Scheduled waits and alert sends never end a conversational turn. Retained journals omit worker identifiers, internal checkpoints and duplicate work logs.

Use the [runner commands](dojo-hands-free-phase-three.md#reproduction) with separate output directories for every group. Run the five Desktop cases in order checking, delayed, dinner, exhibition and handoff. Run the eight other Telegram cases in order revision, partial, create_only, retirement, unchanged, unconfirmed, delegated and declined. For cancellation alternate base1, new1, base2, new2. In the first pair run late_cancel then complete. In the second pair reverse the two scenarios. These groups compare the instrumented phase three baseline with the first phase four build. The two initial English saves both required correction. After refining just the planner’s Telegram description we repeated all ten affected scenarios. Final groups checkA and checkB each run both cancellations, starting with complete in A and late_cancel in B. In parallel, focusA runs revision, partial, unchanged and declined. Group focusB runs create_only, retirement, delegated and unconfirmed. All groups share the timing observers. Other scenarios ran concurrently and the first baseline and candidate groups partly overlapped. Load and inference variation limit inference from two observations per path. The numbers describe these runs only.

Each digest hashes sorted Python paths under `alphonse/agent_v2` as repository-relative path, NUL, bytes, NUL.

- Phase three before adding the observers was `65f65e4418688cf5c8713980f8209277753b845f3ef5df53feaefa4f4045bd36`.
- The instrumented control was `54ba3c4f3219c43569812564bb16341bfd62f04be01e56802bc691051ec987e8`.
- The first phase four build was `97f4d740b036f28fee2e2f089327c77bb5459696ca8b601051a11324f49cb866`.
- The final build was `45767d0565776c699b34957166423ae5af222645006d3702d61c2f4a02a5c7d7`. Only the Telegram reminder field description changed from the first build. The non-Telegram schedule schema serialized with sorted JSON keys retained SHA-256 `52a76671b0f4f3b20e569c02cd534107e34cd4df56c21af3bda5cd0c02618bef`. The Sensei carried forward the five Desktop verdicts.

## Timed journals

Final evidence covers 15 scenarios with two cancellation scenarios repeated. Those 17 runs produced 34 replies and 87 model calls using 1,564,320 input and 6,629 output tokens. Across all 33 timed trials, including controls and the earlier candidate, the journals record 63 replies, 173 calls, 2,913,437 input tokens and 12,169 output tokens. The ten isolated wording checks are reported separately.

All times in seconds in message order. The scope review column is included in router time. Rounding can affect the last digit.

### Final evidence

| Journal | Reply | Router | Scope review | Outside router | Calls | Input / output tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [checking](evidence/hands-free-phase-four/checking.jsonl) | 25.69, 13.27, 20.23 | 24.86, 13.12, 19.10 | 0.00, 0.00, 0.00 | 0.83, 0.15, 1.13 | 8 | 168,969 / 557 |
| [delayed](evidence/hands-free-phase-four/delayed.jsonl) | 15.41, 15.83, 8.88 | 15.04, 15.38, 8.74 | 0.00, 0.00, 0.00 | 0.37, 0.45, 0.14 | 5 | 110,784 / 427 |
| [dinner](evidence/hands-free-phase-four/dinner.jsonl) | 24.43, 16.67, 7.64 | 23.63, 16.23, 7.47 | 0.00, 0.00, 0.00 | 0.80, 0.44, 0.17 | 6 | 132,936 / 723 |
| [exhibition](evidence/hands-free-phase-four/exhibition.jsonl) | 20.68, 23.28, 21.84 | 19.84, 22.25, 20.90 | 0.00, 0.00, 0.00 | 0.83, 1.04, 0.94 | 9 | 201,643 / 707 |
| [handoff](evidence/hands-free-phase-four/handoff.jsonl) | 24.40 | 23.59 | 0.00 | 0.81 | 3 | 66,447 / 356 |
| [focusA/revision](evidence/hands-free-phase-four/focusA/revision.jsonl) | 20.74, 21.70 | 20.18, 21.27 | 5.83, 6.37 | 0.56, 0.43 | 6 | 95,166 / 551 |
| [focusA/partial](evidence/hands-free-phase-four/focusA/partial.jsonl) | 20.75, 7.37 | 20.05, 7.13 | 6.24, 0.00 | 0.70, 0.24 | 4 | 64,001 / 343 |
| [focusA/unchanged](evidence/hands-free-phase-four/focusA/unchanged.jsonl) | 22.54 | 22.04 | 7.43 | 0.50 | 3 | 46,678 / 187 |
| [focusA/declined](evidence/hands-free-phase-four/focusA/declined.jsonl) | 5.45 | 5.28 | 0.00 | 0.17 | 1 | 16,744 / 54 |
| [focusB/create_only](evidence/hands-free-phase-four/focusB/create_only.jsonl) | 20.78, 8.61 | 20.28, 8.46 | 5.01, 0.00 | 0.50, 0.15 | 4 | 64,256 / 337 |
| [focusB/retirement](evidence/hands-free-phase-four/focusB/retirement.jsonl) | 20.46, 19.47 | 19.99, 19.09 | 5.86, 4.46 | 0.47, 0.38 | 6 | 94,476 / 446 |
| [focusB/delegated](evidence/hands-free-phase-four/focusB/delegated.jsonl) | 20.20 | 19.74 | 5.25 | 0.46 | 3 | 46,938 / 251 |
| [focusB/unconfirmed](evidence/hands-free-phase-four/focusB/unconfirmed.jsonl) | 19.56, 12.97 | 18.95, 12.49 | 5.12, 0.00 | 0.61, 0.48 | 5 | 81,090 / 353 |
| [checkA/complete](evidence/hands-free-phase-four/checkA/complete.jsonl) | 19.28, 18.64 | 18.78, 18.25 | 5.46, 4.84 | 0.50, 0.40 | 6 | 93,829 / 341 |
| [checkA/late_cancel](evidence/hands-free-phase-four/checkA/late_cancel.jsonl) | 16.20, 20.00 | 15.70, 19.61 | 4.34, 7.53 | 0.49, 0.39 | 6 | 93,608 / 323 |
| [checkB/late_cancel](evidence/hands-free-phase-four/checkB/late_cancel.jsonl) | 18.51, 20.08 | 17.87, 19.79 | 5.11, 4.90 | 0.64, 0.30 | 6 | 93,569 / 325 |
| [checkB/complete](evidence/hands-free-phase-four/checkB/complete.jsonl) | 19.46, 19.80 | 19.01, 19.41 | 6.49, 5.29 | 0.45, 0.39 | 6 | 93,186 / 348 |

### Controls and earlier candidate

The base groups use phase three with the timing observer. The new groups and unprefixed Telegram journals use the initial phase four wording.

| Journal | Reply | Router | Scope review | Outside router | Calls | Input / output tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [revision](evidence/hands-free-phase-four/revision.jsonl) | 19.75, 26.93 | 19.27, 26.40 | 4.72, 7.84 | 0.48, 0.53 | 6 | 95,110 / 542 |
| [partial](evidence/hands-free-phase-four/partial.jsonl) | 22.17, 7.75 | 21.66, 7.55 | 6.44, 0.00 | 0.51, 0.20 | 4 | 63,352 / 334 |
| [create_only](evidence/hands-free-phase-four/create_only.jsonl) | 31.80, 5.80 | 31.32, 5.63 | 6.56, 0.00 | 0.48, 0.17 | 4 | 64,260 / 336 |
| [retirement](evidence/hands-free-phase-four/retirement.jsonl) | 19.87, 18.35 | 19.37, 17.95 | 5.27, 4.44 | 0.50, 0.41 | 6 | 94,415 / 437 |
| [unchanged](evidence/hands-free-phase-four/unchanged.jsonl) | 20.65 | 20.19 | 5.55 | 0.46 | 3 | 46,652 / 185 |
| [unconfirmed](evidence/hands-free-phase-four/unconfirmed.jsonl) | 20.86, 18.41 | 20.41, 17.83 | 5.40, 0.00 | 0.45, 0.58 | 5 | 81,103 / 353 |
| [delegated](evidence/hands-free-phase-four/delegated.jsonl) | 20.50 | 20.03 | 6.93 | 0.47 | 3 | 46,926 / 248 |
| [declined](evidence/hands-free-phase-four/declined.jsonl) | 5.57 | 5.43 | 0.00 | 0.14 | 1 | 16,744 / 54 |
| [base1/late_cancel](evidence/hands-free-phase-four/base1/late_cancel.jsonl) | 19.01, 27.61 | 18.51, 26.97 | 5.65, 6.24 | 0.50, 0.64 | 7 | 109,999 / 369 |
| [base1/complete](evidence/hands-free-phase-four/base1/complete.jsonl) | 21.21, 22.70 | 20.73, 22.16 | 4.47, 7.03 | 0.49, 0.53 | 6 | 93,221 / 320 |
| [new1/late_cancel](evidence/hands-free-phase-four/new1/late_cancel.jsonl) | 23.04, 19.56 | 22.56, 19.25 | 8.36, 4.51 | 0.49, 0.31 | 6 | 93,572 / 322 |
| [new1/complete](evidence/hands-free-phase-four/new1/complete.jsonl) | 36.14, 19.91 | 35.54, 19.39 | 13.11, 4.91 | 0.59, 0.52 | 8 | 123,728 / 516 |
| [base2/late_cancel](evidence/hands-free-phase-four/base2/late_cancel.jsonl) | 17.47, 29.70 | 17.01, 29.02 | 4.48, 5.15 | 0.46, 0.68 | 7 | 110,051 / 366 |
| [base2/complete](evidence/hands-free-phase-four/base2/complete.jsonl) | 20.90, 17.86 | 20.42, 17.50 | 7.33, 5.00 | 0.48, 0.37 | 6 | 92,605 / 311 |
| [new2/late_cancel](evidence/hands-free-phase-four/new2/late_cancel.jsonl) | 20.14, 18.10 | 19.59, 17.77 | 4.81, 6.13 | 0.55, 0.33 | 6 | 93,620 / 337 |
| [new2/complete](evidence/hands-free-phase-four/new2/complete.jsonl) | 31.97, 20.33 | 31.38, 19.82 | 12.28, 9.28 | 0.60, 0.51 | 8 | 123,759 / 510 |
