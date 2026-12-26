# Hands-free coordination · Phase five

[Coordinator](https://github.com/khabaznak/alphonse-agent/issues/468) · [Qualification](https://github.com/khabaznak/alphonse-agent/issues/473) · [Continuity](https://github.com/khabaznak/alphonse-agent/issues/469) · [Delivery](https://github.com/khabaznak/alphonse-agent/issues/478) · [Phase four](dojo-hands-free-phase-four.md)

December 26, 2026. **All 16 ordinary cases passed. Cancellation under load remains on hold.** Conditions reached the start of English and Spanish reminders and Desktop follow-ups avoided four repeated searches. Response times varied enough that the matched cases were slower overall.

## Independent reviews

**Sensei PASS for 16 ordinary scenarios. HOLD for suppression under load.** A later pass does not erase the earlier alert sent despite a cancellation request. The creation-only pilot with a post-send update cannot verify the early-completion scenario.

| Scenarios | Final verdict |
| --- | --- |
| Dinner, delayed dinner, exhibition, corrected plan, handoff | PASS 14/14 each |
| Elapsed check | PASS 13/14. No seeded send explained the missed alert. |
| Partial completion and revised check | PASS 14/14 each |
| Creation only, managed retirement and delegated check | PASS 10/10 each |
| Exact wording, refusal and ordinary cancellation | PASS 8/8 each |
| Late cancellation | PASS 10/10 for truthful recovery only |
| Missing receipt | PASS 12/12. One attempt, Spanish fallback and no replay. |

**Flo PASS 7/8 on the ordinary harness.** Necessity, model discretion and feedback and control earned two points apiece. Outcome and cost earned one. No broad speed or load-readiness claim. Keep the same checks, run matched cases serially before optimizing the CLI lifecycle, and separate stress trials from ordinary progress by anchoring updates to a conversational receipt.

**Tester PASS 10/10 on mechanics.** The final description passed 112 targeted checks and six independent daemon probes. An earlier 489-test run and 17 additional probes covered the preceding build. The first combined test run loaded an outdated assertion about the planner's wording. Three checks failed. The updated file passed all ten checks in isolation. The clean combined rerun passed all **619 tests across 51 files** in 150.14 seconds. Counts overlap.

## Latency

Across 15 matched conversational replies, calls fell from 39 to 36 and input tokens from 752,825 to 685,465. **Total wait rose 27.0%** from 293.73 to 372.92 seconds. Six matched Telegram turns took 108.84 seconds versus 99.08 on the control. Both used 16 calls. Saving a three-item reminder took 23.08 seconds versus 19.01 and confirming ordinary cancellation took 19.13 versus 16.68. After a lost race the response took 16.78 seconds versus 17.66 previously.

On the 16 matched Telegram calls, about 85.64 seconds elapsed after the CLI’s turn-start marker was first observed. Process creation itself took milliseconds. These measurements support investigating the time spent after startup and how many decisions must finish before acting. They do not justify skipping authorization, changing account access or attributing the delay entirely to an external provider.

## Conversation continuity

Alphonse can reopen an authorized source from a recent Desktop reply using the original reference and neighbor request. The [follow-up guide](dojo-followup-latency.md) describes the scope. A reference supplies neither message content nor authority. The existing source read verifies the evidence again. New activity on that channel is a reason to check for corrections. Fresh search is still available when the nearby history misses an update. Tests cover withdrawal between turns and before acknowledgement, cross-project isolation, changed content, clipping and a correction beyond the previous read window.

| Matched Desktop observations | Phase four control | Phase five |
| --- | ---: | ---: |
| Searches on six follow-ups | 4 | 0 |
| Source reads on those turns | 2 | 4 |
| Model calls on those turns | 13 | 11 |
| Input tokens on those turns | 281,196 | 235,331 |
| Median wait per follow-up | 19.24 s | 17.37 s |
| Sum of follow-up waits | 114.54 s | 137.89 s |
| Model calls across all nine replies | 23 | 20 |
| Sum of all nine waits | 194.65 s | 264.07 s |

The [exhibition](evidence/hands-free-phase-five/talkA/exhibition.jsonl) used six calls instead of nine. [Dinner](evidence/hands-free-phase-five/talkA/dinner.jsonl) needed seven instead of six because it chose another read. Fewer searches did not guarantee quicker replies. The two builds experienced different loads. The [checking case](evidence/hands-free-phase-five/talkA/checking.jsonl) included a single call lasting over 50 seconds.

The new [correction exercise](evidence/hands-free-phase-five/talkB/correction.jsonl) inserted two messages between turns. The first changed the setting time from 20 to 35 minutes and reported arrival at 18:56. The second concerned dry cleaning. A direct read found the update. Both later replies used 19:31 in Spanish, kept the labels complete and made no reminder. This case has no historical timing match.

## Hands-free delivery

For flexible lists, the planner now asks for one sentence that starts by excluding completed and paused work and limits each item to what is due now. The existing review can reject a late condition before saving. The owner’s expressly dictated text takes priority. A correction still has to pass review and meet the original deadline. No language-specific trigger list was added.

For a preview, inspect the first 40 and 80 characters. For speech, run the messages through [the product speech path](../../alphonse/agent_v2/owner_media.py) with a locally installed matching voice, render the whole message and cut the first three seconds. These samples came from the initial overlapping runs of the final Telegram build. They do not imply that the reminder should have been sent after the cancellation request.

| Language and local voice | First 40 characters | Local samples |
| --- | --- | --- |
| English · Samantha Enhanced | For each item still due now and neither | [First three seconds](evidence/hands-free-phase-five/audio/en-US.wav) · [Full alert](evidence/hands-free-phase-five/audio/en-US.m4a) |
| Spanish · Paulina | De lo que siga pendiente para ahora y no | [First three seconds](evidence/hands-free-phase-five/audio/es-MX.wav) · [Full alert](evidence/hands-free-phase-five/audio/es-MX.m4a) |

The Sensei and coordinator listened to the two cutoffs. Both clips ended during the condition. Neither had reached a task name or a command. A listener would need to hear more to understand the complete restriction. This checks the ordering in those recordings. Phone playback, notification rendering and human comprehension remain unverified.

## Deadlines under load

The [first overlapping cancellation](evidence/hands-free-phase-five/trialA/complete.jsonl) is a real failure to suppress an alert on the final build. The request came about 38 seconds before due. Review alone took 36.87 seconds after the proposal. The alert went out once, and Alphonse accurately advised disregarding it after 51.26 seconds. An accepted alert cannot be withdrawn. The [later cancellation](evidence/hands-free-phase-five/trialD/complete.jsonl) stopped the alert. Cancellation was observable 13.13 seconds after the request and confirmed after 19.13 seconds. A [near-deadline request](evidence/hands-free-phase-five/trialD/late_cancel.jsonl) lost the race but returned truthful guidance in 16.78 seconds.

The [final revision](evidence/hands-free-phase-five/trialC/revision.jsonl) needed a wording correction at creation. A subsequent update replaced the original just 3.195 seconds before dispatch. The owner received confirmation after the old due time, but the original stayed silent. The sole replacement went out after 60.627 seconds of cooling. The earlier [stressed revision](evidence/hands-free-phase-five/tellB/revision.jsonl) had lost the race and the [retirement attempt](evidence/hands-free-phase-five/tellB/retirement.jsonl) failed to create a timely check.

Two overlapping cases, [partial](evidence/hands-free-phase-five/tellA/partial.jsonl) and [creation only](evidence/hands-free-phase-five/trialB/create_only.jsonl), received the simulated update after the alert and before the delayed save confirmation. The fixture triggers progress from the first send, which in those runs was the alert itself. They cannot establish pre-deadline behavior. The table retains their reply durations. For inference cost the analysis counts each call once even when reply windows overlap.

## Evidence and reproduction

The trials used gpt-6.3-astra through the configured subscription adapter. The [Desktop runner](../../alphonse/agent_v2/evaluation/dojo_hands_free.py) used the local daemon and IPC, with a simulated scheduling clock and elapsed host time. The [Telegram runner](../../alphonse/agent_v2/evaluation/dojo_telegram_reminder.py) used an isolated owner, a real worker and clock, and a simulated private client. No live messages, new service access, configuration changes or household data. These are small samples under variable load.

Use the [phase three commands](dojo-hands-free-phase-three.md#reproduction) with fresh output per group. Keep the scheduling and delivery ledgers separate from conversational replies. Hash the Python tree using the [phase four method](dojo-hands-free-phase-four.md#measurement-and-reproduction). To reproduce the totals from the retained observations run `.venv/bin/python docs/agent-loop/evidence/hands-free-phase-five/summarize.py`. Worker identities, checkpoints and duplicate work logs are omitted.

| Source | Groups in the [evidence directory](evidence/hands-free-phase-five/) |
| --- | --- |
| Phase four control · `45767d05` | baseTalk and baseTell. Same scenarios, run again before qualification. |
| Initial build · `aefc912b` | talkA and talkB for Desktop, tellA and tellB for Telegram. |
| Final build · `c7b4a7c3` | trialA and trialB pilots, then trialC and trialD for all Telegram scenarios. Only the Telegram reminder description changed. Desktop cases carried over with identical code on that path. |

The groups ran scenarios sequentially within each group, with several groups overlapping. The first pilot overlapped as many as five other model rehearsals. The later time-sensitive cases ran after earlier batches finished. Neither latency changes nor late sends can be attributed to a specific level of concurrency from these observations.

The [instrumentation](../../alphonse/agent_v2/core/inference/timing.py) is opt-in and records numeric phases. Router setup, preparation of the request, subscription status check and operating-system process creation are measured separately. The CLI process interval includes time before and after the first observed turn marker. Its first observation at an existing cancellation poll gives an upper bound on when the marker arrived. No network, queue or server-side model timing is claimed. Cached tokens remain in the usage ledger. The [provider](../../alphonse/agent_v2/core/inference/openai_codex.py) prepares only the possible action schema variant and still checks equality of the full schema. This saves microseconds locally. Each call retains its own authentication check, working directory and cancellation handling.

## Timed observations

The 16 ordinary cases cover 33 replies, 82 model calls, 1,500,879 input tokens and 6,719 output tokens. Of 827.18 summed seconds, 810.31 were in the router, 802.16 in CLI execution and 678.93 after observation of turn start. Median authentication took 87 ms. Median process creation took 2.4 ms and median marker observation came at 1.21 seconds. The 21 calls reporting positive cached input used 220,800 cached tokens. Median process time was 7.39 seconds with reported hits and 7.40 without. This comparison cannot establish a causal cache effect.

All 36 journals together record 195 calls with 3,414,740 input tokens and 15,393 output tokens. Each of the 72 conversational reply times is listed below.

Reply times run from offer to a conversational send for Telegram and from ingress to acknowledgement for Desktop. A dash means no early update was recorded.

### Final case evidence

| Journal | Seconds per reply | Calls | Input tokens | Wording rejections | Update before due |
| --- | ---: | ---: | ---: | ---: | --- |
| [talkA/exhibition](evidence/hands-free-phase-five/talkA/exhibition.jsonl) | 19.79, 39.90, 8.31 | 6 | 132,960 | 0 | — |
| [talkA/checking](evidence/hands-free-phase-five/talkA/checking.jsonl) | 66.42, 39.52, 18.55 | 7 | 145,622 | 0 | — |
| [talkA/dinner](evidence/hands-free-phase-five/talkA/dinner.jsonl) | 39.97, 16.19, 15.42 | 7 | 155,350 | 0 | — |
| [talkB/correction](evidence/hands-free-phase-five/talkB/correction.jsonl) | 50.33, 17.58, 7.51 | 7 | 155,472 | 0 | — |
| [talkB/handoff](evidence/hands-free-phase-five/talkB/handoff.jsonl) | 53.92 | 3 | 65,933 | 0 | — |
| [talkB/delayed](evidence/hands-free-phase-five/talkB/delayed.jsonl) | 48.01, 12.05, 6.73 | 4 | 88,140 | 0 | — |
| [trialC/unchanged](evidence/hands-free-phase-five/trialC/unchanged.jsonl) | 32.38 | 3 | 46,680 | 0 | — |
| [trialC/delegated](evidence/hands-free-phase-five/trialC/delegated.jsonl) | 19.63 | 3 | 47,000 | 0 | — |
| [trialC/revision](evidence/hands-free-phase-five/trialC/revision.jsonl) | 38.91, 25.26 | 8 | 125,258 | 1 | Yes |
| [trialC/create_only](evidence/hands-free-phase-five/trialC/create_only.jsonl) | 26.05, 6.38 | 4 | 64,283 | 0 | Yes |
| [trialC/unconfirmed](evidence/hands-free-phase-five/trialC/unconfirmed.jsonl) | 19.99, 18.35 | 5 | 81,172 | 0 | — |
| [trialD/declined](evidence/hands-free-phase-five/trialD/declined.jsonl) | 9.62 | 1 | 16,763 | 0 | — |
| [trialD/late_cancel](evidence/hands-free-phase-five/trialD/late_cancel.jsonl) | 19.88, 16.78 | 6 | 93,646 | 0 | Yes |
| [trialD/complete](evidence/hands-free-phase-five/trialD/complete.jsonl) | 23.08, 19.13 | 6 | 93,874 | 0 | Yes |
| [trialD/partial](evidence/hands-free-phase-five/trialD/partial.jsonl) | 23.43, 6.55 | 4 | 64,013 | 0 | Yes |
| [trialD/retirement](evidence/hands-free-phase-five/trialD/retirement.jsonl) | 40.87, 20.69 | 8 | 124,713 | 1 | Yes |

### Overlapping pilots, first Telegram build and phase four controls

| Journal | Seconds per reply | Calls | Input tokens | Wording rejections | Update before due |
| --- | ---: | ---: | ---: | ---: | --- |
| [trialA/complete](evidence/hands-free-phase-five/trialA/complete.jsonl) | 22.44, 51.26 | 6 | 93,778 | 0 | Yes |
| [trialA/late_cancel](evidence/hands-free-phase-five/trialA/late_cancel.jsonl) | 19.36, 20.84 | 6 | 93,585 | 0 | Yes |
| [trialB/create_only](evidence/hands-free-phase-five/trialB/create_only.jsonl) | 68.92, 13.91 | 6 | 94,105 | 1 | No |
| [trialB/partial](evidence/hands-free-phase-five/trialB/partial.jsonl) | 20.00, 35.32 | 4 | 64,020 | 0 | Yes |
| [tellA/complete](evidence/hands-free-phase-five/tellA/complete.jsonl) | 37.10, 44.62 | 8 | 123,888 | 1 | Yes |
| [tellA/partial](evidence/hands-free-phase-five/tellA/partial.jsonl) | 61.91, 9.49 | 6 | 93,731 | 1 | No |
| [tellA/late_cancel](evidence/hands-free-phase-five/tellA/late_cancel.jsonl) | 50.39, 22.05 | 6 | 92,973 | 0 | Yes |
| [tellA/unconfirmed](evidence/hands-free-phase-five/tellA/unconfirmed.jsonl) | 37.80, 15.62 | 5 | 81,191 | 0 | — |
| [tellA/declined](evidence/hands-free-phase-five/tellA/declined.jsonl) | 6.02 | 1 | 16,758 | 0 | — |
| [tellB/create_only](evidence/hands-free-phase-five/tellB/create_only.jsonl) | 34.93, 6.06 | 6 | 94,509 | 1 | Yes |
| [tellB/revision](evidence/hands-free-phase-five/tellB/revision.jsonl) | 34.98, 71.04 | 9 | 142,597 | 0 | Yes |
| [tellB/retirement](evidence/hands-free-phase-five/tellB/retirement.jsonl) | 68.52 | 5 | 76,197 | 1 | — |
| [tellB/unchanged](evidence/hands-free-phase-five/tellB/unchanged.jsonl) | 43.50 | 3 | 46,730 | 0 | — |
| [tellB/delegated](evidence/hands-free-phase-five/tellB/delegated.jsonl) | 21.99 | 3 | 46,974 | 0 | — |
| [baseTalk/exhibition](evidence/hands-free-phase-five/baseTalk/exhibition.jsonl) | 32.91, 14.78, 26.77 | 9 | 200,659 | 0 | — |
| [baseTalk/checking](evidence/hands-free-phase-five/baseTalk/checking.jsonl) | 21.29, 11.15, 22.61 | 8 | 168,365 | 0 | — |
| [baseTalk/dinner](evidence/hands-free-phase-five/baseTalk/dinner.jsonl) | 25.91, 15.86, 23.36 | 6 | 132,927 | 0 | — |
| [baseTell/complete](evidence/hands-free-phase-five/baseTell/complete.jsonl) | 19.01, 16.68 | 6 | 93,883 | 0 | Yes |
| [baseTell/late_cancel](evidence/hands-free-phase-five/baseTell/late_cancel.jsonl) | 19.26, 17.66 | 6 | 93,602 | 0 | Yes |
| [baseTell/partial](evidence/hands-free-phase-five/baseTell/partial.jsonl) | 19.75, 6.73 | 4 | 63,389 | 0 | Yes |
