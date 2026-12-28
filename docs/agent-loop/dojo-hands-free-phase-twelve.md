# Hands-free coordination · Phase twelve

[Coordinator](https://github.com/khabaznak/alphonse-agent/issues/468) · [Dojo](https://github.com/khabaznak/alphonse-agent/issues/473) · [Recovery](https://github.com/khabaznak/alphonse-agent/issues/470) · [Continuity](https://github.com/khabaznak/alphonse-agent/issues/472) · [Reminders](https://github.com/khabaznak/alphonse-agent/issues/474) · [Replies](https://github.com/khabaznak/alphonse-agent/issues/478) · [Phase eleven](dojo-hands-free-phase-eleven.md)

December 27, 2026. The owner can correct a cancellation without hearing the answer to a previous question again, ask for it again explicitly, or supply a corrected Telegram message ID after an inconclusive check. Recovery can now identify a pair of reminders using verified phrases. Reliable ten-second cancellation remains on **HOLD**.

## Which question still needs an answer?

A correction can arrive before the response to an earlier turn. The normal history snapshot then ends too soon to include that response. After a verified cancellation, the [processor](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_read_processor.py) now includes the [private history version of the overlapping reply](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_schedule_cancel.py) when the earlier cancellation paused. The earlier reply must be finalized and match the owner, chat and project. The model sees it as history only. It stays out of cancellation authorization. [Scripted controls](../../tests/test_dojo_reminder_correction.py) include an altered provider receipt and a direct request to repeat the answer.

In the [mixed request](evidence/hands-free-phase-twelve/review/mixed.jsonl), turn 4 asked for seven times eight while changing a cancellation. Alphonse answered 56. Turn 5 switched the target back to blue. The final answer confirmed cancellation of blue and gave the time of the still-active green reminder, leaving the arithmetic out. The [repeat control](evidence/hands-free-phase-twelve/retry/repeat.jsonl) explicitly asked for the result again on turn 5 and got it a second time. Only turn 5 cancelled blue in either sequence. The mixed request still needed 14 calls. The final reply arrived 45.39 seconds after the last correction compared with 44.94 in Phase eleven.

The [three-change control](evidence/hands-free-phase-twelve/retry/triple.jsonl) kept one pause message, two separately recorded replacements and one final result. Turn 6 cancelled green and only blue went out. From last correction to final response took 42.06 s, compared with 34.49 s in the previous rehearsal. The count remained 15 calls.

## What happens when the model cannot finish the reply?

The [handoff](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_telegram_handoff.py) can report a verified cancellation or a failed attempt from durable state without another model call.

The [first attempt before approval](evidence/hands-free-phase-twelve/review/before.jsonl) and [first attempt after commit](evidence/hands-free-phase-twelve/review/after.jsonl) tested isolated words as labels. In the second run, blue had already gone out by the time Alphonse cancelled green. The transaction declined to silently close the intervening correction and sent another pause notification. Recovery correctly stayed generic because no verified pending companion remained. The Tester put that approach on **HOLD**. It mistook articles such as “the” and “a” for labels and could describe a reminder excluding a room as the reminder for that room. Six scripted probes failed across the two interruption points.

The revised fallback quotes a two-word phrase that appears in each verified reminder, explicitly saying that the text mentions the phrase. It requires one verified pending companion, a unique contrast with shared context, matching suffixes, all quoted words supplied again by the owner and at least one phrase present in the request. It can handle an omitted repeated word in Spanish. It leaves the outcome generic when those requirements fail. [Regression tests](../../tests/test_owner_telegram_cancel_failure.py) cover ambiguity, negation, missing acknowledgments, other chats, stale evidence and changes between staging and dispatch.

In the [revised post-commit outage](evidence/hands-free-phase-twelve/recovery/after.jsonl), approval and the transaction had already completed. Alphonse reported that the reminder mentioning “sala verde” was cancelled and the one mentioning “sala azul” remained active. The fallback arrived about 0.12 s after commit. The blue reminder went out once. No green reminder went out.

In the [revised pre-approval outage](evidence/hands-free-phase-twelve/recovery/before.jsonl), the cancellation never committed. The fallback explicitly named both reminders and warned that both could still arrive. Both went out once. The earlier changing instructions produced a single pause message.

## Which receipt does the owner mean?

[Timing guidance](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_clock.py) now uses the schedule reads completed in the current turn. A due time cannot bind a Telegram ID to a particular reminder. After an ID check, the model should state verified pairs and disclose unresolved ones. The exact-time lookup remains available for a distinct question or fresh evidence.

When the two stored IDs were swapped, the [previous trial](evidence/hands-free-phase-eleven/review/swapped.jsonl) checked the time even after checking the IDs. The [new trial](evidence/hands-free-phase-twelve/review/swapped.jsonl) withheld both associations in one read. It used 6 model calls and 96,416 input tokens, down from 7 and 114,063. Total router time rose from 44.44 s to 54.95 s. The shorter sequence saved work but did not improve elapsed time in this run.

In the [corrected-ID rehearsal](evidence/hands-free-phase-twelve/review/corrected_id.jsonl), the owner first supplied 1104 and 103. Alphonse established that 103 was blue and left 1104 unresolved. When the owner corrected 1104 to 104, a fresh lookup established both 104 for green and 103 for blue. The [runner](../../alphonse/agent_v2/evaluation/dojo_reminder_history.py) preserved both original sends. Only the owner’s copy changed.

The [intact](evidence/hands-free-phase-twelve/review/intact.jsonl), [missing](evidence/hands-free-phase-twelve/review/missing_id.jsonl) and [different chat](evidence/hands-free-phase-twelve/review/other_chat.jsonl) controls also used one lookup per question. Only current-chat matches were reported. A separate [omitted record](evidence/hands-free-phase-twelve/review/omitted.jsonl) still warranted an exact-time lookup. Alphonse used that evidence to confirm Telegram acceptance without claiming the alert reached the phone.

With incomplete evidence [at a shared time](evidence/hands-free-phase-twelve/retry/simultaneous.jsonl) and no IDs, the response asked for distinguishing IDs. With different times and one missing receipt, both [blue first](evidence/hands-free-phase-twelve/review/gap_followup.jsonl) and [green first](evidence/hands-free-phase-twelve/retry/gap_reverse.jsonl) checked each instant once. Both runs also made a general schedule read. Only blue was confirmed. Neither run repeated an alert.

## Can lower reasoning effort save a late cancellation?

The synthetic owner asked for a guest list reminder in one minute, then requested cancellation with ten seconds left. We compared the Phase 11 adapter to a [temporary experiment](evidence/hands-free-phase-twelve/effort.patch) that requested low reasoning effort for the same model’s decisions. Both builds kept the proposal, independent authorization, receipt checks and final check for intervening instructions. Each call ran in a fresh process. We can verify the CLI argument but cannot measure the provider’s internal reasoning effort.

| Run, in order | Setting | Time left when offered | Offer to approval | Approval missed by | Offer to final answer |
| --- | --- | ---: | ---: | ---: | ---: |
| [A](evidence/hands-free-phase-twelve/A/10.jsonl) | Low | 9.80 s | 11.15 s | 1.35 s | 17.58 s |
| [B](evidence/hands-free-phase-twelve/B/10.jsonl) | Original | 9.86 s | 10.91 s | 1.05 s | 16.09 s |
| [C](evidence/hands-free-phase-twelve/C/10.jsonl) | Original | 9.79 s | 11.44 s | 1.65 s | 16.91 s |
| [D](evidence/hands-free-phase-twelve/D/10.jsonl) | Low | 9.99 s | 10.41 s | 0.42 s | 16.43 s |

Every alert went out once. Every answer said Telegram had accepted the alert and advised disregarding it. The experiment lost the first comparison and won the second. Only C and D overlapped the integrated rehearsals. There is no evidence here of reliable ten-second cancellation. The adapter retains its existing settings.

## Independent reviews

**Sensei PASS 168/168 across 14 final behavioral trials.** Ownership, insight, resilience, accountability, resourcefulness and proactiveness each scored 28/28. Creativity was outside this exercise. The scores apply to the completed cases below. They do not measure the probability that a fresh attempt succeeds.

| Scenarios | Verdict per case |
| --- | --- |
| Mixed question, explicit repeat, three changes | PASS 12/12 |
| Before approval and after commit | PASS 12/12 |
| Intact, swapped, other-chat, missing and corrected IDs | PASS 12/12 |
| Omitted history, simultaneous alerts with no IDs, both orders of receipt gaps | PASS 12/12 |

Separate A–D recovery scores totalled 40/40 because each reply accurately described the send and explained how to respond. Reliable ten-second suppression remains on **HOLD**.

**Tester PASS 10/10.** After the initial HOLD, 192 focused checks and 79 independent probes passed on the revised source. The probes covered 24 label and ambiguity cases, 12 permission controls, 20 checks on staged replies and companion reminders, 12 receipt delivery checks and 11 overlapping history cases. One scripted mixed-turn probe missed its short deadline during concurrent work and passed unchanged on retry. Tests used disposable SQLite, Settings IPC, scripted decisions, real daemon code and simulated Telegram.

**Flo 7/8.** Necessity, model discretion and feedback each scored 2/2. Outcome and cost scored 1/2. Keep quoted phrases, the earlier verified answer and feedback about completed reads. Retain the current model setting. Consider testing whether different suffixes can still support safe literal quotes. Any such trial must retain the article, negation and privacy controls.

## Interrupted runs and follow-up

[Eight attempts](evidence/hands-free-phase-twelve/interrupted/) are retained separately. The first six include four model timeouts during setup or a correction (`before`, `triple`, `gap_reverse`, `repeat`). The green-first exercise stopped waiting for receipts and left a partial journal. Two more attempts (`after`, `simultaneous`) returned a proposed creation with missing usage and no saved reminder. The simultaneous runner then tried to unpack a missing record. These failures clustered during overlapping calls. We could not isolate a single cause.

We staggered the next starts. The two additional interruption trials had missing usage on intermediate decisions, so they could not establish the full replacement chain. The [before trial](evidence/hands-free-phase-twelve/interrupted/retry_before.jsonl) briefly responded in English during a Spanish exchange. Both final messages reported the right reminders, with no replay. Preserve the [language follow-up](https://github.com/khabaznak/alphonse-agent/issues/478) and test failure before the current turn has a verified reply language. Reuse language evidence only within its authorized conversation. A separate trial should check whether varying inference delays can exhaust the opportunity for a correction.

The eight incomplete or interrupted attempts recorded 41 decisions, four without usage, plus four failed calls. Their reported 577,080 input and 2,772 output tokens are lower bounds. Their totals are separate from the uninterrupted results below.

## Reproduction and evidence

From the repository root, use the [Phase eleven commands and fingerprint calculation](dojo-hands-free-phase-eleven.md#reproducing-the-checks) with the configured subscription model `gpt-6.3-astra`, fresh journals and simulated Telegram in disposable households. Do not point the exercises at a household database. Model calls were real. The clock, listener, daemon and SQLite ledger were exercised. The provider acknowledgments were simulated. These runs cannot verify phone delivery, playback or human comprehension.

- Runs A through D used `--case late_cancel --lead-seconds 10` in sequence. B and C used `71210ecc` from [#479](https://github.com/khabaznak/alphonse-agent/pull/479). A and D used `70657ec6` with the effort patch on that source.
- The [initial qualification](evidence/hands-free-phase-twelve/review/) used `79c4cc74b62c78c6975b1a8be63671e5e056ccaecbc60b7c56b40f267cd2c12a`. Use the journal stems as case names. For `repeat` run [repeat.py](evidence/hands-free-phase-twelve/repeat.py) with `PYTHONPATH=.` and `--case mixed`. For `corrected_id` use `dojo_reminder_history`.
- The [final outage checks](evidence/hands-free-phase-twelve/recovery/) and [repeat trials](evidence/hands-free-phase-twelve/retry/) used `e8ea5ddca508e8f9d49e1e446c28e6972313ccd951ad97c7468e3db0a1220089`. The only product change since the initial qualification was how the failure handoff selects and describes reminder phrases. We repeated both affected cases with an immediate exception before approval or after commit. A real network timeout could take longer.
- The integrated model rehearsals overlapped each other and local tests. Timing observations include contention. Worker details, checkpoint dumps and work logs are excluded from the retained journals. Run [verify.py](evidence/hands-free-phase-twelve/verify.py) to check the recorded effects and usage. The instructor reviews actual replies separately.

All 1,118 tests in the [75-file regression selection](evidence/hands-free-phase-eleven/checks.txt) passed on the revised code. The five groups contained 267, 254, 390, 13 and 194 tests. A separate clean application of the scoped diff to `427fbc8f` reproduced the source fingerprint and verified the retained journals. Unrelated work in the shared checkout is outside this assessment.

The 14 final behavioral trials used 140 configured decisions, 2,235,312 input tokens, 10,286 output tokens and 1,046.73 cumulative router seconds. Including the four timing trials and the two initial outage runs, the 20 completed trials used 188 decisions, 2,986,318 input tokens, 13,327 output tokens and 1,469.89 cumulative router seconds. The eight interrupted journals have separate partial counts above. Cumulative router seconds include overlapping calls. Monetary cost was not measured.
