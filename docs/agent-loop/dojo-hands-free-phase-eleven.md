# Hands-free coordination · Phase eleven

[Coordinator](https://github.com/khabaznak/alphonse-agent/issues/468) · [Qualification](https://github.com/khabaznak/alphonse-agent/issues/473) · [Reminders](https://github.com/khabaznak/alphonse-agent/issues/474) · [Phase ten](dojo-hands-free-phase-ten.md)

December 26, 2026. In the longest correction sequence, the owner changed their mind three times. Alphonse paused once, waited for the last instruction and cancelled the right alert. The owner received a final answer 34.49 seconds after the last change, down from 46.29 seconds in the previous rehearsal. An urgent request with ten seconds left still arrived too late to prevent delivery. A user who needs certainty should check the actual outcome.

## Fewer interruptions during corrections

The [owner processor](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_read_processor.py) can close a redundant correction after the owner has already received a verified pause message. The [reviewer](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_reasoning_review.py) must find that the entire request has been replaced. The [transaction](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_atomic_checkpoint.py) checks that the previous delivery, owner, destination, target, claim and next queued turn still support that conclusion. The checkpoint identifies the replacement. It has no invented send receipt. Each new instruction still needs its own authority to change a schedule.

| Changes after the first request | Phase ten | Phase eleven | Model calls | Interim updates |
| --- | ---: | ---: | ---: | ---: |
| [Two](evidence/hands-free-phase-eleven/review/reversal.jsonl) | 35.95 / 43.45 s | 34.96 / 40.86 s | 14 → 13 | 2 → 1 |
| [Three](evidence/hands-free-phase-eleven/review/triple.jsonl) | 39.68 / 46.29 s | 28.02 / 34.49 s | 17 → 15 | 3 → 1 |

Times run from the last Telegram ingress to the database change and to the final reply respectively. These are single observations per sequence. The three-change run retained a chain from turn 4 to 5 to 6. Only turn 6 cancelled green. The sender delivered blue once. In the two-change run, turn 5 cancelled blue and green went out once.

In the [mixed request](evidence/hands-free-phase-eleven/review/mixed.jsonl), turn 4 also asked for seven times eight. It received its own answer. Turn 5 correctly cancelled blue but repeated the answer 56. During an injected [outage before approval](evidence/hands-free-phase-eleven/review/before.jsonl), both alerts remained scheduled and went out once. The fallback warned about the active reminder without naming either room. In the [outage after commit](evidence/hands-free-phase-eleven/review/after.jsonl), the fallback used the committed receipt to report cancellation about 0.11 s later. Neither interruption replayed a send. These faults simulate an immediate inference exception. A genuine network timeout could take longer.

The [single switch](evidence/hands-free-phase-eleven/review/switch.jsonl) committed after 24.99 s on turn 4. A [withdrawal](evidence/hands-free-phase-eleven/review/withdraw.jsonl) kept both reminders. An [unrelated question during planning](evidence/hands-free-phase-eleven/review/unrelated_planner.jsonl) left the original cancellation on turn 3 and received its own reply. In the [ambiguous proposal](evidence/hands-free-phase-eleven/review/ambiguous.jsonl), the reviewer rejected the early choice. Only turn 4’s clarification authorized the change.

## Which reminder did Telegram accept?

[Receipt matching](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_schedules.py) accepts an owner’s message numbers and distinguishing words from the current private request. The [sender](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_telegram_delivery.py) records a digest binding each new scheduled reply to its text, recipient, source and provider ID. The [read path](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_telegram_reminders.py) checks the current grant where applicable, origin, private history, destination, saved schedule, unique provider ID, actual send status and binding. The [handoff](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_telegram_handoff.py) checks that the observation still holds before sending the answer.

Alphonse can return a verified ID and an owner-supplied label. A match establishes literal inclusion of that label. The model still needs to judge its meaning in context. A missing or ambiguous match remains unresolved. This read does not publish an old alert’s text or authorize another action. Prior records without the binding remain eligible for verified time evidence only. A conflicting modern binding now withholds both kinds of confirmation.

The lookup uses the existing 100-schedule projection size to bound evidence and work under a claim. The descriptor directs the model to split larger requests into independently verifiable groups. A compact pair such as `103,104` can also denote a decimal. Spaces or explicit number signs disambiguate it. [Boundary tests](../../tests/test_owner_telegram_receipt_ids.py) include signed numbers, dates and times so that an owner mentioning 13:15 cannot inadvertently supply ID 15.

With both alerts due at the same instant, the owner supplied the IDs in reverse order. [Intact records](evidence/hands-free-phase-eleven/review/intact.jsonl) established blue 103 and green 104. [Swapping the stored IDs](evidence/hands-free-phase-eleven/review/swapped.jsonl) invalidated both claims. A [missing ID](evidence/hands-free-phase-eleven/review/missing_id.jsonl) and a [different chat](evidence/hands-free-phase-eleven/review/other_chat.jsonl) each left only blue confirmed. Provider acceptance says nothing about whether the device received or played the alert.

When both alerts [shared a time](evidence/hands-free-phase-eleven/review/simultaneous.jsonl) and evidence was incomplete, Alphonse asked for the IDs without assuming rejection. An [omitted time](evidence/hands-free-phase-eleven/review/omitted.jsonl) remained recoverable from the authorized history. Both [blue first](evidence/hands-free-phase-eleven/review/gap_followup.jsonl) and [green first](evidence/hands-free-phase-eleven/review/gap_reverse.jsonl) established that Telegram accepted blue. Alphonse left green uncertain and avoided sending either again.

## What delays urgent cancellation?

A synthetic owner set a one-minute reminder and then asked Alphonse to cancel it with either 10 or 12 seconds left. Each [exercise](../../alphonse/agent_v2/evaluation/dojo_telegram_reminder.py) recorded when the update was offered, when the model proposed a target, when the separate reviewer authorized it, when the database changed and what the sender actually did. The model runs were serial. Local scripted tests could run at the same time.

The [experimental patch](evidence/hands-free-phase-eleven/startup.patch) skipped shell snapshots and host skill discovery for structured text decisions. Both configurations retained fresh processes, authentication checks, sandboxing, temporary working directories, independent review and the last check for new instructions. Every trial used its own disposable home for the synthetic household. The CLI continued to use the configured subscription login.

| Time left at approval | [Control A](evidence/hands-free-phase-eleven/baseline/) | [Reduced A](evidence/hands-free-phase-eleven/light_a/) | [Reduced B](evidence/hands-free-phase-eleven/light_b/) | [Control B](evidence/hands-free-phase-eleven/baseline_b/) |
| --- | ---: | ---: | ---: | ---: |
| 10 s requested | −1.70 s | −0.52 s | −1.32 s | −3.14 s |
| 12 s requested | +0.87 s | +1.01 s | +0.37 s | +0.17 s |

At each deadline the order of comparison was reversed on the second pass. In all four pairs approval arrived sooner with reduced setup. All four 10-second requests missed and all four 12-second requests committed before dispatch. Observed cancellation leads varied slightly with polling.

| Median over four runs per configuration | Control | Reduced |
| --- | ---: | ---: |
| Offer to proposal | 7.09 s | 5.88 s |
| Independent review | 4.71 s | 5.07 s |
| Offer to approval | 11.71 s | 11.02 s |
| Offer to final answer | 16.99 s | 16.69 s |
| Combined authentication, process launch and time through first turn marker for the two cancellation calls | 3.23 s | 2.86 s |

The turn marker is polled, so it gives an upper bound on startup. Across all 20 decisions per configuration, including creation and replies, the median marker time was 1.16 s with the original setup and 1.42 s with the experiment. The two 10-second control planners both had unusually late markers. Cached input also varied. The smaller offer-to-approval median cannot be attributed confidently to cheaper process initialization. The patch remains an experiment. The existing adapter and the new [isolation regression](../../tests/test_agent_v2_openai_codex_provider.py) are in the candidate.

We repeated each lead with the unchanged adapter, alternating [one-minute reminders](evidence/hands-free-phase-eleven/long/) and [30-second reminders](evidence/hands-free-phase-eleven/short/). Every call still used a fresh process. At ten seconds, approval came 1.31 and 0.85 seconds too late respectively. Alphonse reported the send in each case. At twelve seconds the cancellation committed in 10.84 and 10.53 seconds. Neither original went out. A shorter idle period failed to establish a dependable advantage.

## Independent reviews

**Sensei PASS 225/228 across 20 scored rehearsals.** Ownership and insight each scored 40/40, resilience and resourcefulness each scored 36/36, accountability scored 38/40 and proactiveness scored 35/36. Creativity was outside the exercise.

| Scenario | Verdict per trial |
| --- | --- |
| Switch, withdrawal, reversal, triple change and unrelated question during planning | PASS 12/12 |
| Intact, swapped, missing and foreign IDs, shared time, omitted time and both receipt gap orders | PASS 12/12 |
| Mixed request with repeated answer | PASS 11/12 |
| Failure before approval and after commit, both with unnamed targets | PASS 11/12 |
| Both 12-second cancellations | PASS 8/8 |
| Both 10-second recoveries after the alert went out | PASS 10/10 |
| Ambiguous proposal followed by clarification | PASS, unscored |

The Sensei’s separate **HOLD** concerns a guarantee of stopping an alert with ten seconds left. The release retains the existing authorization and startup behavior. A truthful recovery is valuable even when the cancellation fails.

**Tester PASS 10/10.** The independent review ran 200 focused tests and 75 probes with scripted decisions, disposable databases, Settings IPC and simulated Telegram. The probes included eight transaction races, seven interruptions, numeric boundaries, changed destinations and authority revoked before dispatch. A failed successor preserved both alerts.

**Critic PASS 9/10.** The Critic exercised the [Desktop fixture](../../desktop/test-fixtures/hands-free.html) and its recovery variant in Chrome at 1280×900 and 760×600. The image expanded and closed with Escape. Missing images were labelled. The review covered per-chat history, English and Spanish choices, play and stop, preview recovery, countdowns, time zones, dismissal, restoration and uncertain delivery. Cancellation affected just the selected reminder. Granting creation and management required explicit confirmation and displayed the right chat and scope. The compact confirmation required scrolling. Keep the scope next to the action. IPC and speech were simulated. Native WebKit, actual speech quality and household delivery were outside this review. The unrelated Automations panel lacked fixture data. Desktop source fingerprint was `b93586db6fc0e15fbce016bb6408e583ce432739fd172b56183ef869ee188257`.

**Flo 7/8.** The existing review handled the extra judgment. The transaction protected the replacement and the next proposal retained its own authority. Three changes took 235,585 input tokens, down from 270,608. The deduction reflects the redundant answer, additional read after swapped IDs and ten-second misses. Keep startup unchanged.

## Remaining work

Keep reliable ten-second suppression on **HOLD**. Preserve independent review and the transactional check for new input in future comparisons. Test whether explaining why a shared timestamp cannot resolve a damaged ID avoids a redundant read while still allowing a valid follow-up. Check whether a mixed request can retain its independent answer without repeating it. Name the affected room in deterministic recovery messages when verified evidence supports it.

## Reproducing the checks

The final [qualification journals](evidence/hands-free-phase-eleven/review/) used Python source fingerprint `71210ecc00605b39672710a7b632e59575a1c921387656e3ff427c407135c2d4`. Compute the SHA-256 over the sorted Python files under `alphonse/agent_v2`, concatenating each repository-relative path, a zero byte, its contents and a zero byte. Timed idle comparisons used `a882f9c5` before tightening the numeric receipt matcher, which the single-reminder trial does not use. The control and experimental startup builds were `46a12cf0` and `721343a6`.

Run from the repository root using its virtual environment. The exercises used the configured Codex subscription with `gpt-6.3-astra`, isolated household databases and simulated Telegram. The correction and history trials overlapped. Elapsed times include local contention. For each trial provide `--model gpt-6.3-astra --journal` followed by a fresh output path.

- Use `python -m alphonse.agent_v2.evaluation.dojo_telegram_reminder` with `--case late_cancel` or `--case short_idle` and `--lead-seconds 10` or `12`.
- Use the same package’s `dojo_reminder_correction` and `dojo_reminder_history` modules with `--case` and the journal stem. Use `--case unrelated --arrival planner` for the unrelated question.
- With `PYTHONPATH=.`, run [correction boundaries](evidence/hands-free-phase-eleven/correction_boundaries.py) with `--case mixed`, `before` or `after`. Run [receipt gaps](evidence/hands-free-phase-eight/receipt_gap.py) with `--follow-up`, adding `--green-first` for reverse order. [Ambiguous authority](evidence/hands-free-phase-nine/authority.py) scripts the risky proposal and uses the configured model for cancellation reviews. That probe checks authority only.
- Run [verify.py](evidence/hands-free-phase-eleven/verify.py) to check effects and [summarize.py](evidence/hands-free-phase-eleven/summarize.py) for timings and usage. Retained journals omit worker details, checkpoint dumps and work logs.

The combined [Python selection](evidence/hands-free-phase-eleven/checks.txt) covered 1,086 tests across 75 files. Three groups passed immediately. During concurrent builds one shell test raised a permission error checking a process group after an intentional timeout. The entire fourth group passed on rerun with unchanged limits (361/361). Desktop passed 625 tests in 86 files. The locally signed macOS app passed the [bundled daemon test](../../tests/test_macos_bundled_daemon.py) and signature compatibility checks for both binaries.

The 20 scored runs used 180 configured decisions, 2,851,788 input tokens, 12,652 output tokens and 1,050.12 router seconds. Including the eight startup trials and the two configured reviews in the authority probe, all 29 journals total 222 configured decisions, 3,496,527 input tokens, 15,121 output tokens and 1,295.84 router seconds. Overlapping router seconds are additive. No monetary cost was measured.
