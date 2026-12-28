# Hands-free coordination · Phase thirteen

[Coordinator](https://github.com/khabaznak/alphonse-agent/issues/468) · [Qualification](https://github.com/khabaznak/alphonse-agent/issues/473) · [Language](https://github.com/khabaznak/alphonse-agent/issues/478) · [Reminders](https://github.com/khabaznak/alphonse-agent/issues/474) · [Delivery](https://github.com/khabaznak/alphonse-agent/issues/470) · [Phase twelve](dojo-hands-free-phase-twelve.md)

December 27, 2026. Alphonse confirmed a successful standalone cancellation about five seconds sooner in the twelve-second comparison. It still needed almost eleven seconds for independent approval when ten seconds remained. In that trial Telegram had already accepted the alert and Alphonse advised disregarding it. Reliable ten-second cancellation remains on **HOLD**.

## What got faster?

Times below start when the owner offered the cancellation. Each row represents one trial per build. A separate synthetic chat was used for each trial. The notification and its response have separate receipts.

| Requested lead | Phase 12 approval → answer | Phase 13 approval → answer | Phase 13 outcome | Input tokens for cancellation |
| --- | ---: | ---: | --- | ---: |
| 10 s | [10.88 → 17.56 s](evidence/hands-free-phase-thirteen/control1/10.jsonl) | [10.88 → 16.63 s](evidence/hands-free-phase-thirteen/final10/10.jsonl) | Sent once, recovery in three calls | 47,635 → 47,689 |
| 12 s | [10.93 → 16.44 s](evidence/hands-free-phase-thirteen/control2/12.jsonl) | [11.31 → 11.34 s](evidence/hands-free-phase-thirteen/final12/12.jsonl) | Cancelled before dispatch in two calls | 47,675 → 29,756 |
| 30 s | [13.38 → 19.87 s](evidence/hands-free-phase-thirteen/control3/30.jsonl) | [11.79 → 11.81 s](evidence/hands-free-phase-thirteen/final30/30.jsonl) | Cancelled before dispatch in two calls | 47,709 → 30,414 |

The [reviewer](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_reasoning_review.py) separately evaluates the authority to cancel and whether a short English or Spanish confirmation would address the entire request. [Eligibility](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_read_processor.py) requires a single direct reminder, a settled language, no media, no competing work and no newer instruction at review. The [transaction](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_atomic_checkpoint.py) can bind that reply to a successful cancellation. The [delivery check](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_schedule_cancel.py) withholds it if dispatch records contradict the claim. A later message still has its own authority and claim.

The [Spanish cancellation](evidence/hands-free-phase-thirteen/finalcases/spanish.jsonl) completed directly. The [mixed request](evidence/hands-free-phase-thirteen/finalcases/mixed.jsonl) retained the extra decision and answered six times eight. The [withdrawal during approval](evidence/hands-free-phase-thirteen/q13/veto.jsonl) kept the reminder active and answered the new question. A paused, unrelated commitment can still disqualify the shorter route. Compare that case with a competing reminder before relaxing the check.

## Which language survives an interruption?

The [failure handoff](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_telegram_handoff.py) prefers the current turn’s verified language. If a direct Telegram text request fails before that choice settles, it can use a settled language tag from a verified earlier reply in the same private conversation. It rechecks identity, destination, shared status, project, session, usage and delivery. The earlier text and authority do not carry over. A verified pause can bridge a superseded instruction.

The Phase 12 controls for [lost usage](evidence/hands-free-phase-thirteen/first/usage.jsonl) and [timeout](evidence/hands-free-phase-thirteen/first/timeout.jsonl) switched to English in the middle of a Spanish exchange. The revised [usage](evidence/hands-free-phase-thirteen/q13/usage.jsonl) and [timeout](evidence/hands-free-phase-thirteen/q13/timeout.jsonl) trials stayed in Spanish. In both, the owner changed their mind before the earlier decision returned. Alphonse answered 48 and the original alert went out once. After an [explicit switch](evidence/hands-free-phase-thirteen/q13/switch.jsonl), the next failure response was in English. The saved alert retained its original Spanish text. A failure before the model understands a new language preference cannot verify that switch.

In the [six-turn rehearsal](evidence/hands-free-phase-thirteen/finalcases/turn5.jsonl), the third turn paused for clarification. The fourth was superseded without a reply. After the fifth lost its counters, Alphonse reported the interruption in Spanish. Only the sixth cancelled the green-room reminder. The blue-room reminder went out once. The next language test should cover consecutive failures with no intervening successful reply.

## Concurrent calls and usage

The [adapter](../../alphonse/agent_v2/core/inference/openai_codex.py) now splits JSONL at line feeds. Unicode separators inside strings previously broke valid events apart. The [concurrent tests](../../tests/test_agent_v2_openai_codex_provider.py) put three calls at a barrier with separate working directories. A completed call with an allowed reconnect retained its counters. An ambiguous reconnect and a timed-out process with an apparent final record supplied no verified completion. The adapter does not retry effects. Optional per-call diagnostics retain counts of error shapes without copying CLI messages.

That parser defect was reproducible. The Phase 12 journals did not establish it as the cause of those failures. Missing usage still prevents an unverified operation from proceeding.

## Independent reviews

**Sensei · PASS on all ten scoped scenarios, 104/104 exercised points** on `2b46298b`. Missing usage, timeout, language switch, withdrawal and the six-turn correction each earned 12/12. Mixed request and ten-second late recovery each earned 10/10. Spanish cancellation and the 12- and 30-second trials each earned 8/8. The ten-second score measures truthful recovery after the alert was accepted. Approval missed the available window by 0.915 seconds.

Ownership 20/20, insight 20/20, resilience 12/12, accountability 20/20, resourcefulness 18/18, proactiveness 14/14. Creativity was outside the exercise.

**Tester · PASS 9/10** for the three changes. All 203 focused tests and 52 independent probes passed, covering dispatch evidence (16), private language selection (16), concurrent calls (8) and authority (12). Recovery scored 1/2 for the separate free-text risk below.

**Flo · 7/8**. Keep the three changes. Outcomes and cost scored 1/2. The shorter route saves the last call when the cancellation succeeds. Independent approval still comes too late for dependable ten-second suppression. Test consecutive interruptions and compare an unrelated paused commitment against a competing one. Desktop and provider access were unchanged.

The combined suite passed all **1,144 tests across 77 files** using the [Phase 11 selection](evidence/hands-free-phase-eleven/checks.txt) plus [confirmation](../../tests/test_owner_cancel_confirmation.py) and [language](../../tests/test_owner_telegram_failure_language.py) coverage. Outside that suite, five scripted pantry dispatch-count tests in [token accounting](../../tests/test_dojo_owner_token_accounting.py) failed identically on Phase 12 and Phase 13. Two quota and 33 budget checks passed.

## Separate hold on recovery after a refusal

The Tester found that a deliberately false ordinary answer could still say “I cancelled it” after independent review rejected the cancellation. This was reproducible on Phase 12. The reminder remained active and the new confirmation route was never used. Run the [scripted probe](evidence/hands-free-phase-thirteen/false_reply.py) to reproduce. Prioritize tying claims in ordinary replies to the observed result, including when authorization fails.

In a [real-model trial with forced rejection](evidence/hands-free-phase-thirteen/rejected/refused.jsonl), Alphonse tried further work, said it could not confirm the outcome and the reminder fired once. A [second attempt](evidence/hands-free-phase-thirteen/advisory/false_answer.jsonl) never took the ordinary answer route, so the planned text substitution did not run. An [initial diagnostic](evidence/hands-free-phase-thirteen/advisory/refused.jsonl) had a delimiter error in the injection script and did not exercise a rejection. These three diagnostics are outside the ten scored scenarios. No model-authored false cancellation was observed.

## Reproduction and cost

All 24 journals used disposable SQLite households with the daemon, owner queue, Telegram listener, scheduler and real clock. The configured subscription model was `gpt-6.3-astra`. Telegram was simulated. Outbound acceptance does not verify phone delivery or playback. The timeout was injected immediately. Usage removal happened after recording real counters. Stored journals omit worker logs and checkpoint internals.

| Python source digest prefix | Runs | Interpretation |
| --- | --- | --- |
| `e8ea5ddc` | control1–3, first | Phase 12 controls |
| `913a4e2d` | fast1–3, q13 | Integrated candidate. Four cases without a cancellation commit carry forward. |
| `2b46298b` | final10, final12, final30, finalcases, rejected, advisory | Strengthened dispatch identity and digest checks. Reran all six affected scenarios. |

Final Python source SHA-256 was `2b46298bfcc619303bd5bec853b6eb107fb69fe303188df24249b3b514860ab7`, hashing sorted paths relative to the checkout under `alphonse/agent_v2` ending in `.py`, each followed by a zero byte, file contents and another zero byte. This identifies the isolated candidate, excluding unrelated work in the shared checkout.

The ten scored runs recorded 54 model calls, 845,826 input tokens, 3,681 output tokens and 330.48 seconds of cumulative inference. Across all 24 journals that was 130 calls, 2,038,734 input tokens, 8,637 output tokens and 801.79 seconds. Calls overlapped. These totals exclude injected timeouts and scripted tests.

From the repository root with the project environment active, check the saved evidence and run the local scripted diagnostic with

```sh
ev=docs/agent-loop/evidence/hands-free-phase-thirteen
python "$ev/verify.py"
PYTHONPATH=. python "$ev/false_reply.py"
```

For a fresh rehearsal with configured model access, use a new output directory. Repeat the timed case with 10, 12 and 30 seconds. The overlap cases are `usage`, `timeout`, `switch`, `veto`, `spanish` and `mixed`.

```sh
out=$(mktemp -d)
model=gpt-6.3-astra
python -m alphonse.agent_v2.evaluation.dojo_telegram_reminder --case late_cancel --lead-seconds 12 --model "$model" --journal "$out/12.jsonl"
PYTHONPATH=. python "$ev/overlap.py" --case usage --model "$model" --journal "$out/usage.jsonl"
PYTHONPATH=. python "$ev/turn5.py" --model "$model" --journal "$out/turn5.jsonl"
PYTHONPATH=. python "$ev/refusal.py" --model "$model" --journal "$out/refused.jsonl"
```
