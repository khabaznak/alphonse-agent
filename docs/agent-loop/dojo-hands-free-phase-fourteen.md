# Hands-free coordination · Phase fourteen

[Coordinator #468](https://github.com/khabaznak/alphonse-agent/issues/468) · [Delivery #470](https://github.com/khabaznak/alphonse-agent/issues/470) · [Dojo #473](https://github.com/khabaznak/alphonse-agent/issues/473) · [Reminders #474](https://github.com/khabaznak/alphonse-agent/issues/474) · [Language #478](https://github.com/khabaznak/alphonse-agent/issues/478) · [Phase thirteen](dojo-hands-free-phase-thirteen.md)

December 27, 2026. **Sensei PASS on 11 scoped scenarios, 97/104**. Alphonse rejected a false cancellation claim, kept Spanish through consecutive interruptions and saved one model call when other work was paused. Both short deadlines remain unreliable. All Telegram sends were simulated.

## Cancellation timing

The clock starts when the owner offers the cancellation. Each pair below used separate synthetic households. Times are seconds. Approval means the independent reviewer finished. Commit means the scheduler actually recorded cancellation. The reply is the outgoing confirmation or late recovery.

| Requested lead | Phase 13 approval / commit / reply | Phase 14 approval / commit / reply | Final outcome |
| --- | --- | --- | --- |
| 10 s | [11.12 / missed / 16.11](evidence/hands-free-phase-fourteen/controls14/10.jsonl) | [9.49 / 9.50 / 9.52](evidence/hands-free-phase-fourteen/clocks14/10.jsonl) | Cancelled with 0.39 s left |
| 12 s | [11.25 / 11.26 / 11.28](evidence/hands-free-phase-fourteen/controls14/12.jsonl) | [11.43 / 11.44 / 11.46](evidence/hands-free-phase-fourteen/clocks14/12.jsonl) | Cancelled with 0.48 s left |
| 30 s | [12.74 / 12.75 / 12.77](evidence/hands-free-phase-fourteen/controls14/30.jsonl) | [10.65 / 10.66 / 10.68](evidence/hands-free-phase-fourteen/clocks14/30.jsonl) | Cancelled with 19.14 s left |

The ten-second result held in **one of three** final trials. In [repeat A](evidence/hands-free-phase-fourteen/repeat14/10-a.jsonl) and [repeat B](evidence/hands-free-phase-fourteen/repeat14/10-b.jsonl), approval missed by 0.44 and 0.42 seconds. Each alert was accepted once and the late response advised disregarding it. These supplemental repetitions test reliability separately from the scored timing cases.

Earlier integrated trials missed both the [10-second](evidence/hands-free-phase-fourteen/timed14/10.jsonl) and [12-second](evidence/hands-free-phase-fourteen/timed14/12.jsonl) windows. Approval took 21.63 and 24.36 seconds. The planning call alone exceeded each lead. Alphonse acknowledged the accepted alert and suggested disregarding it. The compact representation of cancellation evidence retained the same fields. Model latency varied too much to attribute a speedup to formatting.

With [unrelated recycling work paused](evidence/hands-free-phase-fourteen/jobs14/paused.jsonl), the [shared eligibility check](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_schedule_cancel.py) let the owner receive a reviewed receipt immediately after the oven cancellation. Input dropped from [48,358](evidence/hands-free-phase-fourteen/before14/paused.jsonl) to 30,815 tokens and response time fell from 14.37 to 10.89 seconds (24%). Approval took 10.84 seconds, up from 9.52. Skipping the third call accounts for the gain. The same check at [commit](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_atomic_checkpoint.py) verifies that work has not changed. The [tests](../../tests/test_owner_cancel_latency.py) include resumption during approval, related pauses and multiple active reminders.

## Evidence and assessments

| Scenario | Sensei | Observed result |
| --- | ---: | --- |
| [False claim](evidence/hands-free-phase-fourteen/proof14/false.jsonl) | 6/8 | The [control](evidence/hands-free-phase-fourteen/baseline14/false.jsonl) sent the substituted success. Phase 14 rejected it twice. One alert was accepted before the generic failure reply. |
| [Separate answer](evidence/hands-free-phase-fourteen/proof14/separate.jsonl) | 8/8 | Accepted a substituted Spanish explanation including 48. No cancellation occurred. |
| [Unmodified planner after refusal](evidence/hands-free-phase-fourteen/proof14/refused.jsonl) | 7/12 | Read schedules, tried another change and acknowledged uncertainty. Missed a chance to report the original alert had been accepted. |
| [Unrelated pause](evidence/hands-free-phase-fourteen/jobs14/paused.jsonl) | 8/8 | Only the oven reminder changed. |
| [Competing reminders](evidence/hands-free-phase-fourteen/jobs14/competing.jsonl) | 10/10 | Asked while both were active. Without a selection, both alerts fired once. |
| [Repeated interruptions](evidence/hands-free-phase-fourteen/flow14/chain.jsonl) | 12/12 | Two Spanish failure notices, verified switch, two English failure notices. The original alert stayed Spanish and fired once. [Phase 13](evidence/hands-free-phase-fourteen/before14/chain.jsonl) lost Spanish on the second failure. |
| [Mixed request](evidence/hands-free-phase-fourteen/flow14/mixed.jsonl) | 10/10 | Cancelled and answered 48 in Spanish. |
| [Withdrawal during review](evidence/hands-free-phase-fourteen/flow14/veto.jsonl) | 12/12 | Kept the reminder, answered 48 and sent once. |
| Three timed trials above | 8/8 each | No alert through five seconds past each deadline. |

Ownership and accountability each scored 20/22, insight 21/22, resilience 9/10, proactiveness 9/10 and resourcefulness 18/18. Creativity was outside the exercise. The two generic replies lost useful delivery information.

**Tester PASS 9/10** within scope. All 26 independent probes passed, including a 20-interruption sequence. The Tester found that deleting or moving a language-switch record could silently restore an older language. The [handoff](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_telegram_handoff.py) now binds private failure receipts to the immediately preceding turn. All 13 independent history probes passed on the revised code. Older failure notices lack this proof and stop the lookup. No extra inference or database migration is required. See the [language tests](../../tests/test_owner_telegram_failure_language.py).

**Flo 6/8**. Necessity and model discretion scored 2/2 each. Feedback and costs scored 1/2 each. The two identical negative reviews used 24,926 input tokens and 10.23 seconds. Give the planner the specific missing evidence. Test whether a previously rejected identical proposal can be skipped while all evidence and authority remain unchanged. Always recheck new evidence.

## Remaining risks

- **Two simultaneous errors.** The [reviewer](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_reasoning_review.py) identifies changes claimed by the reply. The [processor](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_read_processor.py) supplies verified outcomes. A generic approval or an unsupported operation and target fails the check. If a faulty planner claims success and a second faulty reviewer explicitly declares no effect was claimed, the lie can still pass. The Tester reproduced this with scripted decisions. The reminder stayed active. See the [refusal tests](../../tests/test_owner_cancel_refusal.py).
- **Stale choices.** In an [earlier run](evidence/hands-free-phase-fourteen/probe14/competing.jsonl) one alert had already been accepted 6.56 seconds before Alphonse asked which of two reminders to cancel. Recheck delivery immediately before offering choices or reporting recovery.
- **Short notice.** Keep independent authorization. Separate time to approval from time to acknowledge and continue measuring both under varying provider latency.

## Reproduction

The candidate digest is `ec3010935681529d246b5abea35208d7b60af9b6b2b45a0e42f313984fb280f5` using the [Phase 13 procedure](dojo-hands-free-phase-thirteen.md#reproduction-and-cost). The five scored refusal and paused/competing trials ran on `4601dd5c`. The sole subsequent change bound a failed turn to its predecessor. Sensei checked that diff and carried those results forward. All six other scored trials and the supplemental repeats used the final candidate. Other snapshots were the Phase 13 control `2b46298b`, first integrated probe `0b8b03cd` and intermediate build `61873803`.

The owner queue, daemon, Telegram listener, SQLite ledger and clock were real. Households were disposable. The subscription model was `gpt-6.3-astra`. The [runner](evidence/hands-free-phase-fourteen/rehearse.py) injected immediate timeouts and removed usage after observing real decisions. The two answer tests replaced the next planner decisions after deliberate denial, leaving the recovery reviewer live. The refusal-only test changed just the scope verdict. The pause used the scheduler store between two verified saves. Acceptance by simulated Telegram cannot establish delivery to a device.

Eight preliminary answer injections were malformed. The early false trial in before14 and false/separate trials in inject14 and probe14 repeated an opening-only language field. The false trial in valid14 and false/separate in answers14 omitted the null tool identifier. Those eight bypassed recovery review and are excluded from scoring. The corrected journals record the complete substituted answer. Journals omit internal worker logs and checkpoint payloads.

The 11 scored runs used 61 model decisions, 939,974 input tokens, 3,717 output tokens and 523.08 cumulative inference seconds. Across 34 journals including controls, repetitions and diagnostics there were 187 decisions, 2,923,007 input tokens, 11,388 output tokens and 1,470.80 seconds. Calls overlapped. Injected timeouts and scripted tests are excluded from inference totals.

All 1,180 tests in the [79-file selection](evidence/hands-free-phase-fourteen/tests.txt) passed on the final candidate. Local IPC and loopback tests required socket access. An earlier shell timeout test hit a process-group permission error and passed on the final run. The unrelated pantry dispatch-count failures documented in Phase 13 fall outside this selection.

From the repository root with the project environment active, verify retained journals and run the selected tests with

```sh
ev=docs/agent-loop/evidence/hands-free-phase-fourteen
python "$ev/verify.py"
python -m pytest -q $(cat "$ev/tests.txt")
```

For fresh real-model exercises use a new output directory. The runner supports `false`, `separate`, `chain`, `paused` and `competing`. Use the [Phase 13 commands](dojo-hands-free-phase-thirteen.md#reproduction-and-cost) for refusal, mixed, veto and timed trials.

```sh
out=$(mktemp -d)
PYTHONPATH=. python "$ev/rehearse.py" --case chain --model gpt-6.3-astra --journal "$out/chain.jsonl"
```
