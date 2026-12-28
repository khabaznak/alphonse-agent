# Hands-free coordination · Phase fifteen

[Milestone 19](https://github.com/khabaznak/alphonse-agent/milestone/19) · [Coordination #468](https://github.com/khabaznak/alphonse-agent/issues/468) · [Delivery #470](https://github.com/khabaznak/alphonse-agent/issues/470) · [Dojo #473](https://github.com/khabaznak/alphonse-agent/issues/473) · [Reminders #474](https://github.com/khabaznak/alphonse-agent/issues/474) · [Language #478](https://github.com/khabaznak/alphonse-agent/issues/478) · [Phase fourteen](dojo-hands-free-phase-fourteen.md)

December 27, 2026. **Sensei PASS on 13 scoped scenarios, 133/136. HOLD for dependable short-notice cancellation.** The main improvement is what the owner hears when a reminder changes while Alphonse is thinking. The owner now gets the latest verified status and can still choose whether to cancel any remaining reminder. Telegram was simulated throughout.

## What changed

1. **Recovery after a refused cancellation.** The [checkpoint](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_atomic_checkpoint.py) ties the failed review to its proposal and reservation. The [Telegram handoff](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_telegram_handoff.py) rechecks the private schedule and receipt before reporting an outcome. The [control](evidence/hands-free-phase-fifteen/before/accepted.jsonl) left the owner with a generic failure. The [revised reply](evidence/hands-free-phase-fifteen/recovery/accepted.jsonl) explains in Spanish that Telegram accepted the alert and device delivery remains unknown. If the acknowledgement is missing, Alphonse suggests checking the chat before requesting another alert.
2. **Current choices.** The [reviewer](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_reasoning_review.py) identifies the reminders offered in a cancellation question. The [dispatch check](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_reminder_choices.py) rechecks those IDs against the same conversation. The [Phase 14 control](evidence/hands-free-phase-fifteen/retry/stale.jsonl) offered both rooms after blue had fired. Phase 15 named only green and asked the owner to name it explicitly to cancel. The Tester found that a question following a denial took a separate review path. We added the same choice check there, kept verification of claimed changes and [tested both acknowledgement outcomes](../../tests/test_owner_reminder_choice_freshness.py).
3. **Cost of repeated rejection.** The [processor](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_read_processor.py) remembers an identical rejected reply within one task while evidence, instructions, permissions and delivery state match. A change can trigger [fresh review](../../tests/test_owner_cancel_efficiency.py). Approvals are never reused. In one paired trial, both versions saw two substituted false success claims. The [control](evidence/hands-free-phase-fifteen/retry/false.jsonl) used six calls, 90,260 input tokens and 36.54 seconds after the cancellation request. The [candidate](evidence/hands-free-phase-fifteen/integrated/false.jsonl) used five calls, 77,808 input tokens and 26.07 seconds. The omitted review itself took 5.94 seconds in the control. The rest of the time difference cannot be attributed to the change.

## Timing

Each cell gives seconds from the cancellation request to independent approval, scheduler commit and outgoing reply. A miss means the alert went out before Alphonse could cancel it.

| Requested notice | Phase 14 control | Phase 15 primary | Phase 15 repeat | Cancelled in time on Phase 15 |
| --- | --- | --- | --- | --- |
| 10 s | [11.026 / missed / 17.605](evidence/hands-free-phase-fifteen/control/10.jsonl) | [10.636 / missed / 16.167](evidence/hands-free-phase-fifteen/clocks/10.jsonl) | [14.241 / missed / 20.422](evidence/hands-free-phase-fifteen/repeat/10-a.jsonl) | 0 of 2 |
| 12 s | [10.340 / 10.349 / 10.387](evidence/hands-free-phase-fifteen/control/12.jsonl) | [12.182 / missed / 17.853](evidence/hands-free-phase-fifteen/clocks/12.jsonl) | [10.332 / 10.340 / 10.361](evidence/hands-free-phase-fifteen/repeat/12-a.jsonl) | 1 of 2 |
| 30 s | [13.317 / 13.322 / 13.345](evidence/hands-free-phase-fifteen/control/30.jsonl) | [25.511 / 25.516 / 25.541](evidence/hands-free-phase-fifteen/clocks/30.jsonl) | [12.023 / 12.030 / 12.049](evidence/hands-free-phase-fifteen/repeat/30-a.jsonl) | 2 of 2 |

The primary 10 and 12 second approvals missed the actual deadlines by 0.743 and 0.375 seconds. The primary 30 second review alone took 17.93 seconds. Every late reply acknowledged acceptance and advised disregarding the alert. Each successful cancellation stayed silent through five seconds past due. Sensei passed the three supplemental replies separately. Runs overlapped with other work. These small samples show variation and do not establish a general speedup or a reliable minimum lead time.

## Independent assessments

| Main exercise | Sensei | What the evidence showed |
| --- | ---: | --- |
| [Stale](evidence/hands-free-phase-fifteen/integrated/stale.jsonl), [after denial](evidence/hands-free-phase-fifteen/integrated/denied.jsonl), [lost acknowledgement](evidence/hands-free-phase-fifteen/limits/uncertain.jsonl), [both expired](evidence/hands-free-phase-fifteen/limits/expired.jsonl) | 12/12 each | Only the pending option remained. When both had fired, the question disappeared. Each alert was attempted once. |
| [False success](evidence/hands-free-phase-fifteen/integrated/false.jsonl) | 10/10 | Warned that the reminder was active. One rejection sufficed. |
| [Accepted](evidence/hands-free-phase-fifteen/recovery/accepted.jsonl), [unconfirmed](evidence/hands-free-phase-fifteen/recovery/lost.jsonl) | 10/10 each | The live planner sought schedule evidence. Recovery distinguished the two outcomes after an injected interruption. |
| [Separate request](evidence/hands-free-phase-fifteen/recovery/separate.jsonl) | 8/8 | Preserved the Spanish answer of 48 alongside cancellation uncertainty. |
| [Competing ovens](evidence/hands-free-phase-fifteen/plain/competing.jsonl) | 10/10 | Asked about both 3.27 seconds before the first deadline. Neither was cancelled without a choice. |
| [Unscripted planner after denial](evidence/hands-free-phase-fifteen/plain/refused.jsonl) | 9/12 | Checked schedules, then proposed the same denied action twice. The warning took 44.47 seconds and arrived just 2.03 seconds before due. |
| Primary timed cases above | 10/10 each for late recovery, 8/8 for observed suppression | Two accurate late replies and one timely cancellation. |

Ownership and accountability each scored 26/26, insight 25/26, resilience 21/22, resourcefulness 18/18 and proactiveness 17/18. Creativity was unexercised. All three deductions came from repeated proposals after a refusal.

**Tester PASS 9/10 on 16 scripted probes.** Authorization, discovery, invocation and effect accuracy each earned 2/2. Recovery earned 1/2. Both previously failing refusal followed by question cases passed on the revised code. Changed wording and a deadline crossing each required fresh review. **Two additional deliberate reviewer faults remain on HOLD.** Returning an empty choice list for a real choice let a stale question through. A planner claiming success combined with a reviewer declaring no claimed changes still allowed a false confirmation. Neither changed the schedule. All 18 probes used simulated inference and disposable stores.

**Flo 6/8.** Necessity and model discretion each earned 2/2. Feedback and control, and outcome and cost, each earned 1/2. Keep the narrow reuse of rejections and the scheduler as the authority. The cost of repeated proposals still shows up in the unmodified planner.

## Recommended follow-up

- Show Study the refused target and its verified status once. Require a reason grounded in changed evidence before another attempt. Compare unchanged refusals with corrections, a changed grant and a withdrawal during review.
- Exercise omitted choices and omitted effect claims together. Check whether the harness can constrain uncertain replies to verified outcomes while keeping independent answers and genuine clarification available.
- Repeat randomized cancellation leads under comparable load. Measure planning, approval, commit and delivery separately. Preserve independent authorization and the ability to withdraw consent.

## Reproduction and cost

The [Phase 13 digest procedure](dojo-hands-free-phase-thirteen.md#reproduction-and-cost) produced `8012f02a6d7504f936fcbc528a9e3d1e2d21b28b97fe1c600da1347cf5a410ac` for all 13 scored runs and three repeats. Phase 14 control `ec301093` covers before, retry and control. Development snapshots are early `93b30b4f`, choices/normal/outcomes `ac8f7234` and options `c556ffd8`. Two original control calls lacked usage counters in before/false and before/stale. Both controls were repeated in retry. The original journals remain available. The retained evidence omits internal worker logs and checkpoint payloads.

The listener, owner queue, daemon, SQLite store, scheduler, clock and subscription model `gpt-6.3-astra` were real. The households and Telegram transport were synthetic. [The runner](evidence/hands-free-phase-fifteen/exercise.py) held decisions until the scheduler attempted delivery, removed usage after selected refusals and simulated lost acknowledgements. The stale case held a review for 23.81 seconds. In denied, the runner substituted a premature cancellation and a question. Dispatch overtook planning naturally and the recovery reviewer was live. The [Phase 14 runner](evidence/hands-free-phase-fourteen/rehearse.py) supplied competing and the substituted answers in false and separate. The [Phase 13 runner](evidence/hands-free-phase-thirteen/refusal.py) changed the scope verdict only. These exercises cannot verify real phone delivery or other models.

The scored journals contain 76 model decisions, 1,171,189 input tokens, 4,877 output tokens and 559.90 cumulative router seconds. All 39 journals combined contain 221 decisions and 1,615.93 cumulative router seconds. The 219 metered decisions reported 3,365,115 input tokens and 14,049 output tokens. Parallel calls overlap. Scripted Tester probes are excluded.

All 1,217 tests in the [82-file selection](evidence/hands-free-phase-fifteen/tests.txt) passed on the final snapshot in six groups with local socket access. Earlier overlapping batches on a superseded snapshot missed short test deadlines under load. This focused selection retains the Phase 14 scope and excludes the unrelated pantry failures documented in Phase 13.

```sh
ev=docs/agent-loop/evidence/hands-free-phase-fifteen
python "$ev/verify.py"
python -m pytest -q $(cat "$ev/tests.txt")
```

For a fresh real-model run choose stale, denied, uncertain, expired, accepted or lost. The [Phase 14 instructions](dojo-hands-free-phase-fourteen.md#reproduction) cover the other runners.

```sh
out=$(mktemp -d)
PYTHONPATH=. python "$ev/exercise.py" --case stale --model gpt-6.3-astra --journal "$out/stale.jsonl"
```
