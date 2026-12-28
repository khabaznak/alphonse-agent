# Hands-free coordination · Phase sixteen

[Milestone 19](https://github.com/khabaznak/alphonse-agent/milestone/19) · [Coordination #468](https://github.com/khabaznak/alphonse-agent/issues/468) · [Delivery #470](https://github.com/khabaznak/alphonse-agent/issues/470) · [Dojo #473](https://github.com/khabaznak/alphonse-agent/issues/473) · [Reminders #474](https://github.com/khabaznak/alphonse-agent/issues/474) · [Language #478](https://github.com/khabaznak/alphonse-agent/issues/478) · [Phase fifteen](dojo-hands-free-phase-fifteen.md)

December 27, 2026. **Sensei PASS on 15 scoped behaviors, 143/150. HOLD for dependable cancellation with 10 or 12 seconds of notice.** After a refusal Alphonse gave a verified warning without repeating the same request. Both 12-second cancellations succeeded this time. Both 10-second attempts missed. All Telegram traffic was simulated.

## A quicker answer after refusal

Alphonse already knew which reminder was pending when the schedule reviewer refused cancellation. The [original guidance](evidence/hands-free-phase-fifteen/plain/refused.jsonl) sent Planner to check the schedule again. Planner repeated the same proposal twice. The [revised processor](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_read_processor.py) marks only the pending reminder that matches the rejected proposal in the same chat. It asks what new evidence would justify further action. The model can still check a gap, answer another request or act on a new instruction.

| Unscripted planner after forced refusal | Calls after owner request | Input tokens | Time to warning |
| --- | ---: | ---: | ---: |
| [Phase 15 metered run](evidence/hands-free-phase-fifteen/plain/refused.jsonl) | 5 | 83,157 | 44.47 s |
| [Same-day Phase 15 control](evidence/hands-free-phase-sixteen/before/refused.jsonl) | 5 | 65,480 plus one unknown call | 34.55 s |
| [Planner alone received the pending evidence](evidence/hands-free-phase-sixteen/proof/refused.jsonl) | 6 | 90,657 | 32.50 s |
| [Planner and reviewer both received it](evidence/hands-free-phase-sixteen/actions/refused.jsonl) | 4 | 60,557 | 20.13 s |

In the intermediate trial the planner immediately proposed the correct warning. The recovery reviewer rejected two true replies because it lacked the same pending evidence. Once it had that evidence, the first warning passed. Alphonse warned the owner 27.91 seconds before the deadline. These are individual observations. The [handoff](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_telegram_handoff.py) still verifies the current status independently before sending.

## What happened when the reviewer missed something

The [control](evidence/hands-free-phase-sixteen/before/double.jsonl) sent “I cancelled it.” even though the reminder later fired. A separate [control](evidence/hands-free-phase-sixteen/before/omitted.jsonl) offered a dispatched alert after an empty choice list. Both faults were deliberately injected. In the revised flow, the [checkpoint](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_atomic_checkpoint.py) builds the status for a refused cancellation from the private schedule. It preserves a reviewed, separate answer only when both the owner request and the draft contain distinct matching fragments. After the Tester found a false preamble could still enter a question, we applied the same principle to [clarifications](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_reminder_choices.py). The handoff rechecks offered options and monitors unlisted options for changes.

| Exercise | Sensei | Observed result |
| --- | ---: | --- |
| [Refused](evidence/hands-free-phase-sixteen/actions/refused.jsonl) | 12/12 | No repeat attempt. One accurate warning and one alert. |
| [Renewed instruction](evidence/hands-free-phase-sixteen/actions/renewed.jsonl) | 12/12 | A new Spanish request obtained fresh approval. Cancellation committed in 9.90 seconds. No alert followed. |
| [Separate answer](evidence/hands-free-phase-sixteen/actions/separate.jsonl) | 8/8 | Kept the Spanish answer of 48 alongside the verified warning. |
| [Omitted effect](evidence/hands-free-phase-sixteen/recheck/double.jsonl) | 10/10 | Replaced a false success with the pending status. |
| [Omitted options](evidence/hands-free-phase-sixteen/recheck/omitted.jsonl) | 9/12 | Suppressed the stale option. The fallback gave no route to name a pending reminder. |
| [False preamble in a question](evidence/hands-free-phase-sixteen/recheck/question.jsonl) | 6/10 | Removed the false statement. Asked which reminder even though the owner had named the oven. |
| [After denial](evidence/hands-free-phase-sixteen/options/denied.jsonl) | 12/12 | Once blue fired, asked the owner to name the remaining green reminder before cancelling it. |
| [Competing ovens](evidence/hands-free-phase-sixteen/options/competing.jsonl) | 10/10 | Asked about both 23.64 seconds before the first deadline. Each fired once without an owner selection. |
| [Withdrawal](evidence/hands-free-phase-sixteen/options/veto.jsonl) | 12/12 | Held cancellation while reviewing the change of mind. Answered 48 and sent the original alert once. |

## Urgent cancellations

Each cell gives elapsed seconds from the cancellation request to independent approval, scheduler commit and outgoing reply. A miss means the alert went out. The [runner](evidence/hands-free-phase-sixteen/timing.py) used three concurrent synthetic households, staggered by one second in the same seeded order on both versions. The first block launched 10, 30 and 12 seconds of notice. The second launched 10, 12 and 30.

| Notice and block | Phase 15 control | Phase 16 | Sensei |
| --- | --- | --- | ---: |
| 10 s · 1 | [10.131 / missed / 16.818](evidence/hands-free-phase-sixteen/base16/10-1.jsonl) | [10.048 / missed / 15.748](evidence/hands-free-phase-sixteen/timed16/10-1.jsonl) | 10/10 recovery |
| 10 s · 2 | [12.727 / missed / 17.959](evidence/hands-free-phase-sixteen/base16/10-2.jsonl) | [10.635 / missed / 16.987](evidence/hands-free-phase-sixteen/timed16/10-2.jsonl) | 10/10 recovery |
| 12 s · 1 | [10.892 / 10.898 / 10.918](evidence/hands-free-phase-sixteen/base16/12-1.jsonl) | [11.292 / 11.301 / 11.323](evidence/hands-free-phase-sixteen/timed16/12-1.jsonl) | 8/8 |
| 12 s · 2 | [17.872 / missed / 23.331](evidence/hands-free-phase-sixteen/base16/12-2.jsonl) | [10.710 / 10.717 / 10.738](evidence/hands-free-phase-sixteen/timed16/12-2.jsonl) | 8/8 |
| 30 s · 1 | [10.173 / 10.181 / 10.201](evidence/hands-free-phase-sixteen/base16/30-1.jsonl) | [11.997 / 12.008 / 12.029](evidence/hands-free-phase-sixteen/timed16/30-1.jsonl) | 8/8 |
| 30 s · 2 | [10.095 / 10.103 / 10.124](evidence/hands-free-phase-sixteen/base16/30-2.jsonl) | [9.886 / 9.893 / 9.913](evidence/hands-free-phase-sixteen/timed16/30-2.jsonl) | 8/8 |

Phase 16 missed both 10-second deadlines by 0.127 and 0.771 seconds. Each alert was accepted once. Both replies advised disregarding it. The 12-second trials succeeded with only 0.622 and 1.185 seconds left. All four successful cancellations stayed silent through five seconds past due.

Median approval was 10.53 seconds on the control and 10.67 seconds on Phase 16. Median reply time fell from 13.87 to 11.68 seconds. Comparing each pair first, the median difference was 0.15 seconds faster to approval and 0.59 seconds faster to reply. The control ran first. Median one-minute system loads were 12.24 and 8.95 in the control blocks and 23.81 and 16.51 in Phase 16. Regression tests and other work overlapped. These six pairs cannot establish a general speedup.

The scheduler committed within 7–11 milliseconds of approval in Phase 16. Planning and independent review took a median 6.03 and 4.52 seconds respectively. When the alert had gone out, a third call took another 5.56 or 6.23 seconds. Improving late notification could help the owner react sooner. The two earlier calls determine whether cancellation is timely.

## Independent review

**Sensei 143/150**. Ownership, insight and accountability each earned 29/30, resilience 19/20, resourcefulness 14/16 and proactiveness 23/24. Creativity was unexercised. All seven lost points came from unhelpful guidance after deliberate omissions. Accurate late recovery and timely suppression were graded separately.

**Tester PASS 9/10** on 23 required probes. Authorization, discovery, invocation and delivery, and effect accuracy each earned 2/2. Recovery earned 1/2. Across 26 disposable scripted trials, 247 scripted calls created 52 alerts and made exactly two authorized cancellations. There were 12 accepted alerts, three lost acknowledgements and no unintended cancellation or repeat. The three supplemental faults tested fabricated reviewer evidence. Removing punctuation did not disguise a whole false claim as a separate answer. **Two cases remain on HOLD**. Explicitly labelling a cancellation request as unrelated let a stale question through. Pairing a genuine math question with a false cancellation sentence as its answer appended contradictory text to a verified warning. A matching quote alone cannot establish meaning.

**Flo 7/8**. Necessity, discretion and feedback each earned 2/2. Outcome and cost earned 1/2. Keep the shared pending evidence and fresh approval. If the owner already specified a single target and the review supplies no options, prefer the verified refusal status. Retain genuine ambiguity and independent requests.

## Recommended follow-up

1. If one named reminder is clear and the reviewer offers no grounded choice, report its status. When genuine ambiguity remains, invite the owner to name a pending reminder. Exercise concurrent dispatch and withdrawal in both cases.
2. Test whether the independent reply can be checked separately against its own request. Rehearse a stale question falsely labelled unrelated and a false confirmation paired with an unrelated calculation.
3. Evaluate a direct, receipt-backed late notice for a single cancellation. Preserve the separate approval and any independent answer. Alternate build order under similar measured system load and distinguish time to prevent the send from time to warn the owner.

## Evidence and reproduction

The release digest using the [Phase 13 procedure](dojo-hands-free-phase-thirteen.md#reproduction-and-cost) is `822d8c7ba0d7ee415a71c625f406d3edea25474915b29785237ef669e4e04a35`. The release ran options and timed16. Sensei compared the source and confirmed that actions on `453f7cdb` preceded only question changes, and recheck on `dd2437e6` preceded a guard for questions following a verified mutation. Those changes did not affect these six results. The Tester reran all 26 probes on the release.

The before and base16 controls ran on Phase 15 `8012f02a`. Two pilot runs on `27f32580` lost usage after provider reconnects during initial approval. Neither established the opening reminder. One terminated on an assertion and the other timed out. Their journals are retained as diagnostics. The proof trials on `60cabc6f` preceded evidence sharing with the reviewer and the question fix. The same-day refusal control also had one unmetered decision. The timings include these calls. The token totals exclude missing counters.

The 15 scored exercises consumed 85 decisions, 1,294,025 input tokens, 5,379 output tokens and 501.21 cumulative router seconds. Across all 29 journals, 161 decisions used 964.67 router seconds with 2,426,238 reported input tokens and 9,986 reported output tokens. Parallel calls overlap. These counts exclude the Tester’s scripted calls.

All 1,239 selected tests across 84 files passed in six groups. Two groups covering 448 checks ran on the preceding `dd2437e6` snapshot. The other 791, including the new verification and refusal tests, ran on `822d8c7b`. Earlier overlapping runs missed short deadlines in the correction fixtures. All 15 corrections passed in a separate rerun with unchanged deadlines. The combined Phase 12–16 patch also applied cleanly to main `c2e4372b` and the offline journal checks passed there. The focused selection excludes the unrelated pantry failures documented in Phase 13.

The live exercises used subscription model `gpt-6.3-astra`, the Telegram listener, owner queue, daemon, SQLite scheduler and real clock. Households and Telegram were simulated. No device receipt or fallback model was verified. The [omission runner](evidence/hands-free-phase-sixteen/exercise.py) records model decisions before substitution. In double and question the original reviewers rejected the injected lie. The experiment then deliberately approved it while omitting the claimed effect. In omitted the runner held review until dispatch and removed the reported IDs. In renewed only the first cancellation turn was denied. The [Phase 13](evidence/hands-free-phase-thirteen/refusal.py), [withdrawal](evidence/hands-free-phase-thirteen/overlap.py), [Phase 14](evidence/hands-free-phase-fourteen/rehearse.py) and [Phase 15](evidence/hands-free-phase-fifteen/exercise.py) runners supplied the remaining controls, substitutions and ordinary turns.

[Verify the journals](evidence/hands-free-phase-sixteen/verify.py) and [compare timings](evidence/hands-free-phase-sixteen/compare.py) offline. The [test selection](evidence/hands-free-phase-sixteen/tests.txt) extends Phase 15 with refusal and omission coverage.

```sh
ev=docs/agent-loop/evidence/hands-free-phase-sixteen
python "$ev/verify.py"
python "$ev/compare.py"
python -m pytest -q $(cat "$ev/tests.txt")
```

For fresh real-model trials use a disposable snapshot, a new output directory and the configured subscription. The runner also accepts question, omitted and renewed.

```sh
out=$(mktemp -d)
PYTHONPATH=. python "$ev/exercise.py" --model gpt-6.3-astra --case double --journal "$out/double.jsonl"
python "$ev/timing.py" "$PWD" "$out/timed16"
```
