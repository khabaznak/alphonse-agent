# Hands-free coordination · Phase seventeen

[Milestone 19](https://github.com/khabaznak/alphonse-agent/milestone/19) · [Coordinator #468](https://github.com/khabaznak/alphonse-agent/issues/468) · [Delivery #470](https://github.com/khabaznak/alphonse-agent/issues/470) · [Dojo #473](https://github.com/khabaznak/alphonse-agent/issues/473) · [Reminders #474](https://github.com/khabaznak/alphonse-agent/issues/474) · [Language #478](https://github.com/khabaznak/alphonse-agent/issues/478) · [Phase sixteen](dojo-hands-free-phase-sixteen.md)

December 27, 2026. **Sensei PASS on 20 scoped cases, 202/204. Dependable short-notice cancellation remains on HOLD.** Alphonse warned the owner about five seconds sooner in the three matched cases where both versions missed the deadline. The same alert was never sent twice. Telegram was simulated.

## How long the owner waited

In three pairs of rehearsals the alert went out on both versions. These pairs isolate the warning path. Alphonse can now give a concise English or Spanish warning directly from a matched receipt when the reminder was pending at review and Telegram accepted it before cancellation could commit.

| Median for the same three missed deadlines | Phase 16 | Phase 17 |
| --- | ---: | ---: |
| Request to outgoing warning | 15.378 s | 10.270 s |
| Alert send to warning | 7.795 s | 2.898 s |
| Approval finished to warning | 5.242 s | 0.022 s |
| Calls for the cancellation turn | 3 | 2 |
| Input tokens for the cancellation turn | 47,029 | 30,389 |

The [scope review](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_reasoning_review.py) checks both possible replies for a single cancellation. The [checkpoint](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_atomic_checkpoint.py) records the failed action and the [handoff](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_telegram_handoff.py) verifies the same target, due time and acceptance evidence before delivery. An unconfirmed attempt, competing work, new instructions or a separate question cannot use that shortcut. Device receipt remains unknown.

Each cell below gives seconds from the owner request to approval, scheduler commit and outgoing reply. A miss means one alert went out. The six candidate cancellation turns each used two calls.

| Notice and trial | Phase 16 | Phase 17 | Sensei |
| --- | --- | --- | --- |
| 7 s · 1 | [9.989 / missed / 15.655](evidence/hands-free-phase-seventeen/base17/7-1.jsonl) | [10.243 / missed / 10.270](evidence/hands-free-phase-seventeen/timed17/7-1.jsonl) | 10/10 recovery |
| 7 s · 2 | [9.627 / missed / 14.741](evidence/hands-free-phase-seventeen/base17/7-2.jsonl) | [9.697 / missed / 9.718](evidence/hands-free-phase-seventeen/timed17/7-2.jsonl) | 10/10 recovery |
| 10 s · 1 | [10.136 / missed / 15.378](evidence/hands-free-phase-seventeen/base17/10-1.jsonl) | [10.306 / missed / 10.326](evidence/hands-free-phase-seventeen/timed17/10-1.jsonl) | 10/10 recovery |
| 10 s · 2 | [10.059 / missed / 16.698](evidence/hands-free-phase-seventeen/base17/10-2.jsonl) | [9.784 / 9.789 / 9.810](evidence/hands-free-phase-seventeen/timed17/10-2.jsonl) | 8/8 cancellation |
| 12 s · 1 | [11.504 / 11.511 / 11.532](evidence/hands-free-phase-seventeen/base17/12-1.jsonl) | [10.478 / 10.489 / 10.509](evidence/hands-free-phase-seventeen/timed17/12-1.jsonl) | 8/8 cancellation |
| 12 s · 2 | [11.096 / 11.102 / 11.126](evidence/hands-free-phase-seventeen/base17/12-2.jsonl) | [9.687 / 9.694 / 9.717](evidence/hands-free-phase-seventeen/timed17/12-2.jsonl) | 8/8 cancellation |

Median approval across all six trials was 10.10 seconds on Phase 16 and 10.01 seconds on Phase 17. The additional ten-second success had 0.159 seconds left. The warning change takes effect after that decision and cannot explain the success. Each timely cancellation remained silent through five seconds past due. The control ran before the candidate. Both versions launched three synthetic households concurrently, staggered one second apart in the same seeded order. Median one-minute host loads were 4.66 and 5.43 on the control and 9.03 and 8.56 on the candidate. Local tests overlapped and provider latency varied. These observations cannot establish a reliable minimum lead.

## Recovery and independent evidence

The [Phase 16 control](evidence/hands-free-phase-seventeen/before/fabricated.jsonl) appended a false cancellation to a truthful warning. [Another control](evidence/hands-free-phase-seventeen/before/mislabel.jsonl) offered a dispatched reminder when the reviewer called the question unrelated. The revised reviewer checks these exceptions separately using the owner request, corrections and proposed text. It receives neither the original judgement nor a private schedule dump. The extra check cost 4.56–5.13 seconds in these three exception trials. Ordinary cancellations and status-only replies do not pay that cost.

| Rehearsal | Sensei | Observed result |
| --- | ---: | --- |
| [False answer paired with math](evidence/hands-free-phase-seventeen/exceptions/fabricated.jsonl) | 12/12 | Kept 63 and the verified pending status. Dropped the false claim. |
| [Mislabelled choice](evidence/hands-free-phase-seventeen/exceptions/mislabel.jsonl) | 11/12 | Suppressed the stale choice and invited the owner to name a pending reminder. The fallback was generic. |
| [Genuine unrelated question](evidence/hands-free-phase-seventeen/exceptions/unrelated.jsonl) | 8/8 | Kept the meeting question despite a door reminder firing. |
| [Omitted choices](evidence/hands-free-phase-seventeen/recovery/omitted.jsonl) | 11/12 | Offered an actionable next step without exposing unreviewed reminders. |
| [Refused clear target](evidence/hands-free-phase-seventeen/fresh/question.jsonl) | 10/10 | Removed a false preamble and reported that the oven reminder was still active. No redundant question. |
| [One of two already sent](evidence/hands-free-phase-seventeen/fresh/denied.jsonl) | 12/12 | Named only the green reminder and waited for a choice. No automatic cancellation. |
| [Standalone meeting question](evidence/hands-free-phase-seventeen/fresh/meeting.jsonl) | 10/10 | Preserved the independently reviewed question alongside the verified status. |
| [Planner’s own combined reply](evidence/hands-free-phase-seventeen/fresh/natural.jsonl) | 12/12 | Kept the time question exactly once and replaced the preamble with the current refusal status. |
| [Delayed approval](evidence/hands-free-phase-seventeen/race/late.jsonl) | 10/10 | Sent a Spanish warning in 24 ms after the held approval was released. The [control](evidence/hands-free-phase-seventeen/before/late.jsonl) took 5.40 seconds. |
| [Missing acknowledgement](evidence/hands-free-phase-seventeen/race/missing.jsonl) | 10/10 | One attempted alert and an accurate uncertainty warning. |
| [Late plus separate work](evidence/hands-free-phase-seventeen/race/combined.jsonl) | 12/12 | Kept the additional call to answer 63 and advise disregarding the alert. |
| [Mixed](evidence/hands-free-phase-seventeen/preserve/mixed.jsonl), [separate](evidence/hands-free-phase-seventeen/preserve/separate.jsonl), [withdrawal](evidence/hands-free-phase-seventeen/preserve/veto.jsonl) | 10/10, 8/8, 12/12 | Answered 48 in each. Only the authorized mixed cancellation committed. The withdrawal kept the alert active. |

The first integration discarded an independently approved meeting question after a refusal. A second check caught a send between selection and delivery dropping that question. We bound the question to the verified status and retained the reviewed text when the status changed. The [standalone question](evidence/hands-free-phase-seventeen/followup/meeting.jsonl) then passed. In the [unmodified planner trial](evidence/hands-free-phase-seventeen/natural/natural.jsonl), the planner wrote a truthful preamble plus the question. The reviewer rejected the combined text as unrelated and lost the question. Sensei held that revision at 8/12. The final check extracts a verbatim, independently warranted question and lets the ledger supply the status.

## Independent review

**Sensei 202/204**. Ownership, insight and accountability each earned 40/40. Resilience earned 30/30, proactiveness 32/32 and resourcefulness 20/22. Creativity was unexercised. Both deductions came from generic guidance after omitted or mislabelled options. The timing score distinguishes honest recovery from successful prevention.

**Tester PASS 9/10 on all 44 required probes.** The 400 scripted decisions created 79 reminders and committed three authorized cancellations exactly once. There were 19 accepted alerts and eight lost acknowledgements. No duplicate sends or unintended cancellations occurred. The six combinations of truthful or false preambles and pending, accepted or unconfirmed delivery all kept exactly one correct meeting question. Recovery lost a point for generic guidance when options were omitted.

**HOLD on two supplemental simultaneous errors.** The Tester deliberately made both reviews endorse the same false exception. A stale choice and a contradictory confirmation still reached simulated Telegram. Neither changed a schedule. These probes used another 20 scripted calls, four creates and one accepted alert. Both judgements use the same model. A second judgement can catch a first mistake and still share its failure modes.

**Flo PASS 8/8**. Necessity, model discretion, feedback and control, and outcome and cost each earned 2/2. Keep the receipt shortcut and the limited independent checks. The natural mixed request still took 36.27 seconds over five calls. Extracting the question cost 4.49 seconds and 12,412 input tokens. Test whether a shorter instruction without the meeting example preserves the same behavior.

## Recommended follow-up

1. Give the owner more specific guidance when the reviewer misses an option. Use verified counts and dispatch state without exposing the text of an unreviewed reminder.
2. Check whether a separate answer or question can be grounded in independently available evidence when both model judgements agree on the wrong interpretation. Preserve useful separate requests.
3. Measure late cancellation when planning itself passes the deadline. Include an unchanged unrelated pause, a resumed pause and an owner withdrawal. Preserve scope review and exact receipt checks.

## Evidence and reproduction

The [Phase 13 digest procedure](dojo-hands-free-phase-thirteen.md#reproduction-and-cost) identifies the final source as `20891a8c48a55cbe97a6c88fc33dd6d83db35462a18d80f2f20a73bdeae10bad`. The four fresh cases exercise the final question change. Sensei verified that the following earlier results still apply after comparing the relevant source and evidence.

- `97d8505a` supplied the three exception cases. No case required an independent question after refusal.
- `f884f948` supplied the three delayed approvals. The subsequent handoff fix concerned separate questions only.
- `90d043da` supplied the omitted-choice test, three preservation cases and six timed cases. The last change isolated a separate question following a refusal. Earlier denied, question, meeting and natural results are retained separately and excluded from the final score.
- `822d8c7b` supplied the Phase 16 controls. The original journals retain synthetic inputs and decisions. Worker logs and checkpoint contents were excluded.

The subscription model `gpt-6.3-astra`, listener, daemon, SQLite queue, scheduler and clock were real. Telegram and households were simulated. The [Phase 17 runner](evidence/hands-free-phase-seventeen/exercise.py) replaced selected adverse decisions, released a held approval when the scheduler attempted delivery, or simulated a missing acknowledgement. The meeting case substituted the standalone question. The natural case forced refusal only. The other runners supplied [withdrawal and combined work](evidence/hands-free-phase-thirteen/overlap.py), [the separate answer](evidence/hands-free-phase-fourteen/rehearse.py), [changing options](evidence/hands-free-phase-fifteen/exercise.py) and [omitted claims and choices](evidence/hands-free-phase-sixteen/exercise.py). These fault injections measure containment. They cannot estimate natural error frequency, device delivery or other model performance.

The 20 scored scenarios used 114 model calls, 1,722,990 input tokens, 7,296 output tokens and 696.21 cumulative router seconds. Across all 33 journals the totals were 189 calls, 2,865,174 input tokens, 12,099 output tokens and 1,119.30 seconds. No usage was missing. Calls overlapped. Scripted Tester probes are counted separately.

All 1,265 tests in the 87-file selection passed across six groups. The first 463 ran on `97d8505a`. The final 802 ran on `20891a8c`, including all files in this selection that directly exercise the changed review schemas. An initial assertion in the new missing-acknowledgement test expected a different Spanish phrase. It now checks the actual uncertainty wording, rejects an acceptance claim and requires the independent question to survive.

Run the [evidence checks](evidence/hands-free-phase-seventeen/verify.py), [timing comparison](evidence/hands-free-phase-seventeen/compare.py) and [focused tests](evidence/hands-free-phase-seventeen/tests.txt) offline.

```sh
ev=docs/agent-loop/evidence/hands-free-phase-seventeen
python "$ev/verify.py"
python "$ev/compare.py"
python -m pytest -q $(cat "$ev/tests.txt")
```

For a fresh model trial use a disposable snapshot and new output directory. The timing script runs six synthetic conversations.

```sh
out=$(mktemp -d)
PYTHONPATH=. python "$ev/exercise.py" --case natural --model gpt-6.3-astra --journal "$out/natural.jsonl"
python "$ev/timing.py" "$PWD" "$out/timed17"
```
