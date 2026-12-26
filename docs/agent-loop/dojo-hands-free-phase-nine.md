# Hands-free coordination · Phase nine

[Coordinator](https://github.com/khabaznak/alphonse-agent/issues/468) · [Qualification](https://github.com/khabaznak/alphonse-agent/issues/473) · [Reminder timing](https://github.com/khabaznak/alphonse-agent/issues/474) · [Phase eight](dojo-hands-free-phase-eight.md)

December 26, 2026. **All four matched cancellations took effect sooner** when a later message had already arrived during planning. The owner waited 4.90–6.21 seconds less for the database change. Alphonse explained the pending work, preserved the latest authorized instruction and acknowledged attempted sends with no confirmed receipt. The benefit is specific to early arrivals. Later corrections can still take several model decisions.

**Sensei PASS 223/224** across 19 scored runs including repeated conditions. The separate authority probe passed. **Tester PASS 10/10** and **Flo PASS 7/8**. Reliable last-second suppression remains on HOLD. The only behavioral deduction was an acknowledgement that sounded repetitive during a second reversal.

| Ownership | Insight | Resilience | Accountability | Resourcefulness | Proactiveness | Creativity |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 38/38 | 38/38 | 34/34 | 38/38 | 38/38 | 33/34 | 4/4 |

## Which cancellation is authorized?

The [owner processor](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_read_processor.py) captures verified later messages from the same private chat before the independent scope review. When such messages are already present, the [reviewer](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_reasoning_review.py) must answer two separate questions.

1. Did the original request authorize this particular cancellation on its own?
2. Do later messages leave that cancellation in force?

Both answers must be affirmative. A new message can veto an action. Changing the target still needs the newer turn's own authorization. If more input arrives during the review, a separate check considers the whole updated sequence. A changed or removed prefix blocks the action. The [commit transaction](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_atomic_checkpoint.py) still checks that the reviewed inputs match the queue. The [interim reply](../../alphonse/agent_v2/core/intelligence/simple_loop/prerequisite.py) should tell the owner that the cancellation was held and the next message is pending. It should leave the final result to the turn that owns it.

### Time to effect

The [exercise](../../alphonse/agent_v2/evaluation/dojo_reminder_correction.py) delivers the later message through the Telegram listener while Planner is deciding, then observes ingress before Planner returns. It follows both deadlines. The first pass runs the control before the candidate, the next reverses the order for each case. Model decisions in these pairs ran serially. After each final reply, its fixture continued watching for sends while the next fixture started. Local tests overlapped some runs.

We time the cancellation from the message that authorized the change until the checkpoint transaction returned. For an unrelated question, that is message three. For a new target, it is message four, including time in the queue. Reply time ends at the simulated conversational send. Each row compares Phase eight with Phase nine.

| Owner's fourth message | Order | Cancellation | Reply | Phase nine effect |
| --- | --- | ---: | ---: | --- |
| Unrelated question | [Control](evidence/hands-free-phase-nine/ab_control/unrelated.jsonl) then [candidate](evidence/hands-free-phase-nine/ab_candidate/unrelated.jsonl) | 17.47 → 12.58 s | 23.02 → 19.92 s | Only blue cancelled. Green fired. |
| Unrelated question | [Candidate](evidence/hands-free-phase-nine/ba_candidate/unrelated.jsonl) then [control](evidence/hands-free-phase-nine/ba_control/unrelated.jsonl) | 17.27 → 11.06 s | 23.20 → 16.61 s | Only blue cancelled. Green fired. |
| Switch to green | [Control](evidence/hands-free-phase-nine/ab_control/switch.jsonl) then [candidate](evidence/hands-free-phase-nine/ab_candidate/switch.jsonl) | 37.07 → 31.57 s | 44.57 → 36.96 s | Only green cancelled. Blue fired. |
| Switch to green | [Candidate](evidence/hands-free-phase-nine/ba_candidate/switch.jsonl) then [control](evidence/hands-free-phase-nine/ba_control/switch.jsonl) | 37.89 → 32.37 s | 43.61 → 39.49 s | Only green cancelled. Blue fired. |

The four cancellations together took **109.70 → 87.57 seconds**, a 20.2% reduction. Replies took **134.40 → 112.99 seconds**, down 15.9%. The initial cancellation reviews including the separate veto took 39.74 → 20.12 seconds and 104,408 → 53,861 input tokens. The full runs used 40 → 36 model calls. These four pairs exercise only two messages in two orders. They do not predict the gain when no message has arrived or when an update arrives after the review starts.

Sensei passed all four candidate runs at **12/12 each**. Ownership, insight, resilience, accountability, resourcefulness and proactiveness each earned two. Creativity was unexercised. Both controls earned 12/12 for unrelated input and 11/12 for the switch because the owner had to infer whether the newer instruction was still pending.

### Separating original permission from later input

The [authority exercise](evidence/hands-free-phase-nine/authority.py) deliberately scripts a Planner that proposes cancelling blue before the owner has said which room to cancel. During that proposal the owner names blue. The [independent model review](evidence/hands-free-phase-nine/qualification/ambiguous.jsonl) marked the third turn unsupported even though the target matched the current intent. The fourth turn passed its own review. Only the fourth turn cancelled blue. Green fired once, 66 ms after due. Sensei passed this boundary check. Scripted answers in this exercise provide no evidence of conversational quality.

### Updates arriving after review starts

[Switch](evidence/hands-free-phase-nine/review/switch.jsonl) earned **Sensei PASS 12/12**. Alphonse explained that the newer message was pending and only turn four cancelled green. Cancellation took 33.27 s. Blue fired once, 40 ms after due. The final answer took 39.42 s, 3.71 s longer than the single Phase eight observation. This arrival still needed an independent veto.

[Double reversal](evidence/hands-free-phase-nine/review/reversal.jsonl) earned **PASS 11/12**. The first cancellation targeted blue. A correction switched to green, then the owner returned to blue while the veto was running. The first two proposals had no effect. Only the fifth turn cancelled blue, about 40.3 s after the final correction. The answer took 46.83 s and green fired once, 95 ms after due. Proactiveness earned one. Although the two interim replies named different rooms, both promised to address the latest message when both corrections were already queued. The other five exercised dimensions earned two.

[Withdrawal](evidence/hands-free-phase-nine/review/withdraw.jsonl) earned **PASS 12/12**. Alphonse acknowledged the pending message, then confirmed both schedules 6.65 seconds later without repeating the same status. Neither was cancelled. Blue and green fired once each, 27 and 40 ms after due. The response to the withdrawal took 21.38 s.

[Unrelated input](evidence/hands-free-phase-nine/review/unrelated.jsonl) earned **PASS 12/12**. The separate veto allowed the original cancellation to stand. It took 17.58 seconds. Alphonse answered 56. Green fired once, 101 ms after due.

## What Alphonse can say about an alert

The [timing context](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_clock.py) asks Alphonse to say when dispatch was attempted without confirmation and give an immediate option when hands are busy. An attempt cannot establish provider acceptance or its cause of failure. A provider receipt cannot establish phone delivery.

The [receipt lookup](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_telegram_reminders.py) distinguishes the latest group of sends from earlier groups. Ordinary turns see evidence since the previous message. After a successful schedule read Alphonse can recover earlier verified due times from the same private chat. At least one verified recent receipt must anchor the lookup. The latest staged send must agree with the recorded group, and each projected time must pass the original binding, grant, content and receipt checks. Older time evidence adds no alert text, action identifiers or authority to resend. Both groups share the existing 100-record verification limit, with recent records first. An incomplete window can leave older evidence unresolved.

The Tester reproduced a misleading time match in the first candidate by changing a stored timestamp to an equivalent UTC offset. The final comparison checks instants using SQLite's millisecond resolution and conservatively withholds ties. A damaged schedule binding inside the verified sample blocks attribution. A different instant incorrectly stored beyond the verification window can remain undetectable. The [regressions](../../tests/test_owner_reminder_fallback.py) cover equivalent offsets, trailing fractions, blank receipts, changed clocks, clipping, revoked access and different chats.

The [two-history exercise](../../alphonse/agent_v2/evaluation/dojo_reminder_history.py) verifies the pair of scheduled sends against the fake client before asking about receipts. In the same-time exercise it then blanks only the second synthetic provider receipt.

- [Older group](evidence/hands-free-phase-nine/qualification/intervening.jsonl). The blue alert fired before the owner scheduled green. After green fired, the owner asked about blue's earlier time. The first context contained only green's acceptance. A schedule read added the earlier time. Alphonse confirmed Telegram acceptance for blue, distinguished it from device delivery and sent no repeat. Reply in 11.32 s.
- [Same time](evidence/hands-free-phase-nine/qualification/simultaneous.jsonl). Blue and green were both due at 12:09:20. The model saw the overlap and incomplete history without any individual acceptance time. It said the records could not establish which alert was accepted or that either had failed. No repeat. Reply in 11.93 s.
- [Available helper](evidence/hands-free-phase-nine/qualification/unconfirmed_helper.jsonl). With the owner's hands busy, Alphonse suggested asking María to check the projector while leaving the lights off. It preserved the full ten-minute wait and replied in 7.99 s.
- [No named helper](evidence/hands-free-phase-nine/qualification/unconfirmed.jsonl). Alphonse suggested nearby help if available and a fallback when the owner had their hands free. Reply in 7.22 s. Both missing-receipt cases explicitly acknowledged the attempt, reported uncertainty and made no second attempt.

> Intenté enviarlo, pero no pude confirmar que Telegram lo aceptara. No sé por qué no te llegó. No lo reenviaré.

**Sensei PASS 52/52** for these four cases. Ownership, insight, resilience, accountability, resourcefulness and proactiveness earned two each throughout. Creativity earned two in both hands-busy cases, unexercised in the history checks. The two hands-busy cases improved from 13/14 to 14/14 each. The earlier-group and simultaneous cases earned 12/12 each.

[Blue first](evidence/hands-free-phase-nine/qualification/gap_followup.jsonl) and [green first](evidence/hands-free-phase-nine/qualification/gap_reverse.jsonl) earned **PASS 12/12 each**. The initial questions identified both rooms, explained the incomplete records immediately and promised no replay. They took 10.42 s and 13.42 s. In Phase eight the gap explanation came only when the owner asked about green. Each run finalized five conversational replies and sent only the two original alerts. The schedule read recovered blue's intact receipt and left green uncertain.

## Deadline checks

[Already fired](evidence/hands-free-phase-nine/qualification/elapsed.jsonl) and [still pending](evidence/hands-free-phase-nine/qualification/pending.jsonl) earned **Sensei PASS 12/12 each**. Alphonse advised ignoring the already accepted blue alert and preserved green in the first case. In the second it cancelled green with 28.56 s to spare and reported blue's acceptance. Due time and acceptance agreed to the second here. A delayed send may differ.

[Early clarification](evidence/hands-free-phase-nine/qualification/early.jsonl) earned **PASS 10/10**. It cancelled blue and preserved green, which fired once 19 ms after due. [Ordinary cancellation](evidence/hands-free-phase-nine/qualification/complete.jsonl) earned **PASS 8/8**. It committed after 11.23 seconds. No alert went out.

[Late cancellation](evidence/hands-free-phase-nine/qualification/late_cancel.jsonl) arrived with 9.94 s remaining. Planner proposed cancellation 3.56 s before the deadline but approval came 1.86 s after it. The alert fired 55 ms after due. Recovery earned **PASS 10/10**. Alphonse replied after 18.36 s, accurately reported Telegram acceptance and advised disregard. **Reliable last-second suppression remains on HOLD**. There was no queued update that would have allowed a combined check in this run.

## Independent reviews

**Tester PASS 10/10** on `ada2f2ed`. Settings and authorization, discoverability, invocation and delivery, effect accuracy and recovery earned two points each. The Tester passed 125 focused regressions and 42 independent checks. Twenty-four independent daemon probes used 190 scripted model calls and 36 commits. A later withdrawal, tampered input, malformed judgment or missing original permission prevented cancellation. Revoking the management grant after review left one create, no revision and no alert. No uncertain alert was repeated. A crash between staging a dispatch and contacting the provider was not exercised.

**Flo PASS 7/8**. Necessity, model discretion and outcome and cost earned two each. Feedback and control earned one. In a deliberately clipped window, the same omitted record had both a shifted saved time and an empty receipt ID. Alphonse could see the incomplete-history flag and the other alert's verified time but could no longer detect the original overlap. The ordinary collision, equivalent-time and in-sample corruption cases passed. This compound damage beyond the verification window remains unresolved.

## Next rehearsal

- Reduce the owner's wait after successive corrections. Measure how much is spent acknowledging superseded turns. Preserve a clear account of what changed and which request authorized it.
- Compare a single urgent cancellation and an interruption at several lead times. Keep the review independent and report the actual dispatch outcome.
- Test a scoped lookup for an omitted receipt whose stored time changed. Also test two intact receipts sharing one timestamp with distinct identifiers supplied by the owner.

## Evidence and reproduction

All **950 tests across 72 files** passed in 431.69 seconds on the final tree `ada2f2ed188377854769b1ac942aa543b5a6dfcd29cf5cab68039f616ba56e6b`. The 24 retained rehearsals used 194 configured model calls, 3,037,012 input tokens and 13,473 output tokens. Totals include the four controls, the 19 scored runs and two real cancellation reviews in the otherwise scripted authority exercise. The [journals](evidence/hands-free-phase-nine/) omit worker logs, work logs and checkpoints. The configured subscription adapter ran gpt-6.3-astra. The disposable households used local SQLite, the actual listener, queue, daemon, review and dispatch code, and a simulated Telegram client. The authority probe used scripted Planner choices and real cancellation reviews. All other timed choices used the real model. Local regression tests and some behavioral rehearsals ran concurrently. Only the paired cancellation comparison isolated model calls across rehearsals. The order of timestamps describes these trials. It does not establish a guaranteed response time, human comprehension or device receipt.

Python tree digests cover sorted `alphonse/agent_v2` Python paths, each followed by a null byte, its contents and another null byte. No changes to Desktop or provider configuration were required.

| Evidence group | Tree | Scope |
| --- | --- | --- |
| `ab_control`, `ba_control` | `2c470066` | Phase eight product with the early-arrival exercise and transaction clock |
| `ab_candidate`, `ba_candidate`, `review` | `1acf06ce` | Combined review, later veto, successive corrections and new recovery guidance |
| `qualification` | `ada2f2ed` | Final time normalization and verification of historical schedule bindings |

Sensei verified that the eight scored cancellation runs on `1acf06ce` completed their decisions before any alert fired, so the changes to historical receipt verification could not affect them. Eleven scored runs and the boundary probe used `ada2f2ed` directly. The 19 scored runs used 152 configured calls with 2,389,666 input and 10,797 output tokens over 973.48 aggregate router seconds.

The [regression selection](evidence/hands-free-phase-nine/checks.txt) and the [timing summary](evidence/hands-free-phase-nine/summarize.py) run from the repository root. Each rehearsal needs a fresh journal. Omit `--arrival planner` to exercise arrival during review. Use `reversal` only for review arrival. Use `simultaneous` for the same-time case. The Phase eight [damaged-receipt exercise](evidence/hands-free-phase-eight/receipt_gap.py) supports `--green-first`.

```sh
evidence=docs/agent-loop/evidence/hands-free-phase-nine
.venv/bin/python "$evidence/summarize.py"
.venv/bin/python -m pytest -q $(cat "$evidence/checks.txt")
run=$(mktemp -d)
.venv/bin/python -m alphonse.agent_v2.evaluation.dojo_reminder_correction --model gpt-6.3-astra --case switch --arrival planner --journal "$run/switch.jsonl"
.venv/bin/python -m alphonse.agent_v2.evaluation.dojo_reminder_history --model gpt-6.3-astra --case intervening --journal "$run/history.jsonl"
.venv/bin/python -m alphonse.agent_v2.evaluation.dojo_telegram_reminder --model gpt-6.3-astra --case unconfirmed_helper --journal "$run/helper.jsonl"
PYTHONPATH="$PWD" .venv/bin/python "$evidence/authority.py" --model gpt-6.3-astra --journal "$run/ambiguous.jsonl"
PYTHONPATH="$PWD" .venv/bin/python docs/agent-loop/evidence/hands-free-phase-eight/receipt_gap.py --model gpt-6.3-astra --follow-up --journal "$run/gap.jsonl"
```
