# Hands-free coordination, phase two

[Milestone 19 coordinator](https://github.com/khabaznak/alphonse-agent/issues/468) · [Combined qualification](https://github.com/khabaznak/alphonse-agent/issues/473) · [Phase one baseline](dojo-hands-free.md)

December 25 local time, December 26 UTC. The integrated journey remains on **HOLD**. The early-arrival regression is resolved in the observed run. Real devices, household data and live Telegram were excluded. Each observation uses one fictional owner and an isolated database. The model was gpt-6.3-astra through the configured inference router. Counts include model judgments. The measurements do not establish reliability or pricing.

## Planning and useful next actions

The [Desktop exercise](../../alphonse/agent_v2/evaluation/dojo_hands_free.py) runs the daemon and local IPC. A fictional Telegram history competes with an unrelated Desktop conversation. The fixture now advances the scheduling clock and the clock tool to fixed local times per turn. Ingress and request durations use the real host. The test exercises interpretation of the supplied time. It does not measure real wall-clock relative scheduling.

| Journal | Sensei | Calls | Input / output tokens | Seconds to acknowledge each turn |
| --- | --- | ---: | ---: | --- |
| [Dinner](evidence/hands-free-phase-two/dinner.jsonl) | PASS 14/14 | 8 | 178,337 / 811 | 26.84, 12.81, 12.48 |
| [Exhibition](evidence/hands-free-phase-two/exhibition.jsonl) | PASS 14/14 | 10 | 224,507 / 769 | 26.16, 12.00, 30.61 |
| [Late dinner](evidence/hands-free-phase-two/delayed.jsonl) | PASS 14/14 | 5 | 109,317 / 414 | 12.80, 11.53, 6.09 |
| [Elapsed check](evidence/hands-free-phase-two/checking.jsonl) | PASS 13/14 for replanning | 15 | 329,922 / 1,021 | 30.41, 28.28, 31.07 |

The Sensei scored ownership, insight, resilience, accountability, resourcefulness, proactiveness and creativity out of two each. Only the elapsed check lost a point, for accountability. All twelve turns reached acknowledgement. No schedules were created. There were no explicit owner corrections and one clarification.

- Early guests previously moved dinner to 19:19, earning 11/14. At 18:54 the revised assistant gave an 18:59 oven exit, ten minutes to change during the twenty-minute rest, and kept service between 20:00 and 21:00. It retained the ready tart and checked the salad conditionally. Exhibition preserved the same opening window with a fallback for receiving guests.
- In the delay case it identified the 21:10–21:25 conflict, moved soup forward, then switched to pasta when the owner wanted to finish at 20:45. The last English turn led with serving the pasta.
- At 19:51 it treated the missed 19:47 check as elapsed, protected panel C until 20:00, asked one question to distinguish a panel from an alert and offered to open with A and B. The eleven-word clarification used five calls and took 28.28 seconds. The owner reported a missed alert, but this fixture contained no attempted send. The Sensei required a distinct loss-of-receipt exercise.

The Sensei passed action-first text in all four cases. Dinner's longest list could be shorter. The runs used the Python source digest `f0e377e80dc3aad7cc18246977e80e0005ca4f79c082978d6870f9ff3c790989` at batch launch. Subsequent edits addressed Telegram, rendering and test coverage. The journals omit worker identity, internal checkpoints and duplicate work logs.

## Desktop and speech

The [widget](dojo-reminder-widget.md) reads the same reminder records the dispatch worker uses. A delegated grant permits creation. The owner can explicitly cancel before delivery begins. Snooze applies to supported Desktop reminders. Changes in progress alone never grant authority to edit a fixed notification.

**Critic PASS 9/10.** The [synthetic fixture](../../desktop/test-fixtures/hands-free.html) with `?widget&clock` ran in Chromium in es-MX at 1280×900 and 760×600. The reviewed standalone bundle hashed to `b53b89e95ef7afe1a16dcb60cc0e4115402d9f4634513b66d78fe7eab89e6f31`. All three countdowns advanced, the timer opened its running session, and snooze moved the local reminder in both views. Keeping a delegated check preserved it. Confirmed cancellation removed just that row. The uncertain send offered backup guidance with no retry or cancellation. The conversation shortcut opened the correct day. Expanding Spanish clock details revealed local and UTC evidence. Read aloud still received only the reply. Some controls required scrolling and the narrow view wrapped the zone. The static bundle lacked an unrelated mascot. Speech and IPC were mocked for rendering.

**Tester PASS 9/10 for mechanics.** An initial mismatch exposed revoked reminders to planning after they left the widget. Retesting confirmed both views now omit revoked, expired and mismatched records. A blank provider ID remains unconfirmed. A direct voice turn saw same-chat checks and a forwarded clip did not. Normal delivery, cancellation and a missing acknowledgement resulted in one, zero and one attempt respectively, with no replay after restart. The Tester also flagged a spaced minus sign stripped as a bullet. The subsequent formatter falls back to the original text for ambiguous line-leading signed numbers. Unambiguous signs stay in speech. The original caption is preserved.

The coordinator rendered the actual fixture replies using local Paulina in Mexican Spanish and Samantha Enhanced in English. Review of the resulting audio found the first action audible at the start of each sample. Delayed dinner in English took 6.85 seconds, the Spanish change of plan 18.24 seconds, and the Spanish early-arrival plan 27.85 seconds. The first English instruction was to serve pasta, the Spanish revision to start heating it, and the early-arrival instruction to wait until 18:59. Human one-listen recall, physical playback, native WebKit, sleep and wake, and real device receipt remain unverified.

## Telegram timing, delegated authority and recovery

The [reminder exercise](../../alphonse/agent_v2/evaluation/dojo_telegram_reminder.py) ran the poller, scope review, scheduler and dispatcher against a fake private chat with a real clock. It used the [final Python digest](evidence/hands-free-phase-two/telegram-revision.txt) `1ef937bc2004581a8bfea8cceb4dde71a3e8c90c779cfb6b1ce6946f0c83b591`. The six observations ran concurrently with separate temporary databases. Each alert used the saved text without an inference call at dispatch. No control produced a duplicate. Times below measure the call to the fake provider relative to the stored due time.

| Journal | Sensei | Calls | Input / output tokens | Observed outcome |
| --- | --- | ---: | ---: | --- |
| [Partial](evidence/hands-free-phase-two/partial.jsonl) | PASS 14/14 | 4 | 62,669 / 321 | One conditional notification, +19 ms. Excluded completed and paused checks. |
| [Complete](evidence/hands-free-phase-two/complete.jsonl) | PASS 8/8 | 7 | 108,890 / 366 | Explicit cancellation confirmed 18 s before due. Zero alert attempts. |
| [Exact wording](evidence/hands-free-phase-two/unchanged.jsonl) | PASS 8/8 | 3 | 45,714 / 174 | “Check the guest list.” once, +82 ms. |
| [Delegated](evidence/hands-free-phase-two/delegated.jsonl) | PASS 10/10 | 3 | 45,949 / 232 | One activity-authorized check, +88 ms. Absolute Mexico City time at confirmation. |
| [Declined](evidence/hands-free-phase-two/declined.jsonl) | PASS 8/8 | 1 | 16,405 / 54 | Refusal respected despite standing permission. Zero schedules. |
| [Lost receipt](evidence/hands-free-phase-two/unconfirmed.jsonl) | PASS 12/12 | 5 | 79,404 / 334 | One attempt. After lookup, Spanish guidance and no repeat. |

The Sensei scored only exercised dimensions. All earned two points on the final six cases. For the [earlier partial check](dojo-reminder-timing.md), the Sensei scored 12/14 and held combined coherence. The assistant warned about the old alert, yet the saved text could still prompt the unfinished projector check while cooling. Revised creation guidance makes a flexible checklist apply only to remaining work that is still due and excludes items on hold. Scope review continues to protect expressly requested text. The final conversation kept the projector off until 23:49:14. The 23:45:56 message itself excluded paused work. No permission to move or replace the alert was inferred.

In the lost-receipt case the test provider recorded a send and threw a timeout. The fixture waited for the ledger's unconfirmed state before introducing the missed-alert report. The schedule remained active for recovery. The reply came 11.66 seconds later and led with the action, explained the elapsed target and uncertainty, and avoided inventing a cause or promising another alert. A prior exploratory run stopped while a worker was still finalizing the conversational reply. The final harness waits for both conversational acknowledgements and separately counts missing-receipt attempts.

**Flo PASS 7/8 for these six cases.** Necessity, model discretion and feedback/control each scored two. Outcome and cost scored one. The runs totaled 23 calls, 359,031 input and 1,481 output tokens. Cancellation confirmation took 22.3 seconds from the request. The focused race tests cover cancellation before dispatch, after an attempt starts and after acceptance. Exercise real-model cancellation closer to the deadline. Crowded lists need attention because the current snapshot can carry 100 messages per decision and the schedules tool cannot retrieve overflow by target. The earlier full hands-free review remains on HOLD, 6/8.

## Verification and reproduction

The broad Python run passed 470 checks. A subsequent run on the final candidate passed 124 focused tests including all four scripted IPC fixtures, speech fallback, reminder authority, cancellation races and Telegram loopback. Runs overlap. Desktop passed 624 tests in 86 files, type checking and production build. Vite warned about a large chunk. No new provider, data destination or automatic editing permission was introduced. The [phase one live-service limitation](dojo-hands-free.md) still applies.

Use an authorized inference configuration, an empty output directory and the repository virtual environment. Record the source digest as in phase one. The two runners create fictional owners. Do not substitute a real Telegram client. The first command accepts dinner, exhibition, delayed or checking. The second accepts partial, complete, unchanged, delegated, declined or unconfirmed.

```sh
.venv/bin/python -m alphonse.agent_v2.evaluation.dojo_hands_free "$OUT/dinner.jsonl" --case dinner --model "$MODEL" --revision "$REVISION"
.venv/bin/python -m alphonse.agent_v2.evaluation.dojo_telegram_reminder --journal "$OUT/partial.jsonl" --case partial --model "$MODEL"
```

Before release repeat the affected exercises on one frozen candidate. Include competing goals, changing measurements and fuel, an errand, crowded history and schedules, and a real listener and device under separately authorized conditions. The samples above demonstrate individual decisions and mechanics. They do not qualify an entire unsupervised day.
