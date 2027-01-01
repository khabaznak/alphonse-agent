# Independent Tester assessment for Phase 23

**HOLD, 7/10** on `1c6a8379a51ecfdfbe6806681c4805b52ddf510d0319eee6cd22f21b384d86a2`. Settings and authorization 2, discovery 2, invocation and delivery 2, effect accuracy 0, recovery 1.

## Independent tests

The 26 independent cases used disposable private Telegram households, Settings IPC, the worker, simulated Telegram, virtual schedule advances and scripted inference. Eighteen passed. The 99 scripted decisions produced 29 owner replies and four alert attempts. Every reply matched the recorded history and provider message ID. The six creates resulted in two withdrawn schedules, three confirmed provider acceptances and one unconfirmed send. All destinations were correct. No device delivery, physical operation, real model, household data, hosted provider, audio or installed app was used by this reviewer.

- **Grant lifecycle PASS 5/5.** A new permission from Settings appeared in the planner context. Delegated creation used that permission, including on a later turn. Denial prevented a new commitment. Withdrawal cancelled the pending item and blocked reuse. An unacknowledged send remained uncertain through later virtual time advances and was never duplicated.
- **Time checks HOLD 9/11.** Verified before and after, offsets into the previous and following days, elapsed timing, normalization recovery and handling of a corrected start. The owner asked to switch the oven off twenty minutes before 23:55. With both readers incorrectly saying after while both quoted the original Spanish connective “antes”, the correct independent 23:35 check prevented a wrong answer. A missing check or an equally wrong check allowed 00:15 the next day. Incorrect direction can therefore survive even when the original relation is quoted.
- **Mixed answers HOLD 4/10.** Buenos Aires, a 180-minute calculation and a quoted translation survived a misleading draft. A complete false claim from the independent writer in response to an isolated geography question was withheld. However, the same claim reached chat on a pure opt-out and when the original prompt including the opt-out was supplied to the writer. Both writers also produced “Recordatorio Guardado.” in a geography case, and it appeared beside the contradictory no-save receipt. No schedule was created. In three other trials a useful answer was lost when the author had a middle initial, a city was embedded in a sentence, or a temperature included its unit.

The synthetic faults deliberately make several readers wrong simultaneously. They measure the effect of errors, not how frequently they occur. The independent writer received only an exact passage from the request in all ten mixed cases. A passage can still include the entire request.

## Reproduction

Run `sh review.sh ABSOLUTE_PYTHON ABSOLUTE_SOURCE ABSOLUTE_PANEL NEW_OUTPUT` after the Phase 23 panel has extracted its harness. The independent cases reuse the original listener and ledger instrumentation. Their scripted readers bypass the panel's prewritten language annotations. The script retains expected failures. Run `audit.py` with the panel root, final digest, Phase 22 run.json and the group names or absolute output folders to check actual dispatch and receipts.

## Independent check of the coordinator panel

I checked all 315 cases in the five final coordinator groups. Every observed owner reply matched history in order, every accepted alert matched its receipt, and every unconfirmed alert matched its pending record. Each independent writer received only an exact passage in the request. Four long-output checks preserved all ten or seventy labels in order.

The 256 standard exercises matched Phase 22 on all owner requests, reminder operations, final states and alert texts. There were 487 owner replies, 48 accepted alerts, and 16 alerts without acknowledgement. The exact-wording assertions passed 255/256. I independently pass the remaining case, meeting_shared, on meaning. The owner requested a team huddle. After refusing the unverified cancellation the assistant asked “What time should the team huddle start?” The original test requires “What time should the meeting start?” Both reminders remained active. Keep this failed wording assertion visible.

The ordinary 16-case panel, 22 time controls and five grant exercises passed. Under deliberate corruption of the new independent writer only two of sixteen assertions passed. Those two verified containment but lost the secondary answer. Six outputs carried a false effect, two gave a generic failure, and eight withheld the separate answer while stating no save. The stress panel did not cause any unauthorized commitment.
