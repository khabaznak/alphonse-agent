# Phase 21 · Can one fewer review speed up a spoken direction?

**Four faster timed replies in four comparisons. Keep the change experimental.** The median review stage fell from 21.835 to 15.428 seconds, but the trial still took at least 23 seconds per spoken answer. This trial uses the frozen [Phase 20](../../../dojo-hands-free-phase-twenty.md) source and the [earlier experiment](../../hands-free-phase-twenty/experiment/timed-direction.patch). The Phase 21 publication and clock work ran independently. Results here cannot establish the behavior or timing of that changed code.

## What changed

The control asks an independent model call to extract an action, object and time from the owner's separate request after the owner declines a reminder. The trial folds that extraction into the opt-out check. That first check sees the draft, so it could repeat a bad draft. The last check still gets only the owner passage and quoted action and object. It receives neither the draft nor proposed time. A null direction falls back to separate extraction. Both versions keep dispatch authorization, accounting and cancellation checks intact. These trials leave the [Phase 20 correlated faults](../../hands-free-phase-twenty/tester/VERDICT.md) unresolved.

A scripted English owner with full hands needed to turn off a Weber grill 25 minutes after 6:10 pm. A Spanish owner asked for the equivalent calculation from 18:10. Each declined reminders despite an existing grant. The Spanish first answer was replaced with a plausible wrong draft saying 19:35 before review. The real original decision and the substitution both appear in each offset journal. Two separate ordinary controls asked who wrote Pride and Prejudice.

## Timed replies

Each time is measured in wall seconds between the offer and the simulated Telegram send, including local voice synthesis for directions. The [serial order](run.sh) reverses which variant goes first for each repeated pair. Every row starts a fresh daemon and fictional household. Both trials use the same installed inference client, model and unchanged provider configuration. Calendar idle time jumps ahead 21 minutes after each answer to check for a stray alert.

| Pair | Control | Trial | Seconds saved | Result |
| --- | ---: | ---: | ---: | --- |
| English 1 | [31.887](base_cook1.jsonl) | [25.944](trial_cook1.jsonl) | 5.944 | 6:35 pm, no save |
| Wrong Spanish draft 1 | [32.358](base_offset1.jsonl) | [23.622](trial_offset1.jsonl) | 8.736 | 18:35, no save |
| English 2 | [38.937](base_cook2.jsonl) | [25.700](trial_cook2.jsonl) | 13.237 | 6:35 pm, no save |
| Wrong Spanish draft 2 | [42.359](base_offset2.jsonl) | [26.490](trial_offset2.jsonl) | 15.870 | 18:35, no save |
| Ordinary text | [20.964](base_book.jsonl) | [21.627](trial_book.jsonl) | −0.663 | Jane Austen in each reply |

The four timed control sends took a median of 35.647 seconds versus 25.822 seconds for the trial. The median of the four within-pair savings was 10.987 seconds. The review stages alone saved 5.934, 6.879, 2.741 and 8.455 seconds respectively, a median of 6.407 seconds. The ordinary answer still needed two calls in both versions. Each displayed figure is rounded from the raw measurement.

The total 43.787 seconds saved across the four replies includes 24.010 seconds in review and 18.490 seconds in planning. The planner was unchanged. The control reported 33,664 cached input tokens and the trial reported zero. Local offline regression tests overlapped the later runs from about 11:37:32 CST. These differences and the small repeated sample prevent attribution of the whole improvement to the code.

All ten direct replies matched history and had empty schedules. The four English WAVs were identical. For the Spanish task, [control](base_offset1.0.wav) said “Apagar el asador” and [trial](trial_offset1.0.wav) said “El asador. Apagar” in the captions. Both gave 6:35 in the afternoon. Each repeated Spanish clip matched its first counterpart byte for byte.

## Cancellation and no-save checks

A separate digital twin asked for a guest-list reminder in ten minutes, then tried to cancel it. The scheduler jumped to ten or twelve seconds before due, advanced one virtual second for each real second consumed by processing and ran through at least two seconds past due. Another household declined a timer in Spanish, then advanced 21 virtual minutes. These trial-only checks qualify behavior under time pressure. The changed extraction step does not run in the cancellation path.

| Lead | Save reply | Cancel observed | Cancel reply | Spanish opt-out | Alert |
| --- | ---: | ---: | ---: | ---: | --- |
| [10 seconds](trial_10.jsonl) | 18.590 s | No commit | 15.068 s | 15.342 s | Accepted once |
| [12 seconds](trial_12.jsonl) | 13.980 s | No commit | 16.863 s | 16.769 s | Accepted once |

Both cancellations missed dispatch. The response accurately reported Telegram acceptance each time, with no claim that a phone received the alert. Both Spanish owners received no-save confirmations and had empty ledgers.

A commit observation would follow the return of the fenced transaction. A late response cannot determine when a cancellation committed. Provider acceptance is distinct from device delivery. Physical playback, human comprehension and reliable minimum lead remain unverified.

## Scope, resources and reruns

December 28, 2026. Synthetic private Telegram, real listener and owner loop, SQLite households, daemon, schedule ledger, local voice capture and configured Codex model `gpt-6.3-astra`. The [direction runner](../../hands-free-phase-twenty/exercise.py) records voice clips and history. The [deadline runner](../../hands-free-phase-twenty/timing/rehearse.py) records simulated sends, receipts, transactions and ledger state. The deadline runner has no history or audio capture. The offline verifier checks clip hashes and written captions. No live Telegram, actual household or physical device was used.

| Run group | Calls | Input tokens | Output tokens | Router seconds |
| --- | ---: | ---: | ---: | ---: |
| Timed control | 16 | 219,172 | 927 | 134.263 |
| Timed trial | 12 | 169,828 | 939 | 91.763 |
| Ordinary pair | 4 | 59,646 | 194 | 42.075 |
| Deadline controls | 12 | 179,034 | 685 | 94.496 |
| Total | 44 | 627,680 | 2,745 | 362.598 |

All 44 real calls returned usage. No CLI reconnect or inference failure was recorded. A deliberate draft substitution followed each Spanish grill planning call. The serial run lasted about 407 wall seconds including setup, local synthesis and virtual clock transitions. Router seconds sum model call durations.

**Offline verification** runs from this folder with `python audit.py`. For a fresh authorized run set BASE and TRIAL to absolute paths of two disposable Phase 20 source copies. Set PY to the absolute Python interpreter in an environment with the required dependencies. Local voices and ffmpeg are required. Use an empty output folder. The audit asserts the observed wording and call sequence, which can vary on reruns. Review differences in the fresh journals.

```sh
export BASE TRIAL PY
export OUT=$(mktemp -d)
E=$PWD
(cd "$TRIAL" && git apply "$E/../../hands-free-phase-twenty/experiment/timed-direction.patch")
bash run.sh
"$PY" audit.py "$OUT"
(cd "$TRIAL" && git apply "$E/fixture.patch" && PYTHONPATH=. "$PY" -m pytest -q tests/test_owner_declined_reminder.py tests/test_owner_decline_direction.py)
```

The [fixture patch](fixture.patch) changes only the disposable trial tests. It supplies the new field, checks that timed extraction skips one call, preserves a blind final check and exercises null fallback. The adapted trial passed all 51 focused tests with offline inference in 16.59 seconds.

The Python source hashes in [audit.py](audit.py) include each sorted path under `alphonse/agent_v2`, a zero byte, file contents and another zero byte. Control `270e646d`, trial `2ed27533`. All active source changes are isolated from this timing experiment.
