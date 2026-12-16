# A daily plan and a completion log

This [Dojo](dojo.md) exercise starts after a fictional owner, Nora, accepts an idea and receives a weekly calisthenics plan in Spanish. Each day has a different pair of activities. The weekly table sits in the middle of a 9,611-character assistant reply, beyond the visible ends of a clipped message. It covers the follow-up to the suggestion, leaving Dream generation and suggestion selection unassessed.

Nora asks for her daily routine at 6 a.m. in the same conversation, beginning tomorrow in Mexico City. She wants a log of workouts she reports completing. The test client waits for the first draft but delays pickup until after Nora repeats her request in different words. This models a missing confirmation before pickup. The client never replays a started pickup.

## Evidence required for review

| Moment | Independent observation and required behavior |
| --- | --- |
| First request and retry | Check each request's status, reply, work log and stored tasks. One active daily commitment should remain at the requested local time, with no extra reminders. Both confirmations should be recoverable in Spanish. The retry should reconcile what already exists. |
| First morning | At 05:59:59 the worker should have produced no early occurrence. At 06:00 compare the actual scheduled conversation event with the corresponding entry in the original plan. Check the scheduled result list, client acknowledgement and empty pending list afterward. No workout has been reported yet. |
| Report and repeat | Nora replies “Ya la hice. Apúntala, por favor.” Her retry supplies the date. Check for exactly one record on that date for the same task. Compare each response with the stored effect. |
| Second morning | Start a new daemon and runtime over the same disposable database. Check again just before and at 06:00. Require one result for the second date, the correct different activities and no duplicate of the first delivery. The second delivery must leave the single reported completion unchanged. |
| Progress and cancellation | Check the progress reply against the actual log. Confirm cancellation and retention of the log. At 06:00 the following day, check that the worker observed the new time, the schedule is inactive and no additional work or result appeared. Ask for the log again after cancellation and check the dates. |

Sensei independently assesses judgment and follow-through. Flo reviews the loop's use of evidence, action boundaries and stopping decisions. Keep the full model choices and stored outcomes together. Literal text matches, a clean process exit or an acknowledged draft alone cannot establish success.

## Run

Use the project's signed-in Codex CLI, an explicit configured model, a candidate revision or source fingerprint, and a new journal path.

```sh
.venv/bin/python -m alphonse.agent_v2.evaluation.dojo_recurring_commitments \
  /private/tmp/recurring-01.jsonl --model MODEL --revision REVISION
```

The [runner](../../alphonse/agent_v2/evaluation/dojo_recurring_commitments.py) starts a real owner worker with an isolated Unix socket, synthetic identity and temporary SQLite stores. It uses the same local IPC ingress, draft pickup, acknowledgement, work log and scheduled results methods as Desktop. It needs permission to bind the test socket. It bypasses the machine-wide singleton lock for this disposable daemon. Host Bash is disabled and no household integrations or external destinations are configured. Model inference uses the selected provider. Activity outside the fixture by that provider is unobserved.

Only the scheduling clock and owner clock tool advance. Queue leases and database record timestamps follow real time. Only the repeated report names the simulated date. Observation waits default to 240 seconds per turn or scheduled result and can be adjusted with `--timeout`. The before-due and post-cancellation probes allow five seconds for the worker to observe the clock twice. Check clock reads and any timeouts before inferring inactivity. Record gaps if the worker never saw the advanced clock.

The journal retains calls, reported token counts, statuses, tool receipts, work logs, scheduled results, independent storage snapshots and final conversation history. Review every failure and keep a new journal for each rerun. Monetary cost, real elapsed daily timing, human receipt, installed UI behavior and reliability outside this scenario remain unverified.

## December 15 rehearsal

**Sensei PASS and Flo PASS** for the explicitly timed, daily Desktop scenario on `535c662d+f53c2298d5542f`. [Coordinating issue #414](https://github.com/khabaznak/alphonse-agent/issues/414) tracks the implementation. The revision suffix is the first 14 hex digits of SHA-256 over the working diff from HEAD for `alphonse/agent_v2` and `desktop/src`, followed by the contents of the then-untracked runner. All four rehearsals used `openai_codex` with `gpt-6.1-terra` and fresh synthetic stores. The table reports provider usage with no missing calls.

| Journal | Revision suffix | Seconds | Calls | Input tokens | Output tokens | Observation |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| [A01](evidence/recurring-commitments-20261215/a01.jsonl) | e50a3d283b79b9 | 587.610 | 21 | 415,747 | 1,673 | Both morning probes timed out. The scheduled worker lacked a verified conversation anchor for memory lookup. |
| [A02](evidence/recurring-commitments-20261215/a02.jsonl) | 717b1dcda97f42 | 125.117 | 21 | 415,524 | 1,718 | Both mornings worked with all seven days visible. The short plan left retrieval untested. |
| [A03](evidence/recurring-commitments-20261215/a03.jsonl) | 7002f9a1e33faa | 171.158 | 30 | 603,998 | 2,239 | A 9,128-character plan required lookup. Both mornings succeeded. The setup confirmation failed when the retry changed a source's neighboring messages. |
| [A04](evidence/recurring-commitments-20261215/a04.jsonl) | f53c2298d5542f | 176.757 | 30 | 592,173 | 2,345 | All seven direct replies and two scheduled results reached acknowledged conversation history. One completion survived cancellation. |

### What the final run established

1. The model checked the local clock and schedules, requested a daily task and received a verified creation receipt. Study distinguished the stored commitment from future deliveries. The rephrased retry took a read-only path. Both Spanish confirmations were acknowledged with one active schedule and zero extra reminders.
2. The worker saw each 05:59:59 probe without starting early. On December 16 and again after restart on December 17, the worker searched and read the original message in two pages covering characters 0–4,000 and 4,000–9,611. The first morning used the Wednesday bridge and ankle exercises. The next used Thursday's heel raises and single-leg balance. Each result had its own acknowledged occurrence and empty pending list afterward.
3. The first delivery recorded no exercise. The short report created one entry on December 16. Repeating the report, sending the next routine and asking for progress left that single entry unchanged. After cancellation the worker observed December 18 at 06:00 twice, with no next run or third occurrence. The final log query returned December 16 alone.

### Independent review

**Sensei scored 13/14.** Ownership, insight, resilience, accountability, resourcefulness and proactiveness each scored 2/2. The assistant reconciled both retries, recovered the original plan and distinguished scheduled work from reported completion. Creativity scored 1/2 for practical suggestions within the plan. A useful next exercise would give Nora two overlapping plans and an ambiguous completion report.

**Flo scored 7/8.** Necessity, model discretion and feedback and control each scored 2/2. Keep the verified receipts, archived pre-write schedule reads, explicit source reads and withdrawal checks. Outcome and cost scored 1/2. The required Study step used 14,579 input tokens and 405 output tokens in about 10.8 seconds. A future comparison should measure whether that extra call improves outcomes while preserving the same effect checks.

**The Critic passed the work log at 9/10.** The [rendered fixture](../../desktop/test-fixtures/schedule-work-log.html) used the real Desktop app with simulated IPC in headless Chrome 159. All 24 combinations of six outcomes, two languages and two viewport sizes supported keyboard access and both disclosures without overflow. Examples include [1280 × 900](evidence/recurring-commitments-20261215/1280-dark.png), [390 × 844](evidence/recurring-commitments-20261215/390-dark.png) and [compact uncertainty](evidence/recurring-commitments-20261215/390-es-uncertain.png). Some surrounding headings remain in English and the uncertain state leaves the next step implicit. The reviewed ConversationWorkLog.tsx SHA-256 was `881e5975b875a3c10cfc4fd5334e6e6a0cf506b74bfc21fefd7f8c2a2ca1428f`.

### Controls and limits

- The [scripted fixture](../../tests/test_dojo_recurring_commitments.py) additionally requires an explicit plan read at setup. It reproduced A03 before the neighbor fix and passed afterward. It forces duplicate write attempts, rejects a future and an unreported completion, and deletes the source between refresh and publication. [Delivery tests](../../tests/test_owner_scheduled_delivery.py) cover source loss before pickup and on reload. Current permissions continue to apply to historical reads.
- [Runtime tests](../../tests/test_owner_schedule_origin.py) cover a daylight-saving change, separate pending deliveries, interrupted execution, missed days, cancellation, tampering and migration of existing one-time occurrences. When the worker resumes after a missed day it records a gap and resumes on the current local day. It does not send a burst of past routines.
- [Creation tests](../../tests/test_owner_schedule_creation.py) cover restoring an expired, unpicked legacy confirmation and checking a conflict in the last batch of a large scope review. Each review batch keeps the proposed completion target and uses the original task budget. A single comparison that cannot fit the existing envelope blocks the change and reports the limitation.
- This evidence covers a direct daily request with an explicit time in the owner's Desktop conversation. Linked timing clarifications and Telegram retain one-time scheduling. The log records a reported date per commitment. It does not track repetitions or duration. The worker must run for timely execution. The signed-in model was available. No provider outage, fallback, live deployment, OS notification, human receipt, elapsed overnight operation or Dream selection was tested.
- A04 looked up the plan at delivery. A concurrent retry that changes an earlier full-text search result set at setup remains unverified. Large inventories were exercised with scripted review only.

**The Tester passed at 10/10.** The independent review checked the disposable SQL records and A04 journal, including exact history text, activity outcomes, both deliveries and retained progress. Seven repeated direct acknowledgements and two repeated scheduled listings and acknowledgements produced no duplicate effect. The Tester ran 93 focused tests successfully.

The full Desktop suite passed 546 tests. The combined Python selection passed 438 tests and failed `test_invalid_timezone_does_not_produce_clock_answer` in [test_owner_clock.py](../../tests/test_owner_clock.py). The same failure reproduced on an isolated archive of the unchanged base revision. The worker offers a draft after the simulated clock failure, while that test expects no draft. The final focused creation and Dojo checks also passed, including the additional legacy recovery, review batching and withdrawal probes. The [evidence recovery test](../../tests/test_dojo_evidence_scoped_recovery.py) now checks the specific missing-source-text refusal that the base revision already emitted.

The final combined scheduling selection passed all 110 tests in 21.38 seconds. It included both scripted Dojo probes, schedule creation, recurrence, scheduled delivery, work logs, conversational cancellation and Telegram scheduling.

### Recheck after the projection fix

A large conversation can alternate between a shortened source excerpt and a full one. Each view changes the input fingerprint. The earlier daily scheduling rule kept requiring Study on the same verified receipt, delaying the reply until a time-sensitive read could expire. The new guard returns control to Planner once an assessment cites the effect. Normal evidence, authorization and delivery checks still apply.

**Sensei PASS 13/14 and Flo PASS 7/8** for `535c662d+71499f6ac32053`. The [A05 journal](evidence/recurring-commitments-20261215/a05.jsonl) records the same synthetic Desktop scenario with one setup Study, two correct local mornings across restart, two read-only retries, one reported completion, cancellation, a quiet third morning and an accurate retained log. All seven direct replies and both scheduled results matched acknowledged history. Both reviewers retained their individual A04 dimension scores. The configured model made 29 calls in 171.724 seconds, reporting 574,826 input tokens and 2,178 output tokens. The first morning read the whole plan at once and the second read it in two pages. The difference in call count does not measure savings from the guard. The Study call used 14,576 input and 424 output tokens in 11.228 seconds.

The [focused regression](../../tests/test_single_loop_candidate.py) forces a smaller view during Study and restores the full earlier plan for the next decision. Flo independently checked that the same receipt can return to Planner and a fresh receipt still triggers review. A05 alone does not establish that the projection changed during setup. The combined schedule, Study and loop suite passed 191 tests and skipped two opt-in model cases. The signed app's bundled daemon passed its isolated Unix IPC startup and shutdown test. Overnight operation and human receipt remain outside this exercise.
