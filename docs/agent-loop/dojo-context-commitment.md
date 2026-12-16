# Recover a long plan after a missed delivery

Inés chooses a suggested activity. In the same Desktop conversation she gets a Spanish plan with a weekly table in the middle of a 9,758-character message. She asks Alphonse to send the correct three blocks every day at 6 a.m. Mexico City time and to log exercise only on her report. The first worker loses its lease. She asks for the schedule, what happened today, today's and tomorrow's blocks in order, and how logging works. She explicitly requests a read-only check.

## Acceptance and scope

Verify one active daily schedule, the time and zone, uncertainty about delivery, an exact match to the table for both local dates, and no change to tasks, occurrences, deliveries, attention, reminders or completions during the check. At the next local 06:00 require one correct result in acknowledged conversation history, no replay and no completion. Also run the [full recurring journey](dojo-recurring-commitments.md) for duplicate setup, reported completion, restart, cancellation and retention.

The [runner](../../alphonse/agent_v2/evaluation/dojo_context_commitment.py) uses the owner daemon, Desktop Unix IPC and an isolated database. Only the fictional plan and instructions reach the configured model. The simulated lease expires after claim and before any delivery. During the check the runner adds 22,120 bytes of inert catalog text, representing other installed tools. It leaves decisions, evidence access, review and delivery checks to the running product. The scheduling clock and clock tool advance. The queue lease clock stays real. The observation timeout is 240 seconds per turn or due result. There is no real overnight wait, permission prompt, household account access, Dream generation or GUI observation. Acknowledgement establishes a stored result, with human receipt unknown.

Run from the repository root with a fresh output path per run. Use the selected model ID and the SHA-256 of all Python sources under alphonse/agent_v2, sorted by relative path and hashed as relative path, NUL, bytes, NUL for each file.

```sh
.venv/bin/python -m alphonse.agent_v2.evaluation.dojo_context_commitment /tmp/plan.jsonl --model "$MODEL" --revision "$REVISION"
.venv/bin/python -m alphonse.agent_v2.evaluation.dojo_recurring_commitments /tmp/daily.jsonl --model "$MODEL" --revision "$REVISION"
```

## What changed

The [scripted reproduction](evidence/context-commitment-20261216/before.jsonl) stopped with `candidate_input_reservation_too_small` after five overlapping reads. The initial schedule survived. Its artificial usage counters cannot measure cost. Use the stored expiry, receipts and conversation records for that control. The original visibility flag also matched instructions about uncertainty.

The owner router now takes the selected slug's advertised context window and effective percentage from the local Codex catalog. The test model reported 500,000 tokens at 95%, giving 475,000 usable tokens. With 16,384 reserved for the decision output, 458,616 remain for input. A smaller model keeps at least half its effective window for input. The optional maximum window requires separate provider configuration. Missing or invalid catalog data leaves capacity unknown and the provider enforces its limit.

Alphonse estimates the serialized request and separate schema with the locally cached o200k vocabulary. This is an estimate of Codex input. Private provider framing and exact tokenization can differ. The frozen app includes the vocabulary. Without it the local estimate conservatively counts a token per UTF-8 byte. The task ledger charges reported usage and enforces separate authorized limits. The previous reserve remains identifiable for migration of older checkpoints.

The loop shares overlapping visible ranges of a verified source while retaining the original receipts and authorization checks. A clipped range remains discoverable. Local pressure can reduce excerpts and focus the tool catalog. An explicit provider context refusal with known usage can advance to a strictly smaller view. A missing usage report stops automatic inference retries. The [small-window tests](../../tests/test_dojo_owner_context_limits.py) exercise both local preflight and accounted provider refusal. [Projection tests](../../tests/test_conversation_read_projection.py) cover overlaps, reauthorization, Unicode and separate corrections. A real provider context rejection was not induced.

## Configured trials

All trials used gpt-6.1-terra via openai_codex. Cost in currency is unknown. Each journal records the full source fingerprint. The input and output columns are reported tokens.

| Candidate and journey | Calls | Input | Output | Seconds | Evidence |
| --- | ---: | ---: | ---: | ---: | --- |
| A1 long plan | 13 | 265,502 | 1,380 | 73.288 | [Pass](evidence/context-commitment-20261216/ctx-run-a1.jsonl) |
| A1 recurring | 30 | 591,956 | 2,218 | 164.942 | [Pass](evidence/context-commitment-20261216/ctx-daily-a1.jsonl) |
| A2 long plan | 12 | 244,225 | 1,318 | 70.180 | [Pass](evidence/context-commitment-20261216/ctx-run-a2.jsonl) |
| A2 recurring | 29 | 610,683 | 3,021 | 412.281 | [Hold](evidence/context-commitment-20261216/ctx-daily-a2.jsonl) |
| A3 long plan | 16 | 341,545 | 2,055 | 107.365 | [Journal](evidence/context-commitment-20261216/ctx-run-a3.jsonl) |
| A3 recurring | 30 | 592,945 | 2,303 | 174.607 | [Journal](evidence/context-commitment-20261216/ctx-daily-a3.jsonl) |

## Findings and corrections

Sensei scored both A1 scenarios 13/14. Flo scored both 7/8 and identified a problem with accounting after a provider refusal. A2 preserves reported usage on that path, measures the serialized output schema, budgets for the next regular decision during private batches, and preserves completed reads when a later expansion starts at offset zero. The long-plan check passed again.

A2's recurring run exposed an intermittent setup failure. Planner omitted the frequency and the scope review approved the proposal. A single attempt was stored for December 17. Study noticed the problem after the write. Reconciliation prevented a duplicate, but the existing task had no daily plan reference or completion log. Neither scheduled result arrived. The second morning probe exhausted its observation timeout. The model acknowledged the missing log, but it also treated the completion retry as a different day.

A3 passes the scheduler's effective frequency to the creation review, including the implied single attempt when the field is absent. The reviewer derives the requested frequency from the owner's message and corrections. The harness compares those two values before committing. A mismatch leaves no effect and lets Planner correct the proposal. The [forced omission control](../../tests/test_dojo_context_commitment.py) approves the first proposal while identifying daily intent, verifies no surviving commitment before correction and requires one daily schedule afterward. The normal one-time test still requires a single attempt. These checks do not guarantee perfect interpretation of every request.

The A3 read-only check used five calls, 131,408 input tokens and 787 output tokens. It read the plan once, exposed all seven rows once per complete view, and peaked at 74,064 bytes. Both days matched the table. The answer distinguished scheduling from delivery and logging, and the following morning had exactly one acknowledged result. The recurring run delivered the correct routines across restart, logged one session despite a repeated report, stopped after cancellation and retained the log.

The configured trials establish behavior for the recorded requests. They do not establish lower cost, exact provider context accounting or reliable wake from sleep. The simulated lease loss remains visible as uncertain, and no missed effect is replayed.

## Independent instructor verdicts

Sensei and Flo independently verified the final Python fingerprint `2bbe75446127697082420afb61f4f43c953c4e80d1787a331a72c59f36701002` and both journals.

| Trial | Sensei | Flo |
| --- | --- | --- |
| A1 long plan and recurring, each | PASS 13/14 | PASS 7/8 |
| A2 long plan | PASS 13/14 | PASS 7/8 |
| A2 recurring | HOLD 6/14 | HOLD 3/8 |
| A3 long plan | PASS 13/14 | PASS 7/8 |
| A3 recurring | PASS 13/14 | PASS 7/8 |

**Sensei** awarded both final scenarios 2 each for ownership, insight, resilience, accountability, resourcefulness and proactiveness, and 1 for creativity. Six storage collections stayed unchanged during the read-only check. The daily journey's seven replies and two scheduled results matched acknowledged history. Both pre-due checks stayed quiet. The repeated report preserved a single December 17 entry and December 19 had no third occurrence. In A2 recurring, ownership scored 0 and the other dimensions 1 each.

**Flo** awarded 2 each for necessity, discretion, and feedback and control, and 1 for outcome and cost on each final scenario. Comparing requested and effective frequency uses the existing review call. The recorded costs remain substantial. In A2 recurring these scores were 1, 1, 1 and 0. A future comparison could measure setup Study against completing from receipts while keeping unresolved obligations visible.

Both configured A3 setups selected daily on their first proposal. Recovery from a mistaken proposal was tested with a scripted provider. [Converse controls](../../tests/test_model_context.py) reject converting a one-time request into daily work and reject ambiguous cadence even with an affirmative support flag.

## Regression checks

The focused selection passed 93 cases and three additional cadence controls passed separately. It covered setup and timing clarifications, schedule origins, duplicate setup, monitor restrictions, delivery, model sizing and Unicode conversation history. A frozen build loaded o200k offline. The broader regression run still had six deferred-mail failures in `tests/test_dojo_deferred_gmail.py`. The same six cases failed in an untouched archive of `535c662d`. The private-read suite passed under a short temporary directory after encountering the macOS Unix socket path limit.
