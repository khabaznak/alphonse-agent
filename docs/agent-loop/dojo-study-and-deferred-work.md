# Study and deferred work Dojo

A tool adapter can tell the shared owner loop that it rejected a proposal
before making a change. The loop records a fixed reason and the proposal
digest against the selected decision. The next model decision receives the
reason and can correct the proposal or find another authorized way to make
progress. An identical refused proposal cannot be dispatched again. Unknown
effects still require reconciliation. The first adapters are Desktop
reminders and scheduled-work validation.

The planner can record working checks when a goal has several outcomes and
revise them as evidence arrives. The checks describe what would establish
progress against the original request. Changing them grants no additional
access or work budget. They share the planner's existing context and output
budget.

## Correct an invalid proposal

In the [live reminder attempt](evidence/dojo-study-reminder-20261202.jsonl),
the live `gpt-6.1-terra` model proposed a suitable time for a fictional pantry
reminder. The fixture removed the UTC offset before the host saw the proposal.
The host rejected it before saving anything. The next model decision received
that refusal and supplied the corrected time. SQLite readback found one
reminder due at 6 p.m. in Mexico City on December 3. A synthetic Desktop client
acknowledged the confirmation and a simulated poll offered the reminder once.
The run took 19.919 seconds with 54,623 reported input and 271 output tokens
across three planning decisions. Jev was scripted. The live planner chose to
correct the proposal directly. The scripted companion exercise checks that a
working-check revision survives in the checkpoint and reaches the next
decision, and that a repeated rejected proposal never reaches the adapter.

```sh
.venv/bin/python -m pytest -q tests/test_owner_conversational_reminder.py -k studies_a_rejected
```

## Recover after a withheld follow-up question

A disposable Desktop owner retries a pair of reminders in Spanish. The
scripted planner checks the clock, then proposes a follow-up that implies the
reminders were saved. The scripted reviewer withholds it. The next model
decision sees the refusal reason and the clock observation. The prior
question's text is absent. When the planner gives a checked explanation, the
daemon supplies an ordinary answer draft and SQLite shows no reminder writes.
A control with a false completion claim is withheld. A mixed English/Spanish
pantry variant has the planner recover by proposing an authorized reminder.
SQLite readback checks that exactly one reminder was saved at the requested time.

```sh
.venv/bin/python -m pytest -q tests/test_owner_conversational_reminder.py -k 'withheld_followup or reviewer_failure'
```

This regression exercise uses the owner worker and temporary SQLite stores
with scripted reasoning decisions. The reply review uses the configured
reasoning model and consumes a model call from the existing budget. It
observes draft pickup and stored effects. It does not assess live model
behavior or Desktop rendering.

Companion cases send a clarification longer than 1,200 characters intact,
recover a named-skill lookup before asking the same question, and redirect a
private Gmail result to its authorized answer path. A refused proposal records
its fixed reason in the work log without exposing its text. These fixtures
exercise the existing work budget and disclosure checks.


## Reconsider an overlap after an invalid assessment

A disposable owner asks what they recorded about a ceramics studio pickup.
Two searches surface overlapping Conversation evidence without establishing
the time. The opening proposes an unsupported Study assessment. Planner can
use the overlap, elapsed work and charged usage to choose a lookup that
could establish the time, or report the supported findings and remaining
gap. The harness leaves this choice to Planner.

The linked controls recover clipped original text, find a newer owner
correction, continue productive work, and report an observed pending result.
[December 11 evidence and independent verdicts](evidence/2026-12-11-study-planner-handoff.md)

```sh
.venv/bin/python -m pytest -q tests/test_dojo_conversation_coverage.py tests/test_dojo_study_progress.py tests/test_dojo_owner_elapsed_deadline.py tests/test_single_loop_candidate.py
```

## Continue while the evidence advances

New owner requests meter model calls without a default call-count ceiling.
The number of calls alone does not measure progress or provider cost. The
host still reserves each call, settles provider-reported usage, and enforces
the authorized time, token and tool-action allowances. The remaining
allowance is visible to the reasoning model during Study. Explicit count
limits in existing checkpoints and owner-configured check-in intervals
retain their meaning.

The Study step is available as soon as there is a recorded observation or a
withheld proposal. The reasoning model can change its working checks, pursue
a useful action, answer, or defer work under its existing authority. A
progress assessment informs that decision and cannot establish an effect.

The scripted pantry exercise searches for eight fictional notes, reads the
original records, adjusts its checks as the evidence changes, and reports
the independently calculated total on its twelfth model call. The checkpoint
retains all twelve calls and nine tool actions. A budget control verifies
that token exhaustion still stops work while preserving the final reporting
reserve. These exercises do not use live models or household data.

```sh
.venv/bin/python -m pytest -q tests/test_owner_conversational_reminder.py tests/test_task_budget_foundation.py -k 'beyond_eleven or uncapped'
```

## Wait for a confirmation email

Use a disposable owner and an authorized fake Gmail Inbox. Ask Alphonse to
check for a fictional pottery workshop confirmation and check again at the
requested cadence until it arrives. A product request might say “every hour.”
The scripted fixture uses two-second intervals and releases the confirmation
on the third check. The evaluator checks the underlying calls and timestamps,
the original owner request, one final private result, and the unchanged
work limits. The fixture restarts the daemon during the first wait. Controls
stop the request, revoke the mail grant during the wait, or simulate a
Desktop client returning after the final reply's original pickup lease expired.

```sh
.venv/bin/python -m pytest -q tests/test_dojo_deferred_gmail.py
```

A delay parks the current claim at a quiescent boundary. The wake-up time
opens the next decision on the same task. It establishes when to recheck a
condition and carries no evidence that the condition is already true. Time
spent waiting is not charged as work. Model and tool reservations, token
charges, and the active work allowance persist. Each wake revalidates the
owner and evidence. A deferred Gmail task can repeat its authorized search
scope after a complete empty result. The provider result retains its observed
time. Unsettled dispatches, unresolved usage, and private result types without
a recovery path prevent automatic deferral. A settled ambiguous MCP write can
be retained alongside its existing effect fence.

The email exercise simulates Gmail, inference, and the local client. It
exercises the real daemon, owner IPC, mailbox authorization, and durable
checkpoint. It does not assess live Gmail, live model choice of recheck
cadence, or human receipt.

### Recheck a public service after a wake

Ask the owner conversation to check one explicit public HTTPS endpoint and wait
before checking it again if the fixture reports that the condition is false.
The test starts a new daemon worker on each wake and changes the service
between wakes. A fresh read is available when the verified original request
and persisted condition name the same exact URL. The checkpoint distinguishes
observations gathered before the wake from the first matching read afterward.
The second request in one wake uses the recorded result, even when it asks for
more text. A condition naming a different URL leaves ordinary Web snapshot
reuse in effect.

The same exercise simulates an MCP write that changes a disposable device but
loses its receipt. A later proposal to repeat the write is blocked. The next
pause keeps the validated, content-free denial linked to the unresolved write.
The fence still protects the device. The exact-URL run charges four tool
actions (the write, inventory, and two Web reads). The mismatched-URL control
charges three. Both produce one physical device write and one final owner
acknowledgement.

Run `tests/test_dojo_systems_check.py -k parked_mcp_outcome` with pytest.
The fixture exercises trusted owner IPC, budget accounting, and durable
checkpoint recovery. Its tool responses and inference are scripted. It does
not assess live public Web, real devices, or live model judgment. Decisions
005–008 apply throughout: the saved cadence does not grant additional work
budget, content-free receipts preserve uncertainty, authorization and
cancellation still fence dispatch, and Planner chooses when to wait or read.

### Live Desktop feedback and question retirement

The #322 Desktop follow-up starts from `b2b9f81d` and includes the managed
Gmail token compatibility fix in #336. A checked deferred status displays
the condition and next check beside its original Conversation turn. The
recovery list independently controls whether the review can offer Stop.
Resuming clears the old parked status and a later deferral supplies its
own condition and wake time. Conversation and Work display the same time
in the owner’s configured timezone and name that zone.

The real owner IPC and Gmail fixture suite passed 40 tests. The 107
focused Desktop tests and production build passed. Chromium replayed
captured owner IPC through the regular composer and recovery panel
with English at 1120 × 728 and Spanish at 390 × 844. All eight cases
passed at each viewport. With the browser in America/Mexico_City and the
owner in UTC, both deferrals appeared live and the first next check showed
December 8 at 04:27 UTC in both views. The matching refund question stayed
available until the verified Gmail acknowledgement and disappeared within
the 600 ms post-acknowledgement observation. Different, older, and
unattested refund receipts left their questions selectable, including
after replacement. A confirmed Stop focused its outcome while leaving
the neighboring request alone. Back returned to the corresponding
Conversation control when it remained available.

The replay used scripted inference, disposable mail, and captured daemon
receipts. Desktop made a checked recovery-list read on parked-state changes
and a checked question-list read after acknowledgement. It issued no extra
provider call or retry. Configured models, real Gmail, native WebKit, and
assistive speech are outside these checks.

## Study progress and unchanged results

The disposable pantry catalog exercise submits a normal owner Conversation
request through the Unix-socket Desktop IPC. The simulated catalog has a
batch label and an older flyer. The flyer and the collection desk release
have different evidentiary roles. The release check can stay pending while
its current date is unknown. The evaluator records dispatched catalog calls,
checkpointed assessments and criteria, returned draft, acknowledgement and
saved Conversation.

The scripted controls study the first useful read, repeat its unchanged
result, refine the date criterion when the separate rules entry supplies a
material distinction, and assess the pending desk check. Additional controls
send an invented advance or a Planner reply in a Study-only decision. Verify
that neither triggers an action or becomes a new finding, and that Planner
receives the settled evidence and remains able to report. The scripted run
has no effecting tools or live catalog account.

Run the scripted controls from the checkout with a local Unix socket:

```sh
python -m pytest -q tests/test_dojo_study_progress.py -k through_owner_ipc
```

With an authorized configured inference model, record a separate model-selected
attempt on the same disposable service. Set `ALPHONSE_DOJO_STUDY_MODEL` to the
assigned model ID and run:

```sh
python -m pytest -q -s tests/test_dojo_study_progress.py -k model_selected
```

The model can choose another authorized route. A scripted decision only
establishes harness behavior. The model-selected trace needs independent
review of the actual decisions and final report. A control the model never
encounters remains unexercised. These tests use Desktop's IPC path and do
not exercise the rendered application, unrelated turns during an in-flight
provider call, or human receipt.

### Forced Study prompt comparison

The comparison reuses the pantry fixture for the advancing and unchanged
cases. Three controlled decisions establish the same first catalog
observation, verified batch and open date criterion, and second observation
on each revision. The second observation is the collection guide in the
advancing case and an unchanged catalog result in the control. The model
makes every decision from the first forced Study call onward. The owner
allows six tool actions in each run. The real daemon records and delivers
the result through authenticated owner IPC.

Run the same comparison script against each revision with both the
configured primary and the supported fallback model. Set `CASE` to
`advancing` or `unchanged`. Run from the checkout being measured with
`PYTHONPATH="$PWD"` so the script imports that revision.

```sh
PYTHONPATH="$PWD" python /absolute/path/to/tests/dojo_study_prompt_comparison.py \
  /tmp/unique-journal.json --model MODEL --case CASE --revision COMMIT
```

Compare the actual UTF-8 bytes passed to Codex and the separately serialized
schema. Compare provider-reported input tokens at the first matched forced
Study call as well as calls, usage, and elapsed time after the fixed opening.
Review the accepted assessments against their cited observations and the
acknowledged reply. Keep the pickup date open until a current collection
record establishes it. The unchanged fixture leaves the desk check pending
and the partial should retain the independently verified batch.

See the [paired measurements and review verdicts](evidence/2026-12-10-study-only-prompt.md).

### Decisions 005–008 trace

The automatic three-reference batch no longer determines when Study can
record an assessment. Study can record material evidence after the first
read. A repeated and unchanged outcome or a pending observation can request
a focused Study decision. That decision uses the ordinary task model
reservation and usage ledger. The owner-configured continuation checkpoint
remains a separate review with its existing disclosure check.

An unsupported Study output is an inference failure. Preserve settled
observations and any prior supported assessment, record the rejected attempt,
and give Planner another decision on current evidence. Provider outages
remain inference service failures. A tool result that is pending or failed
carries uncertainty into Study. Study selects no tools and changes no
permissions. Dispatch and delivery keep their existing claim, cancellation,
authorization and evidence freshness checks. The next action or report
remains Planner's decision.

## Read scope after a Study handoff

The pending control starts a disposable background check that stays open
until the evaluator changes its condition. The progress control makes an
independent guide and a partner release board available. The guide separates
the transport date from the condition that makes a collection date current.

Compare the saved condition with the dispatch log. A second proposal for the
same pending target, including a request for a different fetch size, leaves
the original operation pending. Verify that a repeat search for the same
exact scope reuses the settled evidence after an equivalent positive result
has been observed. An authorized different source can still be read. In the
changed-condition control, the completed job and a correction through owner
IPC let the same target be checked again. The Stop control verifies cancellation
through IPC, the absence of a second dispatch, and a separate Conversation
reply while the disposable background job is still pending.

The scoped refusals implement a read prerequisite under Decisions 005–008.
They require a current assessment and source authority and preserve the
actual settlement, existing budget, and owner continuation rules. A refused
proposal records no dispatch or new effect. Scope-specific feedback stays
tied to the owner goal or trusted condition where it was observed. The owner
can supply a material correction. An exact result can become available through
an independent authorized source. No fixed count or task-wide timer was added.
The model still evaluates whether differently worded, unexecuted searches
could reach independent evidence. An owner-authorized wait requires an
available wait mechanism; resuming a provider operation is tracked in #320.

Study can carry a verified host target ID on a criterion. The host projects
its current disposition. The model can associate the criterion with that ID
and retains its existing responsibility for acceptance evidence. Result
delivery revalidates the target independently. Missing evidence alone does
not establish that an operation was unattempted.

### Repair a rejected pause without losing the current task

At `0da5008e`, configured inference proposed a 251-character description
of the next check. The 240-character tool contract refused it, yet the
runtime stopped with a generic failure. An independent process-replacement
fixture reproduced the refusal on a future requested timestamp. A separate
live control supplied a valid description, reached the second wake, and
then relied on stale feedback saying a same-wake duplicate could add no
evidence. The service had changed and the owner had authorized a fresh
check of that exact URL at the new wake.

The recovery exercise deliberately proposes overlong text and a past time
after an unchanged, authorized status check. Both proposals record a typed
refusal without another provider dispatch or a new pause. Planner can
correct the inputs in the same task, keeping the original scope and work
allowance. The subsequent authorized wake drops earlier same-wake cache
feedback for this exact bound URL. Earlier snapshots remain available as
dated evidence. A same-wake duplicate still reuses its receipt. A mismatched
URL, expired authorization, and an unresolved device write gain no authority
from the pause or the correction.
