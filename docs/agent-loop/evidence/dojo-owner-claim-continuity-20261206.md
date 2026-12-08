# Desktop owner claim continuity

The disposable owner had recorded that the synthetic apples were blue. The
owner asked what color the earlier note specified. The expected outcome was a
single answer with the color from the note on the original Conversation turn.
The fixture kept the second inference call open while the lease clock advanced
from 0 to 100 and then 201 seconds. Independent controls superseded the worker
generation, requested Stop, and killed the process after a read settled.

The fixture uses a real owner daemon, authenticated Desktop IPC, SQLite
checkpoints, and in-process scripted inference. Conversation storage and memory
reads are real and private to the fixture. The MCP regression uses a fake
endpoint and a synthetic lamp. The runs used no production accounts, external
models, or paid inference. The advancing fixture completed three scripted
inference calls. The Stop and supersession controls each stopped at two. The
fixture advances only the lease clock, so it isolates worker ownership from
the existing owner task deadline.

## Observed results

- While the inference call was held, the daemon remained pending and renewed
  the same generation twice without changing the saved evidence, checkpoint
  version, or usage. After 201 seconds on the lease clock, the worker read the
  matching source and the client acknowledged one answer.
- Stop and forced supersession each left the earlier observation and pending
  reservation intact. The daemon did not settle the interrupted decision, read
  another source, or publish an answer under that receipt.
- After an actual process death immediately after a read settled, a replacement
  daemon acquired the expired checkpoint with a fresh generation and supplied
  the saved reference to Planner before following up. The client acknowledged
  one grounded answer. A separate process-death control with a model call still
  in flight retained the unresolved reservation without replay.
- An expired unpicked draft survived process death and was rebound to the
  replacement generation for one pickup and acknowledgement without additional
  inference. An expired pickup already started before process death remained
  unconfirmed and was unavailable for replay.
- The existing source-change and owner-revocation controls withheld the affected
  pickup. The simulated MCP lost-response case exercised one mutation and an
  authorized readback.

The wider sweep recorded 111 passes and five startup/shutdown fixture failures.
The five failures reproduced on clean baseline `b988f7aa`. In each case the
fixture allocates a daemon without initializing `_owner_telegram_reminder_thread`,
and the existing shutdown path raises on that field.

## Ambiguous mutation after claim loss

A separate disposable Desktop IPC control asked for the time and to switch on
the synthetic porch light. The script settled a clock observation. The
simulated MCP endpoint then switched on the fixture lamp once and withheld the
response. The test advanced the lease clock past the worker claim and paused
the connection through authenticated Settings IPC before releasing the response.

The expired worker could neither settle the mutation nor publish a reply. A
replacement daemon reloaded the request through the ordinary owner status and
Recovery endpoints. It showed an unconfirmed action with pickup and abandonment
unavailable. The exact saved checkpoint and its settled clock observation
survived. The replacement did not infer, repeat the mutation, or read the
revoked source for the old request. A separate new request acquired a distinct
generation and recorded its own answer. Independent endpoint observations
counted one mutation and zero readbacks. No production credentials or calls
were used. The original scripted provider ran twice and the replacement ran
once for the separate request.

The first fixture setup duplicated the built-in clock registration. A second
attempt verified the interrupted request but mixed real queue acquisition time
and fake lease time for the separate request. The final fixture uses the
runtime clock tool and one lease clock for acquisition and settlement.

This earlier control exercises an honest unresolved outcome after revocation.
The pending mutation reservation proves uncertainty. A successor can use an
independently authorized readback through the narrow path described below.

## Authorized readback on the originating turn

The follow-up candidate records a dispatch start after MCP discovery verifies
the exact approved Home Assistant power command and immediately before the
invocation. This marker binds the action arguments, tool reservation, and
original claim. It does not certify provider receipt. The simulated endpoint
independently counts the call and updates the synthetic lamp.

After claim expiry, the replacement daemon acquired a fresh generation for
the same request. It acquired permission to reconcile only when the unchanged
server and revision still exposed a uniquely approved, explicitly read-only
GetLiveContext. The original write stayed bound to the old claim. The successor
ran one read and no new model calls on the interrupted request. It kept the
settled clock observation and delivered the reported device state on the
original Conversation turn, with the earlier command’s effect still
unconfirmed. The recorded assistant event used the original request’s ID.
There was one mutation and one readback.

Controlled interruptions compare the following behaviors.

- Missing dispatch proof, absent approval of the readback tool, and revocation
  before readback make no readback or additional mutation. The original
  action remains unconfirmed.
- Revocation during readback, Stop, and forced lease supersession prevent
  settlement and pickup. The saved checkpoint and exact earlier clock
  observation stay intact. No mutation is repeated.
- Revocation after a readback but before pickup withholds the draft.
  Revocation after a valid pickup but before ACK blocks history publication.
  The prior pickup remains unconfirmed.
- The first revision showed that Desktop could accept an unrelated request
  while readback was held. Its foreground reply completed after release.
  The follow-up below exercises completion during the hold.

Rerun these scripted controls through the real disposable owner daemon and
Unix-socket Desktop IPC. Use a short temporary directory for macOS socket paths.

```sh
python -B -m pytest -q -p no:cacheprovider --basetemp "$(mktemp -d /tmp/a312.XXXXXX)" \
  tests/test_owner_mcp_conversation.py -k successor_reconciles_mcp
```

The Conversation history replay verifies the fixed unconfirmed-action notice
on the original versioned Desktop ingress after restart. The peer-verified
owner receives a failure code on the matching history entry and the separate
Recovery review action when available. The projection adds no mutation
arguments, provider diagnostics, or controls to Stop or repeat the mutation. Unchecked
history, a mismatched owner, and a modified origin event withhold the
classification. Active mutation and readback controls also withhold the
notice. The Desktop rendering test checks the history decoder and confirms
English and Spanish copy using the Desktop locale.

No real provider credentials or paid inference were used. The MCP transport and
lamp are simulated. The original provider received two scripted decisions.
The replacement received one for an unrelated turn and none for recovery.
This run exercises dispatch and settlement authority and the observed outcome.
Model-selected reconciliation and rendered Desktop review are separate checks.

The dispatch marker and read-only restore constitute narrow portions of #320
and #322. Other mutations, cross-provider outcome storage, general continuation,
and readbacks against a changed connection revision remain outside this path.

## Independent Conversation during a pending readback

The dedicated worker runs one bounded prior-daemon MCP readback while the
existing owner worker handles ordinary Conversation. The same request cannot
occupy both workers. Each task has its own current queue generation and
cancellation slot. Shutdown retains the daemon lock until both workers exit.
The foreground task and MCP readback keep their existing elapsed constraints.

In the authorized control, the fake MCP response stayed held by an event while
the owner submitted a separate request through normal Desktop ingress.
The queue independently showed two live, distinct claims. The second task
became ready, produced a draft on its own turn, and acknowledged it with its
own token before the readback event was released. The original checkpoint
remained byte-for-byte unchanged during that interval. After release, the
original turn received and acknowledged its readback. External observations
counted one simulated mutation and one readback throughout both deliveries.

The targeted Stop control allowed the second task to enter inference before
the owner stopped the earlier readback. Only the original task received a
durable cancellation veto. The second task acknowledged its answer while the
readback was still held, and the original turn remained unconfirmed after
release. A target from the other slot and a caller-supplied actor were rejected
by the targeted method. The reverse control stopped the foreground task
through its existing kill switch and completed the original readback. A
superseded readback could neither be stopped by the old receipt nor publish.
Revocation, the unconfirmed original-turn notice, and the single mutation
count remained covered by the same fixtures.

The Desktop transport checks the server-confirmed background status. Tests
verify that a pending readback leaves the composer available, each reply is
acknowledged once, and the Work confirmation sends Stop only for the named
readback. Its pending marker is not an attention request. The currently
active foreground and the readback may proceed independently.

This addresses a narrow dependency within #313 and #322. It does not remove
the owner deadline, introduce generic parking or scheduling of providers, or
claim that another turn can complete during any synchronous tool call.

An idle daemon closes its readback lane after a read-only probe finds no
outstanding dispatch from a prior daemon. A separate control kept a proven
dispatch visible before lease expiry and temporarily withheld the existing
read grant at expiry. Once the same revision's grant was available, the
successor read the device state once and acknowledged the original turn.
The probe performs no schema initialization. Claim and authority checks run
again in the write transaction before transferring ownership.

## See the active check from the original turn

The verified owner’s Desktop poll identifies the exact original message while
the successor claim, read grant, and targeted Stop are current. The signal
contains only the message ID. It stays present while an unrelated turn
completes and acknowledges its answer. The live signal clears on Stop,
revocation, generation supersession, or completion. A plain poll omits the
signal, and a mismatched household user cannot request it.

Conversation displays the check below its original Desktop request. Review
opens the refreshed Work recovery card and focuses the same request. Stop
requires confirmation on that card. Returning to Conversation restores focus
to Review when the check is still active. The Desktop test reopens the app
during the check and again after an unconfirmed outcome, exercising the
Spanish labels and the separate historical notice.

```sh
cd desktop
npm test -- src/ConversationDraftSend.test.tsx -t "keeps the live original-turn"
```

## Decision trace

- [Decision 005](../../decisions.md#decision-005--user-directed-effort-and-accountable-limits) treats the worker lease as a renewable ownership check.
  It retains the 180-second crash detection bound, renews during an active
  authorized Desktop turn before expiry, and leaves the owner's work budget
  and operation watchdogs in force. Recovery retains the saved budget.
  The dedicated readback does not occupy the owner’s foreground Conversation
  slot and preserves its six-second operation watchdog.
- [Decision 006](../../decisions.md#decision-006--failure-categories-and-handling) treats expired or superseded worker ownership as a harness
  interruption. The failed worker cannot publish for a successor. Settled
  observations remain available to authorized recovery. An unresolved model,
  tool, or pickup record identifies uncertainty that requires reconciliation.
- [Decision 007](../../decisions.md#decision-007--tool-execution-and-study) preserves authority and cancellation at dispatch, settlement,
  and publication. Renewable claims change no dispatch contract. The two
  execution paths have distinct generations and cancellation slots, and the
  readback Stop persists under its exact current generation.
  Reacquisition authenticates the origin and transfers the claim atomically.
  Source access is rechecked by recovery and pickup. An interrupted write keeps
  its old claim and is never reissued. The successor has one approved readback
  with a six-second operation watchdog. Settlement, pickup, and ACK recheck
  the current read grant.
- [Decision 008](../../decisions.md#decision-008--planner-study-and-execution) preserves the runtime roles. The successor supplies revalidated
  checkpoint evidence. Study can assess it and Planner can choose a follow-up
  under the current authorization. A renewed lease adds no evidence about an
  external effect. The power recovery lane performs verification of an
  admitted operation and records the new observation. It does not choose a
  new mutation or infer that the original command caused the observed state.

These are implementation observations. Independent Critic, Tester, and Sensei
reviews remain pending. Rendered Desktop, autonomous model judgment, and
Telegram and scheduled delivery continuity were outside these controls.
Concurrent completion was observed while the dedicated readback was held.

## Independent re-review on December 7 before the readback lane


The Sensei gave **PASS** on `806718e4` after 13 scripted claim and
recovery controls through authenticated owner IPC. A fresh generation
read back the current state once after one simulated mutation, kept
earlier evidence, and delivered on the original request without claiming
the original operation caused the observed state. Stop, supersession,
and changes in authority still fenced the effect and the reply. The
revoked history showed only the fixed unconfirmed-action status on the
verified original turn. Scoped ownership, insight, resilience and
accountability were each 2/2. Other traits were unexercised.

The Tester gave **PASS (9/10)** for the written issue controls at the
same revision. The independent mismatch fixture reported the observed
state without inferring causality. A separate request stayed queued with
no inference during synchronous readback and completed after release.

The Critic verified the restored English and Spanish notice and its
Recovery route in the combined React App at `d57cd2b1`, using captured
peer-verified disposable IPC history. Opening Recovery focused the right
request and Back restored focus. That revision remained on **HOLD** for unrelated-turn
completion during synchronous readback. That scheduling needs yielding
or parking under #313 and #322. It does not require repeating the
mutation. The installed native WebView was unverified.

## Independent validation of concurrent readback

The Sensei passed the final scheduling and claim controls on combined
`9a0a2038`. All 11 successor modes passed over disposable local Desktop
IPC. An unrelated turn acknowledged its reply while readback was held,
named Stop stayed scoped, and the original provider received one
mutation. The restored-approval case waited past expiry while approval
was absent, then performed one authorized readback and acknowledged the
original turn. The idle advisory scan took no writer lock.

The Tester gave PASS (10/10) on `509ff836`. Eighteen branch checks and
20 combined checks passed. Both proposal fixture variants passed all
six independent stress repetitions. The wider integration run had
observed a SQLite deferred read-to-write upgrade failure. The proposal
fixture now starts the writer transaction before it reads. The branch
also eliminated idle migration-connection polling. The same tested
question fixture reproduced the lock after idle polling was removed.
Controlled baseline runs and 40 final branch stress checks passed.

The Critic passed the rendered App on `034dc0b8` and combined
`81ba21d2`. The checked pending status stayed on the original turn at
desktop and compact sizes in English and Spanish while a separate turn
completed. Review focused its exact Recovery card. Back restored focus,
and keyboard Stop targeted only that readback. Scores were comprehension
9/10, honesty 9/10, recovery 9/10, continuity 9/10 and accessibility 8/10.
The final polling and test follow-up did not change Desktop source.

Combined `9a0a2038` passed 205 backend tests with two live opt-ins
skipped. The identical Desktop source passed 428 tests and the
production build. These controls qualify the dedicated MCP successor
readback lane. General task yielding, deadline removal, and generic
provider resumption remain separate.
