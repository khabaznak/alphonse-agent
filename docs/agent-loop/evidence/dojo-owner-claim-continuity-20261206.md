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

This control exercises an honest unresolved outcome after revocation. Same-task
continuation with an independently authorized readback still needs the
cross-generation uncertain-effect receipt and restore eligibility decisions
tracked in #320 and #322. The pending mutation reservation proves uncertainty
and carries no authority to reissue a command or to read a newly selected
source. Decision 006 treats claim loss as a harness interruption and a missing
provider reply as uncertain tool work. Decisions 005, 007, and 008 retain the
original budget and the distinct authorization, Execution, Study, and Planner
boundaries.

## Decision trace

- [Decision 005](../../decisions.md#decision-005--user-directed-effort-and-accountable-limits) treats the worker lease as a renewable ownership check.
  It retains the 180-second crash detection bound, renews during an active
  authorized Desktop turn before expiry, and leaves the owner's work budget
  and operation watchdogs in force. Recovery retains the saved budget.
- [Decision 006](../../decisions.md#decision-006--failure-categories-and-handling) treats expired or superseded worker ownership as a harness
  interruption. The failed worker cannot publish for a successor. Settled
  observations remain available to authorized recovery. An unresolved model,
  tool, or pickup record identifies uncertainty that requires reconciliation.
- [Decision 007](../../decisions.md#decision-007--tool-execution-and-study) preserves authority and cancellation at dispatch, settlement,
  and publication. Renewal changes only the lease and records a clock sample.
  Reacquisition authenticates the origin and transfers the claim atomically.
  Source access is rechecked by recovery and pickup.
- [Decision 008](../../decisions.md#decision-008--planner-study-and-execution) preserves the runtime roles. The successor supplies revalidated
  checkpoint evidence. Study can assess it and Planner can choose a follow-up
  under the current authorization. A renewed lease adds no evidence about an
  external effect.

These are implementation observations. Independent Critic, Tester, and Sensei
reviews remain pending. Rendered Desktop, autonomous model judgment, Telegram
and scheduled delivery continuity, and completing an unrelated turn while a
provider call occupies the owner worker were outside these controls.
