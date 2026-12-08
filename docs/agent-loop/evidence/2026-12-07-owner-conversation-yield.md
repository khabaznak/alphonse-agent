# Separate Conversation during a foreground owner read

Part of #313 and coordinated in #311.

## Baseline

On the archived `363cdfd3` revision, the disposable owner daemon accepted an
unrelated normal Conversation request while a Calendar or web provider was
held. In four trials, the second request remained unclaimed while the first
provider was held. Each trial recorded one original provider dispatch. The
original work log correctly showed a pending tool with zero recorded outcomes.

## Candidate contract

When an authorized, claim-bound native Calendar or web read is in progress,
the daemon can process one separately submitted chat in a second worker.
Desktop offers **Ask separately using chat history** when the daemon confirms
this window. The same composer still supports steering and held follow-ups
for the original. A separate chat uses authenticated owner ingress,
independently tracked claim and draft delivery, and restricted local context.
The original's configured continuation cadence keeps the ordinary worker
responsible for scheduling. The separate slot is withheld during that cadence.
The original keeps its waiting status while the separate slot is occupied.
The named Stop action targets only the original claim. The same endpoint can
target an active separate turn by its own ID.

## Disposable IPC observations

The independent Tester exercised simulated Calendar and web providers using
trusted owner ingress and a real daemon socket. Each of the four Web and
Calendar finish/Stop cases acknowledged the separate reply while the original
adapter was still held. The two requests had distinct claim generations.
Each original provider ran once. The original work log still showed a
pending tool reservation and zero recorded outcomes before release.

The fake-clock Web control sampled 159, 161, 166, and 181 seconds while
the same provider call was held. The original heartbeat renewed the same
generation at 159 seconds. At 181 seconds the separate chat acknowledged
before release, after which the original settled once and recorded 181
seconds of elapsed work.

The named Stop control cancelled the original while the separate inference
was held. Repeating the original ID after it finished returned
`no_active_task`. The separate turn then acknowledged its reply once.
The eight focused checks include the advancing and stagnant task fixtures.

Authenticated Desktop polling identifies the live waiting request after a
client reload. Desktop rechecks that request's status before tracking it.
The owner can still use the named Stop, and the separate reply already in
history remains in its original turn. A tagged request that arrives after the
read finishes uses the same local scope on the main worker. The reminder
control exposes the scope limit, offers the ordinary Conversation route, and
creates no reminder.

Independent native delivery and model-selected review are recorded separately
when run on the final candidate. These IPC checks use scripted models and
simulated data. General yielding outside the exercised native Calendar and
web reads remains open.

## Decisions 005–008

- **005.** A second chat may make progress while an external read is waiting.
  The second worker is limited to local Conversation and clock capabilities.
  The owner's explicit choice authorizes that narrower scope. The limit keeps
  external dispatch under the foreground worker's authority.
- **006.** A provider still in flight is a pending tool execution. An
  explicitly requested capability outside a separate chat's scope is an
  authority restriction. Keep the two outcomes distinct.
- **007.** The owner claim, existing dispatch checks, per-operation bounds,
  cancellation, and settled receipt remain with the original read. Separately
  submitted chat carries its own trusted ingress binding and must pass the
  execution scope check even if the model requests an unavailable tool.
- **008.** Planner chooses how to answer in either turn. The second turn
  can resolve a question using local evidence. The original Planner and Study
  reassess the original read after it returns, using that task's own
  checkpoint.
