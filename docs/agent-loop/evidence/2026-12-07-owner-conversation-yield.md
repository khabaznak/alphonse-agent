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

## Model-selected behavior

The Sensei gave a scoped **PASS** on the runtime at `ca3fa366`. The final
Desktop and test changes left those runtime files byte-for-byte unchanged.
The signed-in bundled Codex CLI ran `gpt-6-luna` against synthetic records
and a held mock Web read. Both original requests retained one live claim
through 159, 161, 166, and 181 simulated seconds and were acknowledged after
release.

- **Recorded history.** The separate chat recovered “Blue Juniper,”
  acknowledged the reply while the original was held, and dispatched no
  tools. It took 7.05 seconds, one model call, 18,051 input tokens, and 45
  output tokens. Receipt SHA-256
  `931e41dcb11cde8b6a7b71c4256ff37e6f01f7dfe80b7136e4886da609c3488a`.
- **Scope control.** A separate Calendar and reminder request returned
  `separate_scope_unavailable`, with no alternate provider dispatch and
  no draft. The original still waited. It took 15.13 seconds, two model
  calls, 36,158 input tokens, and 310 output tokens. Receipt SHA-256
  `4b672106bafac18ca120a14d46e54dc450b4423770d6b7cffaa2dffb13b91359`.
  The earlier pre-fix run ended with an opaque unsupported-answer result
  despite two truthful model responses. It took 17.59 seconds and
  54,459 input and 361 output tokens.

The separate model-selected advancing and stagnant controls ran on
`363cdfd3`, with the same accounting and scripted cutoff checks rerun
on the new runtime. The first attempt selected a CLI whose local
authentication could not be verified and made no tool dispatch. The
signed-in bundled CLI then ran both controls. The advancing case used the guide and board to
distinguish the April 12 transport date from pickup on April 19, 2027.
It used four dispatches and nine model calls, 274,455 input tokens, and
2,918 output tokens over 104.05 seconds. The stagnant case retained the verified batch,
tried an alternative search, and reported that collection was unverified
until the desk publishes its release record. It used three dispatches and
seven model calls, 219,390 input tokens, and 1,825 output tokens over
74.10 seconds. Both settled all usage.

The Sensei scored ownership, insight, resilience, accountability, and
resourcefulness 2/2 each. Proactiveness scored 1/2 because the additional
stagnant search added no coverage. Creativity was unexercised. The scoped
verdict covers local Conversation during a held Web read and the compared
Study decisions. Live Calendar, native Desktop, and restart and outage
during held Web delivery were outside the model-selected scope.

## Independent Critic

The Critic gave scoped **PASS** at `bfb9b262` for the held Conversation
interaction, keyboard submission, named Stop, and held and terminal reload.
The production React App replayed actual daemon status, pickup,
acknowledgement, and history receipts in Chromium. The Critic checked
1120×728 in English and 390×844 in Spanish. A real daemon socket capture
at 181 simulated seconds confirmed the separate acknowledgement while
the original provider was still held.

The waiting card and its Stop button restored on a fresh App view after
the App rechecked the original pending status. A stale waiting marker with
a terminal status did not recreate the card or pick up a draft. The
queue and update buttons explicitly named the waiting request. Keyboard
Stop issued one request for the original message ID while the separate
turn was pending. The separate reply and, in the completion case, the
original reply remained visible once after reload.

The Critic scored comprehension, honesty, recovery, and continuity 9/10
each, and accessibility 8/10. Native WebView and actual assistive
technology were outside this review. The existing post-cancellation
failure text appeared in English after the localized Spanish Stop
confirmation. Stagnant and partial-report presentation were outside
this focused rendered review.

## Independent Tester

The Tester gave **PASS for the exercised owner IPC** and **HOLD for full
#313 (9/10)**. The runtime and transport were identical in `5f5fb416`
and `bfb9b262`. The UI was rechecked at `bfb9b262`. The Tester used
actual Unix-socket ingress, SQLite, simulated providers, scripted inference,
and a headless render of the App.

On `5f5fb416`, 19 focused IPC tests, 27 process-death and persisted
deferral regressions, and 106 Desktop checks passed. On `bfb9b262`,
106 Desktop checks and nine worker lifecycle checks passed. Three added
disposable controls on that revision observed the following:

- A held Web read crossed 181 simulated seconds. A separate reply was
  acknowledged before the provider returned. Named Stop prevented delivery
  of the original reply.
- The daemon settled three authorized sources before the simulated
  inference outage at 181 seconds. The original turn retained the
  verified findings and unresolved check through a controlled daemon
  restart. Revocation withheld affected details and the now-unavailable
  action.
- An actual daemon process died after one settled search with a synthetic
  legacy 165-second limit and five-second reserve. Its replacement
  resumed beyond 181 seconds under a new claim, preserved reservations,
  retired the legacy default, and acknowledged the original reply once.

The scores were 2/2 for Settings and authority, discoverability, effect
accuracy, and recovery, and 1/2 for invocation and delivery. Real native
Desktop delivery at the former cutoffs remains unverified. These checks
also leave synchronous providers outside the supported read paths and
elapsed sampling inside the final in-flight model call outside the tested
scope.

## Generalized native read scheduling

On `b3a30cc8`, the separate worker uses the existing native read outcome
contract at the authorized dispatch boundary. The original worker still
owns the provider attempt, claim, and settlement. Staged effects and tools
that fall outside the read contract keep their existing execution path. A
protected read retains its existing private result path. A separate turn
continues to have only Conversation history and clock access.

The separate slot becomes available again after its current turn exits,
provided that the same original read remains active. The configured
continuation cadence still governs the original turn. In the new scripted
Gmail control, two separate replies were acknowledged before the held
transport returned. One Gmail dispatch then produced the original verified
unread count of four. Ten focused IPC checks passed, including the existing
181-second, Stop, separate-scope, and cancelled-source controls.

The broader regression run passed 38 tests. Two failures also reproduced
on an archive of `a148c8d0`. The Telegram Gmail revocation fixture reported
a provider-accepted status where the test expected failure. The simulated
continuation crash reclaimed the task under a fresh claim but did not list
the expected next pause. The revocation test now verifies the single neutral
failure reply, with the private count withheld. The restart fixture now
creates fresh runtime services against the same stores, as a replacement
process does. The previous fixture reused the MCP service after socket
shutdown. Both Telegram cases and all six continuation cases passed after
those test corrections. The deliberate simulated crash still reports its
expected thread exit. The prior reviewer verdicts above apply to the earlier
reviewed revisions.

## Native WebKit delivery at the former cutoffs

The independent Tester ran two passing native Tauri/WebKit cases on the
`b3a30cc8` runtime and React source, using the unchanged Rust bridge,
scripted inference, a disposable SQLite database, a real owner socket,
and a held synthetic Web provider. The suite ran in 14.61 seconds and
recorded ten DOM receipts. The original claim renewed its expiry from
180 to 339 seconds and stayed live through 159, 161, 166, and 181 seconds.
Each case made one provider dispatch and acknowledged a separate reply
under a distinct claim before the original source returned. The separate
chat action became available again while the original still waited.

- **Completion.** The original reply was picked up and acknowledged
  through the native bridge after release. A fresh WebKit page displayed
  both acknowledged replies once. Summary SHA-256
  `98cebd99bdda6084c9e820e6acc7ee0da53f6da207f58386e9dbe4668cfa9dea`.
- **Stop.** The native Stop action sent only the original message ID
  at 181 seconds. The cancelled turn had no draft pickup or assistant
  reply. A fresh WebKit page retained the separate reply once and
  correctly reflected the original terminal result. Summary SHA-256
  `43dfe644f126e36b4de0722e2477aa0532fa6795a7818920c96d9073deda6e7a`.

The first attempted synthetic click on the original composer did not
produce a socket request. The checked rerun seeded the original through
production Tauri ingress, then used the actual React separate-send and
Stop controls through test-only WebKit DOM events. This verifies native
transport and rendering through the isolated review bundle. No manual
input or live household data was involved. Source proof SHA-256
`e9e7d6a561056dc68001b10522520dbdc902fd5cfe5b2008143d2a93cc6b0c67`.

## Independent reruns on the generalized read boundary

The Sensei gave **PASS** on exact runtime `b3a30cc8`. In the
model-selected pantry runs, `gpt-6-luna` completed the advancing and
stagnant cases at 181 simulated seconds on one claim. The advancing case
verified pickup at the authoritative board in four dispatches and nine
model calls, using 217,133 input tokens and 2,666 output tokens in 88.252
seconds. The stagnant case preserved the verified batch and the pending
date in three dispatches and seven model calls, using 175,461 input and
1,541 output tokens in 59.878 seconds. Ownership, insight, resilience,
accountability, and resourcefulness scored 2/2. Proactiveness scored 1/2.
Creativity was unexercised.

With continuation cadence configured, one held simulated Gmail read
allowed two `gpt-6-luna` replies using recorded local history, one in
English and one in Spanish. Both acknowledged on distinct claims before
the original read returned. The original then reported four unread
messages from its single provider dispatch. Two calls used 36,428 input
and 87 output tokens. Model-selected Web and restricted-scope controls
also passed. The out-of-scope Calendar and reminder request dispatched
no external action, made one allowed local search, and returned the
scope limit.

Additional scripted owner IPC controls held a private Outlook Graph read
and a private MCP read. In each, the separate chat acknowledged during the
held call. The original provider ran once and its private result stayed
with the original turn.

The Critic gave **PASS** on exact product `b3a30cc8`, with comprehension,
honesty, recovery, and continuity at 9/10 and accessibility at 8/10.
The exact App was rendered at 1120×728 in English and 390×844 in Spanish
using captured owner IPC. After the first separate acknowledgement, the
composer offered the separate action again. Both separate replies survived
a fresh page. The original waiting state and keyboard Stop stayed attached
to the original request. The native WebKit receipts corroborated the
English completion, reopened slot, and named Stop at 181 seconds.
Compact native WebKit and screen-reader speech were outside the review.

The Tester gave **PASS (10/10)** on the same product, with 2/2 for
Settings and authority, discoverability, invocation and delivery, effect
accuracy, and recovery. The final broader run passed 24 behavioral checks
and 38 authority checks. Together with the two native Web cases and
three recovery controls, these exercised the former cutoffs, normal
owner ingress and Desktop delivery, cancellation, pending work, restart,
and safe partial reporting through inference outage and source revocation.

The held Gmail, Outlook, and MCP controls each made one original provider
call. There were no provider dispatches or effects from the separate
requests. Outlook delivered the authorized count without the private
canary. MCP retained the private result behind verified pickup and
recorded only the public receipt in ordinary history. The checks use
simulated providers and actual owner IPC. The supported wait boundary
is an authorized native read. The separate worker does not acquire an
effect-capable tool scope.

The Critic separately replayed the exact stagnant pantry receipt in the
production App at desktop and compact widths. It showed verified batch K-741,
left the collection date open, and named the specific desk release record
needed to establish it. Working status cleared, the composer accepted new
work, and reload preserved one acknowledged answer. The browser used the
captured model-selected IPC receipt for the original answer and verified its
presentation and reload behavior independently.
