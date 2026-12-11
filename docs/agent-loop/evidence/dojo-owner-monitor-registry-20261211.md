# Owner Inbox monitor registration Dojo

[Issue #358](https://github.com/khabaznak/alphonse-agent/issues/358) · 2026-12-11

- Baseline `67bd16de363bae1f3026cc3551e1c3eaa326db0b`
- Reviewed candidate `0c0e4490febeca205086d0d736327010f629ffb1`, based on `35c6aa28`
- [Rehearsal](../../../tests/test_dojo_owner_monitor_registry.py) and [existing monitor journeys](../../../tests/test_dojo_owner_monitor.py)

## Baseline and candidate

The rehearsal started the fenced daemon with its default native registry, a
disposable SQLite database, and a synthetic owner with an explicit Gmail Inbox
grant. It submitted each request over the daemon's peer-authenticated Desktop
socket and picked up and acknowledged the selected draft through Desktop IPC.
Between the requests, a real Web Tools settings save enabled web search and
replaced the runtime registry.

| Check | Baseline | Candidate |
| --- | --- | --- |
| Startup, English refund R-481 request | The runtime and Planner catalog lacked the monitor. The scripted Planner reported it could not start one. | Planner received `native.owner_monitor`. The daemon saved one 30-minute monitor and produced its matching in-conversation receipt. One Gmail Inbox search resolved it with the fixture's refund approval. |
| After settings refresh, Spanish Despensa Norte delivery request | Web search became available. The runtime and Planner catalog still lacked the monitor. | Web search became available and Planner received the monitor. The daemon saved one distinct 30-minute monitor and produced its matching receipt. One Gmail Inbox search resolved it with the fixture's Thursday delivery window. |
| After daemon restart and Desktop history reload | The baseline run stopped at the reproduced catalog failure. | Both monitor rows kept their recorded check timestamps, `resolved` status, and current verification state. Authenticated Desktop history returned each receipt and checked result once. The durable events linked each confirmation and result to the originating request ID. |

## Restricted contexts

For each control, the runtime held the monitor descriptor and the account
had an Inbox grant. The scripted Planner attempted to select the monitor
despite its absence from the offered catalog. Each attempt produced zero
monitor commit calls, Inbox reads, rows, or success receipts.

| Origin | Visible result and stored evidence |
| --- | --- |
| Separate Conversation | Desktop returned the existing needs-attention failure. Draft pickup was refused, and history contained no assistant completion for that request. |
| Telegram | An authenticated synthetic private-chat update used the normal Telegram owner claim. The simulated sender received one bounded failure reply, which matched the finalized Telegram receipt and conversation event. |
| Scheduled turn | The owner created a one-time schedule through Desktop and the worker staged a genuine due occurrence. The occurrence recorded an attention marker. An authenticated Desktop follow-up used the owner schedules read to report that completion was uncertain. |

## Scope and cost

The fixture scripts Planner selections, action review, and Gmail evidence
classification. Gmail MCP and OAuth use disposable simulated data. The Telegram
fixture enters through the normalized private update handler and simulates
outbound transport. The scheduled control advances the queue clock to make
the occurrence due. Token counts supplied by test providers are synthetic,
and the fixture incurs no live model or integration charges. These runs
verify authorization, effects and delivery through the exercised product
paths. Live model judgment and provider reliability remain unmeasured.

## Independent verdicts

- **Flo — PASS.** Ten focused tests passed. The shared helper keeps the
  previous startup IDs, order, and collision checks. Default startup and
  web, media, and artifact refresh use the same owner registration. A supplied
  owner registry uses that helper at startup. The owner processor still gates
  exposure by context, and the commit path still checks the claim, owner,
  cancellation, and authorized Inbox grant. Necessity, model discretion,
  feedback and control, and outcome and cost scored 2/2 each for the exercised
  harness behavior.
- **The Critic — PASS.** Reviewed the production React App at 1280 × 900 and
  390 × 844 in Chrome. A disposable transport bridge forwarded requests to
  the real peer-authenticated owner socket. At each width the reviewer sent
  the refund request, saved a Web Tools timeout change from 10 to 12 seconds
  in Settings, sent the distinct delivery request, and reloaded the browser.
  Both saved confirmations and both Monitor-tagged outcomes matched the
  six-message IPC history and the checked SQLite rows. Comprehension 9/10,
  honesty 9/10, continuity 7/10, accessibility 8/10. The run covered keyboard
  focus and compact layout. Native WebKit, screen-reader speech, and failure
  recovery were outside the review. In three of four checks, an immediate
  checked outcome appeared above the future-tense creation confirmation.
  Both messages remained identifiable, though their order can make a
  resolved monitor look active. The reviewer preserved screenshots and
  SQLite/IPC readbacks from the rebased candidate.
- **The Sensei — PASS.** Four Dojo cases passed in two independent runs.
  Ownership 2, insight 2, resilience 1, accountability 2, resourcefulness 2,
  and proactiveness 2. Creativity was unexercised. Each authorized turn used
  one scripted Planner decision, one action review, and one Gmail classifier
  call. The restricted controls used two, two, and five scripted inference
  calls respectively, including schedule creation and status readback.
  The 15 calls reported 1,500 synthetic input and 450 synthetic output
  tokens. Active-check cancellation and autonomous model choice were outside
  the exercise. The review proposes delaying Desktop acknowledgement in a
  follow-up Dojo and checking that one creation receipt and one result
  remain visibly tied to the request in either arrival order.

## Regression verification

The focused Python suite passed all 106 cases in 103.34 seconds. It covered
the new Dojo, owner runtime registration, existing Inbox monitoring, Calendar,
Home Assistant MCP, separate Conversation, and Telegram and scheduled work.
The first run used the macOS default temporary directory and 11 MCP fixtures
could not bind their Unix sockets because the paths were too long. The rerun
used a short disposable pytest base directory under `/tmp`.
