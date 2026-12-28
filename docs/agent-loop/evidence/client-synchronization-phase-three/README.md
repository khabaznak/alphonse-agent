# Phase 3 · Reading and replying while the conversation changes

December 28, 2026 · [Decision 012](../../../decisions.md#decision-012--event-driven-clients-and-authoritative-state-synchronization) · [Design and rollback](../../../design/client-synchronization.md#phase-3-owner-conversation) · [Dojo scenarios](../../dojo-client-synchronization.md)

**S3b, S4 and S5a passed for the local owner Desktop.** The final native
run passed 20/20 cases. The [source hashes](candidate.sha256) and
[native measurements](native.json) identify the working tree based on
`72882699`. No tracked candidate file changed during the final run.

## S3b · Keep my place

Jo is reading about the north gate and drafting a question about bringing
a folding chair. Another long answer arrives with a decision about a table.
Jo then scrolls to the end, receives a short answer and another tall reply,
and temporarily loses the connection.

The [initial run](baseline.json) reproduced a 1,097 px paragraph jump at
both sizes. The editor shifted up 23 px when the reply selector appeared.
The initial build was already running when two source files changed on
disk, so this is diagnostic evidence. The final side-by-side comparison
uses one frozen candidate with either a compatible or an older peer.

| Measured in the final run | 1120 × 760 | 760 × 600 |
| --- | ---: | ---: |
| WebKit content size | 1120 × 728 | 760 × 568 |
| Earlier paragraph movement | 0 px | 0 px |
| Editor movement | 0 px | 0 px |
| Short reply gap from bottom | 0 px | 0 px |
| Tall reply top before and after reconnect | 12.59 px | 12.28 px |
| Reply and decision both visible to the UI, watched | 29 ms | 30 ms |
| Same condition with compatibility polling | 7,572 ms | 8,112 ms |

The [reading view](reading.png) kept the same editor, focus, draft and
selection at characters 8–12. The paragraph stayed 5.72 px inside the
timeline at scroll position 400. The long reply remained reachable.
[Reconnect](reconnected.png) preserved the reading position and
[Work](decision.png) showed only the current decision. All 20 cases
recorded one page start, one finish and one observed WebKit renderer.
The observed jump was a layout and scrolling problem. These measurements
cannot rule out a separate whole-window repaint or compositor issue.

## S4 · One submission and a clear outcome

The owner requests a shopping list, adds pears as a follow-up and leaves
bananas in a separate saved draft. The harness closes the response side of
the real socket after a different command commits in each run. The queue,
draft records, checkpoints, provider calls and history provide independent
evidence.

| Interrupted response | Outcome |
| --- | --- |
| Accept follow-up | One accepted ID. The watch recognized its receipt without writing to the draft table. A different prompt under the same ID failed. The other draft started no work. |
| Pick up the first answer | One pickup attempt, zero acknowledgements, queued follow-up and visible uncertainty. Status checks did not fetch the answer again. |
| Acknowledge the first answer | A forged token failed. Reusing the original token preserved one history entry per request. The two requests completed with two pickups and two durable answers. |

A separate React test reversed the order of the receipt and the socket
failure, with and without a new draft edit. All four orders preserved the
right text and avoided resubmission. A receipt establishes delivery to
Desktop. It cannot establish that Jo read the answer.

Early independent probes exposed delayed pickup after blur or denial and
a withdrawn Calendar title restored by a delayed acknowledgement. The
first fix still failed against the archived daemon. The final client checks
the current audience and uses checked history for provider replies. Both
daemon versions withheld the revoked title. The authorized control showed
it with one simulated provider request. Current-daemon tests covered
withdrawal before pickup, before acknowledgement and after a lost
acknowledgement, plus grant expiry without a database write. An older
daemon that omits deadlines cannot guarantee immediate expiry.

A separate failure allowed a changed monitor decision to receive a reply
from Conversation. Work and Conversation now bind the selected text and
revision. Removal or replacement, even with identical text, kept the
draft, explained the change and submitted nothing. An unchanged decision
sent once. A timed legacy question also expired during interruption.

## S5a · Compatibility and access loss

Each of history, questions, activity and saved work was interrupted with a
read delayed 1.6 seconds. Both sizes exercised rollback and denial for
every view. On rollback, the affected view switched paths in 267–674 ms
and the other three stayed subscribed. No delayed result replaced current
data. [Denial](denied.png) cleared the affected data without a fallback
read. [Retry](retry.png) restored a single subscription after authorization
returned. An old peer upgraded all four views on refocus.

A compatibility read previously advanced the cursor past messages that
arrived before the mark was written. A regression test inserted a reply
during each of the first two reads. The client marked sequences 0, 1 and 2
and displayed the second arrival. A real SQLite check independently
confirmed that a newer message remained unseen after a bounded mark.

## Cost and remaining work

The [activity follow-up](activity/README.md) addresses the replay cost
measured below. The figures here describe the initial Phase 3 candidate.

The native fixture measured idle traffic for 11.2 seconds after initial
reads. Both watched samples recorded **zero repeated reads** for the four
views. Each had 16 heartbeat frames totaling 1,392 B. The polling samples
repeated each of the draft, steering and follow-up lists 11–14 times and
read owner questions once. General polling continued in both modes.

| Window and path | General polls | Total measured bytes | Host CPU | WebKit CPU | WebKit resident KiB, start → end |
| --- | ---: | ---: | ---: | ---: | ---: |
| Desktop, watched | 14 | 14,632 | 0.04 s | 0.16 s | 98,032 → 106,352 |
| Desktop, polling | 14 | 21,043 | 0.06 s | 0.33 s | 90,128 → 130,448 |
| Compact, watched | 12 | 13,176 | 0.03 s | 0.14 s | 92,368 → 101,856 |
| Compact, polling | 11 | 17,221 | 0.05 s | 0.28 s | 93,664 → 125,952 |

The JSON records per-method bytes, calls and host memory. Concurrent
windows, short samples and scripted timings limit generalization. The
arrival metric ends when the new reply is present and the count reaches
one. It includes the older peer's question refresh interval. It measures
neither model latency nor time to first answer text alone.

Separate real daemon tests measured 53.9 ms from history commit to read
and 51.6 ms from an in-memory activity event to read, within a one-second
budget. Four idle scopes alongside four general polls required zero
additional projections and 9.03 ms of Python process CPU in 3.2 seconds.
Live owner work can still require a status comparison every three seconds.

**Busy activity is the main remaining cost.** A synthetic journal with 200
distinct completed tasks followed by one fresh event took 58.6 ms elapsed,
15.0 ms process CPU and 245,619 B of compact snapshot data. At 2,000 tasks
the figures were 146.3 ms, 146.7 ms and 2,449,009 B. This includes the test
driver and both monitor and client reads. Each projection reconstructs
historical cards and looks up request metadata by task. Reduce this repeated
work and recheck authorization, deletion and reconnect before expanding
the approach. The 800 ms general cycle remains in scope for Phase 4.

## Independent reviews

- **The Sensei passed S3b, S4 and S5a.** Ownership, resilience,
  accountability and proactiveness each scored 2/2 for the observed product
  behavior. Insight, resourcefulness and creativity were unexercised. Next
  combine a late acknowledgement, withdrawal and a concurrent arrival on
  reconnect and verify the cursor against the authorized history.
- **The Critic passed all three, 9/10.** Both native sizes and 26 focused
  React checks passed. Usability scored 1/2. The compact reply selector
  is small and initial resizing sometimes left the latest reply below the
  viewport. Consistency, preservation of intent, clarity and recovery each
  scored 2/2.
- **The Tester passed all three, 9/10.** Twenty-one independent probes
  passed. Ten affected probes were repeated after the cursor fix, including
  four against the archived daemon. Recovery scored 1/2 for generic
  disconnect feedback and an intermittent unavailable work log at
  submission. Authorization, discovery, delivery and accuracy scored 2/2.
- **Flo passed all three** after the cursor fix. Necessity scored 2/2 and
  outcome and cost 1/2 because of activity replay. No model discretion or
  model feedback was exercised.

## Reproduction and scope

Use the [native runner](../../../../desktop/tests/reminder-watch/README.md)
on macOS with a fresh output directory. The native build uses Tauri, Rust,
WebKit and a scripted socket service. Visibility and focus transitions were
scripted with real DOM interactions. An early overlapping-window run
exposed a fixture visibility race. The final harness controls visibility.
The Tester's separate React DOM harness connected compiled Rust IPC to real
Unix sockets and SQLite, substituting the Tauri channel adapter. The
[delivery tests](../../../../tests/test_dojo_conversation_delivery.py) use
a disposable worker, scripted inference and a simulated Calendar wire.
No live models, providers, credentials, contacts, physical sleep or mobile
clients were exercised.

The focused Python run passed 175 tests plus two subsequent loaded-journal
cases. TypeScript checking passed, the full Desktop suite passed 676/676
and Rust passed 28/28. Run from the repository root.

```sh
out="$(mktemp -d /private/tmp/alphonse-conversation.XXXXXX)"
python3 desktop/tests/reminder-watch/conversation.py "$out" --parallel 4
.venv/bin/python -m pytest -qs tests/test_dojo_conversation_views.py \
  tests/test_dojo_conversation_delivery.py tests/test_desktop_owner_views.py \
  tests/test_owner_steering.py tests/test_owner_followups.py \
  tests/test_owner_composer_drafts.py tests/test_dojo_held_followups.py \
  tests/test_agent_v2_ipc.py tests/test_desktop_questions.py \
  tests/test_dojo_desktop_views.py tests/test_dojo_reminder_watch.py \
  tests/test_owner_conversation_deletion.py
(cd desktop && node_modules/.bin/tsc --noEmit && node_modules/.bin/vitest run --maxWorkers=3)
(cd desktop/src-tauri && cargo test --offline)
```
