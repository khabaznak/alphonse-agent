# Activity journal · Phase 3 efficiency follow-up

December 28, 2026 · [Original rehearsal](../README.md) · [Protocol](../../../../design/client-synchronization.md#activity-updates-within-a-watch) · [Dojo plan](../../../dojo-client-synchronization.md)

Jo has many completed tasks and is reading a garden plan. A route check
changes while the bench log is open. Updating that check should cost about
one card, preserve the open log and keep the draft in place. A deleted task
should disappear. Reconnecting must recover the authorized state.

## One fresh task in a busy journal

The daemon used **93.0% less process CPU** at 2,000 prior tasks. The
compact response data shrank by **99.92%**. A monitor comparison built
zero cards. The subsequent read rendered exactly one task and named
the evicted task. A request that lost its base received the entire
authorized projection again.

| Prior completed tasks | Mode | Compact data | Median process CPU | Median elapsed |
| ---: | --- | ---: | ---: | ---: |
| 200 | Original | 245,619 B | 15.3 ms | 59.4 ms |
| 200 | Incremental | 1,896 B | 4.7 ms | 7.4 ms |
| 2,000 | Original | 2,449,009 B | 137.6 ms | 137.0 ms |
| 2,000 | Incremental | 1,906 B | 9.6 ms | 11.7 ms |

[Five runs per size and mode](measurements.json) used the same synthetic
completed tasks in a fresh local owner daemon, SQLite database and Unix
socket pair. The original daemon and runner match the previous Phase 3
source hashes. The timer starts after the initial read and covers the new
event, notice and subsequent read. Process CPU includes Python server
threads and the in-process driver. Bytes count compact JSON for the data
field, excluding framing, notices and the request. The 50 ms coalescing
window, time spent in the initial read and concurrent test load affect
wall time. Other tests ran during the revised samples. Use CPU, render
counts and bytes to judge daemon work. These timings do not measure a
person's wait for a model answer.

**Limits.** Full reads on registration, reconnect or a missing base still
scale with the retained journal. The daemon visits the bounded indexes
and checks request positions again. A changed nonprogress UI journal
replaces that part in full. The client still enumerates retained tasks.
The 800 ms main cycle is unchanged. Phase 4 has not started.

An independent real-daemon run with 2,000 events including a different
owner's event transferred 1,908 B for one change and two evictions after
a 2,552,501 B initial read. In that loaded React fixture, reusing unchanged
task bubbles reduced timestamp formatting from 7,992 calls to one.
The single elapsed samples were 509 ms before memoization and 517 ms
after, including the adapter and DOM inspection. This does not establish
an end-to-end speedup at that size.

## What the Dojo checked

- **S3b.** Across 70 seeded batches the Tester's reconstructed cards,
  archives, order and latest event matched independent full reads. The
  journal tests covered eviction, changed request positions, status-only
  updates, missed revisions and reconnect. A task without a request
  previously moved when it updated across midnight. It now keeps the
  earliest progress time still retained by the journal.
- **S4.** Existing interruption tests covered acceptance, pickup, exact
  acknowledgement, withdrawn sources and changed questions. This
  optimization does not acquire a claim or deliver a reply.
- **S5a.** Either peer can lack incremental support. A dropped response,
  a mismatched base or a new generation must recover with a full read.
  The owner, scope and generation remain mandatory. Revocation withheld
  delayed replies. A guest event misrouted to the owner's channel and a
  guest's active work were initially visible through compatibility polling.
  The corrected owner-only poll withheld both.

Rollback originally resumed from a cursor whose cards had already been
cleared. Starting from zero restored the retained logs. Deleting a request
during compatibility polling originally left an archived log behind.
The daemon now filters deletion records and reports changes to the client
even when history is watched separately. Desktop rebuilds the legacy
progress list on deletion. An unsupported transition also clears the old
projection if the disconnect and fallback reach React together.

A stricter native test exposed two further failures. The sidebar reported
Idle even with a running fallback task. It now uses the same status input
as the card. The retry notice also reduced the compact timeline height
from 290 to 252 px while WebKit adjusted the scroll position for a removed
card. Desktop misread the 38 px gap as a deliberate scroll away from the
end. The scroll handler now follows removals as well as additions while
preserving the anchor for someone reading further up.

## Desktop review

The [final native rehearsal](native.json) passed 22/22 cases at 1120 × 760
and 760 × 600 with one observed renderer and page load per case. Document
areas measured 1120 × 728 and 760 × 568. In the three-task activity
fixture, the first read had 11 envelopes. The next three reads sent three
envelopes for a route change, zero for a cooler removal and four for a
completion. Reconnect sent a full eight envelopes for the two remaining
logs. The ordinary updates were visible in 28–39 ms with scripted IPC.

The [reading position](reading.png) stayed at 5.72 px with the same editor,
draft, focus and selection. The unrelated bench log [stayed open](completed.png)
through the changes. A fresh registration after reconnect recreated the
cards with collapsed details. The fixture deliberately scrolled to the end
for the reconnect capture. The separate tall-reply scenario exercised
position across reconnect. Both [rollback](rollback.png) and
[reauthorization](authorized.png) restored the entire running card while
following the end and the status read Working.

The Python regression run passed 205 tests. TypeScript checking and all
685 Desktop tests passed. The client-only projection test with 2,000 prior
tasks measured 25.46 ms initially and 1.39 ms for one replacement. It
verified object identity for every surviving unchanged card. This excludes
React rendering and IPC.

The native fixture exercised the real Tauri application and WebKit with
scripted socket responses and window lifecycle events. Independent tests
used real local sockets, SQLite and compiled Rust IPC with React in jsdom
and an adapter for the Tauri channel. Inference and Calendar were scripted
for the delivery regression. No live model, external provider, household
data, physical sleep or mobile client was involved.

## Independent verdicts

- **The Sensei passed S3b, S4 and S5a.** Ownership, resilience,
  accountability and proactiveness each scored 2/2. Preserving accepted
  work and draft intent, withholding inaccessible data and reporting an
  uncertain pickup were the key evidence. Insight, resourcefulness and
  creativity were unexercised. Next, interrupt an eviction during an
  owner switch and compare each recovered view with a fresh read.
- **The Tester passed the integration checks, 10/10.** Authorization,
  discovery, delivery, effect accuracy and recovery each scored 2/2.
  Nine probes covered mixed peers, lost replies, eviction, guest isolation,
  delayed denial, rollback and deletion. Four affected cases were repeated
  after the status correction. The final scroll adjustment was reviewed
  separately in WebKit.
- **The Critic passed the final Desktop candidate, 9/10.** Intent,
  consistency, status accuracy and recovery each scored 2/2. Usability
  scored 1/2. The compact reply selector is still small. The final review
  included 19 focused React checks and both native sizes after correcting
  the four clipped-card failures.
- **Flo passed S3b and S5a.** Necessity and outcome and cost each scored
  2/2. The measured cost justified retaining one incremental base per
  registration. Model discretion and feedback were unexercised.

## Reproduction

The [candidate hashes](candidate.sha256) cover this follow-up over
`72882699` with the original Phase 3 working changes. Use the
[native harness](../../../../../desktop/tests/reminder-watch/README.md)
on macOS. From the repository root, run the following checks.

```sh
for trial in 1 2 3 4 5
do
  .venv/bin/python -m pytest -qs tests/test_dojo_conversation_views.py -k busy_activity
done
.venv/bin/python -m pytest -qs tests/test_dojo_conversation_views.py \
  tests/test_dojo_conversation_delivery.py tests/test_desktop_owner_views.py \
  tests/test_owner_steering.py tests/test_owner_followups.py tests/test_owner_composer_drafts.py \
  tests/test_dojo_held_followups.py tests/test_agent_v2_ipc.py tests/test_desktop_questions.py \
  tests/test_dojo_desktop_views.py tests/test_dojo_reminder_watch.py \
  tests/test_owner_conversation_deletion.py tests/test_agent_v2_conversations.py \
  tests/test_conversation_read_projection.py
(cd desktop && node_modules/.bin/tsc --noEmit && node_modules/.bin/vitest run --maxWorkers=3)
out="$(mktemp -d /private/tmp/alphonse-activity.XXXXXX)"
python3 desktop/tests/reminder-watch/conversation.py "$out" --parallel 4
```
