# Phase 4 · Retiring the general Desktop poll

December 28, 2026 · [Decision 012](../../../decisions.md#decision-012--event-driven-clients-and-authoritative-state-synchronization) · [Design and rollback](../../../design/client-synchronization.md#phase-4-local-desktop-session) · [Dojo scenarios](../../dojo-client-synchronization.md)

**S1 through S5 passed for the local owner Desktop.** A compatible pair
starts from an authorized session and runs without the 800 ms general
poll. Existing delivery workers and targeted checks remain. An older
peer or generic daemon can still use the original cycle.

The [S5b cancellation follow-up](cancellation/README.md) resolved the
conflicting shutdown feedback recorded in the original review below.

Jo is planning a picnic. While reading about the entrance and drafting a
question about chairs, Jo needs to receive an answer, keep a reminder and
decide whether to bring the mat. After reconnection the [work in progress](restored.png)
and [answer about the gate](recovered.png) are visible. The mat question
is still open in Work. An acknowledgement proves delivery to the client.
It does not establish that Jo read the answer.

## Measured traffic

Each sample covers 11.2 seconds after initial reads in the same native
build. Both compatible windows recorded one initial read per core view,
zero recurring reads for those five views, zero idle widget reads and 20
heartbeat frames. The [Phase 3 watched build](../client-synchronization-phase-three/README.md#cost-and-remaining-work)
still made 14 and 12 general requests in comparable windows.

| Native window | Peer | General polls | Measured bytes | Host CPU | WebKit CPU | Reply and decision visible |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1120 × 760 | Compatible | 0 | 4,788 | 0.06 s | 0.05 s | 30 ms |
| 1120 × 760 | Older protocol | 14 | 21,043 | 0.09 s | 0.38 s | 7,548 ms |
| 760 × 600 | Compatible | 0 | 4,788 | 0.06 s | 0.06 s | 30 ms |
| 760 × 600 | Older protocol | 14 | 21,043 | 0.09 s | 0.36 s | 7,434 ms |

[Native traces](conversation.json) count request, response and watch bytes.
The combined arrival measurement ends when both the new reply and the
decision count are available. It includes the older question refresh
interval. These short, concurrent samples cannot predict model latency,
battery use or typical CPU savings. An independent [real IPC run](bridge.json)
found 25 separate timer, delivery and maintenance requests over 11 seconds,
with zero extra session, widget or general reads.

## S5b · Where each responsibility went

| Responsibility | Trigger and recovery | Compatibility and observed result |
| --- | --- | --- |
| Connection, owner and restart | Session snapshot on registration. Reconnect with a fresh generation. Discard old replies on blur, denial and replacement. | An unsupported session enables one general poller. [Denial](deny.png) withheld data until retry. A real daemon upgrade switched back to watches. |
| Activity, work logs and status | Activity revision and bounded incremental read. Rebuild after a missed base, deletion or restart. | Poll cursors restarted at zero on rollback. One new task after 200 or 2,000 tasks used one card and 1,896 or 1,906 bytes respectively. |
| Waiting work, readback and appearance | Session exposes current owner IDs and mascot context. Reauthorize status before adopting work. Recheck active state on deadlines. | Legacy fields remain available. A separate scripted probe matched all 42 readback comparisons, 12 active. A held Calendar request woke on completion and a failed worker cleared its active appearance. |
| Questions and expiry | Questions watch and grant deadlines. Verify the selected question revision at submission. | Separate list fallback. Replaced or expired decisions could not submit stale text. The unanswered mat decision survived restart. |
| Conversation history and cursor | Authorized day snapshot on change. Restore the reading anchor after withdrawal and reauthorization. | General poll supplies the legacy unseen signal. Bounded cursor writes preserved arrivals between read and mark on empty and populated days. |
| Drafts, steering and follow-ups | Owner work snapshot, command receipts and released-item status. Reconcile by immutable ID. | Separate legacy lists. Lost add receipt produced one accepted follow-up. A saved draft alone dispatched nothing. |
| Answer pickup and recovery | Session hint, command response and a three-second check while eligible work is pending. Recovery list remains separate because it can rebind a claim. Refresh it after acknowledgement. | Old poll drives the same guarded commands. The real daemon restored both active and expired claims. The scripted restart produced one pickup and one matching receipt in each window. |
| Generic queued deliveries | Only the legacy client leases a completion. Confirm each acquisition with its client, outbox ID and attempt. | Lost request or reply was tested across real daemon restart. Native attempts 1 and 2 showed one copy. Owner watches and owner fallback never leased the generic item. |
| Widgets and external files | Session, drawer and requested widget changes. Revalidate visible bound skill widgets every three seconds. Ignore retired responses. | Legacy inline or deferred context. Garden notes changed at restart and completion. Four stalled reads left cancellation available. |
| Reminder cues and scheduled delivery | Dedicated workers keep the existing claim and receipt protocols. Countdown stays local. | Watched and legacy reminders each produced two cues and two acknowledgements across open and closed drawers. Restart produced one cue and one receipt. |
| Maintenance | Existing capability, commitment and recovery checks continue at ten seconds. Timer, scheduled-result, integration and Calendar checks keep separate schedules. | The method traces show these remaining calls. The idle result measures retirement of the general cycle only. |

## Dojo outcomes

- **S1 and S2** · [24 reminder cases](reminders.json) passed. Focus survived a
  burst with one outstanding and one catch-up read. Over 16.5 seconds the
  watched reminder list needed no repeated read. Visible cancellation took
  19–21 ms. Real socket recovery took 3.063 s after a dropped notice and
  3.005 s after an external commit. Cancellation took 5 ms under backpressure
  and 1.6 ms with four stalled widget requests. Restoring a prior generation
  could not revive stale rows.
- **S3a** · [50 workspace cases](workspaces.json) passed. Shared consumers
  retained one registration. Household, Work and Agenda had no repeated
  idle snapshot over 31.6 seconds. Missed changes recovered in 2.011–2.752 s.
  Private rows cleared on access changes. A departed member and an incomplete
  Calendar stayed explicit.
- **S3b** · The reader kept the draft, selection, focus, composer and earlier
  paragraph. Following a short reply still reached the bottom. The watched
  tall reply stayed 12.59 px below the top through reconnect. A different
  task's update preserved the open work log.
- **S4** · Losing pickup left one attempt, zero acknowledgements and explicit
  uncertainty. A lost acknowledgement permitted the exact token only. Two
  accepted requests produced two answers. Delayed status after blur could
  not start pickup. Withdrawal withheld the private Calendar title. Both
  Work and Conversation refused a replaced monitor question even when its
  text was identical.
- **S5a and S5b** · The [30 conversation cases](conversation.json) include
  per-view rollback, denial, reconnect and the legacy lease. Unsupported
  questions or saved work did not restart general polling. History,
  activity and session rollback did. A delayed old waiting ID was ignored.
  In the real daemon rehearsal a listener restarted during active work,
  then a full daemon replacement recovered the uncollected answer while
  preserving a reminder and a question. Two scripted decisions produced
  four history rows and an empty queue. Both real-time and advanced
  claim-clock variants passed.

## Failures, fixes and independent review

1. The initial native run passed 27 of 28 checks. A late line wrap moved
   the [compact legacy reply](before-wrap.png) to −9.41 px. Desktop now
   preserves the inset while the reply resizes, until the reader moves.
   The [final reply](long.png) held 12.28 px on that path.
2. The Tester found a stale **Show answer** action after a confirmed receipt.
   An immediate recovery read now supersedes the earlier result. The repeated
   restart showed one answer and no stale action.
3. The Critic put the first 30/30 rerun on **HOLD**. The [desktop viewport](before-recovery.png)
   showed the oldest message while the answer was below the fold. A delayed
   scroll event after log expansion could cancel following. Desktop now
   distinguishes its own bottom jump from a reader's scroll. The native
   fixture requires the actual progress and answer text inside the viewport.
   Both sizes passed. Manual scrolling still takes precedence.
4. Running all suites simultaneously produced five Desktop failures, a
   teardown error and two Python failures. One subscription test expected
   the next frame to be a change even when a valid heartbeat came first.
   It now accepts unchanged heartbeats within the original five-second
   budget and still requires a newer revision. The separate yield timeout
   and Desktop failures cleared on staggered reruns without increased limits.

**The Sensei gave PASS for S1, S2, S3a, S3b, S4, S5a and S5b.** Ownership,
resilience and proactiveness scored 2/2 each. Accountability scored 1/2.
A separate clean shutdown during scripted inference cancelled work. The
work log reported cancellation while the composer advised reopening
Desktop because it could not confirm the outcome. The next rehearsal
should distinguish proven cancellation from unknown delivery, then send
a fresh request without repeating an earlier pickup. Scripted decisions
did not exercise model insight, resourcefulness or creativity.

**The Critic gave PASS, 9/10** after clearing the hold. All 104 native
cases had one page start, finish and renderer. The final 70 focused checks
included 40 independent probes. The remaining clarity suggestion is to
place **Retry session** beside the alert explaining the failure.

**The Tester gave PASS, 9/10** across 17 independent probes using React in
jsdom, compiled Rust IPC and real daemon sockets. Affected probes ran again
after the acknowledgement fix. Some fixture work-log reads were unavailable.
Flo endorsed the command separation and requested the pre-expiry restart and
staggered reruns recorded above.

## Reproduction and limits

The [source manifest](candidate.sha256) identifies the reviewed files in
the working tree based on `72882699`. Follow the [native runner guide](../../../../desktop/tests/reminder-watch/README.md)
using fresh temporary homes. Run the suites separately on a logged-in Mac.
The desktop and compact windows were 1120 × 760 and 760 × 600, with content
areas 1120 × 728 and 760 × 568. The reminder and workspace builds preceded
the final conversation-only scroll fix. All 30 conversation runs and the
focused scroll checks exercised that fix.

- TypeScript passed. Desktop passed 695 tests in 91 files. Rust passed 28.
- [Python selection](python-tests.txt) passed 224 checks. Five additional
  [cost checks](reminder-cost.txt) recorded zero full idle reminder projections,
  one per unrelated burst and three over 10.5 seconds of steady writes.
  Conversation writes still caused 30 projections for 30 messages.
- Native Tauri used scripted peers and lifecycle events. Separate real
  daemons used disposable SQLite, Unix sockets, simulated providers,
  scripted inference and controlled lease clocks. The compatibility cases
  exercised protocol behavior. No external service, real household,
  live model, OS notification delivery, physical sleep or remote device
  participated. The lease test kept the client mounted across daemon
  restart. One renderer and navigation per case cannot rule out compositor
  flicker or establish the cause of the originally reported blinks.
