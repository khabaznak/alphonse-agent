# Synchronization between Alphonse services and their clients

**Status** Phases 1–4 implemented for local owner Desktop, later phases proposed · December 28, 2026 · [Decision 012](../decisions.md#decision-012--event-driven-clients-and-authoritative-state-synchronization)

A person reading an earlier reply should keep their place when a reminder
changes. A phone waking after three hours should learn that a pickup has
already been covered. In both cases the client needs the latest authorized
view of a record. Start with small change notices and read that view again
when needed. Keep SQLite as the source of durable state.

## Starting point

At the start of migration [Desktop](../../desktop/src/App.tsx) scheduled a poll every 800 ms.
It passed separate activity and UI cursors. The [poll cycle](../../desktop/src/pollState.ts)
avoids overlapping main polls. Owner sessions also checked saved drafts,
steering and follow-ups. Individual views run additional timers.
The [Rust bridge](../../desktop/src-tauri/src/main.rs) opens a Unix socket
for each ordinary request and reads the response through end of stream.

Three details affect migration.

- The [daemon](../../alphonse/agent_v2/daemon.py) keeps filtered activity
  and UI journals in memory, retaining up to 2,000 entries each. A sequence
  gap can mean another audience saw an event. Neither cursor guarantees
  recovery across restarts or a long absence.
- Outside owner-only mode, `poll_desktop` can lease deliveries. Even
  [listing drafts](../../alphonse/agent_v2/owner_composer_drafts.py) can
  reconcile a submission receipt and persist the result. Inventory effects
  before removing any read loop.
- [Owner answer pickup](../../desktop/src/ownerConversation.ts) has its own
  one-time retrieval and exact-token acknowledgement rules. Preserve them
  independently of what a client has displayed or synchronized.

The [window investigation](../../desktop/tests/window-blink/findings.md)
distinguishes a visual interruption from a WebKit reload. Measure both.
Changing transport alone cannot correct forced scrolling or components
that clear themselves during refresh.

## Who owns a record

| Record | Authority | Who can receive an update |
| --- | --- | --- |
| Conversation, private reminder, personal task | The person's daemon | Devices authorized for that view |
| Household pickup or chore | Optional household service | Members and devices with access to the assignment |
| Request to call across homes | Sender's personal daemon in the first trial | Named recipient under a specific grant |
| Phone arrival rule | The phone | Local by default. A separate grant governs any disclosure |
| Reading position, unsent input, open panels | The current client | Local to the interaction |

One computer may host personal and household services. Keep their stores,
identities and access checks separate. The household service records shared
decisions without inference. If a driver cancels, finding a replacement
requires a coordinator with an explicit delegation. Hosting and administration
alone assign nobody that job.

Follow the [federation design](household-federation.md) for enrollment,
departure and disclosure. A person can keep using a personal Alphonse
without joining a household. Share only the selected record with its
audience. Keep private sources, credentials, memory, raw media and reasoning
checkpoints out of shared updates. An incoming notice grants no authority
and starts no reasoning turn by itself.

## Desktop communication

```text
React views  ↔  session store  ↔  synchronization client
                                         ↕
                                   Tauri / Rust
                           ┌─────────────┴─────────────┐
                     commands and reads         change notices
                     existing local IPC       persistent Unix socket
                           └─────────────┬─────────────┘
                                  Python daemon
                                         ↕
                              records and revisions
```

Rust owns the watch connection and its retries for each service session.
It passes ordered notices to the intended webview over a
[Tauri channel](https://v2.tauri.app/develop/calling-frontend/). Use a
separately bounded listener for watches. The [current IPC server](../../alphonse/agent_v2/ipc.py)
has a finite pool of request handlers. A slow subscriber must leave room
for cancellation and ordinary commands. Never hold a database transaction
open while waiting for a client.

The synchronization client owns subscriptions, refreshes and recovery.
Share a watch when two components need the same authorized view. Release
it when the last consumer leaves. Keep background delivery workers independent
of which panels are visible. React selects individual records from the store
and keeps stable row identities. Keep focus, unsent text and the visible
paragraph during a same-scope refresh. Follow replies at the bottom and
offer **New reply** when the person is reading earlier messages. Reserve
space for connection status so a transient failure cannot move the composer.

## Versioned protocol

Negotiate a protocol version and supported views on connection. Bind the
session to a verified peer. A client-supplied user ID, subscription handle
or transport address cannot grant access. Check the service, person, device,
current grants, resource and audience before subscribing, reading, notifying
or acting. Repeat the check for delayed work and retries.

| Message | Meaning | Example |
| --- | --- | --- |
| Command | Ask the authority to perform an operation | Accept pickup P at revision 4 |
| Query | Read current authorized state | Read the reminder list and its revision |
| Subscription | Register or release interest in a named view | Watch my reminders |
| Change notice | A subscribed view has changed | Watch W has reached revision 18 |
| Receipt | Evidence of a particular outcome | The host recorded acceptance of P |

### Start and refresh a watch

1. Register the watcher **before** reading. Assign an opaque handle and
   session generation. Scope the cache to the issuing service, person,
   device, audience and view parameters. A day change creates a new view.
2. Read the snapshot and its revision in one consistent transaction.
   Keep the highest advertised revision while a read is in flight.
3. Advance the affected view revision in the same transaction as the
   underlying change. Publish only after commit. Cover every writer,
   including jobs, grant changes and deletions. Schedule a recheck when
   time alone can change eligibility, such as a grant expiring.
4. Allow one read at a time per view. Collapse bursts into one pending
   refresh. Reject responses from a former session or scope. If the result
   predates a known change, fetch again before enabling affected actions.
   Ignore duplicate or older notices once the view has caught up.

For example, a cancellation can commit while the initial read is in flight.
These messages illustrate the ordering. The wire format remains open.

```text
Desktop → daemon    watch reminders
daemon → Desktop    ready W, generation G
Desktop → daemon    read reminders
daemon → Desktop    changed W, revision 18
daemon → Desktop    snapshot revision 17     (already stale)
Desktop → daemon    read reminders
daemon → Desktop    snapshot revision 18     (apply to G only)
```

Send only the handle and view revision in routine notices. Avoid global
counters that expose activity outside the audience. Revisions can skip
when notices coalesce. For large or rapidly changing views, consider
incremental updates after profiling. Apply a delta only to the exact base
revision it names. Recover from a mismatch with a fresh authorized snapshot.

### Recover and withdraw access

On wake, reconnect or a missed signal, compare scoped revisions. An
occasional lightweight revision check can catch a commit whose notification
was lost. Set its interval from the view's freshness needs and measured
costs. On overflow, daemon restart, restore or uncertain continuity, start
a new generation and read fresh snapshots. A revision is meaningful only
within its authority and generation. No durable log of every UI event is
required. Preserve important decisions and receipts in their own records.

Show stale state only where the view permits it. Preserve existing privacy
clearing on blur or loss of visibility. Revalidate permission even when the
data revision is unchanged. Give protected cached views a local access
deadline bounded by the grant's expiry and the permitted offline window.
If a revocation notice is lost, the next authorization check or local
deadline must still end access. On revocation, failed authorization or
expiry, close affected watches, clear protected content and pending notices,
and discard late reads. Recheck queued disclosures before sending. An
offline device cannot immediately know about remote revocation. Require
live verification for views that permit no offline access.

### Commands and evidence

For new retryable record changes, use a stable operation ID and an expected
record revision. The authority verifies current permission, then checks
for a prior result bound to the same principal, operation and intent.
Reject reuse with different input. For a new operation, check the revision
and store the change and receipt atomically. A stale competing acceptance
gets a conflict and the current permitted view. A lost response can be
reconciled without a second acceptance. A past receipt and the current
assignment may differ. After a backup restore, start a fresh generation
even if revision numbers repeat. If the restore may have lost a receipt,
keep the earlier operation unresolved until independent evidence settles
it. A missing receipt cannot establish that an operation never ran.

This rule covers records the service controls. After an uncertain external
send, look for independent evidence before attempting another effect.
Preserve distinctions between pending locally, accepted by a service,
received by a device, answered by a person, agreed and completed. A view
revision establishes none of these on its own. Follow [attention and
closure](attention-and-closure.md) when deciding what still needs a reply.

## Remote clients and offline work

Keep the owner socket local. A remote endpoint exposes only enrolled
operations. Try a short-lived, single-use invitation confirmed on a
trusted device. Bind the new device to a person and revoke it independently.
Keep administrative credentials off the joining device. Evaluate
[iroh](https://docs.iroh.computer/languages/kotlin) and a private Tailscale
pilot separately from the protocol. Test direct and relayed paths. Decide
key recovery, host transfer, retention, provider exposure and compatibility
before using real household data.

Prototype Kotlin and Compose for Android. By default the phone talks to
its personal daemon. Test a separate, narrow household grant so an enrolled
phone can accept a pickup while its personal daemon sleeps. If both roles
live on the sleeping Mac, show the change as pending. Recheck authority
and revision on reconnect before publishing it.

[Android can suspend networking](https://developer.android.com/training/monitoring-device-state/doze-standby).
Catch up on resume. Evaluate optional push as a minimal wake-up hint. For
opted-in local reminders, save the occurrence and expiry in advance, check
local permission and cancellation, and identify offline information as last
known. Wait for reconnection if current confirmation is required. An arrival
can prompt a question. Only an attributed report can establish what the
person said they did.

## Phase 1 reminder protocol

The [pilot evidence](../agent-loop/evidence/client-synchronization-phase-one/README.md)
covers the owner’s At hand widget and its use in the Reminders dialog.
The delivery worker still claims cues and acknowledges dismissal separately.
The main Desktop poll, other list checks and one-second countdown continue.

- [Rust](../../desktop/src-tauri/src/reminder_watch.rs) probes the command
  socket with a version 1 `ping` carrying `{"watch":"reminders"}`. Only the
  exact old ready reply selects five-second polling. The extra
  `reminder_watch: 1` selects a local Unix stream at the socket path plus
  `.watch`. To roll back, restart the daemon with
  `ALPHONSE_V2_REMINDER_WATCH=0`. Restore the default and reopen the view
  to negotiate again. A transport fault initiates recovery. A denial
  clears the view and ends that subscription.
- The [daemon](../../alphonse/agent_v2/reminder_watch.py) authenticates
  the local OS peer and active owner on registration and snapshot reads.
  The socket is the handle. Each registration gets a fresh generation.
  Only `ready`, `changed` and `heartbeat` with generation and revision, or
  `denied` alone, cross the stream. Phase 1 reserved eight stream slots separately
  from the 32 command slots. Phase 3 raised the stream limit to 12. A blocked send times out after one second.
  Tauri forwards metadata through a channel, ending watches on navigation
  or window destruction.
- `owner_reminder_watch_snapshot` takes the current user and generation.
  It returns the same authorized rows as `owner_reminder_snapshot`, plus
  the generation, revision and earliest applicable grant expiry. The
  [hook](../../desktop/src/reminderWatch.ts) drops superseded responses,
  guards actions during reconciliation, and invalidates the view on
  blur, suspension, lost authority, grant expiry and disconnection.
  A failed read gets one retry on the next live revision frame. Permission
  errors end the watch. Confirmations and cancellation receipts belong to
  the session that issued them.
- The pilot derives its version from the committed projection. It assigns
  a sequence number to each observed change in that projection within a
  generation. This differs from the target transactionally maintained
  revision above. An edit reversed before observation can disappear
  entirely. There is no history of changes to replay. Commands, receipts
  and delivery records remain authoritative.
- [SQLite commit hints](../../alphonse/agent_v2/database.py) wake the
  monitor after a local write that could affect its query. SQLite reports
  which tables and columns a statement accesses when preparing it. While
  a watch is open, new connections to that database record write targets.
  The read-only monitor records the columns its actual queries use,
  including nested authorization checks. No row values go into the filter.
  Inserts and deletes match at table level. Updates match on column.
  Retain the union over a connection's lifetime to cover cached statements.
  Older connections without metadata wake the watch conservatively.
- A fixed interval of up to 50 ms groups closely spaced hints. The same
  read-only connection checks `PRAGMA data_version` and current ownership
  at least every three seconds. Ignoring a hint never advances that
  baseline. An intervening commit, even from an external writer, prompts
  a comparison on the next check. Grant expiry schedules its own check.
  Every comparison uses a short transaction that ends before socket I/O.
  Client requests still read fresh authorized snapshots.
- Only changes visible to that owner advance the advertised revision.
  Heartbeats repeat that revision to catch lost notices. Rust detects a
  silent stream after five seconds and the UI clears a silent channel
  after six. These are recovery timers, independent of grant deadlines.

The [daemon efficiency rehearsal](../agent-loop/evidence/client-synchronization-phase-one/daemon-efficiency.md)
measures the remaining cost. Writes to shared inputs such as conversation
history can still cause a comparison per commit. The pilot was limited
to a local widget.

## Phase 2 shared Desktop views

[The client registry](../../desktop/src/clientView.ts) belongs to one
WebView connected to the local service. Consumers use React's
`useSyncExternalStore` and share a subscription, a current result and one
outstanding read for the same user, view, scope, time zone and read path.
The final unsubscribe closes the channel and retires its callbacks.
An older generation, audience or revision cannot replace the current one.
A change during a read queues at most one follow-up for the newest revision.
An interrupted manual refresh also gets a retry on the next heartbeat,
even at an unchanged revision. A failure clears the data. A denial ends
the subscription. Blur, suspension and loss of visibility retire reads
until the window is active again.

The [Rust bridge](../../desktop/src-tauri/src/reminder_watch.rs) probes
each view by name with version 1 `ping`. A `view_watch: 1` reply enables
`watch_view` on the local stream with `user`, `view` and `scope`. The command
`desktop_view_snapshot` takes those fields plus the stream generation.
The reply echoes them with a revision, data and any applicable grant
deadline. The daemon verifies the local peer and current active owner and
rejects a generation reused with a different scope. A stream carries the
same metadata-only notices as Phase 1. No remote endpoint is enabled.

| View | Scope and UI behavior | Disable on daemon restart |
| --- | --- | --- |
| Household | `include_personal` is a required boolean. Switching audiences clears the old cards. Opening a record requires a fresh membership or task check. | `ALPHONSE_V2_HOUSEHOLD_WATCH=0` |
| Work | Empty scope. Filter the authorized dashboard by member locally. A missing member leaves the selection unavailable until the user changes it. | `ALPHONSE_V2_WORK_WATCH=0` |
| Agenda in Work | `start_day` inclusive and `end_day` exclusive, 1–42 civil days. The displayed week can share the current week’s read. | `ALPHONSE_V2_AGENDA_WATCH=0` |
| Reminders | At hand and Work share the existing owner watch. Watched Desktop rows include `series_id`, null for a single reminder. | `ALPHONSE_V2_REMINDER_WATCH=0` |

Only an exact older ready response selects compatibility reads. Each
workspace falls back independently to its previous 30-second read.
Work uses its paginated Desktop reminder list when the reminder watch
is unavailable or a Phase 1 response omits recurrence metadata. The
widget keeps its own five-second fallback when unsupported. Restore
the default and reopen or refocus to negotiate again.

[Local projections](../../alphonse/agent_v2/desktop_views.py) bind the
existing store queries to one read-only SQLite transaction. The Household
question query omits expired requests without expiring tasks. Local
midnight and pending question deadlines wake the monitor even without a
write. Generation timestamps do not advance Household revisions. Active
delegated schedules must still pass the widget's permission checks.
Workspace snapshots and the current daemon's legacy workspace reads
include the earliest expiry of a returned grant-bound row. The client
clears at that deadline even during a stalled read. Older daemons that
omit deadlines cannot provide this guarantee. A cancelled schedule may
still appear in owner history.

The local Agenda monitor never requests provider data. The separate
`desktop_calendar_overlay` command checks the owner and time zone before
and after the existing authorized Calendar read. It retains a 30-second
refresh cycle and reacts to configuration changes. While sources load
or fail, Work preserves available entries and withholds definitive totals
and empty-day claims. Legacy Agenda still combines both sources.

The [Phase 2 Dojo report](../agent-loop/evidence/client-synchronization-phase-two/README.md)
covers the measured scope. At this stage the 800 ms Desktop cycle, conversation,
commitments, owner recovery, cue pickup and acknowledgements continued.
Cross-device identity, mobile transport and federation remain open.

## Phase 3 owner conversation

[Desktop](../../desktop/src/conversationViews.ts) asks for four independent
views on the existing local channel. Each requires the verified local peer,
active owner and owner-only daemon. This keeps the general daemon's task
question registration, delivery leases and other legacy behavior intact.
This phase grants no remote access. The bridge and listener each allow 12
watches for the eight view types and overlapping scopes during navigation.

| View | Authorized state | What prompts a new read |
| --- | --- | --- |
| `conversation` | Selected local day, up to 500 messages, including rechecked cards | History, deletion, access changes or the next personal grant expiry |
| `activity` | Current status, latest owner event, progress by task and visible UI cards | Runtime event or status wake, database change or heartbeat reconciliation |
| `questions` | Confirmed owner questions, including monitor decisions | Changes in the delivered question, reply, dismissal or eligibility |
| `owner_work` | Saved drafts, steering and held follow-ups | Receipts or work changes, including three-second status checks for live references |

The [daemon](../../alphonse/agent_v2/desktop_views.py) binds the stores used
for each projection to a read transaction. In-memory event wakes carry no
payload. A separate renderer derives cards from the bounded journal without
advancing the old client's cursors. See the [initial rehearsal](../agent-loop/evidence/client-synchronization-phase-three/README.md)
and the [activity follow-up](../agent-loop/evidence/client-synchronization-phase-three/activity/README.md).

A [read of saved work](../../alphonse/agent_v2/desktop_owner_views.py) can
recognize an immutable submission receipt. Only commands persist resolution,
claim work or perform recovery. A saved draft alone starts nothing. Desktop
keeps the visible paragraph anchored unless the reader is following the
newest message. It preserves the unsent draft independently of the selected
day's history. Both history paths advance the display cursor only through
the greatest sequence returned. Only current decisions count toward Needs
your input. Work and the composer send the selected version of a live
monitor decision and preserve the draft if that version is gone.

The [delivery path](../../desktop/src/ownerConversation.ts) remains serialized.
A notice cannot collect an answer. After an uncertain pickup, Desktop checks
status and reports uncertainty. It can retry an acknowledgement only with
the original token. An acknowledgement records client receipt and provides
no evidence of a human read. A delayed pickup cannot populate a retired
view. Calendar and Gmail replies come from checked history after receipt,
so an old acknowledgement cannot restore withdrawn content. A current
daemon supplies access deadlines on both watched and compatibility reads.
An older daemon without deadlines cannot guarantee immediate removal at
expiry. Explicit denial clears the affected view and offers a retry.

Each view falls back independently on an explicit unsupported response.
Set the corresponding daemon variable to `0` and reconnect to exercise
rollback. The variables are `ALPHONSE_V2_CONVERSATION_WATCH`,
`ALPHONSE_V2_ACTIVITY_WATCH`, `ALPHONSE_V2_QUESTIONS_WATCH` and
`ALPHONSE_V2_OWNER_WORK_WATCH`. A capable client signals which history and
activity work the main poll can skip. It also stops the recurring question,
draft, steering and follow-up list requests for supported watches.

Phase 3 retained the 800 ms cycle. Remaining responsibilities included connection
state, active owner readback and waiting requests, answer pickup and delivery,
widget coordination and legacy paths. Recovery can rebind a claim and stays
separate from passive observation. The [activity rehearsal](../agent-loop/evidence/client-synchronization-phase-three/activity/README.md)
measured the cost of journal replay before retiring the cycle.

### Activity updates within a watch

The [activity journal](../../alphonse/agent_v2/desktop_activity.py) retains
2,000 events. For the current owner, the monitor compares event sequences,
the first retained progress time per task, request dates and positions, task
order, visible UI sequences and status. It joins the request positions in
one query. It checks deletion records using an index on owner and source
digest. It builds no cards. The daemon keeps the most recently observed
index and the index of the last snapshot it prepared for that registration.
They can differ if several changes arrived before a read.

The first read is complete. Its `progress_count` is the number of task
progress envelopes at the front of `ui_events` and advertises support for
incremental reads. Older clients still receive a complete stream. A client
with a retained result can supply `base_revision` on its next activity read.
Authorization, generation, scope and database identity checks apply to
every read. A missing or mismatched base produces a new full snapshot.
A new registration always starts from scratch.

- A matching response echoes the base and replaces each changed task as a
  unit. `removed_tasks` drops evicted or deleted logs. A terminal closure
  instead preserves its final work log. `task_order` corrects ordering if
  pruning a task's earliest entry changed its relative position.
- `reuse_ui` preserves the separate UI cards while their journal is
  unchanged. Otherwise the suffix replaces them. The current activity
  event, cursors and status accompany both forms.
- [Desktop](../../desktop/src/activitySnapshot.ts) verifies the response
  against the exact retained result before publishing it. Unchanged tasks
  keep their card objects. A malformed update discards the base and requests
  a full read. Superseded or unauthorized sessions cannot apply late results.
- On fallback, Desktop clears the old projection and replays both legacy
  cursors from zero. When polling activity alongside watched history, the
  current daemon still returns the deletion revision so that a removed
  request invalidates legacy progress. A fully watched pair skips this read.

This reduces routine card construction and transfer. It still scans bounded
indexes and rebuilds the complete authorized view on recovery. Scope this
optimization to activity until another view shows a comparable measured cost.

## Phase 4 local Desktop session

The normal Tauri owner client starts a [session watch](../../desktop/src/desktopSession.ts)
after resolving the current user. It can start while disconnected. The first
authorized snapshot establishes the connection. The remaining subscriptions
then open by audience and view. The local bridge and listener still allow
12 simultaneous registrations each. Session is the ninth view type.

The scope is empty. The daemon checks the local peer, owner-only mode and
current owner. The snapshot contains the daemon identity, active waiting
and readback IDs for this owner, mascot context and a delivery revision.
The revision is a per-owner, in-memory hint within a daemon lifetime.
Ready, failed, waiting and readback changes can wake Desktop without
sending answer text, tokens or a task list over the notice channel.
The listener compares the current state on signals, deadlines and heartbeats.
A quiet heartbeat causes no Desktop read. A new generation requires
a fresh authorized snapshot. Blur retires the subscription. Denial withholds
the session and offers **Retry session**.

### Delivery and recovery

- Session observation cannot lease an outbox item, restore a claim, accept
  a follow-up, take an answer or acknowledge it. Desktop serializes command
  receipts and wakeups through one runner. Only a tracked request, a confirmed
  waiting or released request, or an explicit recovery action can lead to pickup.
- A three-second check covers outstanding work, background deferrals and
  the permitted retry of an acknowledgement. It stops when settled. Before
  starting a one-time pickup, check that the authorizing session and history
  are still current. A pickup already in progress may finish after blur.
  Rendering requires current access. An unknown pickup stays uncertain.
  Only the original token can confirm delivery. A receipt refreshes recovery
  and outstanding decisions so a delivered answer cannot remain actionable.
- Shutdown can leave a worker lease marked `processing` after the loop has
  recorded cancellation. Check the current owner's matching history and
  checkpoint before reporting that outcome. A verified cancellation closes
  only that request, frees its recovery slot and appears in history and the
  Work log. Desktop refreshes authorized history for the label. A cached
  notice cannot establish the outcome. Preserve any separate schedule receipt.
  When a reply, pickup or action remains unresolved, retain its recovery
  path and show uncertainty. These reads neither rewrite the lease nor
  repeat the request. See the [restart rehearsal](../agent-loop/evidence/client-synchronization-phase-four/cancellation/README.md).
- Recovery stays an explicit command because it can rebind an expired claim.
  Separate capability, recovery and commitment checks remain on their existing
  ten-second schedules. Reminder and scheduled-result workers retain their
  distinct delivery responsibilities.
- Widget context refreshes on session, drawer and requested widget changes.
  A visible bound skill widget also rechecks external files and access every
  three seconds. Reads are serialized separately from delivery. Discard
  retired, wrong-member or wrong-daemon responses.

### Compatibility and rollback

An older peer, generic daemon or explicit session rollback keeps the single
legacy cycle. Set `ALPHONSE_V2_SESSION_WATCH=0` on the daemon and reconnect
to negotiate it. Disabling a live watch can first invalidate access. Retry
or reconnect to negotiate again. Unsupported activity or history also
requires the legacy cycle, with watched fields skipped. Questions and saved
work can use their own legacy commands independently. The generic outbox
has one lease consumer and acknowledgements identify the exact attempt.
A denied, malformed or disconnected watch grants no fallback authority.
The [Phase 4 Dojo record](../agent-loop/evidence/client-synchronization-phase-four/README.md)
maps each responsibility to its recovery path and measurements.
Remote clients still require the separate identity work in Phase 5.

## Implementation phases

Use the [Dojo plan](../agent-loop/dojo-client-synchronization.md) to judge
each step. Negotiate support per view. An older daemon can keep the existing
poll path. During comparison, keep any second observer read-only and isolated
from delivery. In normal use select one refresh path per view. Roll back a
view by closing its watch, invalidating in-flight reads and restoring the
previous authorized refresh path. A permission denial ends access and
never triggers compatibility fallback.

| Phase | Change | Evidence before expanding |
| --- | --- | --- |
| 1. Prove a watch | Replace the [At hand widget's](../../desktop/src/ReminderWidget.tsx) five-second read of the [reminder snapshot](../../alphonse/agent_v2/owner_reminder_snapshot.py). Keep the local countdown and delivery workers. | S1–S2 and S5a. Quiet idle view, recovery after loss, fallback and unchanged cue and acknowledgement counts. |
| 2. Share client state | Centralize subscriptions and connection recovery. Migrate Household and work views independently. | S2, S3a and S5a. Stable layout, shared reads, correct clearing on scope changes. |
| 3. Migrate conversation | Cover questions, activity, history and owner work. Separate answer pickup and acknowledgements from rendering. | S3b, S4 and S5a. Reader keeps their place. Pending decisions stay actionable. An interrupted answer is recovered safely. |
| 4. Retire general polling | Map every poll responsibility to a tested replacement. Remove the 800 ms cycle for capable peers. | S1–S5. Delivery, recovery, fallback and cancellation survive under load. |
| 5. Establish remote identity | Enroll and revoke disposable devices on a restricted endpoint. | S6. No inherited owner powers or stale access. |
| 6. Rehearse federation | Try a cross-home callback first, then competing pickup offers and departure. | S7–S8. Selective disclosure, one confirmed assignment and explicit handoff. |
| 7. Rehearse Android | Exercise local reminders, interrupted synchronization and optional direct household access. | S9. Compare simulated behavior with locked-device, reboot and permission tests. |
