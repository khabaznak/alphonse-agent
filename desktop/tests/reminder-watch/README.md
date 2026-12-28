# Native Desktop watch Dojo

Run from the repository root on a logged-in macOS desktop with Xcode command
line tools, Python 3, Node, the Desktop npm dependencies and a warm Cargo cache.
Use a fresh output directory. The application windows are visible.

```sh
python3 desktop/tests/reminder-watch/run.py "$(mktemp -d /private/tmp/reminder-dojo.XXXXXX)" --parallel-sizes
```

Omit `--parallel-sizes` to run one window at a time. For a focused check, append
`--cases local receipt --sizes compact`. A failed assertion, missing screenshot,
extra page load or changed renderer PID fails the run.

The runner builds a temporary copy of the current Desktop. Vite embeds the
production frontend bundle in a debug Tauri binary. The copy uses an incognito
WebView, a distinct application ID, no bundled sidecar and a test-only capture
command. Every case has its own temporary home and Unix sockets. All daemon
responses, reminders, owners, delivery effects and Telegram operations are
synthetic. No model or provider runs. The real application, Rust channel, socket
transport, widget and delivery workers run. For daemon behavior use separate
real IPC tests as described in the [Dojo plan](../../../docs/agent-loop/dojo-client-synchronization.md).

The capable reminder and workspace peers also serve an authorized session
and empty history, activity, questions and saved work. Require all five
initial reads and zero `desktop_poll` calls in these cases. See
`sessionReads` and `calls` in each `result.json`. The older `poll` peers
explicitly omit these capabilities. The workspace upgrade enables just
the selected workspace. The Conversation upgrade enables all five views.

## Household, Work and Agenda

Run the Phase 2 cases with the same prerequisites and isolation. Concurrency
defaults to one window. Use a lower value on constrained systems.

```sh
out="$(mktemp -d /private/tmp/view-dojo.XXXXXX)"
python3 desktop/tests/reminder-watch/views.py "$out" --parallel 6
python3 desktop/tests/reminder-watch/view_report.py "$out"
```

For focused checks append e.g. `--views household --cases scope blur`.
Each case runs at both sizes. The synthetic service advertises a single
workspace view at a time so the other Work dependencies exercise compatibility paths.
Commitment review is unavailable in these fixtures. The combined case
advertises all Work subscriptions together and provides an empty commitment
review with a synthetic Calendar appointment.

| Case | Exercise |
| --- | --- |
| poll | Wait 31.6 seconds with an older peer. Check one recurring read, then enable support and refocus. |
| watch | Wait 31.6 seconds with no recurring local snapshots. Mount another copy of the same workspace in a hidden React root, delay a read, verify both retain and update rows, then close one. Update the survivor, drop a notice, race a burst against another snapshot and close the final consumer. |
| scope | Delay a read across Only you → Shared, a Work member filter change or a week change. Remove the selected member and return to Visible work explicitly. |
| blur, wake | Blur during a read, cycle visibility and refocus. Separately suspend, replace the service and resume. |
| restore, rollback, deny | Replace the service at the same revision, return to legacy reads or refuse access. Return the old read late. |
| combined | Change a project, a local agenda entry and a reminder together. Verify each view reads once per update and the synthetic Calendar appointment persists without another provider read. |

Compare `change` to `updated` (one second) and `silent` to `repaired` (four
seconds). Check `continuous` for DOM presence, focus, scroll and geometry.
`view_frames` counts Unix socket frame bytes across all enabled views.
The Calendar overlay remains separate from local view snapshots.
The renderer fixture exercises client recovery with scripted server
responses. Use the real daemon checks for projection cost, authorization,
backpressure and publication on commit.

## Reminder workloads

| Case | Exercise |
| --- | --- |
| poll, watch | Same reminders, 16.5 seconds idle, cancellation from another client, then one delivery and dismissal each with At hand open and closed. Watch also drops one notice and sends duplicate changes during a delayed read. |
| local, receipt | Keep a Telegram alert, then confirm cancellation. Delay the notice and read, or restore the same ID with new content before returning the old receipt. |
| privacy, wake | Blur through hide and show, then refocus. Separately simulate suspension, cancellation, daemon restart and wake. |
| race, retry | Cancel while the first read is outstanding. Separately drop one snapshot response while keeping the stream healthy. |
| restore, rollback | Change generations while a read is outstanding, reusing the same revision or switching to the old protocol. |
| deny, expiry | Refuse the next watch or expire a grant one second after the snapshot. Neither permits fallback. |

## Reading the evidence

`candidate.json` identifies the watch source files. Each case and size has
`result.json`, `host.log` and WKWebView PNG captures. The native content sizes
are 1120 × 760 and 760 × 600. The web document's measured dimensions can differ
and appear in the `visible` record. Page-load callbacks and WebKit process IDs
(where available) cover the capture interval. They do not diagnose every
compositor repaint or observe OS-level termination reasons.

Subtract `measurements.baseline` from `measurements.idle` for request counts,
CPU seconds and Unix socket payload bytes. Exclude `dojo_observation` from
product traffic. `watch` bytes are server frames, including heartbeats.
`ps` samples cumulative CPU time and resident KiB for the Tauri host and
WebKit content process. Other processes, including the fake daemon and GPU,
are excluded. Short measurements vary with machine load.

Compare monotonic `ms` on `cancel` and `cancelled`, `silent` and `repaired`,
or `interrupt` and `replacement`. These include the WebView observer and IPC
round trip. The scripted checks allow four seconds for a missing notice,
including one three-second heartbeat, and six for old-peer polling.
The `history` array records row changes observed by a DOM mutation observer.

The disposable frontend drives DOM focus and buttons programmatically.
It scripts the document's focus and visibility and logs native transitions
separately to avoid depending on which app the user is working in. Wake and
blur tests exercise lifecycle handlers without sleeping the machine. This
fixture does not test hardware input, real sleep, daemon backpressure,
protected release signing, or end-to-end delivery to a person.

## Conversation, owner work, questions, activity and session

Run Phases 3 and 4 against the simulated Unix service. This uses the same isolated
Tauri build, observe-only test commands and disposable identities.

```sh
out="$(mktemp -d /private/tmp/chat-dojo.XXXXXX)"
python3 desktop/tests/reminder-watch/conversation.py "$out" --parallel 4
```

The reading case holds a selection inside an unsent draft while the reader
is partway through a conversation. After 11.2 idle seconds the service adds
a long reply and a current question. Check the original paragraph's position,
selection, focus, composer position and the sidebar decision count. Move to
the end explicitly, resolve the question and append a short reply. Then
add another long reply to check that the reader sees its beginning. Repeat
on an older peer and re-negotiate support. This exercises display, with no
claim that a person has read an answer.

The fault cases hold a snapshot for 1.6 seconds while the service drops the
selected stream. On reconnect it either refuses the stream or offers only
the previous read path for that view. Independent subscriptions should
stay up. A denied session retires the related views until the reader
retries. A DOM observer checks for the stale reply. For the delayed session,
check that the client never tries to adopt the obsolete waiting message.
Require zero `desktop_poll` calls on the compatible path, including
independent rollback of questions or saved work, and no idle widget reads.
Session, activity and history rollback exercise general polling.

The `--cases restart` rehearsal starts with a waiting request, its active
progress card and a separate unresolved question. Open At hand and add
Reminders. Replace the simulated daemon and drop all subscriptions. Require
fresh reads of all five views and the reminder list, changed progress,
updated Garden notes, the original decision and a single reminder offer.
Dismiss it. Finish the waiting request and require one pickup and matching
acknowledgement, one displayed answer after history reconciliation and a
new widget value. Finally open Work to check the original decision.
The service validates the reminder and answer tokens.

The `--cases cancel unknown` rehearsals interrupt the gate-hours request
while a separate decision about the picnic mat remains unanswered.
The replacement peer either confirms cancellation or reports an unsettled
action. Check the confirmed message in the viewport and open its Work log.
Send a new question about a folding chair through the ordinary composer.
Require one submission, pickup and exact receipt for the new ID only,
one visible answer and the original decision in Work. For an unsettled action,
check “Outcome unconfirmed” and “Interrupted” in the Work log alongside
the action warning. Require no automatic pickup, receipt or replay.
Both checks wait past the pending-work safety interval.

The separate `--cases lease` rehearsal turns off owner-only mode and the
watch capabilities. It leases a synthetic completion through the older
general poll, drops the first acknowledgement connection without recording
a receipt, and simulates lease expiry by the next poll. Require the same
client to confirm attempts 1 and 2 with the exact outbox ID, and check the
conversation for a single displayed answer. This observes client recovery.
Use daemon tests for real lease timing and storage.

The `--cases delta` rehearsal checks a running task and two completed work
logs at both sizes. With one log open and a draft selected, change the route,
remove the cooler log, then complete the route. Only changed cards cross
the socket. Check the exact base revision, unchanged log and reading position
after each update. Reconnect the activity stream and require a fresh read
that retains the two current logs and leaves the removed log absent. The
summary includes the request bases, envelope counts and DOM observations.
This case exercises the native client against a scripted service. Use the
Python Dojo to measure the real daemon with a loaded journal.

For repeatable parallel runs, script document visibility as well as focus.
An overlapping window can trigger a native visibility event when the other
window resizes. Record these events without letting them determine the
scripted reader's visibility.

For a focused rerun use `--cases watch poll`, or
`--cases rollback deny --views questions --sizes compact`. Each case records
the command counts, WebView process IDs, measurements and observation order
in `result.json`. The completed run also writes `summary.json`.
