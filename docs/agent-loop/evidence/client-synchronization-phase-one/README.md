# Phase 1 · Reminder synchronization on Desktop

December 27, 2026 · [Decision 012](../../../decisions.md#decision-012--event-driven-clients-and-authoritative-state-synchronization) · [Protocol](../../../design/client-synchronization.md#phase-1-reminder-protocol) · [Scenarios](../../dojo-client-synchronization.md)

The [daemon efficiency follow-up](daemon-efficiency.md) records the revised
watch and reruns the background write and recovery cases. The measurements
below describe the initial pilot.

Jo, a scripted owner, keeps a place in At hand while a second authorized
control changes the plan. The expected outcome is one current list, an
uninterrupted countdown, no action on the cancelled plan and exactly one
alert for each due reminder. A restored plan can reuse a previous ID.
A lost connection grants no permission to repeat a command.

## Scope and reproduction

The candidate was the working tree over `c2e4372b` with Desktop 0.1.0
and daemon protocol 1. [Native observations](native.json) include source
hashes, event order, idle calls and bytes by method, window measurements
and process samples. The [macOS runner](../../../../desktop/tests/reminder-watch/README.md)
builds an instrumented copy with a Vite bundle and debug Tauri host. It
exercises the real widget, WebKit, Rust and Unix transport against a
scripted daemon. Both sizes ran in parallel. The 1120 × 760 and 760 × 600
windows reported document viewports of 1120 × 728 and 760 × 568. DOM
focus was real. Focus, visibility and suspension events were scripted.

Run these from the repository root with a disposable native output folder.

```sh
.venv/bin/python -m pytest -qs tests/test_dojo_reminder_watch.py tests/measure_reminder_watch.py
(cd desktop && node_modules/.bin/vitest run src/*[Rr]eminder*.test.* src/*Timer*.test.* && node_modules/.bin/tsc --noEmit)
(cd desktop/src-tauri && cargo test --offline)
python3 desktop/tests/reminder-watch/run.py "$(mktemp -d /private/tmp/reminder-dojo.XXXXXX)" --parallel-sizes
```

The [daemon cases](../../../../tests/test_dojo_reminder_watch.py) used actual
owner IPC, SQLite, a controlled grant clock, test identities and a synthetic
Telegram binding. A separate disposable adapter connected the real Python
and Rust transports to React in jsdom, replacing the WebView channel.
All five adapter cases passed on recheck. No real household, provider,
human delivery, model call or agent decision was involved. There was
no actual machine sleep, physical input or mobile test. The tests record
what a person could see and do. They cannot establish human comprehension.

## S1 · Reading through changes

The comparison started with two rows and the first Conversation control
focused. The polling baseline was the same build with the old daemon
capability reply. Idle time excluded startup and included three polling
intervals. Bytes cover widget snapshots or heartbeat frames in that window.
Cancellation latency runs from the synthetic external change to its
observation in the WebView. CPU is the change in cumulative process time.
Memory is resident size at the end of the window. Other processes, including
the GPU, are outside the sample.

| Window | Mode | Idle list reads | Widget bytes | Cancellation | CPU seconds, host / WebKit | End KiB, host / WebKit |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Desktop | Poll | 3 | 1,923 | 2,647 ms | 0.13 / 0.68 | 130,096 / 129,408 |
| Desktop | Watch | 0 | 435 | 16 ms | 0.13 / 0.63 | 109,216 / 122,096 |
| Compact | Poll | 3 | 1,923 | 3,356 ms | 0.10 / 0.49 | 131,648 / 120,832 |
| Compact | Watch | 0 | 435 | 16 ms | 0.12 / 0.67 | 110,976 / 120,256 |

Five heartbeats replaced three idle reads over 16.5 seconds in each
window. The independent one-second countdown advanced. The first control
retained its DOM identity, focus, position and scroll offsets. The initial
race never displayed the cancelled action. A burst of duplicate notices
required the pending read and one catch-up. A rolled-back SQLite update
published nothing. One cue appeared and was acknowledged with the drawer
open and another with it closed, in each mode and size.

The main poll continued. On Desktop both modes ran 20 cycles. In the
compact window polling ran 17 and the watch case ran 21. Total compact
traffic increased from 26,607 to 29,971 bytes despite the smaller widget
traffic. These short samples do not establish overall CPU or memory
savings. Each run recorded one page start and finish and one observed
renderer PID. The cause of the reported intermittent blink remains open.

## S2 · Loss and recovery

The target for an otherwise healthy connection was four seconds, allowing
one three-second heartbeat and a second for dispatch and rendering. Native
repair took 279 ms on Desktop and 2,992 ms in the compact window. On
real IPC a dropped notice recovered in 3.054 s and an external SQLite write
in 3.000 s. The adapter observed recovery in 3.282 s. With a full Unix
send buffer a second cancellation completed in 2 ms. The stalled stream
timed out and a new generation read the empty list. A real database backup
restored different contents at the same numeric revision after restart.

A stale response could neither undo the restored view nor re-enable a
cancelled item. The native receipt case returned the old cancellation
1.2 seconds after the interruption. The restored plan stayed available.
When a command read alone failed, a healthy stream enabled one fresh read.
When the app woke, it showed just the surviving row.

## S5a · Compatibility and privacy

The old peer used polling. The capable peer used the watch. During
rollback, the old watch's delayed reply lost to a fresh legacy snapshot.
The daemon also restarted with the view disabled. Wrong owner, inactive
owner and disabled owner ingress denied access. A grant expired without
a write. Denial and expiry cleared private rows and issued zero legacy
reads on both native sizes. Blur followed by hide and show kept rows
withheld until focus returned.

## Cost of comparing committed snapshots

The [opt-in measurement](../../../../tests/measure_reminder_watch.py) used
two Desktop rows after the first read. It includes test driver and writer
CPU in the same Python process. The second CPU column counts only the
thread time inside the reminder projection. This small sample establishes
the direction of the tradeoff in this fixture.

| Workload | Mode | Full projections | Process CPU | Projection CPU |
| --- | --- | ---: | ---: | ---: |
| 10.5 s quiet | Poll | 2 | 8.30 ms | 1.98 ms |
| 10.5 s quiet | Watch | 0 | 2.68 ms | 0 ms |
| 30 unrelated writes 40 ms apart over a 2 s window | Poll | 0 | 24.48 ms | 0 ms |
| Same burst | Watch | 23 | 46.95 ms | 17.86 ms |
| 13 unrelated writes 800 ms apart over 10.5 s | Poll | 2 | 23.65 ms | 1.67 ms |
| Same steady writes | Watch | 13 | 34.22 ms | 16.35 ms |

The original monitor compared the list 30 times during the 40 ms burst.
A fixed 50 ms interval reduced this to 23. A tight series of 30 commits
and a creation needed one comparison. The steady workload still prompted
one comparison per write. None of the unrelated changes advanced the
owner's revision. Profile and narrow the wake source before expanding to
busier views. The pilot assigns a generation-local sequence to observed
committed snapshots. It does not maintain a revision in every writer.

## Failures and independent review

The first native trial exposed disclosure after a blurred window became
visible without regaining focus. Independent checks also found focus loss
on local edits, a failed read that stranded an otherwise healthy stream,
an available cancellation button after success and an old receipt that
could hide a restored row. The final fixture repeats these conditions.
The corrective rules separate focus from visibility, reserve immediate
clearing for access changes and interruptions, retry one read on a live
stream and bind local confirmation state to its session.

- **The Critic gave S1, S2 and S5a PASS, 9/10.** All 24 native runs and
  28 focused checks passed. The paused view still says “Checking
  reminders…” and permission denial shares a generic Retry state with
  temporary failure.
- **The Sensei gave S1 PASS, S2 PASS and S5a PASS.** Ownership, resilience,
  accountability and proactiveness scored 2/2 each for scripted behavior.
  Insight, resourcefulness and creativity were unexercised. Continue
  testing old receipts and reads together when changing generations.
- **The Tester gave synchronization PASS, 9/10.** Independent adapter
  checks covered authorization, ordering, delivery and recovery. The
  efficiency concern above remains. This review preceded the final
  cancellation guards and batching. The final candidate passed the adapter
  rerun, the native receipt cases and the full send buffer test.
- **Flo recommended retaining the pilot scope.** The comparison above
  measures the suggested burst and steady write workloads. Before
  expanding, repeat them with concurrent cancellation and expiry.

The final focused suites passed 168 Python cases, 46 frontend cases,
TypeScript compilation and 25 Rust cases. The two opt-in cost comparisons
also passed. No wider Desktop rollout or change to agent behavior was
evaluated.
