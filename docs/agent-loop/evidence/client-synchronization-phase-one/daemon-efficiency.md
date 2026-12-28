# Phase 1 follow-up · Reminder watch efficiency

December 27, 2026 · [Decision 012](../../../decisions.md#decision-012--event-driven-clients-and-authoritative-state-synchronization) · [Original pilot](README.md) · [Workloads](../../dojo-client-synchronization.md#s1-and-s2-under-background-writes)

**S1, S2 and S5a passed the daemon recheck.** During 30 profile edits the
watch rebuilt the authorized list once, down from 23 times. During 13
spaced edits it rebuilt the list three times, down from 13. No unrelated
edit changed the advertised revision. No Phase 2 view was migrated.

## What changed

The previous monitor woke for every local commit and opened a new database
connection for each comparison. The [revised monitor](../../../../alphonse/agent_v2/reminder_watch.py)
reuses one read-only connection. The [commit observer](../../../../alphonse/agent_v2/database.py)
checks table and column dependencies recorded by SQLite as queries are
prepared. A write outside the observed inputs skips the immediate wake.
This filter only schedules work. The daemon still checks the active owner
and authorization, and the independent heartbeat still detects commits
from other writers. An expiring grant has its own deadline. No schema
migration, event journal or change to the client protocol was needed.

## Before and after

Jo leaves two Desktop reminders open. Another view changes profile
information. The windows match the pilot and exclude registration and the
initial authorized read. A comparison means one full reminder projection
inside the daemon. The client made no further snapshot requests in these
watch windows. The remaining checks came from the three-second heartbeat.

| Window | Comparisons before → after | Projection CPU before → after | Process CPU before → after | Polling process CPU |
| --- | ---: | ---: | ---: | ---: |
| Quiet for 10.5 s | 0 → 0 | 0 → 0 ms | 1.95 → 1.92 ms | 6.79 ms |
| 30 writes 40 ms apart in 2 s | 23 → 1 | 18.50 → 0.44 ms | 49.95 → 21.63 ms | 19.34 ms |
| 13 writes 800 ms apart in 10.5 s | 13 → 3 | 12.51 → 0.75 ms | 26.78 → 12.93 ms | 14.72 ms |

Process time includes the test driver, writers and daemon. Projection CPU
is thread time spent inside the snapshot function. The comparison uses
the original watch rerun immediately before the change, the revised run
and its polling control. These short samples vary with load. Polling
made no reads in the two-second burst and used less process CPU there.
A separate optimized run also measured 0, 1 and 3 comparisons.

### A larger home and shared inputs

The Tester ran 30 commits 75 ms apart per workload with 25 Desktop reminders
and one delegated Telegram reminder, observing through the next heartbeat.
Each used the same fixture before and after the change.

| Writes | Comparisons before → after | Projection CPU before → after | Process CPU before → after |
| --- | ---: | ---: | ---: |
| Profile updates | 30 → 1 | 60.55 → 0.42 ms | 90.41 → 18.93 ms |
| Read cursors | 30 → 1 | 40.32 → 0.43 ms | 64.98 → 24.19 ms |
| New conversation messages | 30 → 30 | 77.62 → 19.29 ms | 118.43 → 58.18 ms |

**Remaining cost.** The watch queries conversation history to verify
the origin of a Telegram reminder. An insertion into that table can
affect membership. The observer sees table names and columns, without
the identities of individual rows. Each insertion in this run still led
to a comparison. The monitor retained the authorized list and emitted
no change notice. The repository benchmark reproduced 1, 1 and 30
comparisons respectively. Connections that predate the watch or have
previously prepared relevant writes can also cause extra checks.

## Correctness under load

A second view continually marked messages seen while Jo cancelled a
Desktop reminder or lost access to a private Telegram reminder. Each
interruption ran separately. The clock for expiry followed monotonic
elapsed time relative to a synthetic grant deadline. Times below end at
the fresh authorized IPC result, before rendering.

| Condition | Observed | Required |
| --- | ---: | ---: |
| Local cancellation | 7.1 ms | Under 1 s |
| Grant withdrawal | 6.6 ms | Under 1 s |
| Time-only expiry | 4.7 ms past deadline | Under 1 s |
| Revocation wake suppressed during 70 cursor writes | 2.750 s | Under 4 s |
| Dropped change notice | 3.058 s | Under 4 s |
| SQLite write outside the daemon | 3.003 s | Under 4 s |

The first four cases each needed one monitor comparison. The remaining
row matched the independent fixture. The command path also accepted
cancellation in 5 ms with a full watch send buffer. The tests covered
rollback, two consumers, repeated cached statements, trigger-driven edits,
a newly created schedule, an invalidated finalized checkpoint, restart,
restore, owner deactivation and rollback to the legacy daemon path.
The Tester's additional mixed chat and cursor writes included removal of
the originating message and credential rotation. Both removed access.

## Scope, review and reproduction

The original watch used the [pilot hashes](native.json). The working
base advanced from `c2e4372b` to `c5450d45` during the run. The revised
daemon files have SHA-256 prefixes `83a67a863e5a` for database.py,
`32fec6f3a438` for reminder_watch.py and `0642fcb6fef1` for
owner_reminder_snapshot.py. The watch IPC, Rust and widget sources
matched the original native evidence.

- **The Tester gave PASS, 9/10** across 16 independent workloads. The
  remaining point concerned comparisons on the shared conversation table.
- **The Sensei gave S1 PASS, S2 PASS and S5a PASS** for scripted product
  behavior. Ownership, resilience, accountability and proactiveness
  remained 2/2 each. No model judgment was exercised.
- **Flo recommended retaining the optimization** and the independent
  heartbeat. Necessity and outcome/cost each scored 2/2.

Run the [IPC cases](../../../../tests/test_dojo_reminder_watch.py) and
[opt-in comparisons](../../../../tests/measure_reminder_watch.py) from the
repository root with permission to bind temporary Unix sockets.

```sh
.venv/bin/python -m pytest -qs tests/test_dojo_reminder_watch.py
.venv/bin/python -m pytest -qs tests/measure_reminder_watch.py
```

The broader Python regression run passed 392 tests, including the 17
watch IPC cases. It covered the daemon, queue, conversation store,
reminder lifecycle, consent, restart and Telegram handoff. The five
opt-in cost cases passed separately. A disposable
Python–Rust–React adapter passed five checks with a simulated WebView
channel. The daemon exercises used real SQLite and Unix sockets with
synthetic people and provider responses. The original native UI evidence
remains separate. This follow-up did not rerun the simulated daemon in
Tauri, exercise mobile devices, contact real providers or diagnose the
wider Desktop blink.
