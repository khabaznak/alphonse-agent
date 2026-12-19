# Clear a backlog and keep the current warning

December 19, 2026. Follow-up to #446 on base `38522dfa`.

The earlier exercise showed that dismissing the final warning removed the
badge. It missed the pile of protected notices and paused schedules still
visible every time the person returned. Rehearse a mixed backlog and check
the reopened list as well as the count.

## Exercise

Use an empty temporary profile. Give the owner one current warning,
five linked retired notices, two paused schedules and one old schedule
whose delivery is uncertain. The owner wants to put away the old records
without changing any work. They then finish reviewing the current warning.

The [rendered review](desktop/README.md) covers both widths, keyboard use,
Undo, reopening, restoring a single item and losing access. The
[quiet result](desktop/390-quiet.png) keeps History available on request.
The browser fixture simulates the Tauri bridge. Separate worker checks
exercise persistence.

## Independent runtime check

**Tester PASS, 10/10.** The Tester used a disposable SQLite profile and
the real owner daemon over a private Unix socket. Clearing one notice and
then clearing all eight older records each supported Undo. Restoring a
schedule from history left the warning active. Only a separate dismissal
quieted that warning. Restart preserved the choices. Thirteen underlying
tables stayed unchanged. One concurrent clear succeeded and the other
was rejected. Stale batches, an injected actor, inclusion of an active
warning and revoked authority all failed safely. The separate reminder
receipt also remained available. The tested runtime files had SHA-256
prefixes `5c782aaa` for commitment_recovery.py and `9520d818` for ipc.py.

## Repeatable checks

The [ledger tests](../../../../tests/test_commitment_recovery.py) exercise
rollback on a failed second write and a paused schedule becoming active.
The [private IPC scenario](../../../../tests/test_dojo_commitment_recovery.py)
checks restart, exact selection and before/after snapshots. Use an empty
temporary HOME with a short temporary socket path. The sandbox denied
initial socket binding. The rerun allowed private sockets.

TypeScript and all 583 Desktop tests passed. The focused Python suite
passed 78 tests and skipped three opt-in live Dreaming tests. It covered
commitment recovery, Dojo recovery and recurring commitments, review
reminders, Dreaming, legacy inventory and owner schedule recovery and
review. No model calls, live delivery, installed app or household data
were needed. Desktop list preferences stay outside the model and worker
inventory. Agent decisions and delivery behavior are unchanged.
