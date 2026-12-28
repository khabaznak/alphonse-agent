# Decision 012 · Local release verification

December 28, 2026 · [Phase 4](../README.md) · [Cancellation](../cancellation/README.md)

The candidate is `adb4c913` based on `18d91fbe`. The isolated checkout
includes Phases 1–4 and cancellation recovery. It excludes concurrent
hands-free reminder and notice dismissal edits. The previous reports
describe their original working trees. These results cover the integrated
release.

- [Python selection](python-tests.txt) passed 412 checks in 221.81 seconds.
  TypeScript passed. Desktop passed 704 tests in 91 files. Rust passed 28.
- [Native Tauri](native.json) passed 34/34 with no changed candidate paths.
  Both compatible windows recorded zero general polls in the 11.2-second
  idle sample. Windows measured 1120 × 760 and 760 × 600, with content
  areas of 1120 × 728 and 760 × 568. The peers and lifecycle were scripted.
- The locally signed app and daemon passed the identity comparison against
  the previous installation. The packaged daemon passed the separate
  start and stop test with a temporary home, Unix socket and SQLite database.
- **The Sensei gave PASS for S1, S2, S3a, S3b, S4, S5a and S5b.** The review
  included an independent 17/17 cancellation rerun and confirmed applicability
  of the earlier 24 reminder and 50 workspace runs. Ownership, resilience,
  accountability and proactiveness each scored 2/2. Scripted inference
  left model insight, resourcefulness and creativity unassessed.
- **The Tester gave PASS, 10/10.** All [eight independent probes](bridge.json)
  passed with zero general polls. The fixture used React in jsdom, the
  isolated real daemon, compiled Rust commands and non-session subscriptions,
  and a Python socket adapter for the session stream. Three initial reconnect
  failures cleared after the test adapter handled a closed connection and
  matched the client's reconnect delay. The native cases exercised the
  actual Rust session stream. No live providers or household actions ran.
- **The Critic gave PASS, 9/10** on `adb4c913`. All 24 manifest hashes
  matched. The review covered cancellation, uncertain outcomes and restart
  at both sizes in the native fixtures. Each retained a single renderer.
  The compact composer separates the warning from recovery guidance.
  The earlier workspace acceptance stands. Live household use, assistive
  technology and physical sleep and wake remain outside this review.
