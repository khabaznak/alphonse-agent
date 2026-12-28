# S5b · Cancellation after a daemon restart

December 28, 2026 · [Phase 4](../README.md) · [Scenario](../../../dojo-client-synchronization.md#s5b--retirement-of-the-main-cycle) · [Design](../../../../design/client-synchronization.md#delivery-and-recovery)

**PASS.** Jo can see which request was cancelled and send another without
reopening Desktop. An unsettled action still requires care. The Work log
explains the uncertainty and Desktop does not repeat the request.

## What changed

Stopping the daemon during inference left a queue row marked `processing`
while the loop recorded `cancelled`. Before the fix, a replacement daemon
returned `unavailable` for status and recovery. The Work log said cancelled
while the composer advised reopening Desktop.

Status, history, recovery and the Work log now check the same cancellation
evidence. The owner, request and history must match. The checkpoint must
record cancellation with no outstanding action, reply or delivery conflict.
Status uses the existing terminal failure code `cancelled`. Desktop refreshes
authorized history before labelling the original request. A stale local
notice cannot supply the label. Confirmed cancellations are skipped before
counting recovery items, preserving space for older answers. Separate
schedule receipts stay available.

This is a read-side fix. The worker lease can still say `processing` after
expiry. Reading the outcome leaves the lease, attempt count, generation and
checkpoint unchanged. Cancellation does not establish that earlier actions
were undone.

## Observations

| Exercise | Observed outcome |
| --- | --- |
| [Native Desktop](native.json) · 34/34 | One page load and renderer per case. The four cancellation and uncertainty windows recorded zero general polls. Both sizes waited an extra 3.3 seconds to catch unintended retries. |
| Confirmed shutdown | [Request cancelled](cancelled.png) appeared below the gate-hours question. The [Work log](worklog.png) agreed. Only the [new question about a folding chair](recovered.png) received a submission, pickup and acknowledgement, one each. Its answer appeared once. “Bring the picnic mat?” remained in Work. |
| Unsettled action | The [compact Work log](effect-warning.png) showed the interrupted request and action warning after scrolling. Zero submissions, pickups or acknowledgements. The composer retained uncertainty. |
| [Real daemon and compiled Rust IPC](bridge.json) · 8/8 | A replacement runtime restored the open question and reminder. Only the earlier clarification and fresh request had matching pickup and receipt pairs. The interrupted request had no answer or delivery. All eight probes recorded zero general polls. |
| Delivery and stale history controls | Losing the pickup response left one pickup and zero acknowledgements. Losing the acknowledgement response and restarting with a ready answer each preserved unique deliveries. An active checkpoint, different actor or pending action kept the draft without replay. Restored history overrode a stale local cancellation notice. |
| [Daemon regression](../../../../../tests/test_dojo_desktop_cancellation.py) · 17/17 | Restart before and after simulated lease expiry gave the same result. The scripted provider ran twice for two requests. Fourteen conflicting or invalid inputs never produced a cancellation label. With a one-item page, the older ready answer remained accessible. |

The native windows measured 1120 × 760 and 760 × 600 with content areas of
1120 × 728 and 760 × 568. The native runner used the real Tauri client,
scripted socket peers and simulated lifecycle events. The independent bridge
probes used React in jsdom, compiled Rust commands and subscriptions, local
Unix sockets and disposable SQLite. The Python fixture paused inference,
stopped the daemon and built a new runtime on the same database. The expiry
variant moved only lease timestamps. No live model, provider, household data
or external delivery was involved. Native rendering and real daemon behavior
were verified in separate fixtures.

## Independent review

- **The Sensei gave PASS for S5b.** Ownership, resilience, accountability
  and proactiveness scored 2/2 each. The review confirmed that uncertain
  effects and stale history stay distinct from proven cancellation.
  Scripted inference did not exercise insight, resourcefulness or creativity.
- **The Tester gave PASS, 10/10** on the eight bridge probes and 17 daemon
  checks, including the one-item recovery page.
- **The Critic gave PASS, 9/10** after reviewing the 34 native cases,
  [six independent reruns](independent-native.json) and 202 focused checks
  including 20 independent English and Spanish probes. Recovery guidance
  scored 1/2. Keeping guidance nearer the warning would help. Both warnings
  are reachable by scrolling in compact view. Assistive technology was
  untested.
- Flo flagged the stale local notice and the risk of filtering cancellations
  after filling a recovery page. Both have regression coverage.

## Failures and reruns

The first real restart reproduced the contradiction. Early fixtures also
read a viewport flag from the peer and reused an already stopped runtime.
The corrected fixtures measure visibility in the client and rebuild the
runtime. A malformed budget initially failed the test expecting an
interrupted log. The daemon correctly withheld the invalid log. The test now
requires that rejection.

An earlier native run lost the draft selection in the desktop legacy poll
case. No submission occurred. The cause remains unresolved. The full rerun
and both independent legacy windows passed. One earlier Python run also
missed a legacy queue claim in the owner answer case. It passed on the next
broad run and in the final daemon batch.

## Reproduction

The [source manifest](candidate.sha256) covers the reviewed paths in the
working tree based on `9c51ea26`. Follow the [native setup](../../../../../desktop/tests/reminder-watch/README.md)
on a logged-in Mac. From the repository root run the focused checks below.
Omit `--cases cancel unknown` for the complete conversation run.

```sh
.venv/bin/python -m pytest -q tests/test_dojo_desktop_cancellation.py
out="$(mktemp -d /private/tmp/cancellation-dojo.XXXXXX)"
python3 desktop/tests/reminder-watch/conversation.py "$out" --parallel 4 --cases cancel unknown
(cd desktop && npx tsc --noEmit && npm test)
```

TypeScript passed. Desktop passed 698 tests in 91 files in 37.94 seconds.
The [Python selection](python-tests.txt) passed 223 checks across four
batches. Cancellation and related visibility checks took 24.59 seconds
(33), session and recovery 27.49 seconds (71), daemon 22.70 seconds (30),
and views and reminders 41.65 seconds (89). Counts overlap with the focused
checks above. The bridge probes were independent review fixtures. Their
recorded traces are included for comparison.
