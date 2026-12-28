# Phase 2 · Shared Desktop subscriptions

December 27, 2026 · [Decision 012](../../../decisions.md#decision-012--event-driven-clients-and-authoritative-state-synchronization) · [Protocol and rollback](../../../design/client-synchronization.md#phase-2-shared-desktop-views) · [Dojo plan](../../dojo-client-synchronization.md)

Jo wants to check a shared garden project, switch away from private plans
and keep reading while another household member changes the schedule.
The test owner also needs a delegated reminder to disappear when permission
expires, even when no worker has updated the underlying schedule.

## What changed on screen

The final native rehearsal passed **50/50** cases. Six watched windows
each stayed idle for 31.6 seconds without another local snapshot. Each
matched polling window repeated its target read once. The same control
kept focus and position through the delayed read and subsequent updates.
The observer measured scroll offsets from 12 to 337 px and reported no
blank, shifted or replaced control. All 50 runs recorded one page start
and one WebKit content process each.

| View | Routine change to visible update | Repair after a dropped notice | Legacy read payload | Watch frames over idle period |
| --- | --- | --- | --- | --- |
| Household | 27 ms | 2.663–2.695 s | 921 B | 10 heartbeats, 870 B |
| Work | 26–28 ms | 2.666–2.723 s | 961 B | 10 heartbeats, 870 B |
| Agenda inside Work | 28–31 ms | 2.638–2.666 s | 1,164 B | 10 heartbeats, 870 B |

These timings include the scripted service, Rust bridge and WebKit observer.
The [native measurements](native.json) include hashes, calls and bytes by
method, CPU, resident memory, geometry and per-case results. See the
[Household refresh](household-refresh.png) and [unavailable Work member](member-unavailable.png)
captures. The 1120 × 760 and 760 × 600 windows measured 1120 × 728 and
760 × 568 in the document. DOM interaction and focus were real. Window
activation, visibility and sleep events were scripted.

The full client still made 39–40 general polls per sample. The six
watched samples transferred 56,006–57,576 B each across all methods,
against 56,653–57,550 B for polling. Host CPU was 0.18–0.21 s with watches
and 0.14–0.20 s with polling. WebKit CPU was 0.74–0.92 s and 0.70–0.97 s
respectively. Concurrent windows and short samples limit interpretation.
There is no clear overall client CPU or bandwidth saving here. These
observations cannot exclude compositor flicker elsewhere in Desktop.

## Daemon cost and combined interruption

Four real IPC scopes ran together for 31 seconds after their initial reads.
They covered shared and personal Household, Work and one Agenda week.
The polling comparison performed four additional projections and used
72.65 ms of Python process CPU. Watching performed zero additional
projections and used 18.53 ms. This single synthetic run includes the
in-process driver and excludes provider work. Its CPU ratio should not be
extrapolated to a busy home.

For a harder S2 check, an external SQLite writer removed project membership
without a local wake. The harness then dropped the resulting change frame.
Repair took 5.003–5.027 s, inside the separate 6.5-second allowance for two
three-second heartbeat periods and the snapshot round trip. The eight
projections for detection and recovery took 20.47 ms of thread CPU.
A single missing notice has a tighter four-second target.

## Failure and recovery checks

- **S2.** A single missing notice recovered inside the four-second window.
  Bursts during a delayed read settled in 509–512 ms. A replacement service
  at the same revision displayed new data in 260–263 ms. A response held
  for 1.4 seconds never overwrote it. Real IPC tests stopped and restarted
  the service, rejected retired generations and exercised database restore.
  A stalled Agenda socket left an independent reminder cancellation available
  in 3.23 ms in the Tester's probe. The existing reminder cases checked cue
  and acknowledgement counts with polling, watching and the drawer closed.
- **S3a.** Two consumers shared one registration and one initial read. The
  survivor updated after the first closed. The last closure released the
  stream. Delayed replies could not undo a privacy change, blur, date change
  or membership loss. A departing member initially reset the filter to all
  visible work. The corrected view keeps the unavailable selection until
  Jo explicitly chooses another. A pending Calendar read initially produced
  false zeroes. Now the dashboard withholds counts and empty-day messages
  while showing available rows. Changing the project, schedule and reminder
  together triggered one fresh read each and no second Calendar request.
- **S5a.** Each old peer retained its own read path. Replacing one watch
  with legacy reads took 260–290 ms. Supported denials cleared the view
  without fallback. A failed manual refresh originally missed its retry at
  an unchanged revision. A regression test now exercises that heartbeat.
  A Phase 1 reminder response without recurrence metadata uses the paginated
  Work reminder list. Other capable views keep their watches.

The Tester initially held the candidate because an expired delegated
Telegram schedule remained active in the three workspaces. After repair,
a time-only expiry removed it from all four eligible views within 68 ms
in the final independent real IPC run, without mutating the schedule.
Standing grants remained visible. A separate withdrawal can retain
cancelled history for its owner. Excluded audiences received no expiry
metadata. Flo caught the same risk for a cached fallback row. Against the
updated daemon, a held legacy refresh still cleared the row by 100 ms
after expiry and its late response could not restore it. A genuinely
older daemon omitting deadlines can only offer its previous polling behavior.

## Independent review

| Reviewer | Final verdict and evidence |
| --- | --- |
| Sensei | **S2 PASS · S3a PASS · S5a PASS.** Reviewed all native reports, actual daemon tests and source hashes. Ownership, resilience, accountability and proactiveness scored 2/2 each. Insight, resourcefulness and creativity were unexercised. Combine member departure with a delayed Calendar overlay in a future rehearsal. |
| Tester | **PASS 10/10.** Confirmed grant expiry, rotation, withdrawal and standing access, plus recovery in the compiled Rust and React adapter. Authorization, delivery, recovery, continuity and independent evidence scored 2/2 each. |
| Critic | **PASS 9/10.** Reviewed both sizes and ran 35 focused checks including nine independent probes. Continuity, layout, privacy and recovery scored 2/2 each. Clarity scored 1/2 because “See the plan” still looks active during its brief refresh guard. |
| Flo | **S2 PASS · S3a PASS · S5a PASS.** The shared client deadline resolved the rollback hold without another poll. Necessity and outcome/cost scored 2/2 each. No model discretion or feedback was exercised. |

## Reproduction and scope

The working tree was based on `72882699`. The final checks passed 178
Python cases, 190 Desktop tests, TypeScript checking and 28 Rust tests.
The [daemon hashes](daemon.json) and native manifest identify the tested
source files. The [native runner](../../../../desktop/tests/reminder-watch/README.md)
uses a disposable debug Tauri build with a Vite bundle, real WebKit and a
scripted Unix service. Single-view fixtures isolate the target and omit
commitment review. The combined case supplies that review and a synthetic
appointment. The first Work fixture used an incorrect button selector.
The final run uses the projects pane. The daemon comparison checks the
local portion of Agenda separately because the legacy result also includes
Calendar status.

The [daemon scenarios](../../../../tests/test_dojo_desktop_views.py) and
[resource comparison](../../../../tests/measure_desktop_views.py) use the
actual Python IPC server, local stores and SQLite with synthetic owners.
The Tester also used a separate React/jsdom channel adapter to exercise the
compiled Rust transport against the real daemon. No live provider, model,
household data, device enrollment, OS sleep or external delivery was used.

```sh
.venv/bin/python -m pytest -qs tests/test_dojo_desktop_views.py tests/test_dojo_reminder_watch.py tests/test_work_dashboard.py tests/test_agenda.py tests/test_household_overview.py tests/test_agent_v2_ipc.py tests/test_owner_reminder_snapshot.py tests/test_desktop_questions.py tests/test_agent_v2_ask_question_ui.py tests/test_agent_v2_native_ask_question_tool.py tests/test_agent_v2_work_items.py tests/measure_desktop_views.py
(cd desktop && node_modules/.bin/tsc --noEmit && node_modules/.bin/vitest run --maxWorkers=3 src/clientView.test.tsx src/*[Rr]eminder*.test.* src/OwnerTimers.test.tsx src/ConversationDraftSend.test.tsx src/*[Ww]ork*.test.*)
(cd desktop/src-tauri && cargo test --offline)
out="$(mktemp -d /private/tmp/view-dojo.XXXXXX)"
python3 desktop/tests/reminder-watch/views.py "$out" --parallel 6 --cases scope combined blur watch poll restore rollback deny wake
python3 desktop/tests/reminder-watch/view_report.py "$out"
```
