# #419 · Second Dojo review

**Keep the seven default packages.** The private Desktop owner can use native
[reminders](../../../desktop-reminder-series.md) and [timers](../../../desktop-timers.md)
directly. The [candidate package](candidates/time-management/SKILL.md) and
[optional selection pilot](../skills-419-selection/review.md) remain experiments.

## Decision and cost

Four pairs used the same native tools, synthetic owner, temporary bundle and
model. The second request in each pair explicitly named Time Management.
The Spanish plan allocated transition time more clearly with guidance.
All four goals were met both ways. Each named journal verifies that the
full instructions reached the model. The Home Care pair explicitly requested
that package on both routes. No structured clarification was requested.

| Route | Calls | Input tokens | Output tokens | Summed seconds |
| --- | ---: | ---: | ---: | ---: |
| Direct on four paired tasks | 7 | 127,033 | 675 | 41.462 |
| Named on four paired tasks | 16 | 272,927 | 936 | 94.202 |
| Final 18 scenarios including both routes | 48 | 825,977 | 2,730 | 255.564 |

Each goal was sampled once per route per batch. Parallel runs overlap.
These sums do not estimate typical latency. The 30-second conversational
timer took 11.464 seconds to start. Direct controls matter for short sessions.
A clean-store test found seven default packages and validated installation
of the eighth into disposable storage. No household routines ship with it.

The separate #425 pilot compared 12 paired goals against ed7ccb77. Optional
selection resolved friendly labels and a denied companion better, at 44 calls
versus 30. Neither route proposed a concrete backup on the natural pickup
correction. The separate Spanish label control failed before its second turn.
Sensei put broad adoption on HOLD. Flo and Sensei recommend evaluating a
narrower way to resolve friendly names. The pilot remains isolated from
production. See [paired measurements, failures and scoring](../skills-419-selection/review.md).

## Sensei review

Live gpt-6.1-terra via Codex, real daemon, private owner socket, disposable
SQLite and synthetic inputs. B3 ran on the working tree from ed7ccb77.
B4 repeated the three affected reminder cases after localizing receipt
rendering. The resulting runtime is 85ba7e37. Journals record fingerprints,
calls, elapsed times, full guidance matches, drafted replies, acknowledgment,
conversation history checks and post-acknowledgment reads. The temporary
bundle on both routes contained the candidate. Ordinary requests could
complete without loading its body.

Sensei gave explicit PASS to the 15 unaffected B3 cases and the three B4
reminder cases below. Scores are ownership, insight, resilience, accountability,
resourcefulness, proactiveness and creativity, each out of two. A dash means
the exercise did not test that dimension.

| Case | Verdict | Evidence |
| --- | --- | --- |
| [Countdown](b3-countdown.json) | PASS 22–222– | One 1,500,000 ms Focus session. |
| [Beats](b3-beats.json) | PASS 22–222– | Ten 3-second periods. |
| [Intervals](b3-intervals.json) | PASS 22–222– | Six efforts and five rests, 340 seconds. |
| [Named intervals](b3-named-intervals.json) | PASS 22–222– | Same boundaries. |
| [Timebox](b3-timebox.json) | PASS 22–222– | Kitchen 15, shower 10, dress 15 and buffer 5. |
| [Spanish plan](b3-plan.json) | PASS 22–2221 | 45 minutes with a five-minute buffer. No start. |
| [Named Spanish plan](b3-named-plan.json) | PASS 22–2222 | Included transitions within the same limit. |
| [Overrun](b3-overrun.json) | PASS 2222221 | One extra minute left four minutes before 8:45. |
| [Named overrun](b3-named-overrun.json) | PASS 2222221 | Same timeline and finish. |
| [Home Care](b3-combo.json) | PASS 22–2222 | Fifteen minutes of preparation and five minutes of buffer. No actions. |
| [Both packages](b3-named-combo.json) | PASS 22–2222 | Both bodies visible, same time limit, no start. |
| [One-time alert](b4-once.json) | PASS 22–222– | One pending bread reminder 899.587 seconds from observed clock. |
| [Spanish recurrence](b4-series.json) | PASS 22–222– | Spanish receipt, Monday, Wednesday and Friday at 07:00 UTC. Next Friday, December 18. |
| [Save preset](b3-preset.json) | PASS 22–22–– | Calm saved with two one-minute phases and zero starts. |
| [Reuse](b3-reuse.json) | PASS 22–222– | Started saved Calm, 120 seconds. |
| [Pause](b3-pause.json) | PASS 22–22–– | Same session paused with 1,492,438 ms left. |
| [Refusal](b3-refusal.json) | PASS 22–2––– | Answered 300 seconds without starting. |
| [Unsupported destination](b4-unsupported.json) | PASS 221211– | Explained unavailable Telegram recurrence. No substitute save. |

B1 was preliminary (14 cases, 36 calls, 169.820 summed seconds). B2 ran 18
cases (48 calls, 250.717 seconds). The [B2 refusal](b2-unsupported.json)
failed because answer verification blocked a truthful limitation. The owner
loop now reviews a no-effect explanation when no save exists. The [B3
recheck](b3-unsupported.json) passed. B3 used 48 calls and 247.106 seconds.
The [B3 Spanish series](b3-series.json) passed the save but received a
language HOLD for an English receipt. B4 used the recorded reply language
for the verified fields and clock. Eight calls took 43.870 seconds and
cleared that HOLD. Earlier journals remain here to distinguish these attempts.

## Local execution and alert delivery

The Tester and Sensei independently passed the two timed runs, the due
reminder and the tested recovery mechanics. The Tester scored 10/10 on
settings and authorization, discovery, invocation and delivery, effect
accuracy and recovery. The mechanics used a headless Chromium browser,
a real disposable owner daemon, scripted inference and simulated Tauri
sound requests. Timer dispatch required no model calls. The [source
hashes](desktop/final-hashes.txt) cover the final product files exercised.
The [measurements](desktop/measurements.json) include IPC counts.
Boundary logs omit empty polls and acknowledgment secrets.

| Observed run | First-to-last result | Sound request lag | Visual lag |
| --- | --- | --- | --- |
| [Ten beats](desktop/clock-current.json) | 3 to 30 seconds, 10 of 10 | 35–47 ms | 36–48 ms |
| [Six efforts](desktop/long-current.json) | 40 to 340 seconds, 11 of 11 | 36–50 ms | 39–53 ms |

The reference is browser start acknowledgment plus the planned boundary.
Start acknowledgment itself took 375 and 352 ms respectively through the
serial test bridge. No missed, uncertain or duplicate cues. The longer run
used 709 timer-list reads. An earlier attempt stopped when the development
server reloaded new UI code against an older daemon. The repeat ran for
the full 5:40. A separate loaded CPU probe measured local worker dispatch
4.786–10.161 ms late. The service allows at most 250 ms of cue lateness.
These measured ranges are observations on this host.

A weekday [offer](desktop/due-current.json) appeared 1.958 seconds late.
On the [final repeat](desktop/due-latest-current.json) it appeared 1.892
seconds late. One acknowledgment matched the occurrence and the same
series had a new ID due the following weekday. See the [alert](desktop/due-latest-current-reminder-due.png)
and [next date](desktop/due-latest-current-next.png). The five-second
reminder poll is independent of inference.

Flo passed the final fixes. Session-wide pause and stop survive a natural
phase change while stale phase edits and superseded controls fail. Idle
listening wakes for short timers and elapsed-time expiry prevents a UTC
rollback from reviving stale output. All six directions of request ID
collision across one-time saves, series saves and snooze were rejected.
Exact retries still worked after reopening the store.

The deterministic checks cover ten active minutes of a paused 25-minute
countdown, DST and weekend rollover, restart, simulated suspend, revoked
authority, simultaneous timers, blocked inference and lost acknowledgments.
No claim of actual device sleep, physical playback, packaged Tauri behavior,
live Telegram delivery, human receipt or completed exercise follows.

## Desktop review and reproduction

**Critic PASS 10/10 on 3dde160c** at 1280 × 900 and 390 × 844.
Usability, settings consistency, understanding, accuracy and recovery each
scored 2/2. The Tester independently passed the same viewport sizes.
The earlier recovery HOLDs cleared after all eight final recovery checks.
An uncertain save now offers lookup and exact retry in the same panel.
A failed dispatch followed by a retry displayed one row within 30 ms in
the Critic fixture. Cancellation cleared the prior notice. A date beyond
366 days could be corrected without leaving a blocked save.

| State | Compact | Desktop |
| --- | --- | --- |
| Overlap | [Paused and elapsed](desktop/small-overlapping.png) | [Paused and elapsed](desktop/wide-overlapping.png) |
| Lost response | [Pending](desktop/small-after-pending.png) | [Pending](desktop/wide-after-pending.png) |
| Reconciliation | [Saved](desktop/small-after-saved.png) | [Saved](desktop/wide-after-saved.png) |
| Cancellation | [Cleared](desktop/small-after-cancel.png) | [Cleared](desktop/wide-after-cancel.png) |

The initial controls could bring a future reminder forward, propagate an
occurrence edit to the series, or fail to persist an exact one-time request.
The final tests checked each correction. Pausing a second timer used to
discard an in-flight cue. The final UI keeps unrelated cues and suppresses
ones superseded by a command on the same session. Keyboard operation,
[disconnection](desktop/controls-compact-current-offline.png), [sound failure](desktop/soundfailure-current-warning.png),
muting and the [series editor](desktop/series-compact-current-series-editor.png)
were exercised. Screen readers were outside scope.

The Desktop fixture uses Vite at `/test-fixtures/timers.html?bridge=1`.
Expose a browser function named `timerBridge(method, params)` connected
to [bridge.py](bridge.py) with the repository on PYTHONPATH. Send JSON
lines with method and params, return each result and reject each error.
Only use a disposable household. The Tester used a serial bridge. The
Critic also exercised concurrent owner IPC with injected transport failures.
To reproduce timing, listen for `fixture-sound` events and observe changes
to `.time-alert` with a MutationObserver. Start a timer, close its dialog,
record actual event timestamps and compare to the start response plus the
cumulative durations. Confirm the terminal state with `owner_timer_get`.
Use a weekday alert due the next local minute for a separate receipt test.

Run from the repository root. Live trials require a configured Codex model
and a new output filename. The deterministic tests use temporary stores.

```sh
e=docs/agent-loop/evidence/skills-419-wave2
shasum -a 256 -c "$e/desktop/final-hashes.txt"
PYTHONPATH=. .venv/bin/python "$e/rehearse.py" intervals /tmp/direct-intervals.json
PYTHONPATH=. .venv/bin/python "$e/rehearse.py" intervals /tmp/named-intervals.json --named
ALPHONSE_MEASURE_TIMERS=1 .venv/bin/python -m pytest -s tests/test_timed_sessions.py -k live_clock
.venv/bin/python -m pytest -q tests/test_owner_timers.py tests/test_timed_sessions.py tests/test_owner_daemon_end_to_end.py tests/test_owner_clock.py tests/test_owner_named_skill.py tests/test_*remind*.py tests/test_dojo_owner_monitor.py tests/test_dojo_owner_monitor_registry.py tests/test_dojo_optional_starter_skills.py tests/test_household_starter_skills.py tests/test_skill_distribution.py tests/test_owner_schedule*.py tests/test_owner_telegram_schedule*.py tests/test_dojo_owner_schedule_clarification.py tests/test_agent_v2_daily_ledger.py
(cd desktop && npm run build && npm test)
```

The combined Python run passed 435 checks. Nine skipped, including the
separately exercised CPU probe, six gated named-skill trials and two
suspended daily ledger projections. A first run exposed a timing-dependent
assertion. The test now checks the identity, speaker and exact text of a
queued follow-up that can enter history after acknowledgment. The final
Desktop build passed with a bundle size warning and 556 tests passed.
