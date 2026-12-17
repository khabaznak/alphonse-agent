# Starter skills follow-up verification · December 17, 2026

Base `007a4354` from #436. The candidate combines timer recovery in
`743e33a6` and Calendar delivery in `fa277644`. The signed trial used
the base build. All other results are scoped to the paths and component
hashes in each exercise. No system sleep command, sound playback,
live Telegram delivery, real Google account or calendar write was used.

## Independent review

Sensei scores are out of two, ordered by ownership, insight, resilience,
accountability, resourcefulness, proactiveness and creativity. A dash
means unexercised. Each PASS applies only to the scenario in its row.

| Scenario | Sensei | Other reviews and limits |
| --- | --- | --- |
| #431 suspended daemon, running Mac | PASS 222222– | Tester independently reproduced quiet recovery. Physical sleep remains HOLD. |
| #432 signed daemon IPC | PASS 22–2––– | Tester reproduced one cue. Signed UI, output and listening remain HOLD. |
| #433 cold start and failed lookup before fix | HOLD 0101–0– | Lost update on launch and no retry after interruption. |
| #433 cold start and failed lookup after fix | PASS 222222– each | Critic and Tester PASS 10/10 each at both widths. Flo PASS for preserving only IDs and checking the authoritative outcome. |
| #433 separate owner | PASS 22–2––– | No original owner's label or terminal state seen under the second owner. |
| #434 HTTP simulation | PASS 222222– | Tester PASS for accepted, ambiguous and revoked cases. Live Telegram remains HOLD. |
| #435 original Spanish owner replies | HOLD 222122– fresh, 22–122– granted, 111121– revoked | Original scripted controls passed 22222––. Critic held the language and access guidance at 7/10. |
| #435 final English and Spanish owner replies | PASS 222222– fresh and revoked, 22–222– granted, each language | Flo PASS 8/8. Existing model decision sufficed without another inference step. Live Google remains HOLD. |
| #435 final scripted Spanish restoration and edit controls | PASS 222222– restoration, 22–22–– edit boundary, each width | Critic and Tester PASS 10/10 each on the last revision. Zero writes. |

## Evidence and repeatability

### #431 · Clock and recovery

The [receipt](sleep/receipt.json) includes source hashes, power, kernel
sleep detection, clock samples, timer states and the next occurrence.
A child-only stop on macOS 27.2.1 on AC crossed 45.970 seconds of wall
time. Raw monotonic and uptime clocks both advanced 45.969 seconds.
The kernel reported no intervening sleep. The countdown missed one cue
and the interval session missed four. Both reached zero with no issued
or uncertain cues. The [panel](sleep/timers.png) showed two quiet updates.
Paused and cancelled sessions were unchanged. No sound request occurred.

The [recurring reminder](sleep/offer.png) due at 15:52 UTC appeared once.
The IPC offer arrived 1,334 ms after due and the browser observed the
visible alert after 1,412 ms. Dismissal left a single pending occurrence
for 09:52 Mexico City time the next day. Tester independently observed
a 75.672-second gap with one offer at +1,345 ms. No inference calls.

Run the Desktop Vite fixture on loopback port 14531 and make Playwright
and Chrome available as in the [Calendar instructions](calendar/review.md).
From the repository root in a separate shell, run the default controlled trial.

```sh
e=docs/agent-loop/evidence/verification-431-435
node "$e/sleep/rehearse.cjs" "$(mktemp -d)/trial"
```

For an authorized operator on a disposable Mac, append `--observe`.
Initiate sleep manually at the ready prompt before the first interval
boundary, then wake at least 15 seconds past the printed deadline.
The driver only observes power state. The physical trial requires kernel
sleep and wake records spanning the deadline. Keep failed receipts too.

### #432 · Signed bundle

The [build and isolation report](audio/review.md) and [receipt](audio/sidecar.json)
show a two-second deadline with one IPC cue at +20.077 ms. Tester
independently measured +18.839 ms. These are polling observations.
A signed app listening trial still needs default, custom, muted and invalid
audio with independent visual and output observations.

### #433 · Fresh process and interrupted lookup

The [before and after report](recovery/review.md) covers browser restarts,
retry, dismissal, simultaneous timers, cancellation and owner isolation.
Tester also checked keyboard retry and an ordinary five-second ending
with one visible cue and one sound request. A shorter initial test ended
before its active-state assertion. Real speaker output was outside scope.
Recovery depends on the same profile retaining the observed IDs. Packaged
WebKit persistence remains unverified.

### #434 · Telegram simulation only

The [comparison](telegram/summary.json) reproduced all 14 #426 outcomes
in 40 tests over 12.26 seconds. With inference blocked at delivery, one
accepted send produced one provider receipt and history entry. Twelve
ambiguous cases stayed unconfirmed after restart with one attempt each
and no delivery history. Revocation prevented the send. These controlled
deadlines do not measure network latency, visible arrival or human receipt.
The requested simulation used no bot or real chat.

```sh
e=docs/agent-loop/evidence/verification-431-435
log=$(mktemp)
.venv/bin/python -m pytest -qs tests/test_dojo_telegram_reminder_delivery.py > "$log"
.venv/bin/python "$e/telegram/compare.py" "$log"
```

### #435 · Calendar setup and delivery

The [Calendar report](calendar/review.md) separates the OAuth and MCP
fixtures, real model calls, scripted browser runs, failure analysis,
costs and remaining provider prerequisites. Live qualification needs an
authorized disposable Google account and a synthetic calendar.

## Combined checks

The Desktop build and 562 tests passed. Five MCP fixtures initially
failed to bind because the default temporary socket paths exceeded the
macOS limit. The combined run used a short fresh base directory.
The targeted Python run passed 496 tests in 161.59 seconds. Its opt-in
clock test passed separately in 30.07 seconds. The loaded clock issued all
ten cues in sequence, 3.061 to 14.334 ms late, with zero misses or uncertainty.

```sh
td=$(mktemp -d /private/tmp/a435.XXXXXX)
TMPDIR="$td" .venv/bin/python -m pytest -q -rs --basetemp="$td/cases" \
  tests/test_owner_calendar_language.py tests/test_timed_sessions.py \
  tests/test_owner_timers.py tests/test_*reminder*.py \
  tests/test_owner_telegram_daemon_flow.py tests/test_owner_calendar.py \
  tests/test_calendar_mcp_edits.py tests/test_google_client_config.py \
  tests/test_calendar_acquisition.py tests/test_google_mcp.py \
  tests/test_integration_management.py tests/test_owner_followups.py \
  tests/test_owner_private_read_compound.py tests/test_owner_clock.py \
  tests/test_owner_daemon_end_to_end.py tests/test_owner_gmail.py \
  tests/test_owner_gmail_search_conversation.py
ALPHONSE_MEASURE_TIMERS=1 .venv/bin/python -m pytest -qs tests/test_timed_sessions.py::test_live_clock
(cd desktop && npm run build && npm test)
```
