# #433 · Recovering a timer after an interruption

**A fix was needed.** On 007a4354 a timer had 1,970 ms left when the
browser process closed. The daemon recorded elapsed time and one cue issued
while Desktop was absent. On return, Desktop showed only the paused timer.
Dropping a different timer's first final-state response left an uncertainty
notice with no way to retry. Reconnecting did not trigger another lookup.

The revised [panel](../../../../../desktop/src/OwnerTimers.tsx) saves only
observed session IDs in the owner's local storage. A fresh instance checks
those IDs through the existing private owner API. The daemon supplies
both the outcome and the title. A live cue takes precedence. An elapsed
timer without a live cue gets a quiet update until dismissal. A failed
lookup offers a manual check or another attempt on reconnect. No model
calls, server changes, automatic polling loop per failed lookup or saved
timer labels were needed. See the [scope of recovery](../../../../desktop-timers.md).

## Observations on December 17, 2026 UTC

| Run | Remaining at process exit | Return | First lookup interrupted | Reconnected |
| --- | ---: | --- | --- | --- |
| [Baseline](before-1280.json) | 1,970 ms | [No update](before-1280-reopened.png) | [Unverified](before-1280-unknown.png) | [Still unverified](before-1280-reconnected.png) |
| [1280 × 900](after-1280.json) | 1,989 ms | [One update](after-1280-reopened.png) | [Check again](after-1280-unknown.png) | [One update](after-1280-reconnected.png) |
| [390 × 844](after-390.json) | 1,964 ms | [One update](after-390-reopened.png) | [Check again](after-390-unknown.png) | [One update](after-390-reconnected.png) |

Each run used four separate headless Chrome 159 processes sharing one
temporary profile and two disposable real owner daemons. The
[Desktop fixture](../../../../../desktop/test-fixtures/timers.html) simulated
identity, sound and unrelated services. Timer and reminder calls used
the [IPC bridge](../../skills-419-wave2/bridge.py) and offline scripted
inference. No actual sounds or external services. Independent IPC
reads confirmed elapsed, paused and cancelled states before reopening.
Switching the fixture identity and daemon showed only the other owner's
active timer. Neither profile lookup exposed the original owner's labels
to the alternate owner. On returning to the original owner, the paused
timer stayed paused and the cancelled timer produced no elapsed notice.
Dismissal survived another process launch.

The second scenario paused the renderer through expiry, dropped one
successful lookup response, simulated list unavailability, then restored
connectivity. Each revised run looked up that same ID twice, showing
one quiet ending on the successful retry. No sound request or live
visual alert occurred in these recovery scenarios. The JSON records
include each lookup, independent observations and source hashes. This
exercise does not establish release WebKit storage persistence, behavior
after clearing a profile, physical sleep or device audio.

The [component tests](../../../../../desktop/src/OwnerTimers.test.tsx)
also cover a mismatched ID, manual retry, dismissal, the connection prop
changing and a live cue winning over a pending lookup. All 11 passed.
TypeScript checking passed.

## Repeat

From the repository root, run Vite on a local port in a separate shell.
Make Playwright available via NODE_PATH if necessary. The runner needs
Chrome, local sockets and a fresh output directory. Use --baseline only
when serving the original 007a4354 files.

```sh
(cd desktop && ./node_modules/.bin/vite --host 127.0.0.1 --port 14533 --strictPort)
```

```sh
export DOJO_OUTPUT=$(mktemp -d)
runner=docs/agent-loop/evidence/verification-431-435/recovery/rehearse.cjs
node "$runner"
node "$runner" --compact
(cd desktop && npm test -- src/OwnerTimers.test.tsx && ./node_modules/.bin/tsc --noEmit)
```
