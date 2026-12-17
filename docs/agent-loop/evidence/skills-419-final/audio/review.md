# Native timer alert probe · #428

The previous native command returned success when macOS started a process.
An existing but undecodable file could fail after launch with no warning in
the timer panel. The command now waits for the player's exit status on a
blocking worker, keeping the webview responsive and reaping the child.
Desktop can report an unsuccessful exit. A successful exit confirms only
the command outcome.

## Dojo setup

The [probe](rehearse.py) builds a disposable unsigned macOS Tauri app from
the actual Rust host using a separate app identifier and hidden WebKit
window. It bundles a [fixture entry point](probe.tsx) with the production
OwnerTimers component and Desktop API. The [observer](observe.ts) records
invoke timestamps without replacing responses. The CLI uses a temporary
source tree, a locked, offline Cargo build and no signing credentials. The
test bundle omits the distribution sidecar. A private socket bridge sends
timer calls to a real disposable Python daemon with a synthetic owner.
No model calls, household credentials, volume changes or settings changes
were needed.

Run at the repository root on macOS with Desktop dependencies installed
and the locked crates cached. The default run uses only silent controls.
Add `--chime` for one audible macOS default alert when appropriate.

```sh
e=docs/agent-loop/evidence/skills-419-final/audio
PYTHONPATH=. .venv/bin/python "$e/rehearse.py"
```

The [recorded run](receipt.json) used `--chime` on Apple Silicon after a
silent rehearsal. Times are milliseconds relative to the browser's start
acknowledgment plus 1,500 ms. The DOM observation records a change inside
a hidden WebKit window. It cannot establish that a person saw the cue.

| Case | DOM change | Sound request | Native command time | Result |
| --- | ---: | ---: | ---: | --- |
| Muted | +25 | None | — | Visual cue only |
| 100 ms silent WAV | +39 | +37 | 917 | macOS player exited successfully |
| Invalid WAV | +37 | +36 | 93 | Player failed and the panel showed its fallback warning |
| Default chime | +42 | +41 | 528 | One system alert command completed successfully |

All four timer readbacks were elapsed with one issued cue and zero misses.
The default chime command started at 05:15:08.332 UTC on 2026-12-17.
Native command time includes player setup and exit. It cannot measure
audio onset, physical speaker output, mute state or human receipt. This
exercise also leaves system sleep and signed release installation unverified.

The original sandbox denied six socket tests and the silent Core Audio
queue. With local device and socket access, all 21 Rust tests passed,
including rejection of a missing path and a player failure on malformed
audio. The first silent fixture showed a disconnected idle poll at shutdown.
The final probe tolerates that disconnect only after its completion signal.
Source hashes in the receipt identify the tested files on base 811324c0.
