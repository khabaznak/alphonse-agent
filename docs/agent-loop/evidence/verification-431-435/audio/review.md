# #432 · Locally signed macOS bundle

**Partial verification, December 17, 2026 UTC.** On Apple Silicon macOS
27.2.1 (26B131), a clean archive of `007a4354` built Desktop 0.1.0 and
its PyInstaller sidecar using the existing pinned local release identity.
The archive reused the existing virtual environment and Node dependencies.
Build output, cache and PyInstaller scratch paths were temporary. Nothing
was installed over the household app or submitted for notarization.

The release verifier checked both designated requirements and the nested
bundle signature. The packaged daemon startup and shutdown test passed
in 14.11 seconds. A separate [private IPC test](sidecar.py) with a disposable
owner observed one final cue 20.077 ms after the two-second deadline
measured from start acknowledgment. The [receipt](sidecar.json) records
zero missed or uncertain cues and exit code zero. This measured a local
polling client. It exercised no inference, renderer or audio player.

A separate temporary copy used a unique bundle identifier for WebKit
isolation. Only its outer signature was renewed using the same identity.
The signed daemon hashes matched. Desktop executable hashes matched after
removing signatures from temporary comparison copies. See [comparison](match.json).
That app started its bundled daemon with a dedicated socket, database,
synthetic owner, home and workspace. The launcher verified the database
path and worker readiness. UI discovery was interrupted before interaction.
The launcher had exited. Cleanup verified the exact temporary executable,
terminated the isolated instance and confirmed its process group was empty.

**Open checks.** No authorized listening trial ran. No default chime,
custom file, mute or invalid-file case was exercised in this signed UI.
Output settings, visual timing, physical audibility and independent
end-to-end verdicts remain open. The [earlier unsigned probe](../../skills-419-final/audio/review.md)
is separate evidence. Preserve device volume and obtain an authorized
listening environment before the four signed UI cases.

## Reproduction

Use the [release build procedure](../../../../macos-signing.md) on the same
revision in a disposable checkout with a previously configured local
identity. From the checkout root, set `app` to the verified bundle.

```sh
ALPHONSE_MACOS_APP_BUNDLE="$app" .venv/bin/python -m pytest -q tests/test_macos_bundled_daemon.py
PYTHONPATH=. .venv/bin/python docs/agent-loop/evidence/verification-431-435/audio/sidecar.py "$app"
```
