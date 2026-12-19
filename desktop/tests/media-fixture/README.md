# Desktop media rehearsal

In desktop run `npm run dev -- --host 127.0.0.1 --port 1456` and visit
[the fixture](http://127.0.0.1:1456/tests/media-fixture/) at 1440×900 and 760×600.
It loads the production App with a fictional owner, simulated IPC, synthetic Web
Audio input, real browser MediaRecorder and simulated local speech playback.
It never needs a hardware microphone or a household connection.

Review file selection, image paste, recording and stopping, attachment
removal, cloud disclosure, captioned and audio-only sends. The first accepted
message stays pending. Reload between submissions. Check Read aloud and Stop
reading on the existing answer. Open Settings → Tools to review Telegram
preferences. Add `?denied` to simulate microphone denial, `?reject` to
simulate pre-enqueue rejection or `?unavailable` for missing voices. Access
`window.mediaFixture` for the in-memory submissions, tracks and speech calls.
Use synthetic files only. This fixture does not exercise the native webview,
the real microphone, physical playback, the daemon or the inference provider.
