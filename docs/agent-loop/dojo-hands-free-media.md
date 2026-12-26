# Bilingual speech and image history

Milestone 19, #475 and #477. First candidate based on `8c1e587d` with
uncommitted changes. Use synthetic media and a disposable owner database.

## What ran

- Run `.venv/bin/python -m pytest -q tests/test_owner_{image_history,voice_selection,media,telegram_media,telegram_daemon_flow,telegram_handoff,telegram_ingress,telegram_listener,telegram_poller}.py`.
  The 110 checks passed with local Unix socket access. Earlier sandbox runs
  blocked two daemon binds. The tests use fake Telegram and inference
  responses. They cover correct voice selection, one-send behavior, private
  image access after queue removal, deletion and Telegram access withdrawal.
- In `desktop/`, run `./node_modules/.bin/vitest run src/Conversation{Media,Message,DraftSend}.test.tsx`
  and `./node_modules/.bin/tsc --noEmit`. All 62 tests and type checking passed.
  Web Speech and IPC were simulated. These checks do not establish playback
  quality or actual rendering on a phone.

## Local speech comparison

For one short instruction about checking an oven in ten minutes, elapsed
rendering times on this Mac included setup and file output. These are single
observations, not a benchmark of steady-state latency.

| Path | Spanish | English | Observations |
| --- | ---: | ---: | --- |
| macOS installed voices | 3.47 s | 1.26 s | Paulina for Mexico and Samantha Enhanced for the US. Includes discovery and AAC output. The sandbox blocked AAC conversion, which worked outside it. |
| Qwen3-TTS 0.6B CustomVoice | 13.37 s | 16.09 s | Ryan, CPU, two threads, WAV. The existing adapter could not resolve the model ID with offline mode enabled. Passing the already cached snapshot path worked. |

Neither path made a paid inference call or downloaded a model. Qwen required
an existing 2.3 GB cache and separate runtime dependencies. Installed voices
were selected for the current candidate. The alternatives were not compared
by a human listener.

The coordinator also listened to three synthetic installed-voice clips
with times, temperatures and one mixed-language instruction. Actions and
numbers were intelligible in this check. The Spanish pronunciation of
“Weber” could be mistaken for “nueve”. A qualified listener should evaluate
names, units, mixed-language phrases and timing through both actual playback
paths. Live provider delivery, human playback signoff, independent rendered
review and the combined milestone rehearsal remain open in this record.


## Private Telegram image retention recheck

Saving images now requires explicit consent for the mapped private chat.
The daemon compares the authenticated owner and current destination with a
versioned token from the settings view. A later grant cannot backfill old
images or apply to an earlier pending Telegram update. Desktop inputs retain
their own event-bound history policy.

Retained Telegram image bytes use AES-256-GCM with a random nonce per
image. The key for each grant lives in the configured credential vault.
Missing key access prevents saving or reading a copy. Removing consent
deletes the grant and its retained bytes in one transaction. Key cleanup
runs after revocation, or on the next settings visit for an unlink or a
temporarily inaccessible vault. Queue bytes, filenames, captions, backups,
storage remnants and provider copies remain outside this guarantee.

The focused command
`PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_owner_image_history.py tests/test_owner_telegram_media.py`
passed 47 tests using an in-memory credential backend and disposable owner
databases. Checks include initial refusal, stale consent, a second private
chat, delayed input, ciphertext substitution, key loss, revocation during
key loss, unrecoverable legacy images, credential changes, unlink and the
Desktop IPC boundary. No live vault or Telegram credentials were used.
