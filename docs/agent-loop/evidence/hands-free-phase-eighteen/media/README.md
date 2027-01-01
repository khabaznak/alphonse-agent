# Phase 18 • Desktop and bilingual speech

The fictional cook needs the action, the item and the time without reading
a caption. This check exercises delivery and playback preparation on
`72882699`, December 28, 2026. The instructions and reply languages are
scripted. No model calls, provider accounts, household records, microphone
capture or changes to system volume were needed to prepare these samples.

## Blind check

Give a fresh digital twin **only** the listed WAV files and the prompt
below. Withhold the [answer key](prompts.json), this report and captions.
Give an English listener 413 and 951, and a Mexican Spanish listener 782,
268 and 536. Compare each first report with the corresponding row. Record
any material omissions or ambiguities, including confused quantities or
directions. Treat the listening verdict separately from transport success.

> You are working in a busy kitchen. Listen once to each instruction.
> Say what you would do, when and for whom. Include any amounts, units,
> names, warnings and corrections you heard. Flag anything unclear without
> guessing. Report each clip separately.

## Delivery and rendering

| Clip | Path | Selected local voice | Wall seconds |
| --- | --- | --- | ---: |
| [413](clips/413.wav) | Telegram | Samantha Enhanced | 2.506 |
| [782](clips/782.wav) | Telegram | Paulina, Mexico | 1.304 |
| [268](clips/268.wav) | Telegram | Paulina, Mexico | 1.292 |
| [951](clips/951.wav) | Desktop | Samantha, US | 0.945 |
| [536](clips/536.wav) | Desktop | Paulina, Mexico | 0.739 |
| [614](clips/614.wav) | Telegram | Eddy, Mexico | 1.022 |
| [329](clips/329.wav) | Telegram | Paulina, Mexico | 1.359 |

A first listener reported an ambiguous proper name in clip 268. Two
[separate follow-ups](more.json) test a saved Mexican Spanish voice
preference and a device description with the default voice. Score these
separately using a fresh listener where possible. Repetition can cue the
listener. All original selections were automatic.

**PASS for delivery preparation.** Each Telegram case used a fresh owner
database, a saved voice opt-in and the real listener’s `prepare_reply` and
`send_reply`. The fake client captured a single voice message with the
complete original caption. Timing includes settings lookup, voice selection
and AAC synthesis before dispatch. The listener was never connected to a bot.

Each Desktop case clicked **Read aloud** on a rendered React conversation
message using jsdom. The capture verified one Web Speech call, the exact
text, the language and a local voice using the installed macOS inventory.
The first harness run stopped because Desktop chose standard Samantha while
Telegram preferred Enhanced. The corrected harness rendered the actual
selection for each path. Desktop timing measures only a separate local
`say` and AAC rendering of the captured utterance. Web Speech was mocked.
[Render measurements and WAV checksums](renders.json) refer to the final
run. Its three Telegram clips were byte-identical to the preliminary run.
All clips are decoded to mono PCM at 16 kHz with metadata stripped.

## Images and reminders

**PASS for the focused automated checks.** The 142 Python tests across
ten files took 15.78 seconds. Synthetic history reads worked across queue
cleanup. Revocation, lost keys and unavailable or altered records denied
access. Consent was per private chat, with an in-memory vault. The widget
snapshot tests advanced the scheduler beyond the deadline and reopened
the queue. Accepted alerts cleared, unconfirmed alerts remained visible
and neither sent twice. Revocation and expiry removed stale records.

All 82 Desktop tests in seven files passed in 11.20 seconds. They included
a virtual countdown, changed due time, wake refresh, a targeted cancellation,
a stale owner and withheld replay on an ambiguous send. The separate
capture test passed in 1.06 seconds. No real sleep cycle, production vault,
native WebKit audio, phone speaker, human comprehension or real Telegram
delivery was tested here.

## Reproduce

Use a clean macOS checkout with the project Python and Desktop dependencies,
installed local voices, FFmpeg and permission for disposable local sockets.
Run in zsh from the repository root. The output directory is private and
the capture test runs in a disposable copy.

```sh
e="$PWD/docs/agent-loop/evidence/hands-free-phase-eighteen/media"
t=$(mktemp -d)
mkdir "$t/front"
cp -R desktop/{src,vite.config.ts,package.json,tsconfig.json} "$t/front/"
ln -s "$PWD/desktop/node_modules" "$t/front/node_modules"
cp "$e/capture.tsx" "$t/front/src/capture.test.tsx"
.venv/bin/python -c 'from alphonse.agent_v2.owner_media import installed_voices; import json; print(json.dumps(installed_voices()))' > "$t/inventory.json"
(cd "$t/front" && INVENTORY="$t/inventory.json" PROMPTS="$e/prompts.json" PACKETS="$t/packets.json" ./node_modules/.bin/vitest run src/capture.test.tsx)
PYTHONPATH=.:tests .venv/bin/python "$e/render.py" "$t/clips" "$t/packets.json" > "$t/renders.json"
PYTHONPATH=.:tests .venv/bin/python "$e/render.py" "$t/more" - > "$t/followup-renders.json"
.venv/bin/python -m pytest -q tests/test_owner_{image_history,media,telegram_media,voice_selection,reminder_snapshot,reminder_grants,telegram_listener,telegram_daemon_flow,telegram_ingress,telegram_poller}.py
(cd desktop && ./node_modules/.bin/vitest run src/{ConversationMedia,ConversationMessage,ConversationDraftSend,ReminderWidget,OwnerReminders,ReminderSchedule,ownerReminderTime}.test.*)
```

## Listening results

The coordinator, Critic and Tester acted as three digital listeners. All
heard the five initial samples before checking captions. The two independent
reviewers also heard both follow-ups blind. The coordinator knew the initial
key during follow-up. The listeners use related models. Treat this as a
repeatable ambiguity check, not a population estimate.

| Sample | What the listeners recovered |
| --- | --- |
| 413 | Move the green tray up now. Check at 6:45, rejecting 6:15. |
| 782 | Set the oven to 165 °C and check the bread at 19:25. |
| 951 | Ask Maya for 250 mL of stock at 7:35. Keep the soup covered. |
| 536 | Save two slices for Inés and serve the tart at 8:15 after coffee. |
| 268, 614 | All recovered 14 minutes and excluded 40. The object to turn off was unclear in both voices. One listener heard “nuever”. |
| 329 | All identified the grill after hearing “el asador Weber”. |

The follow-up changed a scripted caption. The assistant has no new automatic
pronunciation or rewording behavior. For an instruction involving equipment,
the object matters as much as the time. Keep mixed-language identification
open. No physical phone, kitchen noise or human comprehension was tested.

## Independent Desktop review

**Critic PASS 9/10.** On macOS with Chrome 159, the reviewer served
`desktop/test-fixtures/hands-free.html` from a clean copy of all 366 tracked
Desktop files at `72882699`. Review covered 1280 × 900 and 760 × 600 with
`?widget&clock`, `?recovery` and `?locked` in separate sessions. The
[photo](desktop/1280-image.png) enlarged by keyboard, focused Close and
returned focus on Escape. The old unavailable image stayed unavailable.
The clock details remained separate from speech. The [voice controls](desktop/760-voices.png)
kept language choices, supported local preview and stop, and offered
Automatic after a simulated Telegram preview failure.

The [widget](desktop/1280-widget.png) distinguished unconfirmed delivery,
the delegated reminder and a running timer. Keeping the reminder preserved it.
Confirming removed only that entry. Snooze and local cancellation left the
timer running. The [recovery view](desktop/760-recovery-visible.png) offered
backup guidance, dismissal and restoration without retrying. A locked vault
disabled new retention while still allowing removal. Independent review used
mocked IPC and Web Speech. Native WebKit and screen readers remain untested.

At the compact size [snoozing](desktop/760-snooze-settled.png) jumped to
the top of the list. The confirmation began at y=656, below the 600 px
viewport. Preserve the reading position and show status beside the affected
row. The reviewer deducted one usability point.
