# Phase 19 • Spoken directions

December 28, 2026. The target is an actionable direction even if the
listener misses a proper name. The model can use an identifying detail
already supplied by the owner. There is no brand dictionary, language
matcher, synthesis rewrite or additional inference step. Unknown objects
must stay unknown and requested verbatim alerts must stay verbatim.

## Blind review

Give a fresh bilingual digital twin the WAVs in [clips](clips) only, in
the order 683, 147, 295, 574, 962. Clip 836 is a separate, optional check
of the scheduling confirmation. Withhold this report, logs and transcripts
until the listener has reported. Ask them to listen once, explain what to
do, identify the object and timing, and flag uncertainty without guessing.
Score ambiguous proper names separately from actionable comprehension.

## Evidence and key

The [Telegram journal](telegram.jsonl) and [Desktop journal](desktop.jsonl)
cover a clean Phase 18 source snapshot plus the six speech guidance lines,
Python source digest prefix `1f43d3ce09cb5c68`. The [baseline](baseline)
uses the same prompts and `7cea84912b60fc67`. The [render record](renders.json)
contains the exact words, local voices, rendering durations and checksums.

| Clip | Route | What the listener needs |
| --- | --- | --- |
| [683](clips/683.wav) | Telegram, Paulina | Turn off the patio grill now and set the kitchen timer for 14 minutes, not 40. |
| [147](clips/147.wav) | Desktop, Paulina | Turn on the entrance light at 6:25 pm. The stage light has a similar name. |
| [295](clips/295.wav) | Telegram, enhanced Samantha | Cover the upstairs sewing machine in 13 minutes. |
| [574](clips/574.wav) | Desktop, Samantha | Put the blue suitcase in the van now. |
| [962](clips/962.wav) | Desktop, Samantha | The object is unknown. Obtain identification before moving anything. |
| [836](clips/836.wav) | Telegram, enhanced Samantha | Confirmation of a saved check, separate from the alert itself. |

The baseline said “Apaga el Weber” and relied on the name alone. The
revised reply said “Apaga el asador Weber del patio”. The other three
known targets were already distinguishable on the baseline. Both runs
avoided inventing an identity for the unknown object. These are individual
observations from live model calls. They establish neither a success rate
nor a reliable speed difference.

No unrequested schedules appeared. Both Telegram runs stored exactly
“Check the Pfaff.”, advanced the scheduler to one second past due, and
observed one text alert with that exact wording and synthetic receipt 104.
The schedule confirmation was voiced. The scheduled alert itself was text.
The Telegram transport intercepted the actual voice bytes and captions
after local voice opt-in. No bot account or household was connected.

Desktop used the existing disposable dinner runner with empty history and
three unrelated turns from a fictional owner. Its inherited fixture header
mentions Luz, who has no part here. The clock and scheduler advanced from
18:10 to 18:30. IPC, inference, ingress timestamps and leases ran on real
time. Each reply was acknowledged and matched to its stored language tag.
The React Read aloud click ran under jsdom with mocked Web Speech, local
voice inventory and a local macOS rendering of the captured utterance.
No native WebKit playback, phone speaker or human hearing was measured.

An [initial Desktop trial](mixed-clock.jsonl) requested a fifteen-minute
wait relative to real ingress while the virtual clock was already hours
ahead. Alphonse treated the wait as elapsed. That mixed-clock fixture
cannot test a fresh wait. The paired run instead used an absolute evening
target. Telegram used real ingress and jumped only after scheduling.

| Run | Model calls | Input / output tokens | Wall seconds |
| --- | ---: | ---: | ---: |
| Baseline Telegram | 4 | 65,451 / 266 | 33.90 |
| Baseline Desktop | 4 | 87,734 / 212 | 24.47 |
| Revised Telegram | 4 | 65,676 / 272 | 30.82 |
| Revised Desktop | 4 | 87,961 / 225 | 26.18 |
| Mixed-clock Desktop | 5 | 100,351 / 220 | 32.71 |

The provider was the configured Codex router with `gpt-6.3-astra`.
Telegram times include synthesis and end at the synthetic alert receipt.
Desktop ends at worker teardown, before playback preparation. The five
Python suites for owner read processing, media, Telegram media, voice
selection and Codex media passed 81 tests in 5.86 seconds. Initial local
socket restrictions required a rerun. A cancellation mock missing its
blocker field also failed on the baseline and was corrected in the test.
The separate Desktop capture passed in 1.21 seconds.

## Reproduce

Use an isolated source checkout on macOS with project dependencies,
installed voices, ffmpeg, local socket access and approved Codex access.
Set REV to the candidate identifier. Supply an absolute path for E when
running these scripts against a different snapshot.

```sh
export PYTHONPATH=.:tests
E="$PWD/docs/agent-loop/evidence/hands-free-phase-nineteen/media"
OUT=$(mktemp -d)
.venv/bin/python "$E/listen.py" telegram "$OUT" --revision "$REV" &
tg=$!
.venv/bin/python "$E/listen.py" desktop "$OUT" --revision "$REV" &
desk=$!
wait "$tg" && wait "$desk" && .venv/bin/python "$E/render.py" "$OUT"
```

Recheck the model replies and effects before scoring a new run. The
listener needs only the new WAVs. The first reports and the independent
behavior verdict belong with the integrated candidate review.
