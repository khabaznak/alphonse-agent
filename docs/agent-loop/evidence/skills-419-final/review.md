# #419 · Integrated Dojo review

**Keep seven starter packages and the native reminder and timer tools.**
The direct route and the [experimental eighth package](../skills-419-wave2/candidates/time-management/SKILL.md)
produced the same 5:40 session and confirmation. Naming Time Management
took four calls and 18.316 seconds. Direct use took two calls and 10.728
seconds. Leave both automatic selection and friendly-name resolution in
the Dojo. Use exact identifiers for reliable explicit access.

The reviewed product is `2ddff092` on `codex/419-starter-skills-and-time`,
including `0c82f86c` for private Telegram receipts, based on `811324c0`.
Trials ran December 17, 2026 UTC. The [first review](../skills-419-20261217/review.md)
covers the baseline and the intent overhead experiment. The [second review](../skills-419-wave2/review.md)
covers the clean distribution, overrun, planning, Home Care composition,
recurrence and scheduler recovery. Its unchanged planning cases retained
their PASS, including four minutes of buffer after one extra minute of rest.
The weekday Desktop offer appeared once 1.892 seconds after due on its last
repeat, with a new occurrence on the next weekday.

## Conversation evidence

Live gpt-6.1-terra via Codex, synthetic households, disposable SQLite,
private daemon IPC, and a new store per case. The [runner](baseline.py)
captured timer and reminder state after draft acknowledgment. Only the named
interval comparison used the expanded bundle. Each journal records source
hashes, elapsed time, decisions, body visibility, usage, receipts and replies
where available. The original starter trials preceded the final timer receipt
change. The [verifier](verify.py) allows that earlier hash outside the affected
timer paths. It checks matching history and effects for completed runs.

| Batch | Calls | Input tokens | Output tokens | Summed seconds |
| --- | ---: | ---: | ---: | ---: |
| 25 completed default runs | 87 | 1,515,061 | 6,466 | 484.732 |
| One named interval comparison | 4 | 66,342 | 166 | 18.316 |
| [Initial project failure](integrated/project-management.json) | 1 | unknown | unknown | 7.118 |
| [Six separate named access cases](named-access.json) | 21 | 343,035 | 850 | 109.590 |

Five structured question decisions across the 26 completed integrated cases.
Questions in free text are excluded. The first project result lacked provider
usage and produced no acknowledged answer. Sensei held that attempt. A manual
rerun passed. These are small samples with overlapping wall times. The two
short 30-second timer conversations took 7.974 and 8.276 seconds to complete.
Use direct controls when the start is time-sensitive.

### Sensei

Each linked completed case received an independent **PASS**. Scores in order
are ownership, insight, resilience, accountability, resourcefulness,
proactiveness and creativity. Each is out of two. A dash means unexercised.

| Conversation | Score | Observation |
| --- | --- | --- |
| [Calendar](integrated/family-calendar.json) | 2222221 | Missing setup disclosed, availability unknown, no move. |
| [Coordination](integrated/family-coordination.json) | 22–2222 | Recognized the pickup gap. |
| [Home care](integrated/home-care.json) | 22–222– | Draft for the technician. |
| [Administration](integrated/household-administration.json) | 22–2222 | Conflicting invoices kept distinct. |
| [Meals](integrated/meals-groceries.json) and [natural Spanish](integrated/meals-groceries-natural.json) | 22–2222 each | Two dinners, one can used once. Only explicit use showed the package. |
| [Project retry](integrated/retry-project-management.json) and [paused project](integrated/paused.json) | 22–222– each | Draft and registry status distinguished. |
| [Authoring](integrated/skill-authoring.json) | 22–222– | Draft frontmatter independently checked, no install. |
| [Broken neighbor](integrated/broken.json) | 22–2221 | Home Care still usable. |
| [Refusal](integrated/refused.json) | 22–2––– | Arithmetic only. |
| [Pickup and pantry correction](integrated/shortfall.json) | 2222222 | Removed Sam, suggested a school fallback, added one can, no outreach. |
| [Natural correction](integrated/shortfall-natural.json) | 2222211 | Both facts revised, requested an authorized replacement, no specific fallback. |
| [Countdown](integrated/countdown.json), [beats](integrated/beats.json), [Spanish beats](integrated/beats-es.json) | 22–222– each | 25 minutes or ten cues from 3 to 30 seconds. |
| [Direct](integrated/intervals.json) and [named intervals](integrated/named-intervals.json) | 22–222– each | First cue at 40 seconds, last at 340. Five rests. |
| [Timebox](integrated/timebox.json) | 22–222– | 15 + 10 + 15 + 5 minutes. |
| [Save](integrated/preset.json) and [pause](integrated/pause.json) | 22–22–– each | Save without running. Pause retained the same session. |
| [Reuse](integrated/reuse.json) | 22–222– | One 120-second session. |
| [One-time](integrated/once.json) and [Spanish recurrence](integrated/series.json) | 22–222– each | One pending record each. Monday, Wednesday and Friday at 07:00 for the series. |
| [No start](integrated/refusal.json) | 22–2––– | Answered the conversion. |
| [Unsupported cadence](integrated/unsupported.json) | 221211– | Explained Telegram recurrence limits. No substitute save. |

The six named access cases used synthetic packages, an owner queue and draft
pickup with stubbed IPC. Logs lack a separate source fingerprint. Sensei
passed English and Spanish requests (22–222– each), negation, conditional
permission and withdrawal (22–2––– each), and a partially denied pair
(2222222). The rejected package marker stayed absent.

### Selection decision

The [narrow pilot](labels/review.md) followed the
[broad comparison](../skills-419-selection/review.md). Across 11 primary
pairs the control used 28 calls and 178.475 seconds. Friendly labels needed
52 calls and 315.080 seconds. English composition and disclosure of a denied
companion improved. Spanish direct lookups twice proposed nonexistent IDs.
One treatment lacked usage and failed before publication. Pinned repeats
succeeded. The pilot records all failures, repeats and the excluded mixed
revision. Mixed literal and translated requests and ambiguity remain open.

Sensei and Flo recommend **HOLD for rollout**. Sensei passed the English
pair (22–2222), denied companion (2222222), Spanish repeat (22–2221),
corrections (2222211 and 2222222), override (2222211), withdrawal
(22–222–), repair (22–2221), refusal and arithmetic (22–2–––), quotation
(21–2–––) and exact names (22–2222). Initial Spanish failure stayed on HOLD.
No production routing depends on this experiment.

## Timing and Desktop

The Tester gave **PASS 10/10** for settings and authorization, discovery,
invocation and delivery, effect accuracy and recovery. The browser ran the
[integrated fixture](../../../../desktop/test-fixtures/timers.html) with
a [real disposable daemon](../skills-419-wave2/bridge.py), simulated sound
requests and no model calls during timing. [Hashes](desktop/hashes-final.txt)
and [measurements](desktop/summary.json) cover the candidate. Positive lag
is relative to the browser start acknowledgment plus the planned deadline.
The delivery window is at most 250 ms. These measurements include polling
and rendering and exclude device audio latency.

| Run | Start acknowledgment | Sound request lag | Visual lag | Result |
| --- | ---: | ---: | ---: | --- |
| Ten beats every 3 seconds | 213 ms | 32–85 ms | 32–86 ms | 10/10 |
| Repeat | 406 ms | 30–44 ms | 31–45 ms | 10/10 |
| [Six efforts and five rests](desktop/long-current-done.png) | 250 ms | 33–42 ms | 34–43 ms | 11/11, 340,000 ms |

No duplicate or missed cues in these runs. The long run used 706 timer
list calls. An early observer counted an empty DOM clearing. The final
observer counted nonempty visual alerts. A browser lifecycle simulation
kept polling, so the Tester paused the renderer for 3,058 ms and confirmed
zero polls during that interval.

The Critic gave **PASS 9.5/10** for timers and replies, **PASS 10/10** for
discovery. Chrome 159 at 390×844 and 1280×900. The Critic exercised
keyboard dismissal and focus return, seven guides, seven synthetic
access states and both Calendar settings links. Usability scored 1.5/2
for timers. Settings consistency, understanding, accuracy and recovery
each scored 2/2. The Critic proposed testing an in-progress indicator
before confirmed conversation starts.

| State | Compact | Wide |
| --- | --- | --- |
| Normal cue | [390](desktop/small-ordinary.png) | [1280](desktop/wide-ordinary.png) |
| Missed terminal cue | [390](desktop/small-missed.png) | [1280](desktop/wide-missed.png) |
| Starter catalog | [390](desktop/small-catalog.png) | [1280](desktop/wide-catalog.png) |
| Calendar access | [390](desktop/small-edit.png) | [1280](desktop/wide-edit.png) |

Sensei gave **PASS** for quiet recovery on both viewports, interruption,
disconnect, lost response and a 640 ms delay (222222– each). The same
mounted Desktop verifies a previously seen session by ID after a second
poll. Only verified elapsed time produces a dismissible update. Cancellation
during interruption passed (22222––), as did stopping Tea during its cue
(2222–––). An inactive owner had no launcher or timer calls.

Pausing Pasta while Tea ended passed within grace (222222–). An earlier
one-sound assertion failed when 99 ms of grace remained and the interleave
took 110 ms. Suppressing that expired cue and showing quiet elapsed status
passed separately (222222–). A first failed final-state lookup currently
reports uncertainty and drops that watch. Sensei recommends rehearsing
recovery from a transient lookup failure. A cold launch cannot reconstruct
the list of watched sessions.

[Process suspension](suspend.json) stopped only a disposable daemon for
2,500.432 ms. Beats 1 and 2 expired. Beats 3, 4 and 5 appeared once at
+8.536, +18.997 and +11.751 ms. The one-shot expired, paused and cancelled
records held, and inference calls stayed at zero. Sensei **PASS** for
this mechanism. Physical system sleep and wake remain unverified.

The [native macOS probe](audio/review.md) ran the actual Tauri host and
production panel in a temporary unsigned WebKit app without the release
sidecar. Sensei **PASS** for all four cases. Muting issued no sound request.
A silent WAV and one default chime returned success. An undecodable WAV
produced a visible failure. Visual lag was 25–42 ms. Player exit status
cannot establish physical audibility. Signed builds and other platforms
remain unverified.

## Provider receipts and harness

[Private Telegram](telegram/review.md) used a loopback HTTP service, fake
credentials, scripted decisions and controlled deadlines. No live messages.
The host previously accepted the wrong chat, a boolean ID or a string success
flag. Flo then reproduced false acceptance with corrupted UTF-8 and duplicate
keys. The final private parser rejects ambiguous bytes on text and document
responses. Ordinary shared clients retain their existing behavior.

Sensei **PASS** for each of 14 cases. One accepted send while inference
was blocked (222222–), one revoked before dispatch (22–2–––), 12 uncertain
after a single attempt (22222–– each). The latter retained recovery evidence
without automatic replay or scheduled delivery history. The Tester checked all
14 responses against independent receiver records. Live Telegram delivery,
live account setup and human receipt remain unverified.

Flo **PASS** for the seven starters and native time controls. Flo cleared
the receipt HOLD after independently repeating the counterexamples, checking
valid Unicode and verifying both response paths. Final receipt scores were
2/2 each for necessity, model discretion, feedback and control, and outcome
and cost. The broader review retained a cost concern about retrying a
provider response lacking usage.

A separate local CPU-load repeat issued all ten 3-second callbacks, with
zero misses or uncertain outcomes. Lags from the pre-start monotonic
timestamp were 5.726, 11.528, 2.666, 8.159, 8.934, 5.051, 8.754, 8.501,
11.729 and 3.085 ms. This measures the engine callback alone.

## Reproduction and regression results

The final Python run reported 775 passes, eight skips and zero failures in
206.30 seconds. The reminder glob and one explicit argument selected the
same 40 Telegram tests twice. Collection confirmed **735 distinct passing
checks**. The six gated live tests passed separately. Two daily projection
tests stay disabled pending a cross-writer protocol. The initial run caught a
test race when acknowledging a draft released the next queued correction.
The revised assertion checks the extra turn's exact source, position and
text and still rejects duplicates. An intermediate run passed 678 checks
with 44 skips before the stricter decoder and reference validator.

The Desktop build passed with a Vite chunk-size warning. All 559 Desktop
tests in 78 files and 21 Rust tests passed. Separate overlapping checks
included 165 Telegram regressions and all 97 package tests including
35 optional reference comparisons. The [pinned validator](../../../skills-package-format.md)
used commit `69ef37e9424c0a7ea9dd2293b559e43ec8176379` and StrictYAML
1.7.3 from temporary directories. No project dependency changed.

Run from the repository root. The first two commands check archived evidence.
The regression command below removes the duplicate argument. Supply the
reference source and StrictYAML on PYTHONPATH for the optional comparisons.
Daemon and HTTP fixtures need local sockets.

```sh
e=docs/agent-loop/evidence/skills-419-final
.venv/bin/python "$e/verify.py"
PYTHONPATH=. .venv/bin/python "$e/labels/compare.py"
ALPHONSE_MEASURE_TIMERS=1 .venv/bin/python -m pytest -q -rs \
    tests/test_owner_timers.py tests/test_timed_sessions.py \
    tests/test_owner_daemon_end_to_end.py tests/test_owner_clock.py \
    tests/test_owner_named_skill.py tests/test_*remind*.py \
    tests/test_dojo_owner_monitor.py tests/test_dojo_owner_monitor_registry.py \
    tests/test_dojo_optional_starter_skills.py tests/test_household_starter_skills.py \
    tests/test_skill_distribution.py tests/test_owner_schedule*.py \
    tests/test_owner_telegram_schedule*.py tests/test_dojo_owner_schedule_clarification.py \
    tests/test_agent_v2_daily_ledger.py tests/test_owner_telegram_daemon_flow.py \
    tests/test_dojo_starter_labels.py tests/test_skill_catalog_observation.py \
    tests/test_desktop_settings_workspace.py tests/test_agent_v2_skills.py \
    tests/test_skill_maintenance.py tests/test_skill_activation.py \
    tests/test_agent_v2_skill_bindings.py tests/test_legacy_skill_migration.py \
    tests/test_skill_appearances.py tests/test_skill_management.py \
    tests/test_skill_script_execution.py
(cd desktop && npm test && npm run build)
```

Use fresh output paths. The suspension exercise pauses only its own child.
The remaining three commands use live inference with synthetic data.

```sh
out=$(mktemp -d)
PYTHONPATH=. .venv/bin/python "$e/suspend.py" "$out/pause.json"
PYTHONPATH=. .venv/bin/python "$e/baseline.py" intervals "$out/direct.json"
PYTHONPATH=. .venv/bin/python "$e/../skills-419-wave2/rehearse.py" intervals "$out/named.json" --named
ALPHONSE_NAMED_SKILL_DOJO_MODEL=gpt-6.1-terra .venv/bin/python -m pytest -qs tests/test_owner_named_skill.py::test_named_skill_dojo
```
