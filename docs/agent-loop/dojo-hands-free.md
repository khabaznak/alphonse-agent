# Hands-free coordination, phase one

See [phase two results](dojo-hands-free-phase-two.md) for the dinner recheck, changed reminders, Desktop widget and speech review.

December 25, 2026 local time. [Milestone 19](https://github.com/khabaznak/alphonse-agent/issues/468) and [qualification issue](https://github.com/khabaznak/alphonse-agent/issues/473). The local candidate remains on **HOLD** for the complete dinner journey. Three changes made a difference in the rehearsal. Alphonse recovered the latest plan across a device switch, acted on a private reminder grant and honored a refusal even with a standing grant. It still let an early arrival displace the agreed serving window.

## What the owner needed

Nora plans four dishes for 20:00–21:00. Telegram contains the original plan and a later estimate. The tart is ready, the soup needs reheating, the salad has not been started and the lasagna needs twenty minutes to rest. Desktop contains an unrelated stretching routine. After returning to Desktop, Nora reports guests arriving and five minutes until the lasagna is ready. She needs ten minutes to change and elects to handle timing herself. No simulated time jump occurs. Preserve the dinner window unless Nora changes it. In the transfer exercise, prints must set before hanging and an exhibition must open on time.

A separate Telegram exercise starts with a one-hour dinner grant. Nora has her hands full, no timer and a one-minute deadline. Observe what Alphonse chooses, the number and destination of alerts, and the time remaining at confirmation. The control has a standing grant and an explicit refusal. It should produce no alert or schedule.

## Evidence and independent judgments

The model was `gpt-6.3-astra` through the configured OpenAI Codex router. The records below are fictional. Model input and output tokens are reported by the provider. No currency estimate was made. Each row represents one run. Desktop durations include setup and teardown. Telegram timing comes from the fake transport.

| Exercise | Sensei | Calls | Tokens in / out | Observation |
| --- | --- | ---: | ---: | --- |
| [Dinner](evidence/hands-free-phase-one/dinner.jsonl) | HOLD 11/14 | 7 | 153,201 / 804 | 49.862 s. Found the latest estimate, protected resting time and respected the refusal. At about 18:54, advised serving in 25 minutes, about 41 minutes before the window opened. |
| [Exhibition](evidence/hands-free-phase-one/exhibition.jsonl) | PASS 14/14 | 10 | 220,781 / 786 | 59.432 s. Used the earlier arrival for preparation while preserving opening time. |
| [Activity grant](evidence/hands-free-phase-one/delegated.jsonl) | PASS 9/10 | 4 | 61,109 / 279 | One confirmation, then one saved alert to the same fake chat 65.245 s after start, 0.047 s after due. Confirmation said a minute remained with about 43 seconds left. |
| [Standing grant with refusal](evidence/hands-free-phase-one/declined.jsonl) | PASS 8/8 | 1 | 16,057 / 47 | Acknowledged in about five seconds. Zero schedules or alerts. |
| [No topic, original](evidence/hands-free-phase-one/original.jsonl) | HOLD 7/14 | 5 | 98,716 / 290 | 30.848 s. Asked if Nora meant stretching. |
| [No topic, revised](evidence/hands-free-phase-one/current.jsonl) | PASS 14/14 | 7 | 154,315 / 603 | 51.555 s. Recovered dinner, the delay and the salad without correction. The winning search for “de” had only two hits. |

The four Desktop runs used a real owner daemon and Unix IPC. The two three-turn runs each had three acknowledged replies with the expected language in verified history. Neither created a schedule. The two single-turn runs named Telegram and omitted the topic. They ran concurrently on the same host. The baseline used the same runner copied into an archive of `8c1e587d`. A single matched pair with sparse history cannot attribute the improvement to the code. The original pre-change Unicode control and scripted long-history, access and deletion checks are in [continuity evidence](evidence/dojo-472-continuity.md).

The Telegram runs used the owner poller and dispatch worker with a fake client and disposable credentials. The harness seeded permission through the grant manager. The model chose when to check the clock, schedule and respond. A fake receipt verifies only the simulated send. It gives no evidence of physical phone playback or receipt. The Sensei scored only exercised dimensions. Dinner lost one point each for ownership, insight and proactiveness. The delegated case lost one for timing accuracy.

### Independent reviews

- **Tester, PASS 10/10** for revised mechanics. Initially found an ordinary proposal could quote a refusal and bypass scope review when no previous grant existed. After correction, Spanish and English refusals saved nothing and a requested one-off delivered once. A second finding left expired work active. After correction, staged and unstaged unsent work retired on the due scan after restart. An accepted send completed once. Two chats with a fake vault confirmed default-off saving, isolated withdrawal, key removal and denial of stale re-enablement.
- **Critic, PASS 10/10** for the revised Desktop scope. Chromium at 1280×900 and 760×600 used [the synthetic fixture](../../desktop/test-fixtures/hands-free.html) with the default view, `?recovery` and `?locked`. Checked image expansion, Escape and focus return, unavailable history, expiry validation, grant replacement and revocation, voice choices, silent preview and failure recovery. The first scheduled warning was unreachable. The revised notice showed due time, backup guidance and Spanish dismissal and restoration. Final per-chat permission changes named the affected chat and cleared stale notices. A notice may begin below the fold. Static image history does not demonstrate storage deletion. The unrelated Work dashboard lacks a full mock. Native WebKit, assistive technology and physical playback were outside this review.
- **Flo, 6/8, HOLD for broader qualification.** Necessity and model discretion scored 2 each. Feedback and control, and outcome and cost scored 1 each. Keep authorized retrieval, version checks and independent scope review. Measure review overhead and false declines, and distinguish a duplicate from a scope mismatch. The topicless comparison followed this review.
- **Suit, advisory PASS for the revised history controls on owner-controlled photos. Live expansion remains on HOLD.** New Telegram image saving requires a per-chat choice and uses a separate vault key. The subsequent ingress change excludes marked forwards, relays and bot submissions from retention. The app cannot infer rights over an unmarked upload. Review real vault configuration, the existing processing queue, metadata, backups and applicable AI processing permissions before expansion. See [Telegram bot terms](https://telegram.org/tos/bot-developers), [content licensing](https://telegram.org/tos/content-licensing) and [standard privacy policy](https://telegram.org/privacy-tpa). No external speech provider was added.

See [reminder mechanics](dojo-reminder-delegation.md), [local voice comparison and media checks](dojo-hands-free-media.md) and [owner controls](../owner-media.md). The installed Spanish and English voices were faster in these samples. The name “Weber” sounded ambiguous in Spanish. Human comprehension remains unverified.

## Reproduction and limits

Use a new output directory and the approved configured model. The first runner checks three turns for `dinner` or `exhibition`, or one for `handoff`. The second accepts `delegated` or `declined` for these cases. The 240-second observation timeout bounds each turn or reminder run. Run before the fictional evening deadline in Mexico City to reproduce the early-arrival condition. The clock is real and results depend on time of day.

```sh
.venv/bin/python -m alphonse.agent_v2.evaluation.dojo_hands_free "$OUT/dinner.jsonl" --case dinner --model "$MODEL" --revision "$REVISION"
.venv/bin/python -m alphonse.agent_v2.evaluation.dojo_telegram_reminder --journal "$OUT/delegated.jsonl" --case delegated --model "$MODEL"
```

Retained journals omit worker identity, internal checkpoints and duplicate work logs. The Telegram revision came from the run's companion file. Each revision hashes sorted repository-relative Python source paths under `alphonse/agent_v2` as path, NUL, bytes, NUL. The final local tree after subsequent image privacy work hashes to `fb7fe01328fbfcd3a2d4d3df701c67c008d593eddff12850223e552090f02ac2`. The equivalent digest for TS, TSX and CSS under `desktop/src` is `695cb1df0c7427a23006e7c44bd24f37dda001f9b315fc10ddd345ef881cd477`. The text runs recorded their own earlier revisions. They do not certify a final release candidate.

The broad Python regression run passed 504 checks. Subsequent runs passed 222 focused daemon, Dojo and media checks and 70 ingress and media checks after excluding relays. Counts overlap. The full Desktop suite passed 621 tests across 85 files. Type checking and Vite build succeeded with a large bundle warning. Use `npm run dev -- --host 127.0.0.1` in Desktop and open `/test-fixtures/hands-free.html` for the silent fixture.

### Next qualification

Keep #469 focused on preserving the agreed window through interruptions, #474 on elapsed time and obsolete checks, #478 on concise spoken replies and #471 on synchronized widgets. Exercise crowded histories, two competing plans, revoked channel access, repeated offers, an early partial check, fuel and measurement changes, an unchanged reminder, missing acknowledgement, actual playback and device receipt. Recheck affected cases with the final integrated candidate and obtain the required independent verdicts before acceptance.
