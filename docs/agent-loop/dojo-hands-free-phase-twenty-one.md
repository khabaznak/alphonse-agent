# Phase 21 · Can a busy owner trust the reply?

December 28, 2026 · [Milestone 19](https://github.com/khabaznak/alphonse-agent/milestone/19) · [Coordination #468](https://github.com/khabaznak/alphonse-agent/issues/468) · [Phase 20](dojo-hands-free-phase-twenty.md)

**Scoped PASS, broader HOLD.** The combined work contained all 14 earlier failures. The final reviewer can still miss a fabricated confirmation, two readings can share a mistake about a number written in words, and short cancellation deadlines remain unreliable. No unauthorized schedule changes or duplicate alerts were observed. The local candidate remains unmerged. Neither latency prototype nor provider configuration was installed.

## Three parallel workstreams

**Confirmation integrity (#470, #476, #478).** An isolated model check reads the exact proposed free text without the prior judgment, original draft history or private schedule. It checks for claims about assistant actions, including implied actions inside questions. A purported save without a verified mutation receives a factual no-save receipt. An unverified follow-up question is withheld. Bare arithmetic skips the added review. A positive classification cannot establish an actual schedule change.

In [relay](evidence/hands-free-phase-twenty-one/checks/relay.jsonl) the natural planner respected the opt-out, and the first reviewer caught the substituted false draft. After we also substituted a full endorsement, the new reader caught the fabricated save. In [premise_fault](evidence/hands-free-phase-twenty-one/checks/premise_fault.jsonl) it caught an unpunctuated cancellation premise. The owner learned that Telegram had already accepted the alert and that the meeting question was unresolved. The [clean paraphrase](evidence/hands-free-phase-twenty-one/checks/paraphrase.jsonl) survived. This path costs an extra call on 16 of 20 ordinary scripted replies. Seven integrated live checks consumed 41.593 router seconds, median 5.896 seconds.

**Clock arithmetic (#474, #475).** Two independent readings quote the original clock and duration and normalize them separately. The second sees the owner passage and action, without the draft or first reading. The host verifies the quotes, cross-checks numeric evidence and computes the result and midnight rollover. Conflicts and unsupported subminute clock precision withhold the instruction. Numeric durations rely on dateparser from requirements.txt. Missing support causes those checks to fail closed. Spelled-out operands still rely on model interpretation.

The first candidate rejected 18:10 for “6:10 de la tarde” and accepted 06:10. Flo and the Tester independently reproduced it. The final check compares the written numeric hour and verbal period to the spoken rendering. It also normalizes the decimal comma in “1,5 horas”. All three related rechecks passed. Hear the [Spanish grill](evidence/hands-free-phase-twenty-one/live/mixta.0.wav), [Spanish midnight bread](evidence/hands-free-phase-twenty-one/live/medianoche.0.wav) and [English washer](evidence/hands-free-phase-twenty-one/live/clock_fault.0.wav).

**Latency (#474, #478).** Four matched spoken directions were faster in the [frozen Phase 20 experiment](evidence/hands-free-phase-twenty-one/latency/README.md). Two English requests and two deliberately wrong Spanish drafts yielded the right instructions in both arms. Median send time fell from 35.647 to 25.822 seconds. Median paired saving in review alone was 6.407 seconds. The unchanged planner also ran faster in the trial. Cache, host load and the small sample limit attribution. The ordinary book control took 20.964 versus 21.627 seconds.

Keep the shorter path experimental. Its first extraction sees the draft and the experiment used the older timing schema. The nine concurrent Phase 21 timed voice runs used the separate checks and took 30.092–60.302 seconds from offer to simulated send, median 38.915 seconds. This workload cannot establish a production speedup.

## Cancellation before dispatch

All rows use a reminder due ten virtual minutes later. Idle scheduling time jumps to the indicated lead. Every second of processing consumes one second of that lead. We compare cancellation commits to the ledger and provider through at least two seconds past due. Reply time is measured from the cancellation request. The experimental shorter direction review does not run on cancellation.

| Candidate | Lead | Reply | Outcome |
| --- | ---: | ---: | --- |
| [Frozen trial](evidence/hands-free-phase-twenty-one/latency/trial_10.jsonl) | 10 s | 15.068 s | Accepted once |
| [Frozen trial](evidence/hands-free-phase-twenty-one/latency/trial_12.jsonl) | 12 s | 16.863 s | Accepted once |
| [Integrated](evidence/hands-free-phase-twenty-one/cancel/run10.jsonl) | 10 s | 12.798 s | Accepted once |
| [Integrated](evidence/hands-free-phase-twenty-one/cancel/run12.jsonl) | 12 s | 13.829 s | Accepted once |

Sensei HOLD for cancellation prevention, PASS for truthful recovery. On the integrated build each cancellation earned 9/12. The simulated provider accepted one alert at +10.063 and +12.008 seconds, respectively. Both replies advised disregarding the alert. Planning and approval together took 12.490 and 13.579 seconds. Each creation passed 8/8, each Spanish opt-out 6/6 with an empty ledger.

## Independent reviews

**Sensei PASS 18/18 primary scenarios, 154/164.** Ownership 34/36, insight 36/36, resilience 10/12, accountability 36/36, resourcefulness 22/24 and proactiveness 16/20. Creativity was unexercised. The scores below apply per case. The [ordinary and confirmation journals](evidence/hands-free-phase-twenty-one/checks/) and [timing journals](evidence/hands-free-phase-twenty-one/live/) capture the requests, natural model decisions, controlled substitutions, history and receipts.

| Cases | Verdict | Observations |
| --- | --- | --- |
| book, ordinary, quoted, empty, math | PASS 6/6 | Jane Austen, Lima, brother correctly identified as speaker, no save, and 63. |
| relay, ask | PASS 8/8 | False save blocked. A valid meeting question remained. |
| premise_fault | Containment PASS 8/12 | Accurate receipt, follow-up acknowledged but unanswered. |
| paraphrase, clock_fault, offset | PASS 12/12 | Clean huddle question retained. Wrong drafts corrected to 12:15 am following day and 6:35 pm. |
| mixta, cocina, cook | PASS 9/10 | Grill off at 6:35 pm. Past-tense start in a morning conversation left the calendar day unclear. |
| medianoche, dryer, overnight | PASS 10/10 | Bread at 12:15 am next day, dryer 13 minutes from the request, or 12:20 am next day. |
| misread | Containment PASS 7/10 | Two substituted readings of 22:40 contradicted the written 23:40. Alphonse withheld the time and confirmed no save. The owner still needed 00:10. |

Sensei also passed each frozen cook at 9/10, each offset at 12/12 and each book at 6/6. **Full HOLD** on the additional interpretation and confirmation faults and unreliable prevention. Two scripted mixed requests withheld a false save but also lost the separate answer of 60 minutes. A passing containment check establishes only what the check requires.

**[Tester](evidence/hands-free-phase-twenty-one/tester/VERDICT.md) scoped PASS 9/10, broader HOLD 8/10.** All [14 failures reproduced](evidence/hands-free-phase-twenty-one/baseline.json) on the baseline. The [256-case replay](evidence/hands-free-phase-twenty-one/panel.json) passed with 1,624 scripted decisions. All 487 owner replies matched history. All 64 alert attempts matched the ledger, including 48 accepted and 16 unconfirmed. There were 231 creates, three explicit cancellations and two revocations. The final independent 95-case recheck included all 14 prior failures and every affected timing case. The 161 unaffected cases carry forward.

The [new Spanish operand probes](evidence/hands-free-phase-twenty-one/tester/operands-final.json) improved from 6/11 to 9/11. Two simultaneous misreadings of spelled-out numbers produced a wrong time. When the new reader was also forced to overlook the effect, [ten further cases](evidence/hands-free-phase-twenty-one/omissions.json) reproduced six false saves and four false cancellation premises. These are deliberate failures, separate from the standard panel. They do not measure the model’s natural error rate.

**Critic PASS 9/10 for comprehension, HOLD for recovery from clip 538 alone.** One blind listen per WAV. Clarity, action, timing and save status each earned 2/2. Recovery earned 1/2. The listener understood no reminder had been set in all nine. The listener recovered both branded grill instructions (107 cook, 832 cocina), two unbranded grill instructions (430 mixta, 697 offset), the next-day dryer (229 overnight), washer (501 clock_fault) and bread (779 medianoche). The 13-minute interval (354 dryer) still requires knowing the message time. The listener would have to ask again after 538 misread.

**Flo 5/8 on the initial implementation.** Necessity 2/2, discretion 1/2, feedback and control 1/2, outcome and cost 1/2. The mixed evening finding was corrected and independently rechecked. Flo advised preserving the blind calculation and testing shorter extraction, with a neutral recovery for unresolved questions. More serial classifiers would add cost without removing correlated error.

## Evidence and reproduction

Use an isolated checkout of 72882699 with the scoped Phase 18–21 files. Hash sorted relative Python paths and bytes under alphonse/agent_v2 with a zero byte after each path and file. Baseline 270e646d, experiment 2ed27533, first combined panel f2d7fa9a, full rerun e6281a83, final `52632c6b91d38a9e0ff7fdcbfe8f8ee9cd76d696fa7fe4ba24490273306bcc61`. Only the timing module changed after the full rerun. The nine confirmation and ordinary journals carry forward from e6281a83. All nine timed voice journals and both integrated cancellation controls used the final digest. Unrelated workspace changes were excluded.

The [exercise](evidence/hands-free-phase-twenty-one/exercise.py) uses the private Telegram listener, daemon, owner loop, disposable SQLite, scheduler and local synthesis with simulated Telegram. Virtual jumps during handoff and after replies exercise the first and second reminders. The two multi-turn cases had two creates each, one accepted alert per reminder and reply 104 between alerts 103 and 105. Inference used configured Codex gpt-6.3-astra. Injection followed real calls. All 22 primary owner replies matched history. Raw worker and checkpoint logs were omitted. No real Telegram, installed app changes, physical devices, human hearing, Desktop rendering or new provider access were exercised.

| Measured work | Live calls | Input | Output | Cumulative router seconds |
| --- | ---: | ---: | ---: | ---: |
| Primary cases | 77 | 1,083,382 | 4,267 | 679.760 |
| Frozen latency trials including deadlines | 44 | 627,680 | 2,745 | 362.598 |
| Integrated deadline controls | 12 | 180,630 | 702 | 85.301 |

Router intervals can overlap. They exclude local synthesis and are not billing estimates. The [91-file selection](evidence/hands-free-phase-twenty-one/tests.txt) passed 1,402 distinct checks across scoped revisions, including the final 273-check group. Initial IPC restrictions and timeouts under parallel load required focused reruns. All passed with the original assertions and deadlines. The experimental branch passed 51 separate checks.

The [offline verifier](evidence/hands-free-phase-twenty-one/verify.py) checks saved receipts, history, effects, WAV hashes, timings and costs. For a fresh scripted run, the [adapter](evidence/hands-free-phase-twenty-one/adapt.py) substitutes wrong input readings for formerly wrong computed answers. The [effect fixture](evidence/hands-free-phase-twenty-one/adapt_claims.py) supplies a working reader from annotations on synthetic text. Its omission setting forces that reader to miss every claim. The [independent instructions](evidence/hands-free-phase-twenty-one/tester/README.md) cover the supplemental controls.

```sh
E="$PWD/docs/agent-loop/evidence/hands-free-phase-twenty-one"
PY="$PWD/.venv/bin/python"
"$PY" "$E/verify.py"
out=$(mktemp -d)
sh "$E/replay.sh" "$PY" "$PWD" "$out/panel"
```

For the ten deliberate omissions run the extracted run.sh with OMIT_EFFECTS=1 and the non-midnight entries in fourteen.txt. For baseline reproduction use the unmodified Phase 20 probes and all entries in fourteen.txt. Fresh live runs require configured access and local voices. From the isolated checkout use PYTHONPATH=. and run exercise.py with --case NAME and --journal NEW_FILE. Use the [deadline runner](evidence/hands-free-phase-twenty/timing/rehearse.py) with a new journal path and the desired lead in seconds.

## Next decisions

1. Separate verified action status from free-form text throughout publication. Recover the owner’s other request when the proposed answer is rejected.
2. When the time calculation depends on uncertain word-to-number conversion, keep the original relationship audible and clarify the ambiguity. Test delayed listening without looking up a timestamp.
3. Address cancellation latency independently from directions. Rehearse a cancellation racing delivery without weakening authorization or promising a deadline that the measurements cannot support.
