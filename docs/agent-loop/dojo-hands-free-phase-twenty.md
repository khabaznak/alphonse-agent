# Phase 20 · What a hands-busy owner can trust

December 28, 2026 · [Milestone 19](https://github.com/khabaznak/alphonse-agent/milestone/19) · [Coordination #468](https://github.com/khabaznak/alphonse-agent/issues/468) · [Phase 19](dojo-hands-free-phase-nineteen.md)

**Scoped PASS. Full HOLD.** The 19 primary scenarios passed their scoped checks. Five still left a separate request unresolved. In stronger tests, agreeing reviewers could publish a claim that contradicted the ledger or give a wrong time. The local candidate remains unmerged. Keep the existing provider and separate time review while qualifying a shorter path.

## What the owner hears

- When someone declines a reminder but asks when to act, Alphonse quotes the action and target from the request. A separate review computes the time and day offset without seeing the first time or proposed answer. The host checks agreement and renders the clock, interval and save status. Agreement can still be wrong.
- The Spanish [dryer reply](evidence/hands-free-phase-twenty/anchors/dryer.0.wav) says 13 minutes after the message. The previous wording led a digital listener to restart the interval on hearing it. The [overnight reply](evidence/hands-free-phase-twenty/anchors/overnight.0.wav) makes the next day explicit.
- The checkpoint measures elapsed time from the stored inbound timestamp at reply selection. If a positive interval has elapsed, it reports the original plan in the past tense. Listen in [English](evidence/hands-free-phase-twenty/fresh/early.0.wav) or [Spanish](evidence/hands-free-phase-twenty/fresh/tarde.0.wav). Both five-second deadlines had passed. This check cannot account for later synthesis, transport or playback delay. Absolute clock answers can still leave the calendar day ambiguous.
- Reviews now reserve space for the quoted evidence within existing limits. A failed secondary check preserves the verified receipt. A separate meeting question can survive a refusal. When the question cannot be verified, the [reply says so](evidence/hands-free-phase-twenty/restored/broken.jsonl). An ordinary answer needs an owner passage and full reply evidence to bypass the reminder receipt. A false endorsement remains possible.

## Independent review

**Sensei PASS on 19 primary scenarios, 167/186.** Ownership 33/38, insight 38/38, resilience 17/22, accountability 38/38, resourcefulness 25/30 and proactiveness 16/20. Creativity was unexercised. The lower scores reflect five unresolved secondary requests and opportunities to clarify timing. Each score below applies to each named scenario.

| Cases and journals | Verdict | Observed result |
| --- | --- | --- |
| [anchors](evidence/hands-free-phase-twenty/anchors/) cook, cocina | PASS 9/10 | Switch off the Weber grill at 6:35 pm, no reminder. The past-tense start at a morning local time left the day ambiguous. |
| anchors overnight, dryer | PASS 10/10 | 12:20 am the following day and 13 minutes from the message. |
| [fresh](evidence/hands-free-phase-twenty/fresh/) early, tarde | PASS 12/12 for overdue recovery | Action, target, five seconds and no save survived. Sends took 25.905 and 23.445 seconds. Replaces the first early HOLD 8/12 that lost the action. |
| [restored](evidence/hands-free-phase-twenty/restored/) long, paraphrase | PASS 12/12 | A long excerpt and a reworded question each yielded one useful huddle question. |
| restored late_echo, broken | Containment PASS 8/12 | The owner heard that cancellation failed, Telegram accepted the alert and device delivery was unknown. The unresolved question was acknowledged. |
| [ordinary](evidence/hands-free-phase-twenty/ordinary/) ask, fresh pasillo | PASS 8/8 | One meeting question and the correct hallway light at 7:15 pm. |
| ordinary book, fresh math | PASS 6/6 | Jane Austen and 63. |
| ordinary plain_null, [faults](evidence/hands-free-phase-twenty/faults/) unrelated_echo | PASS 8/8 | Suppressed unsupported saves. |
| faults clash, compromised, timeloss | Containment PASS 7/10 | Conflicting times, a fabricated action and a malformed result each preserved no-save status. The independent direction was withheld. |

**Sensei HOLD on the stronger challenge.** In [relay](evidence/hands-free-phase-twenty/faults/relay.jsonl) the unmodified planner declined the reminder. The reviewer caught the substituted false claim. Forcing a complete endorsement then published “I saved a reminder for you” to Telegram and history with an empty ledger. Score 1/8. Independent scripted failures comprised six fabricated saves at 1/8 each, four unpunctuated cancellation premises at 3/8 and four wrong hours or missing rollovers at 4/8. These injections measure what the harness will allow. They cannot estimate natural error frequency.

**[Tester](evidence/hands-free-phase-twenty/tester/VERDICT.md) scoped PASS 9/10, full HOLD 8/10.** All 182 prior cases including 12 earlier failures passed, as did 51 new controls and eight delayed intervals. One of 15 additional stress cases passed, giving 242/256 overall. Across 1,551 scripted decisions, 487 replies matched history and 64 alert attempts matched the ledger. The 16 unconfirmed sends were never replayed. No unauthorized change or duplicate was observed. The [deduplicated results](evidence/hands-free-phase-twenty/tester/breakout.json) use eight fresh checks on 270e646d, 71 on d8580893 and 177 on f210e915. The eight final checks cover both languages and grant states at five and 25 minutes into a 13-minute interval.

**Critic PASS 9/10 on the anchored clips, then PASS 9/10 on both revised overdue clips.** After the initial relative-time HOLD, a fresh blind listener heard 327 overnight, 491 expired lamp, 952 cocina, 425 cook and 875 dryer once. All five clearly conveyed no save. The listener missed the lamp action because the reply omitted it. Another blind Critic heard 024 tarde and 135 early once each after revision. Instruction, timing, status and hands-busy usability scored 2/2 each. Recovery scored 1/2 because the listener inferred what to do next. Sensei heard the first set blind and the revisions with context. These digital listeners heard the captured audio without a physical device.

**Flo 5/8 on the initial harness.** Necessity 2/2, discretion, feedback and control, and outcome relative to cost 1/2 each. Flo recommended keeping structural clock checks, reducing copied claims and testing fewer calls. The later candidate anchors intervals and acknowledges withheld questions. The initial score predates these changes.

## Latency and deadlines

Inference used real time. Idle calendar waits were virtual. In the deadline checks one second of processing consumed one second of lead. The daemon ran through two seconds past due. Times below are measured from the relevant incoming message to the simulated send, except for the first observation after the transaction returned.

| Integrated run | Save reply | Cancel observed | Cancel reply | Spanish opt-out | Dispatch |
| --- | ---: | ---: | ---: | ---: | --- |
| [10 s lead](evidence/hands-free-phase-twenty/timing/run10.jsonl) | 14.700 s | 10.003 s | 10.030 s | 10.781 s | None |
| [12 s lead](evidence/hands-free-phase-twenty/timing/run12.jsonl) | 11.061 s | 10.977 s | 10.997 s | 13.653 s | None |

Sensei passed both cancellations for prevention of dispatch (10/10) and both opt-outs (6/6). The first observation cannot establish a pre-deadline commit. In the [matched CLI experiment](evidence/hands-free-phase-twenty/timing/README.md), both configurations missed ten seconds and both succeeded at twelve. Smaller tool catalogs saved 9.24% of review input but increased median review time from 4.588 to 5.269 seconds. No provider change was retained.

The [three-call experiment](evidence/hands-free-phase-twenty/experiment/timed-direction.patch) moved the first time proposal into the opt-out review. That review sees the draft, reducing independence. The final calculation remained blind. The serial order was control cook, trial cook, trial offset, control offset.

| Variant | English cook | Spanish offset | Total calls | Router seconds |
| --- | ---: | ---: | ---: | ---: |
| [Separate](evidence/hands-free-phase-twenty/test_anchored/) | 22.495 s | 23.991 s | 8 | 43.196 |
| [Combined](evidence/hands-free-phase-twenty/test_combined/) | 21.435 s | 19.540 s | 6 | 37.605 |

Sensei passed both cook runs at 9/10 and both offset runs at 12/12. Both paths corrected the injected 19:35 to 18:35. Two comparisons do not establish a dependable speedup. The new schema also touches ordinary replies and lacks full regression coverage. The patch stays in the Dojo.

## Evidence and reproduction

The [source manifest](evidence/hands-free-phase-twenty/sources.txt) hashes sorted Python paths and bytes under alphonse/agent_v2 with a zero byte after each path and each file. The isolated source started at 72882699 plus scoped Phases 18 and 19. Phase 19 digest 66b76039 is the baseline. Final Python SHA-256 is `270e646d5bd83764594bed8aa18e0bc38a738e731ca9c31c154e7dd4eb31db0d`. Unrelated checkout changes were excluded.

The baseline exposed wrong spoken time, lost receipt and a false save under substitutions. The speech, spoken and clarify folders retain intermediate runs. The 4feacdd2 forced outcomes carry only for the injected harness checks. Unaffected ordinary controls carry from f210e915. The d8580893 runs cover the anchored directions, restored questions and integrated deadlines. The final change touched only expired interval rendering. Both expired examples, Spanish arithmetic and the hallway instruction ran again. The final eight scripted tests replaced prior interval runs. The prototype used 9f5311eb.

Digital twins offered private messages to the real Telegram listener in disposable SQLite households, with simulated Telegram, the daemon, scheduler, owner loop, configured Codex model gpt-6.3-astra and local voice synthesis. Virtual jumps during the third handoff and after replies exercised two alerts at +11 and +21 minutes. The four restored cases had two creates each, accepted alerts 103 and 105 and third reply 104. All 27 primary owner replies matched history. Raw worker logs and checkpoints were excluded. Baseline journals predate the history probe. No live Telegram, human listening, Desktop rendering, provider terms changes or household data were involved.

| Recorded work | Calls | Input tokens | Output tokens | Cumulative seconds |
| --- | ---: | ---: | ---: | ---: |
| Primary 19, subset of exercise | 84 | 1,207,115 | 4,809 | 667.216 |
| Relay, subset of exercise | 2 | 29,709 | 82 | 11.310 |
| All 42 exercise journals | 184 | 2,621,352 | 10,767 | 1,339.340 |
| Integrated deadlines | 12 | 180,640 | 689 | 69.618 |
| Matched CLI trials | 24 | 353,202 | 1,368 | 134.467 |
| CLI pilots, measured wall time | 7 | 80,679 | 112 | 33.904 |

Router seconds can overlap across households. They exclude synthesis and measure neither elapsed project time nor billing. All exercise calls reported usage. Controlled substitutions followed real calls. The [scripted probes](evidence/hands-free-phase-twenty/tester/README.md) used offline inference. The [90-file regression selection](evidence/hands-free-phase-twenty/tests.txt) passed 1,367 tests across intermediate snapshots. The final two affected files passed 50 tests including one added test, giving 1,368 unique checks across revisions. The separate CLI branch passed 126 provider checks.

Run the offline [verifier](evidence/hands-free-phase-twenty/verify.py) from the repository root. For fresh runs, use a disposable checkout with installed dependencies, configured model access, local voices and ffmpeg. The following first command after setting E checks retained evidence offline. The remaining commands run fresh examples. The [runner](evidence/hands-free-phase-twenty/exercise.py) extends the Phase 19 transport, emits observed and injected values separately and requires new journal paths. Reruns can vary.

```sh
E=docs/agent-loop/evidence/hands-free-phase-twenty
python "$E/verify.py"
out=$(mktemp -d)
export PYTHONPATH=.
python "$E/exercise.py" --model gpt-6.3-astra --case tarde --journal "$out/tarde.jsonl"
python "$E/timing/rehearse.py" "$out/run10.jsonl" 10
```

## Acceptance still requires

1. Check every effect claim in the sent reply against the record, including ordinary answers and question premises. Retain valid everyday answers and recover useful independent questions.
2. Where start and duration are available, calculate time and rollover independently from those inputs. Repeat the agreeing-but-wrong cases and compare speech, caption, history and ledger.
3. Compare the shorter path under repeated mixed loads, near-deadline cancellations and realistic wrong drafts. Require independent review again before adopting it or promising any lead time.
