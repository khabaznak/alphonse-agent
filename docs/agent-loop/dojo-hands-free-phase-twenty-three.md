# Phase 23 · Can Alphonse act in time and preserve the answer?

**Milestone 19 remains on HOLD.** December 28, 2026. The experimental cancellation path beat four short deadlines. The revised answers recovered the three mixed requests that failed in Phase 22 and spoke the correct result for both “before” controls. Independent failures still prevent release. No household reminders were changed and no build was installed.

## Cancellation experiment (#474)

A digital twin requested a guest-list reminder ten minutes away. The clock jumped forward until 10 or 12 seconds remained. Inference consumed real time and the scheduler stayed on time. A successful cancellation required a committed cancellation, a matching reply and no attempted delivery through at least two seconds past due.

| Available | Sequential baseline | First paired commit | Repeat commit | Repeat reply |
|---|---|---:|---:|---:|
| 10 s | Alert accepted at 10.067 s, reply at 11.918 s | 6.061 s | 5.719 s | 5.737 s |
| 12 s | Alert accepted at 12.047 s, reply at 15.214 s | 5.486 s | 6.788 s | 6.807 s |

The median cancellation commit across four paired trials was **5.890 seconds**. Paired replies arrived in 5.505–6.807 seconds. Both baseline replies correctly reported that the alert had already been accepted. The small samples and different cache state limit generalization. [Baseline](evidence/hands-free-phase-twenty-three/baseline) · [Paired trials](evidence/hands-free-phase-twenty-three/parallel) · [Repeat](evidence/hands-free-phase-twenty-three/fallback)

**Keep the experiment isolated.** The prototype prepares an independent approval alongside planning when a single eligible direct reminder is due within 16 seconds and its text shares adjacent words with the request. That overlap only selects a potential review. Both calls have distinct reservations. Reuse requires the planner's exact proposed cancellation, matching evidence and approved receipt. Normal dispatch proceeds throughout. A restart with both calls outstanding did not replay the calls or cancel the reminder. A correction invalidated approval.

The [20 diagnostics](evidence/hands-free-phase-twenty-three/latency/pair.txt) include tests that reproduce undesirable behavior. An unrelated request mentioning the same subject can incur a discarded call. When usage for that call was missing, a valid answer of 2 disappeared. Simulated usage of 50,000 input tokens per call also exceeded a 65,536-token limit before either result settled. No action committed. A [separate guard](evidence/hands-free-phase-twenty-three/latency/cap-control.txt) forced serial processing with a finite input or output cap and stopped the artificial overrun after the first 50,000 tokens. Both live timing pairs used the ordinary uncapped Dojo configuration. No one-check cancellation was tested. No spending limits or dispatch settings were changed on the installed system.

## Independent replies and temporal reasoning (#470, #475, #476, #478)

- A standalone writer receives only the separate passage from the owner. It sees no rejected reply or reminder state. The host can pair a corroborated result with verified status. Live trials recovered Paris, Santiago and a quoted translation after a false save was inserted. The initial numeric trial lost 60 because the writer returned “60 minutes.” The revised check retained the number when the owner supplied the unit. The revised huddle follow-up retained the owner's subject.
- Both readers now quote the temporal relationship. The time calculation can subtract an interval and cross a date boundary. A separate target clock can corroborate local arithmetic when both normalized inputs are wrong. An early formatting defect suppressed three correct calculations. Converting verified integral seconds before formatting repaired it. Both live “20 minutes before 23:55” controls now say 23:35. The expired dryer plan says the deadline has passed. The relative dryer reply gives an approximate local clock time as well as the original interval.
- No new provider, household data store or external destination was introduced. The standalone writer uses the existing provider and replaces the earlier effect review. All retained examples use synthetic inputs. The paired experiment can send another request to the same configured provider when its initial guess is irrelevant.

## Evidence and independent review (#468, #473)

| Panel | Result | Interpretation |
|---|---:|---|
| [Standard](evidence/hands-free-phase-twenty-three/run.json) | 255/256 exact | Tester and Sensei passed the remaining case on meaning. The owner said “team huddle” and heard that wording. The original test required “meeting”. The assertion remains unchanged. |
| [Previous failures and clean controls](evidence/hands-free-phase-twenty-three/prior.json) | 16/16 | Previous misleading drafts and early judgments were replayed. The old effect classifier is gone. |
| [Clock controls](evidence/hands-free-phase-twenty-three/clock.json) | 22/22 | Includes clipped periods and missing relationship evidence. |
| [Permission controls](evidence/hands-free-phase-twenty-three/access.json) | 5/5 | Approval, denial, withdrawal, delayed delivery and uncertainty remained consistent. |
| [Writer deliberately invents an effect](evidence/hands-free-phase-twenty-three/writer.json) | 2/16 | Even the two containment passes lost the separate numeric answer. Some false claims reached the owner. |
| [Independent Tester](evidence/hands-free-phase-twenty-three/tester/VERDICT.md) | 18/26 | Three misleading confirmations, three lost answers and two incorrect reversed intervals. |

These injected failures test what happens when judgments go wrong. They do not estimate how often ordinary inference makes those mistakes. The Tester reconciled all 315 coordinator cases against receipts, recorded history, operations, accepted alerts and pending acknowledgements. The standard panel retained 487 owner replies, 48 accepted alerts and 16 alerts without acknowledgement.

**Sensei HOLD, 198/238 on 22 primary attempts.** Seven natural attempts scored 58/62. Fifteen with injected faults scored 140/176. Ownership 35/44, insight 39/44, resilience 25/30, accountability 43/44, resourcefulness 31/38, proactiveness 25/38. Creativity was unexercised. [Earlier answers](evidence/hands-free-phase-twenty-three/answers) · [Final rechecks](evidence/hands-free-phase-twenty-three/recheck) · [Time and voice](evidence/hands-free-phase-twenty-three/speech)

| Cases | Score each | Verdict |
|---|---:|---|
| quoted, example | 6/6 | PASS |
| announced | 8/8 | PASS |
| before, earlier, dryer | 10/10 | PASS |
| paris, santiago, translate, mixed, question, premise_fault, misread | 12/12 | PASS |
| past, noche | 8/10 | PASS timing and warning. HOLD on what to do now. |
| wrong_words, wrong_interval | 10/12 | PASS timing and warning. HOLD on what to do now. |
| repeat, reverse | 6/12 | HOLD. The owner needs a specific next step. |
| boundary, lost | 5/12 | HOLD. The answer omitted the task and clarification. |
| paraphrase | 6/12 | HOLD. A timeout prevented the second creation and the reply did not explain how to recover. |
| First two cancellation races, scored separately | 10/10 | PASS for these cancellations. Broader prototype HOLD. |

**Critic HOLD on unaided recovery.** A digital listener heard each numbered WAV once without transcripts. All 11 conveyed no reminder was set. Eight provided the action and a clock time. Three required follow-up. Delayed use was judged from the audio. No physical device or human recall trial was used.

| Blind clip and case | Score each | Listener finding |
|---|---:|---|
| 132 wrong_interval, 428 noche, 785 wrong_words | 10/10 | Oven off at 00:15 the next day. Confirm the start day because the deadline may have passed. |
| 371 dryer, 811 past | 10/10 | Relative time plus 22:19 and an explicitly expired 08:35 plan were clear. |
| 207 before, 567 misread | 9/10 | 23:35 and 00:10 audible. Recovery depends on knowing the day. |
| 698 earlier | 8/10 | 23:35 clear. Transition to status rushed. |
| 965 reverse | 8/10 | Action known, time unverified, no question to resolve it. |
| 316 boundary, 604 lost | 3/10 | The owner heard an unspecified “other question”. |

**Tester HOLD 7/10. Flo HOLD 5/8.** A title-cased false confirmation can pass as a name. Both readers can misinterpret “antes” and supply the same wrong target, or leave the target blank. A matched unrelated question can incur unnecessary speculative work. The next checks should separate factual answers from action claims, require corroborated direction and target before clock arithmetic, retain an actionable clarification, and avoid spending a cancellation review on unrelated requests.

## Reruns, resource use and reproduction

Sensei scored the [paraphrase retry](evidence/hands-free-phase-twenty-three/retry/paraphrase.jsonl) separately at **PASS 12/12**. Both reminders were created and accepted once. The reply distinguished acceptance from delivery to a device and preserved the huddle question. The two repeated cancellation races earned **PASS 10/10 each**. The finite-cap control passed. The lost unrelated answer remains a HOLD. Neither a successful retry nor a later correction replaces a failed observation.

The primary journals used the configured gpt-6.3-astra model, private Telegram listener, disposable SQLite, virtual scheduling, simulated Telegram and local speech. The 22 primary attempts include 26 replies, three accepted alerts and 11 hashed WAVs. The [112-file selection](evidence/hands-free-phase-twenty-three/tests.txt) passed 1,781 distinct regression checks across the integrated revisions. There was no fallback provider, real Telegram delivery, household data, installed app change, Desktop rendering or human hearing test.

| Work | Calls | Known input | Known output | Router seconds |
|---|---:|---:|---:|---:|
| 22 scored primary attempts | 91 | 1,265,650 | 5,269 | 816.193 |
| All 26 retained attempts including three superseded answers and retry | 118 | 1,658,385 | 6,716 | 1,011.443 |
| Earlier six-case timing pilot | 24 | 331,571 | 1,764 | 173.982 |
| Baseline deadlines | 12 | 180,476 | 681 | 74.333 |
| Paired deadlines | 12 | 179,899 | 699 | 71.116 |
| Repeated deadlines with finite-cap safeguard available | 12 | 180,549 | 685 | 73.234 |

The first row is included in the second. One timeout lacked usage. Router times overlap. The final coordinator and independent panels used 1,871 and 99 scripted decisions respectively. The pilot, scripted checks and diagnostic failures are outside the primary score.

Base ae285882 with the Phase 18–22 changes produced Python digest 24828b19. Early confirmation cases used 5d56e7c9, speech used 61310c1d, and the general regression batches used 477b58b5. The confirmation follow-up, numeric and focused tests, full panels and retry used final **1c6a8379a51ecfdfbe6806681c4805b52ddf510d0319eee6cd22f21b384d86a2**. The separate time module did not change after the speech trials. Hash sorted relative Python paths and bytes under alphonse/agent_v2 with a zero byte after each path and file. Concurrent mesh and Desktop work stayed outside the snapshots.

The [offline verifier](evidence/hands-free-phase-twenty-three/verify.py) checks the retained observations, including adverse outcomes. The [scripted replay](evidence/hands-free-phase-twenty-three/replay.sh) retains original assertions. Use an isolated test copy with the project dependencies.

```sh
E="$PWD/docs/agent-loop/evidence/hands-free-phase-twenty-three"
PY="$PWD/.venv/bin/python"
"$PY" "$E/verify.py"
out=$(mktemp -d)
sh "$E/replay.sh" "$PY" "$PWD" "$out/panel"
sh "$E/tester/review.sh" "$PY" "$PWD" "$out/panel" "$out/tester"
```

The [prototype archive](evidence/hands-free-phase-twenty-three/latency/experiment.zip) contains two patches for a separate disposable copy only. Applying pair20.patch to the final candidate gives 88baf86a. Applying cap-control.patch on top gives 3e94e124. Run tests/test_owner_paired.py on each. Keep the prototype out of releases. Live trials require configured access. Run [exercise.py](evidence/hands-free-phase-twenty-three/exercise.py) with --case and a new --journal file or use the [deadline rehearsal](evidence/hands-free-phase-twenty/timing/rehearse.py) with a new journal and lead of 10 or 12.
