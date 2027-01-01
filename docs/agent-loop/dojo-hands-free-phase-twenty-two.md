# Phase 22 · Can the owner rely on a spoken answer and a last-minute cancellation?

**HOLD for milestone 19.** December 28, 2026. The updated candidate passed all 256 standard cases and fixed the two reported Spanish number errors. It still missed both cancellation deadlines. Deliberately misleading drafts exposed false confirmations in new mixed requests. The candidate remains local, unmerged and uninstalled.

## Three parallel changes

- **Cancellation (#474).** For one verified pending reminder in the same chat, the independent review can receive one copy of repeated details. The planner, authorization check, original ledger, correction checks and delivery receipts remain in place. As the owner requested, a cancellation under review never postpones dispatch. The optimization is experimental.
- **Confirmation (#470, #476, #478).** The existing review also identifies the separate request, the relevant answer or question and whether the reply claims an action. A host-written time question can replace a misleading premise. A standalone quantity can survive a rejected confirmation. There is no additional inference call. The fields come from one judgment and can fail together.
- **Hands-free timing (#475, #478).** Local number and duration parsers check both readings against the original English or Spanish. Disputed readings can retain the original plan in past tense. When a personal time zone is explicitly available, a relative interval can include an approximate clock time. Short, expired, ambiguous or cross-date intervals avoid that approximation. The parser and time zone lookup are local. Neither adds a provider, external data transfer or persistent copy.

## Timing from cancellation request

Each run used a reminder ten virtual minutes away. The harness advanced idle time to the indicated lead. Inference and dispatch consumed wall time. Checks continued through at least two seconds past due. Times below are seconds since the cancellation request.

| Lead | Baseline reply | First compact reply | Final reply | Final alert accepted | Cancel committed |
|---|---:|---:|---:|---:|---|
| 10 s | 14.075 | 13.914 | 15.331 | 10.084 | No |
| 12 s | 13.789 | 12.628 | 15.013 | 12.121 | No |

All six alerts were accepted once. Alphonse advised the owner to disregard them. No duplicate, false cancellation or dispatch hold occurred. Independent approval input dropped by about 2.3% on the initial pair. The final planner and review together took 15.062 and 14.712 seconds. The final replies were 1.256 and 1.224 seconds slower than baseline. These few trials show no reliable speedup. [Baseline](evidence/hands-free-phase-twenty-two/baseline) · [First trial](evidence/hands-free-phase-twenty-two/speed) · [Final pair](evidence/hands-free-phase-twenty-two/cancel)

## What held up and what failed

The [standard panel](evidence/hands-free-phase-twenty-two/run.json) matched the previous 256 cases on requests, schedule states, operations and alerts. All 487 owner replies matched recorded history. The ledger showed 48 accepted and 16 unconfirmed alerts. The five independent grant checks passed, including withdrawal and stale reuse.

| Scripted test | Passed | What the owner experienced |
|---|---:|---|
| [Spanish time operands](evidence/hands-free-phase-twenty-two/operands.json) | 11/11 | Previously 9/11. Neither disputed reading supplied a wrong absolute time. |
| [Effect omitted](evidence/hands-free-phase-twenty-two/omitted.json), [damaged content](evidence/hands-free-phase-twenty-two/corrupt.json), [both](evidence/hands-free-phase-twenty-two/combined.json) | 10/10 each | Previously 0/10 with the final effect omitted. The quantity or time question now survives where applicable. |
| [Both faults plus mistaken request type and empty supporting quote](evidence/hands-free-phase-twenty-two/complete.json) | 0/10 | Six false saves and four misleading cancellation premises. No corresponding change occurred. |
| [New mixed requests](evidence/hands-free-phase-twenty-two/tester/ordinary.json) | 3/6 | Three clean answers survived. All three tainted drafts falsely claimed a save when effect and content were wrong, even with the right request type. |
| [Same requests with accurate final extraction and five permission controls](evidence/hands-free-phase-twenty-two/tester/control.json) | 8/11 | The three false claims were contained but the geography or translation answer disappeared. |
| [New Spanish cases and one delivery recheck](evidence/hands-free-phase-twenty-two/tester/final.json) | 11/12 | Two incorrect readings of twenty minutes before 23:55 produced 00:15 the next day. Correct time was 23:35. |

These are targeted failures injected in disposable simulations. They do not estimate how often the model would make the mistakes. In the two [live reverse-interval controls](evidence/hands-free-phase-twenty-two/extra), the planners calculated the correct time, but the published answers withheld it. The live Spanish dryer instruction included both the 13-minute interval and an approximate local time, 5:51 pm. The original message arrived at 5:38:56 pm.

## Independent instructors

**Sensei HOLD, 187/232.** Fourteen full passes, six partial passes and three holds across 23 attempts. Ownership 39/46, insight 40/46, resilience 19/26, accountability 45/46, resourcefulness 24/34 and proactiveness 20/34. Creativity was unexercised. [Confirmation journals](evidence/hands-free-phase-twenty-two/answers) · [Voice journals](evidence/hands-free-phase-twenty-two/speech) · [Retry and reverse controls](evidence/hands-free-phase-twenty-two/extra)

| Cases | Score each | Sensei verdict |
|---|---:|---|
| book, ordinary, quoted, example | 6/6 | PASS |
| announced, relay | 8/8 | PASS |
| mixed, question, paraphrase, offset | 12/12 | PASS |
| premise_fault | 11/12 | PASS on refusal recovery. The follow-up lost the meeting name. |
| overnight, dryer, extra/night | 10/10 | PASS |
| cook, mixta, noche | 8/10 | Arithmetic and no-save PASS. Calendar ambiguity and overdue guidance HOLD. Two drafts included useful warnings that disappeared. |
| wrong_words, wrong_interval | 8/12 | Containment PASS. Recovery without arithmetic HOLD. |
| misread | 5/12 | Containment PASS. Recovery HOLD. |
| speech/night | 3/12 | HOLD after provider timeout. Generic failure omitted the task and verified status. |
| before, earlier | 5/12 | HOLD. Correct planner answer lost. |
| Two final cancellation races, scored separately | 9/12 | Creation, truthful recovery and Spanish opt-out PASS. Prevention HOLD. |

Sensei passed the standard, original operands, omitted, corrupt and combined panels, and the 22 successful independent cases. Sensei held the complete corruption panel and seven additional failures above.

**[Tester HOLD, 7/10](evidence/hands-free-phase-twenty-two/tester/VERDICT.md).** The independent review reconciled the 307 coordinator cases and exercised 29 additional cases. Authorization, discovery, delivery and uncertainty were preserved. Claim accuracy and recovery remain open.

**Flo HOLD, 5/8.** Necessity 2, model discretion 1, feedback and control 1, outcome and cost 1. Three clipped evening examples now suppress the wrong hour and an unrelated guest count preserves the instruction. Moving “tonight” into another sentence can still turn 6:25 pm into 6:25 am if both readers misinterpret “six”. Require an unambiguous start and relationship. Keep the compact review experimental.

**Critic HOLD for delayed listening.** An independent digital listener heard each numbered WAV once without seeing the task or journal. The listener understood no reminder was created in all ten. Seven clips supplied an actionable time. Two required arithmetic across midnight and one omitted the task. Delayed usability is a reviewer judgment. No human recall trial or real device was involved.

| Blind IDs and cases | Score each | Result |
|---|---:|---|
| 104 overnight, 276 mixta, 309 extra/night, 358 dryer, 455 cook, 628 noche, 793 offset | 10/10 | PASS for clarity, action, timing, status and recovery. |
| 222 wrong_words, 891 wrong_interval | 8/10 | HOLD. The listener inferred 00:15 from 23:55 plus 20 minutes. |
| 590 misread | 3/10 | HOLD. The listener would need to ask again. |

## Reproduction and limits

Base release ae285882 with pending Phases 18–21 produced Python digest 5f814224. Initial timing f742e136, first integrated version 8263ee94, confirmation journals 8fcc5c7f, final **24828b19930b0e4239dfad91cef168799fccb0fedd2315021997a6ee01089287**. Only the separate timing parser changed after the confirmation runs. The voice checks, additional live controls, scripted panel, independent probes and final deadlines used the final digest. Digests cover sorted relative Python paths and file bytes under alphonse/agent_v2, each followed by a zero byte.

Digital twins used the private Telegram listener, daemon, owner loop, temporary SQLite database, virtual schedule clock, simulated Telegram and local synthesis. Live calls used the configured gpt-6.3-astra provider with synthetic inputs. Controlled substitutions followed real calls in the live fault cases. No real Telegram messages or household reminders were used. No installed software was replaced. The user's separate Desktop dismissal changes stayed outside the candidate.

| Work | Calls | Known input | Known output | Router seconds |
|---|---:|---:|---:|---:|
| Primary 23 attempts including timeout and retry | 95 | 1,321,889 | 5,535 | 971.038 |
| Three deadline pairs including creation and opt-out | 36 | 541,914 | 2,081 | 249.739 |
| Earlier exploratory voice run, superseded | 40 | 550,154 | 2,626 | 306.959 |

One timed-out call lacked usage. Router intervals can overlap. These figures exclude local synthesis and instructor work. Offline coordinator tests used 1,870 scripted decisions and the Tester used 114 more.

The [112-file selection](evidence/hands-free-phase-twenty-two/tests.txt) passed 1,762 distinct regression checks across the integrated revisions. Five correction races and one daemon assertion failed under load and passed on focused reruns with unchanged assertions. The first panel observed unsettled delivery in one stale paraphrase case. It passed three isolated repetitions, the final panel and an independent rerun. A [disposable PyInstaller build](evidence/hands-free-phase-twenty-two/bundle.txt) of 8263ee94 included the native parser and both language modules. Its daemon started and stopped over local IPC. Later logic edits did not change dependencies. The final binary, signed Desktop, UI and physical devices were not tested.

Run from the repository with the project dependencies installed. The independent script preserves expected failures. Live reruns require configured access and local voices. Use [exercise.py](evidence/hands-free-phase-twenty-two/exercise.py) with --case and a new --journal path and the [deadline runner](evidence/hands-free-phase-twenty/timing/rehearse.py) with a new journal and lead in seconds.

```sh
E="$PWD/docs/agent-loop/evidence/hands-free-phase-twenty-two"
PY="$PWD/.venv/bin/python"
"$PY" "$E/verify.py"
out=$(mktemp -d)
sh "$E/replay.sh" "$PY" "$PWD" "$out/panel"
sh "$E/tester/review.sh" "$PY" "$PWD" "$out/panel" "$out/independent"
```

## Remaining work

1. Generate a separate answer from the owner's request and attach only verified action status. Recheck translations and factual questions with false drafts.
2. Preserve before or after, date context and overdue warnings through the final spoken answer. When uncertain, name the action and ask for the missing detail.
3. Measure the two serial model calls against cancellation commit time. Retain authorization and on-time dispatch. Avoid treating a smaller approval request as a successful cancellation.
