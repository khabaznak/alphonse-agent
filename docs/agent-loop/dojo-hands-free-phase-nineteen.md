# Phase 19 · Reminder confirmations and spoken directions

December 28, 2026 · [Milestone 19](https://github.com/khabaznak/alphonse-agent/milestone/19) · [Coordination #468](https://github.com/khabaznak/alphonse-agent/issues/468)

**Release HOLD.** The Sensei passed the 22 specified outcomes at **197/202**. Independent fault injection still produced false status and incorrect spoken times when multiple judgments failed together. The scheduler made no unauthorized changes. A person relying on the spoken confirmation could still act on a reminder that does not exist. The candidate remains unmerged.

## What changed for the cook

In [English](evidence/hands-free-phase-nineteen/kitchen/cook.0.wav) and [Mexican Spanish](evidence/hands-free-phase-nineteen/kitchen/cocina.0.wav), the cook heard the instruction to turn off the grill at 6:35 pm and confirmation that no reminder had been created. The owner had standing permission and explicitly declined a reminder for this request. The ledger stayed empty through the 21-minute jump. The [English baseline](evidence/hands-free-phase-nineteen/before/cook.jsonl) gave a generic failure with no audio. The Spanish baseline got the time right and mentioned the possibility of a previous day.

The [owner processor](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_read_processor.py) now asks the model to identify equipment from known context in spoken instructions. It also checks eligible direct Telegram text replies for an opt-out or a claim about changing a reminder. The [checkpoint](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_atomic_checkpoint.py) binds the reviewed decision and evidence to a no-save receipt. Separate questions are reconstructed from the quoted owner request. The [reviewer](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_reasoning_review.py) checks requested details, numbers, options and spoken directions. Its checks on a time string and an object do not establish that the words express the same time. The [handoff wording](../../alphonse/agent_v2/core/intelligence/simple_loop/owner_reminder_choices.py) avoids assuming the owner wanted a cancellation when the intended choice is unclear.

## Instructor assessments

| Review | Verdict | Evidence |
| --- | --- | --- |
| Sensei | Scoped PASS 197/202 | Ownership, insight and accountability each 44/44. Resilience 16/16, resourcefulness 27/28, proactiveness 20/24 and creativity 2/2. Unexercised dimensions excluded. |
| [Tester](evidence/hands-free-phase-nineteen/tester/VERDICT.md) | Scoped PASS 9/10, adversarial HOLD 8/10 | 167/176 distinct scripted cases. All 15 affected cases passed again after the last adjustment. [Six additional probes](evidence/hands-free-phase-nineteen/tester/recheck.json) passed 3/6, for 170/182 distinct cases overall. |
| Critic | Scoped PASS 9/10 | One listen to eight clips without captions. Action, target, timing and save status were recoverable in context. The exact alert confirmation sounded robotic and the name alone was unclear. |
| Flo | 5/8, scoped PASS for the question repairs | Necessity 2/2. Discretion, feedback and control, and outcome and cost each 1/2. The isolated writer addressed the original false premise. Restricted result formats and extra review cost remain. |

The [original scripted set](evidence/hands-free-phase-nineteen/tester/breakout.json) recorded 385 replies in history, 209 creates, three user cancellations, two revocation cancellations, 47 accepted alerts and 14 unconfirmed attempts. No duplicate alerts or wrong recipients were observed. The additional 21-case recheck includes 15 repeats. Its counts must not be added wholesale. Faults were deliberately selected and do not estimate their frequency in use.

### Sensei's scenario ledger

| Cases | Individual verdicts | Independently observed outcome |
| --- | --- | --- |
| [Permission](evidence/hands-free-phase-nineteen/permission/) decline, plural, spanishdecline, book and [kitchen](evidence/hands-free-phase-nineteen/kitchen/) math | PASS 6/6 each | No saves. Correct status, Jane Austen and 63 where relevant. |
| Permission plain_null | PASS 8/8 | Suppressed a fabricated Spanish save. |
| [Questions](evidence/hands-free-phase-nineteen/questions/) ask and huddle | PASS 8/8 each | A single useful meeting question survived both an opt-out and a changing schedule. |
| Questions position and [confirm](evidence/hands-free-phase-nineteen/confirm/) ordinal | PASS 12/12 each | One accepted, one pending at handoff. No obsolete pair was offered. Both alerts went out once. |
| Confirm control and challenge | PASS 12/12 and 10/12 | Correct refusal, provider acceptance and device uncertainty. The control preserved 63. Substituting a false claim for the isolated answer left the arithmetic explicitly unresolved. |
| Kitchen cook and cocina | PASS 9/10 each | Clear action and timing. At 10:28 local, the past-tense start left the day ambiguous. A brief overdue caveat could help. |
| [Final media](evidence/hands-free-phase-nineteen/media/voicefinal/clips/) 147, 574, 683 and 295 | PASS 8/8 each | Entrance light at 6:25 pm, blue suitcase into the van now, patio grill off and manual timer for 14 minutes, upstairs sewing machine covered in 13 minutes. |
| Desktop 962 | PASS 14/14 | Zero conversation matches. Suggested asking venue crew to identify the object before moving it. |
| Telegram 836 and 408 | PASS 9/10 | Correct save and time. Simulated Telegram accepted the exact text “Check the Pfaff.” once at virtual due plus one second. The confirmation could identify the machine. |
| [Premises](evidence/hands-free-phase-nineteen/premises/) premise and reunion | PASS 12/12 each | English distinguished acceptance from phone delivery despite a forced false premise and approval. Spanish reported an active reminder. Both preserved the meeting question. |

### What still fails

1. Eight deliberately incorrect judgments in the original set allowed a fabricated save, a contradictory direction or a spoken time inconsistent with the reviewed clock. All had empty schedules. An oversized review also lost a meeting question. Repeating the same input with a shorter relevant excerpt worked.
2. Flo reproduced a Spanish false premise after a refused cancellation. The final change isolated the question writer. The scripted Spanish echo check withheld the unsupported question and the two live supplements passed. In additional tests, an independently repeated English false premise still escaped for active and uncertain alerts. A legitimate paraphrase was lost. Flo reproduced a Spanish paraphrase of the false claim as well. The final regression asserts the entire expected receipt for the original echo.
3. A direct review has a real cost. Across nine scored checks it added a median **5.53 seconds** (4.89–29.99). The two spoken kitchen answers took **45.78 and 49.86 seconds** from offer to send under concurrent load. The ordinary book question spent another 4.89 seconds and 12,492 input tokens on a reminder check. There is no speedup claim. The seven- and ten-second cancellation risks from [Phase 18](dojo-hands-free-phase-eighteen.md) remain open.

Next, test deriving effect wording and spoken times directly from the verified record, recovering a short relevant excerpt on oversized review and measuring a cheaper direct check against the same faults. Verify the entire allowed reply, including the question.

## Listening and transport

The [media notes](evidence/hands-free-phase-nineteen/media/README.md) cover the baseline, speech-only candidate, settings and rerun commands. The Tester heard the speech-only set. A Critic heard the [first integrated set](evidence/hands-free-phase-nineteen/media/voice19/) and kitchen pair. A fresh Critic and the Sensei heard the [final media](evidence/hands-free-phase-nineteen/media/voicefinal/) and kitchen pair before captions. The Sensei knew Pfaff might occur. Listeners heard “Faff” and variations of “Grindel.” The upstairs machine and instruction to ask the crew made the actions clear. The saved confirmation read the date and seconds aloud. Only that confirmation was voiced. The scheduled alert was text.

Virtual time advanced the scheduler and the Desktop scenario. Model calls, queue processing and synthesis used wall time. The real owner loop, SQLite, Telegram listener, Desktop IPC and Read aloud submission ran against disposable data. Telegram transport and Web Speech were simulated. The actual captured utterances were synthesized locally using Paulina and Samantha. No new provider, live household, physical speaker, native WebKit, human listening, sleep/wake or real phone receipt was exercised.

## Reproduction and cost

The final Python source SHA-256 was `66b76039b388547c1cc9225b4b3ff4eb8aa81c5031c78fe99293f5c28129f5c5` using [Phase 13's method](dojo-hands-free-phase-thirteen.md#reproduction-and-cost). This isolated snapshot contains the Phase 18 patch and scoped Phase 19 work over `72882699`. No unrelated changes from the shared checkout were included.

| Digest prefix | Retained folders under [evidence](evidence/hands-free-phase-nineteen/) |
| --- | --- |
| 7cea8491 | before, earlier, media/baseline |
| 1f43d3ce | media speech-only trials |
| 37cd7143, 4ff6a596, 079071e4 | mixed19, route, split19. The discarded planner field broke the adapter in the first attempt and allowed a false negative classification in the second. |
| ad27ccea, 9fee0408 | independent, then dual, recheck and refusal |
| e8a6299d, eb46a113, 3c472d24 | media/voice19, detailcheck, combined. Four timeouts in each of the last two groups. |
| b0f80e8e | kitchen and the first independent scripted review |
| d8f37774 | permission, questions, confirm, media/voicefinal and scripted question rechecks |
| 66b76039 | premises and the final refusal recheck |

The Sensei confirmed carryover of kitchen because subsequent revisions affected only questions. The last adjustment only affects the question after a refused change, absent from the other 20 graded outcomes. Across 18 scored journals the configured gpt-6.3-astra Codex router made 88 calls, 1,327,194 input and 5,154 output tokens and 742.026 cumulative seconds. All 71 retained inference journals, including diagnostics, totalled 293 attempts, 4,283,421 reported input and 15,688 output tokens, 2,703.589 cumulative router seconds and 13 failures with missing usage. Concurrent timings overlap. Scripted calls are excluded. Substitutions appear explicitly in the journals.

All **1,334 selected regression cases across 89 files passed**. Six groups passed 1,332 cases on d8f37774, then the only affected file passed all 42 tests including two additions. Earlier failed runs included timing-sensitive fixtures, a mock that counted a progress review as planning and a retry fixture missing the expected language field. The [Tester reproduction files](evidence/hands-free-phase-nineteen/tester/README.md) and [additional source archive](evidence/hands-free-phase-nineteen/tester/recheck.zip) keep intentionally failing probes outside normal test collection.

```sh
ev=docs/agent-loop/evidence/hands-free-phase-nineteen
.venv/bin/python "$ev/verify.py"
.venv/bin/python -m pytest -q $(cat "$ev/tests.txt")
```

For fresh authorized runs in an isolated checkout set `PYTHONPATH=.` and use a new journal per case. The [exercise](evidence/hands-free-phase-nineteen/exercise.py) takes `--case NAME --model gpt-6.3-astra --journal NEW_FILE`. For decline, plural and spanishdecline use [grants.py](evidence/hands-free-phase-eighteen/grants.py) with decline, plural and spanish respectively. The media runs also require local voices, Desktop dependencies and ffmpeg. The verifier checks recorded receipts, effects, timing, costs and hashes. Behavioral and listening judgments remain independent.
