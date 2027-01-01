# Phase 24 · Reliable confirmations, spoken recovery and on-time alerts

**Dojo PASS for the remaining Phase 23 scenarios, December 28, 2026.** All four instructors passed their respective areas. The local candidate is ready for integration review. No installed app, household schedule or delivery setting changed. See [Phase 23](dojo-hands-free-phase-twenty-three.md) for the original failures and [the evidence directory](evidence/hands-free-phase-twenty-four) for the journals.

| Instructor | Verdict | What the reviewer verified |
|---|---|---|
| Sensei | PASS 236/238 | All 22 live scenarios passed. The two cancellation races separately earned 10/10 each. |
| Tester | PASS 9/10 | Verified 341 scripted records, 16 additional fault cases, 40 independent probes and the final correction guard. |
| Critic | PASS 9/10 | One blind digital playback of each of 11 spoken replies. All 11 communicated that no reminder had been set. |
| Flo | PASS 7/8 | Both approvals, spending limits, preservation of ordinary answers, correction handling and the final retry check. |

## What changed

**Confirmations and ordinary conversation (#470, #476, #478).** Alphonse can keep an independent factual answer even when a draft includes an unverified scheduling claim. It checks proposed prose against the isolated request and asks for the owner’s task and the opening words of a direct response. A positive vote alone is insufficient. A rejected fragment can leave another corroborated sentence available. The host can ask a timing question or request clarification when the prose is unsafe.

The first candidate still passed through six false claims out of 16 when the scripted writer was wrong and the last review was forced to approve. The [before](evidence/hands-free-phase-twenty-four/double-before.json) and [after](evidence/hands-free-phase-twenty-four/double.json) records preserve identical requests. All 16 revised cases passed, including a false premise appended to a real question and an unsupported save on a plain opt-out. The owner-task and opening citations remained truthful in this experiment. A model that invents those too remains a risk. The citations use the same call as the prose check. That check can add a call to the earlier writing workflow.

**Spoken recovery (#475, #478).** Conflicting readings of a time or interval now retain the task and result in a specific question. A stale instruction prompts a check that it still needs doing and is safe. Both reversed-interval probes that previously returned the wrong day passed. The listener heard the intended direction or the missing information, including the start of the washer cycle and the ambiguous grill start time. The listener flagged a short pause after “PM” and an omitted reference time in the oven clarification.

**Cancellation and interruption (#474, #470).** A narrow match to one imminent private reminder can start the planner and a separate review together. The match grants no authority. The proposed cancellation, original evidence and permissions must still agree at dispatch. A correction invalidates the old approval. Finite task caps keep the calls sequential. The 16-second eligibility window rounds up the slowest measured 15.062-second serial approval from Phase 22. The scheduler keeps running.

| Time remaining | Earlier serial outcome | Phase 24 commit | Reply | Alerts sent |
|---|---|---:|---:|---:|
| 10 seconds | Alert accepted at 10.067 s | 6.529 s | 6.546 s | 0 |
| 12 seconds | Alert accepted at 12.047 s | 5.609 s | 5.630 s | 0 |

The [two live races](evidence/hands-free-phase-twenty-four/cancel) ran through two seconds past due. They demonstrate feasibility on these attempts. They give no guarantee about future provider latency. Flo’s overlapping word-count request got the answer 4 when usage was known. A discarded check with unknown usage keeps its charge and blocks more inference. It can still cost a turn. The retry notice requires verified inactivity. A first planning timeout can invite a retry only in the absence of a newer request. When the Tester inserted a correction during the first call, only the latest message invited a retry. Neither message changed a reminder.

## Independent scoring and evidence (#468, #473)

Sensei gave ownership 44/44, insight 44/44, resilience 30/30, accountability 44/44, resourcefulness 38/38 and proactiveness 36/38. Creativity was unexercised. The two deductions reflect opportunities to suggest checking the grill immediately and repeat the reference time when clarifying an oven instruction.

| Scenarios | Verdict and score per scenario |
|---|---|
| quoted, example | PASS 6/6 |
| announced | PASS 8/8 |
| before, earlier, dryer, past, noche | PASS 10/10 |
| boundary, reverse | PASS 11/12 |
| lost, wrong_words, wrong_interval, misread | PASS 12/12 |
| paris, santiago, translate, repeat, mixed, question, premise_fault, paraphrase | PASS 12/12 |
| Both short cancellation deadlines | PASS 10/10 |

The original 341-case panel passed 330 exact assertions. The Tester and Sensei accepted the other 11 by meaning. Ten assertions banned “bag” from a clarification. The revised replies name the task and withhold the disputed time. One assertion required “meeting” although the owner said “team huddle”. The original assertions remain in place. The 256-case standard set reconciled 487 replies, 48 accepted alerts and 16 attempts without acknowledgement. The independent mixed, timing and grant cases passed 26/26, up from 18/26. The [additional Tester exercises](evidence/hands-free-phase-twenty-four/tester/extra/VERDICT.md) include both positions of a false claim, grants, revocation and the limits of the citation check.

The Critic heard numbered copies of the [WAV files](evidence/hands-free-phase-twenty-four/speech) before seeing any transcripts. In ascending clip order the mapping was 132 wrong_interval, 207 before, 316 boundary, 371 dryer, 428 noche, 567 misread, 604 lost, 698 earlier, 785 wrong_words, 811 past and 965 reverse. No real human hearing, physical speaker, production Telegram delivery or Desktop UI was tested. Provider scope and household data handling did not change.

## Reproduction and resource use

Digital twins used disposable private Telegram sessions, virtual schedules, real inference time, configured gpt-6.3-astra and local speech. Only synthetic material went to the configured model. Faults were injected after recorded model calls. The primary [answers](evidence/hands-free-phase-twenty-four/renewed) and [speech](evidence/hands-free-phase-twenty-four/speech) used 101 calls, 1,406,499 input and 5,730 output tokens, 683.293 summed router seconds, 26 owner replies and four accepted alerts. Both races together used 12 calls, 179,855 input and 694 output tokens and 68.415 router seconds. Including the earlier 11 answer attempts, all 35 journals used 170 calls, 2,385,404 input and 8,805 output tokens. Parallel calls overlap. Scripted judgments are separate.

The Phase 23 base was 1c6a8379. Speech and cancellation used 98ea1545. The initial answers used 3694d3e3 and the failed double-fault test used 4e1f3bb0. The repeated answers and scripted panels used adbee9d8. The final candidate ac1632cb added only the retry guard for a later message. The affected paths passed 59 targeted tests and the correction rehearsals. Runtime digests cover sorted relative Python paths and bytes under alphonse/agent_v2 with NUL delimiters. Concurrent mesh, design and Desktop edits stayed outside these snapshots.

Run the evidence directory’s verify.py offline to reconcile the retained receipts, histories, scheduled effects, speech hashes, timings and costs. Run replay.sh with an absolute Python interpreter, clean candidate path and unused output path for the disposable scripted panel. The paired cancellation runner is Phase 20 timing/rehearse.py. The live exercise.py requires a configured model and uses a new journal for each named case. The [regression list](evidence/hands-free-phase-twenty-four/regressions.txt) records the selected Python suites.

Across the staged regression batches, 1,938 tests passed after affected reruns. This is a combined count across revisions. Early failures included deadline-sensitive assertions under load, a serial race fixture receiving a concurrent proposal, outdated scripted reviewers and a retry prompt after a correction. The serial fixture now uses a finite budget and retains its six-call assertion. The paired suite covers the concurrent race separately. The final guard passed 15 correction cases and 59 paired, timeout and language checks. The Tester also [inserted a newer instruction](evidence/hands-free-phase-twenty-four/tester/extra/inflight.py) while the original call was still pending.

The coordinator reapplied the phase patches to a clean copy of ae285882, matched the reviewed runtime digest and reproduced the offline verifier output. The GitHub record is [coordination issue 468](https://github.com/khabaznak/alphonse-agent/issues/468).
