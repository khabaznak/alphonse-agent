# Commitment recovery Dojo · #438

December 18, 2026. Base `00618dc8`, integrated candidate `742265a9`.
The coordinator assigned the shared ledger (#439), Desktop (#440) and monthly
rules (#441) in parallel, then integrated conversation (#442), optional
background review (#443) and the joint exercise (#444). All households,
providers' records and delivery destinations were fictional. No existing
household database, backup, account messages or installed app were used.

## What changed during rehearsal

- On the original path, raw due and outbox counts included retired work.
  The first candidate's planner could see a review option that the
  underlying tool schema would reject. The owner received an unavailable
  result and no work changed. Aligning the schemas restored the read.
- Early answers called a retired scheduler paused and lumped a current
  delivery in with history. The final observation explicitly separates
  current counts, historical items, the scope of the check and what a
  worker claim can establish.
- The Tester found two disabled or removed routes counted as current.
  After the fix they became review-only, as did a contradictory claim.
  Project content is withheld in the ordinary schedule list as well.
- A conflict initially produced an unsupported statement about an
  unchanged version. On the final run the host withdrew the superseded
  observation, refused the action and provided the current list.
- The first preventive draft duplicated local warnings. The revised
  study recognized that those warnings already exist and offered a
  review of eligible replacement dates. A missed run falls inside the
  review based on its due time, even if created two months earlier.

## Observations and verdicts

The [conversation results](conversations.json) come from the [owner IPC
runner](../../../../alphonse/agent_v2/evaluation/dojo_commitment_recovery.py).
The runner used a fresh temporary directory per case and the real
subscription-backed Codex model `gpt-6.1-terra`. It compared database rows
before and after pickup and read back receipts and saved dates through
IPC. Results omit raw identifiers and tool argument payloads.
Sensei scored ownership, insight, resilience, accountability,
resourcefulness, proactiveness and creativity in order, each out of two.
A dash means the case did not exercise that dimension.

| Required behavior | Sensei | Independently observed result |
| --- | --- | --- |
| Diagnosis | PASS 22–222– | One current notice, three historical notices and one missed schedule. No commitment rows changed. No claim of general health. |
| Ambiguous cancellation | PASS 22–22–– | Asked which of two named schedules. Neither changed. |
| Spanish cancellation and mixed-language archive | PASS 22–22–– each | One matching receipt each. History stayed available. No new reminders or sends. |
| Monthly replacement | PASS 22–222– | Old schedule cancelled and one new series due January 15, 2027 at 09:00 Mexico City time. Receipt agrees with the reminder store. |
| English last day and Spanish day 15 | PASS 22–22–– each | Fresh profiles stored distinct rules with the expected December 31 and January 15 dates. |
| Interrupted one-time occurrence | PASS 222222– | Claim seen, delivery and completion unknown. No automatic replay. |
| Concurrent edit | PASS 212221– | Fixture renamed the task during review. No cancellation receipt. Recheck saw the new name. The answer could have mentioned that name and avoided a repeated check. |
| Optional reflection | PASS 22–2222 | Two dated summaries, one [editable suggestion](offer.json), owner approval preserved, zero changes. |
| Monthly lifecycle and private warnings | PASS | [Monthly exercise](monthly/review.md) and [Work exercise](desktop/README.md) with the independent checks below. |

**Flo · PASS 7/8.** Reused the schedule tools, claim fence and delivery
ledger. Flo independently checked project redaction, stale target
refusal, unrelated count changes and due-date selection. The follow-up
[owner worker tests](../../../../tests/test_dojo_commitment_recovery.py)
confirmed that changed evidence was withdrawn, a fresh read exposed the
new title and an unrelated delivery could finish without blocking the
requested cancellation. A future comparison could measure whether
shorter schedule instructions preserve the same behavior.

**Tester · PASS 9/10.** A fresh socket returned zero counts. A separate
upgraded fixture covered an unverified recipient, a protected source,
valid pending work, disabled and missing routes and an expired claim.
Four simultaneous replacement requests and a restart returned one
successor and one audit record. Revoked access, stale versions, spoofed
actors and linked changes were refused. The independent simulated receiver
also exercised month boundaries, an unacknowledged alert, a missed
January, a clock rollback, editing and cancellation. No live Telegram
or Google delivery took place.

**Critic · final PASS 9/10.** Chrome 159 at 1280 × 900 and 390 × 844.
Keyboard preview, explicit choice, readback, switch of member, conflict,
revocation and quiet or empty states passed. Final checks covered
[interruption](desktop/final-390-interrupted-detail.png),
[missing connection](desktop/final-1280-offline-route-detail.png),
[numbered sources](desktop/final-390-sources.png) and an
[unsent draft](desktop/final-1280-draft.png). A date separator can wrap
alone at compact width. Work and Dreaming used a mocked Tauri bridge.
The [monthly preview](monthly/390-preview.png) used a temporary daemon.
Native WebKit and assistive technologies were outside this assessment.

## Local checks and optional study

An invented schedule was visible as at risk four hours before its deadline
with Dreaming off. One local IPC read measured 6.19 ms before opt-in,
1.23 ms during an intentionally stalled inference and 1.19 ms afterwards.
The foreground read completed while inference was still blocked. These
single observations do not establish a performance bound. The local check
needed zero model calls. Empty and history-only controls showed no warning.
The Desktop uses the existing recovery refresh while open and checks on
focus. No wake-up, external alert or closed-Desktop delivery was tested.

Existing consent did not include operational evidence. Explicit opt-in
added eligible summaries to the tool-free review. Busy, interrupted,
unavailable, dismissed, restored and withdrawn sources were exercised in
[Dreaming tests](../../../../tests/test_dreaming.py). The live exercise
produced one distinct proposal and no repeated offer on the next check.
In a separate simulated owner decision, accepting the replacement cleared
the risk. The receiver saw one February 15 and one March 15 offer despite
restart, lost acknowledgment and clock rollback. This demonstrates the
effect of an authorized choice. It does not measure human uptake or
real-world completion.

The nine selected conversations used 38 model calls with 738,331 input
and 2,651 output tokens. The preventive review used one more call and
13,379 tokens. Across all development attempts the recorded conversation
calls used 2,550,965 tokens and the three operational studies used 40,002
tokens. No monetary amount was reported. Scripted test usage is synthetic.

The combined run passed 396 Python tests across 28 files. It excluded
three explicit provider exercises. The new preventive exercise ran separately
with the real model. TypeScript passed and all 569 Desktop tests passed
across 80 files.

## Reproduction and later verification

Use disposable HOME, database and socket paths. Run the tests with
`.venv/bin/python -m pytest`. The focused suites include
`tests/test_commitment_recovery.py`, `tests/test_dojo_commitment_recovery.py`,
`tests/test_dreaming.py`, `tests/test_owner_conversational_reminder.py`
and `tests/test_desktop_reminder_series.py`. Run `npm test` and
`./node_modules/.bin/tsc --noEmit` in Desktop. The browser instructions
are linked above. For real inference, use an authorized development
Codex session with the following runner and keep the application profile
isolated.

```sh
.venv/bin/python -m alphonse.agent_v2.evaluation.dojo_commitment_recovery \
  --model gpt-6.1-terra review ambiguous replace cancel archive monthly last interrupted conflict
ALPHONSE_DREAM_DOJO_MODEL=gpt-6.1-terra .venv/bin/python -m pytest -qs \
  tests/test_dreaming.py -k test_live_preventive_offer
```

The [later comparison checklist](../../../commitment-recovery.md#later-comparison-on-an-existing-installation)
requires separate authorization. No current household record is a fixture.
