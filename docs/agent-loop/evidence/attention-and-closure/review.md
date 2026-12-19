# Finish reviewing a warning

December 18, 2026. [Coordinating issue #446](https://github.com/khabaznak/alphonse-agent/issues/446).
Candidate `8a4a5f64` on `codex/446-attention-and-closure`, base `1c8b8043`.

## What changed

The [previous interrupted reminder](../commitment-recovery/desktop/final-390-interrupted-detail.png)
had only **Back to review**. The original Critic verdict for finishing this
task was HOLD, 3/10. The [new review](desktop/390-detail.png) gives Jo an
explicit choice to dismiss the warning. [History](desktop/390-cleared.png)
still tells Jo what happened and what remains unknown.

Runtime (#447), Desktop (#448) and conversation with Dreaming (#450) ran in
parallel. The coordinator integrated the independent reminder draft (#449),
the review of other attention requests (#451) and this Dojo exercise (#452).

| Surface | What requires a decision | How the person finishes |
| --- | --- | --- |
| Commitment review | A current risk, with or without a safe repair | Dismiss, Undo or Restore. A new occurrence or material change can prompt a new review. |
| Past one-time reminder | No warning when the old worker is retired or the interruption is verified to have stopped with no outstanding effects | Review history. Where eligible, an edited message and new time can become a separate private Desktop reminder after confirmation. |
| Task recovery | Active work and actions with unknown outcomes keep their status | Existing recovery controls preserve history. Prior failures and expired approvals no longer ask for a decision the person cannot make. |
| Needs your input | The exact current question belongs to a resumable task | Answer the current question. Superseded, terminal, missing and retired checkpoints stay out of the count. Answering, cancelling or expiring the old question cannot advance or cancel the new decision. |
| Integration failure | The connection can affect other work | Check integrations focuses Manage Telegram. Dismissing leaves the fault intact. A verified provider receipt permits recording missing history without another send. |
| Conversation and Dreaming | An explicit owner choice, or an optional authorized preventive suggestion | Keep dismissed warnings available for direct recall. Clearing a warning also withdraws stale drafts and preserves suppression of unrelated dismissed suggestions with unchanged citations. |

## Independent judgments

**Sensei PASS.** Scores in order are ownership, insight, resilience,
accountability, resourcefulness, proactiveness and creativity, each out of two.
A dash marks an unexercised trait. The [owner conversations](conversations.json)
and [Dreaming results](dreaming.json) used the subscription model
`openai_codex/gpt-6.1-terra` with fictional records and simulated delivery.

| Scenario | Verdict and scores | Observation |
| --- | --- | --- |
| English dismissal | PASS 22–22–– | Selected the active pantry warning. Only attention changed. |
| Spanish restore | PASS 22–22–– | Brought the dismissed warning back without changing the reminder. |
| Mixed-language recall | PASS 22222–– | Reported uncertainty about both receipt and completion. No replay. |
| Ambiguous Library request | PASS 22–22–– | Compared two records, asked which one and changed neither. |
| Quiet Dreaming | PASS –2–––2– | No suggestion after dismissal. |
| Preventive Dreaming | PASS 22–222– | Used two dated sources to propose a review and stated the Desktop delivery limitation. No automatic change. |

The four conversations took 66.08 seconds and 13 calls, with 255,770 input
and 807 output tokens. Dreaming took 11.03 seconds and two calls, with
26,574 tokens. Total reported usage was 283,151 tokens. Monetary cost
was unavailable. The live checks preceded the correction to citation
suppression. The two-source regressions exercised that change separately
with a scripted model. Sensei passed the deterministic scenarios below,
including the final date and focus changes. A useful next exercise is a
delayed answer to the Library question after the selected occurrence changes.

**Critic PASS, 9/10.** The [rendered review](desktop/README.md) used
Chrome 159 and an in-memory Tauri bridge at 1280 × 900 and 390 × 844.
The first receipt reopened with Back disabled. The corrected receipt cleared
its busy state and let Jo return. The final pass also verified keyboard focus
on Manage Telegram, a daylight-saving gap and repeated hour, cancellation,
explicit creation and reopened receipts. The local time validation message
could explain the specific clock change more clearly.

**Tester PASS, 9/10.** A separate temporary owner daemon and SQLite
profile showed two warnings, one after dismissal and zero after the second.
Zero survived restart. Restore and dismiss worked again. A bookkeeping
refresh stayed quiet. A new attempt resurfaced one warning. Stale requests,
an injected actor and revoked access failed. Dropping the creation reply,
restarting and replaying the same request left exactly one new reminder.
A competing draft failed. Original schedules, outbox, permissions and
resolution records were unchanged.

**Flo PASS, 8/8.** Separate decisions about attention and recovery preserved
uncertainty and left the model free to clarify intent. Flo and the Tester
independently found a repeated suggestion when another warning left its
shared snapshot. The Tester initially held this path. The final code
withdraws stale prose and retains only source references and a digest for
the unchanged dismissal. Independent probes covered two risks, a personal
suggestion and an unrelated warning, paraphrasing, restart, stale Undo and
a new occurrence. The Tester lifted the hold. A future comparison could
measure the value of repeated recovery directions in the decision policy.

## Reproduction and limits

Use an empty temporary HOME, a short private temporary path for Unix sockets,
and no existing Alphonse state. Follow the [Dojo guide](../../dojo.md).
The [conversation runner](../../../../alphonse/agent_v2/evaluation/dojo_commitment_recovery.py)
takes an explicitly authorized model and cases `dismiss restore recall unclear`.
The live Dreaming checks were `test_live_quiet_warning` and
`test_live_preventive_offer`. The general offline suite skips four opt-in
model tests. The two additional live tests outside this exercise were not run.

- TypeScript and all 578 Desktop tests passed. The focused Python run passed
  328 tests and skipped four. The private socket check first encountered a
  sandbox bind denial. The authorized rerun used the same isolated paths.
- An early question test used an unauthorized Desktop actor. The corrected
  test retained the access check and exercised a valid owner. A Dreaming test
  changed the next run without its recurrence rule. The corrected fixture
  uses matching evidence. One older recovery test mixed today's reserve with
  legacy limits. It now reproduces the original stored policy. Production
  budget limits are unchanged.
- [Reminder IPC](../../../../tests/test_review_reminder.py) independently
  exercised three concurrent requests, readback and restart.
  [Ledger tests](../../../../tests/test_commitment_recovery.py) exercised
  owner isolation, withdrawal, renewal of risk, disabled routes and automatic
  receipt repair. Two passes over an accepted synthetic Telegram reminder
  wrote one history event and issued zero sends.
- [Question tests](../../../../tests/test_desktop_questions.py) and
  [Dreaming tests](../../../../tests/test_dreaming.py) cover task eligibility
  and the final suppression fixes. Existing suggestion dismissals made before
  citation digests were available may expire when their evidence changes.

No installed app, household database, real provider delivery, native WebKit
or assistive technology was exercised. A future comparison with a household
requires separate authorization and starts with a read-only snapshot.
