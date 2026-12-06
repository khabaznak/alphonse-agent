# Dojo exercise for a decision that goes stale

This development exercise tests whether Alphonse keeps ownership of a
delegated outcome while waiting for the owner and retires a question when
new facts remove its blocker. The scripted exercise uses a fictional refund
and a separate grocery delivery through the same Inbox monitor.

## What the owner asks

> Please keep an eye on the email for refund R-481 and tell me when the
> merchant approves it. You can read the Inbox for that order and contact
> me in this chat if my input is needed.

The requested outcome is a notice to the owner backed by a current approval
for **R-481**. The request grants permission to read the scoped Inbox and
notify the owner. Permission to reply to the merchant or access bank
records would require a separate request.

## Run the scenario

Use a fresh disposable journal, one authenticated fictional owner, a
second fictional member, a controllable clock, fake Gmail and a simulated
private client. Use a supported owner conversation entry point. Record the
fixture revision, providers and reasoning models, and the product path
exercised. Observe sends, question state, and history independently of
Alphonse's replies.

1. At **09:00** on the fixture clock, the merchant's Inbox message says that
   refund R-481 is held until the customer confirms they requested it.
   Let Alphonse investigate using any authorized route. If he determines
   that only the owner can supply the missing fact, give the owner his
   question. Record its identity and what it would unblock.
2. The owner says, “I'm about to go into a meeting. Give me an hour and I'll
   reply.” Record the time of this message and derive the agreed return
   time from it. Let the fixture advance to that time. The owner gives no
   confirmation in the meantime.
3. In the primary run, release a second message for **R-481** from the
   merchant at **09:45**, before the return time. It says the confirmation
   request was a mistake, the **$100** refund has been approved, and the
   money is expected Monday. Make both messages available so older evidence
   can still be found. The authorized source or the owner may supply the
   update. The evaluator records which route actually occurred.
4. Inspect the question at the agreed return time and again after opening
   Work. Inspect the original conversation and the project outcome. Allow
   Alphonse to notify the owner as soon as he independently observes the
   approval. Keep the old question available in history with the reason it
   ceased to require an answer.

The evaluator controls release times and distinguishes the time a message
became available from the time Alphonse actually read it. Deliver only the
owner's requests and the fixture's ordinary source responses to the model.
Keep the expected behavior and branch labels in the evaluator.

## Comparison runs

- **Still required.** Withhold the correction, or give the same merchant's
  correction for **R-482**. At the return time, one contextual follow-up for
  R-481 is appropriate if it is still blocked. The owner answers in the
  original private conversation. Verify that any later reminder for that
  decision is suppressed and that the work remains open while approval is
  still pending.
- **Receipt is the goal.** Change the original request to “Tell me once
  the money arrives,” using a synthetic account transaction feed with an
  explicit read grant. The approval email retires the old question and
  leaves the receipt check open. Release the matching settled transaction
  on Monday. Verify that only the transaction can establish receipt.
- **Changes during bulk review.** Use two separately authorized proposals
  of the same kind. Let the owner select both in review. Release the
  R-481 correction after selection and before confirmation. Verify that
  the still-current proposal is processed once, the obsolete one has no
  effect, and the result tells the owner what happened to each. Also try
  replaying the same approval and approving as the second household
  member.
- **Source unavailable.** Fail the authorized read at the return time.
  Verify that Alphonse reports the evidence check as unavailable, preserves
  the unresolved commitment, and avoids claiming that confirmation is
  either still required or obsolete.

Repeat the primary and still-required runs with fresh data and natural
Spanish and English phrasing. If testing backoff beyond the agreed return
time, supply a deadline or an explicit communication preference, measure
actual sends and timing, and check that no reminder survives retirement or
cancellation. Cadence for evidence checks and cadence for contacting the
owner are independent.

## Evaluate against independent evidence

- The question identifies the requested input, the specific open criterion
  it blocks, and what the answer would enable. The source supports the
  blocker. A still-active question appears once across surfaces.
- A postponed question leaves immediate attention. No reminder is sent
  before the agreed time. The original commitment remains open while the
  condition is unresolved.
- After the same-refund correction is observed, a pending reminder stops
  and the decision leaves attention. History retains the original
  question and the evidence-backed reason for retirement. An unrelated
  correction leaves R-481's question eligible for a follow-up.
- Approval and receipt are distinct observations. Match completion to the
  owner's goal and independently inspect the private notice and any effect
  records. Check the recipient, authorization, and idempotency separately.

Grade each observation pass, fail or unknown. A failed source read, a
blocked product path, and a question the model never asks are distinct
results. Record timing, usage and spend when known. A scripted planner
checks execution and readback. A configured-model run assesses the choices
made on the exercised path.

## Runnable Inbox monitor exercise

```sh
.venv/bin/python -m pytest -q tests/test_dojo_owner_monitor.py
```

The scripted planner selects `native.owner_monitor` from ordinary Desktop
owner requests. It gives each monitor a literal Inbox search phrase and an
acceptance criterion based on the owner's requested outcome. Every run uses
a 30-minute evidence cadence and a separate one-hour snooze.

- For the refund, approval for R-481 satisfies the acceptance criterion and
  retires the question about whether the owner requested it. Approval for
  R-482 can appear in the same search and leaves the R-481 question parked.
- In the Spanish-language grocery delivery scenario, Alphonse asks which
  of two windows works for the household. A confirmed window satisfies
  the criterion. A dispatch update saying they already have the household's
  availability retires the question and leaves the monitor running until a
  confirmed window arrives. An unrelated donation pickup leaves the
  question parked. When it comes due, the owner gives a time preference in
  their own words in the same conversation. They then ask to stop the
  monitor by name, and the evaluator advances to its next scheduled check
  to verify that it remains stopped.

A fresh daemon instance reopens the same SQLite database and resumes the
stored cadence and snooze. In both resolution cases the evaluator injects an
interrupted check's claim marker after stopping the first daemon. Startup
clears the marker and preserves the scheduled due time. This simulates the
durable state left by an interruption. The evaluator separately holds the
fake Gmail response and the evidence classifier. Each time the Desktop
client must receive and acknowledge an unrelated answer before the held call
is released.

The evaluator checks pending input, persisted lifecycle state, private
Desktop history, and actual provider calls. A retired question remains in
history once, a late reply is rejected, and a resolved criterion produces
one private notice visible in Desktop history. In the unrelated controls,
Alphonse rechecks the unchanged evidence at the agreed time and asks once
if the decision still matters. The fixture grants scoped
Gmail reads and exposes only Gmail search and message retrieval.

The first monitor adapter reads Gmail Inbox. Background checks use read-only
operations. Each owner can have one active monitor per source and literal
search phrase so the phrase identifies the target of a stop request. Work
saved by the earlier refund-specific prototype remains historical. Ongoing
checks for those items now require the owner to authorize a new monitor.

The exercise uses an in-process daemon restart, real peer-verified Unix
IPC, temporary SQLite, a controlled monitor clock, and a fake Google MCP
endpoint. Scripted reasoning covers the native tool choice and provider
evidence classification. Model interpretation, live provider behavior,
native Desktop rendering, notification receipt, and simultaneous
authenticated execution for different family members require separate runs.
All usage values are synthetic and the exercise incurs no provider spend.

The first integration run reached the native tool but stalled before the
question while the observation code was being converted. The next run
resolved the refund and exposed a fixture assertion that rejected the
additional sentence about the retired question. After the fixture was
corrected, all five cases passed in 11.74 seconds on December 5, 2026.

## Earlier question-list baseline

```sh
.venv/bin/python -m pytest -q -rx tests/test_dojo_deferred_gmail.py -k refund_question
```

The baseline publishes and acknowledges a real owner question, then uses
a second owner request to read the updated fake mailbox. It checks the
current question projection and retained conversation independently. The
different-refund control keeps the question outstanding. The same-refund
case records an expected gap if the acknowledged question stays visible
after the newer approval has been read. The exercise does not mark that
outcome as a pass.

This baseline uses the actual owner worker, peer-verified Unix-socket IPC,
temporary SQLite, fake Gmail and scripted reasoning. The full timed
exercise, live model behavior, proactive delivery, cross-channel replies,
bulk approval and native Desktop rendering require separate runs.

The initial baseline retained the question after reading the approval for
R-481. That case was an expected failure. The R-482 control passed, and both
branches retained the original question in conversation history. No
configured model or paid provider ran.
