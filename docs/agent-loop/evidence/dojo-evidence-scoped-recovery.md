# Evidence-scoped owner recovery

Backend and fixtures at `153ba67c`. Smoke comparisons use the archived PR base
`116eab3b`. The daemon, decision chooser, SQLite claim and checkpoint stores, and
Conversation pickup and acknowledgement are production paths. Model responses,
web results, Gmail transport, and the command timeout are scripted. The
schedule is a future row in a disposable SQLite database. No external work or
configured model ran.

## Observed controls

The focused regression run passed 297 tests. It included the owner daemon,
Gmail and web fixtures, schedule and reminder checks, and MCP reconciliation.

- **Malformed decision with new evidence.** Two provider responses contain a
  non-object payload. A permitted lookup of the pantry catalog changes the
  verified evidence between refusals. The repair then reads the independent
  verification sheet, reports 17 dry kits in crate P-42, and delivers one
  acknowledged draft. The budget records two reads, five model calls, 500 input
  tokens, and 100 output tokens. The Work Log records the parse stage and groups
  both refusals under the same category. The archived runtime rejected the
  first payload before another decision and made zero reads.
- **Malformed decision with unchanged evidence.** Two unreadable responses
  produce one scoped refusal and a controlled `model_response_invalid` result
  with zero tools dispatched. Both model calls are settled. Neither request
  reuses the rejected bytes.
- **Schedule prerequisites.** Three invalid timing proposals are withheld. The
  model reads two separate timing records between attempts, then supplies the
  verified ISO time. The durable database contains one matching schedule and
  the synthetic client acknowledges its receipt. Four actions are charged,
  covering both records, the required clock check, and the schedule. The
  archived runtime stopped after the third refusal, with both records retained
  and zero schedules. With unchanged evidence, two invalid timing proposals
  produce `prerequisite_unavailable`, zero dispatched actions, and zero
  schedules.
- **Unsupported answer.** The incomplete history projections cannot establish
  the count. Two unsupported proposals are withheld in distinct evidence
  scopes. Three authorized page reads establish 75 matching notes and the
  client acknowledges the supported count. The checkpoint and subsequent
  prompts exclude the rejected answer text.
- **Authorization and independent work.** A request to read a source outside
  the authorized conversation scope produces a pre-dispatch refusal. The
  separate permitted verification sheet supplies the finding. The ledger
  records one tool action and no reservation for the denied source.
- **Unconfirmed effect.** The existing timeout fixture physically invokes its
  simulated command once. A later malformed decision and attempted command
  replay retain the timed-out observation and leave its effects unconfirmed.
  No second command launches. A separate control with unreported usage offers
  no repair.
- **Gmail.** Three successful, empty searches supply evidence for a fourth
  materially different authorized query. The fourth finds the fixture match,
  and private content appears through authorized Desktop pickup. The duplicate,
  ungranted-label, and widened-date cases remain covered by the existing
  owner fixture.

The scripted provider reports its own synthetic usage. These runs incur no
configured model cost. Model-selected behavior and independent Desktop usability are pending. The Sensei, The Critic, and The
Tester gates remain open.

## Scheduling notice and authenticated reload

The scheduling follow-up starts from integration `bd872377`, where the same
generic notice appeared for both invalid proposals and missing timing. This
exercise uses the production Desktop owner IPC, claim, checkpoint, scheduling
validation, and history readback. A scripted provider selects the actions and
reviews the clarifying question. Chromium and acceptance review are separate
from these fixture and React checks.

- **Supplied timestamp.** A Spanish request contains one future ISO timestamp
  with an explicit offset. Two invalid proposals produce a fixed notice that
  acknowledges the supplied date and time and says the task was not scheduled.
  A control first proposes asking the owner to repeat the time. The normal
  question review withholds it, and the rejected text is not delivered.
- **Genuinely missing time.** Following one invalid proposal, Planner asks
  which date and time to use. The existing review accepts the Spanish question.
  Desktop picks it up, acknowledges it, and restores it from history.
- **Insufficient proof of missing time.** Repeated invalid proposals after a
  relative timing request or an English request without a time produce the
  neutral timing refusal. Neither proposal proves what the owner omitted.
- **Prior activity and readback.** A prior authorized web read retains its
  accounting and suppresses the zero-tool scheduling receipt. In the zero-tool
  cases, no schedule row is created and no tool reservation survives. The
  internally checked clock can roll back with the rejected transaction. The
  reader restores the notice only when the terminal checkpoint is bound to
  the verified original Desktop event. A separate client can read it with
  authenticated owner history or status after the daemon’s volatile cache is
  cleared. The unverified history request, a different user, and a mismatched
  checkpoint fail the disclosure checks. Recovery neither dispatches a retry
  nor returns rejected argument bytes.

The zero-tool fixtures settle two to four scripted model calls, with 100 input
and 20 output tokens each. The existing question review accounts for one call
when Planner chooses clarification. Projecting or reloading the notice uses no
inference. The product path adds no provider, no evidence source, and no new
grant. Only receipts bound to the current owner claim can publish, and replay
or effect claims still use the existing fences. Planner retains responsibility
for using the time or asking for a missing detail, and Study is unchanged.

The focused IPC file passed all 12 tests. The four Desktop suites passed 93
tests, including a live original-turn notice and reload with empty local
storage. The production Desktop build passed. The broader owner regression
run passed 243 of 249 tests. The same six cases in
`test_owner_failure_recovery.py` fail on the clean `bd872377` archive as well.
Those fixture providers reject the extra Planner decision after a denied
source, before the existing recovery composer runs.

## Scheduling after a targeted timing reply

The independent exercise at `6eaef00a` found one saved row in each locale
with the corrected UTC time, but the due occurrence for a short targeted reply
contained only the new timing phrase. The new fixture answers the exact
acknowledged scheduling question from the normal owner IPC in English and
Spanish. It covers a time-only reply and a full restatement in each language.
The real due transaction verifies that the staged request is the original task
verbatim and publishes the corrected canonical UTC instant. The test rolls
back the occurrence before any work or provider runs. The existing owner
cancel endpoint prevents later staging in the cancel control.

On the linked turn, the host checks the exact original task, acknowledgement
and current reply. When the reply contains a single explicit ISO instant, the
host compares it directly with the proposed time. For natural relative timing,
the established reasoning path uses the original reply’s receipt time and the
owner’s checked timezone. It reviews the exact task, question and proposed
instant in one metered call before a claim-fenced commit. A question can be the
Planner’s first decision.
The schedule binds its payload and due time to the verified exchange. A second
reply to the same question and a second staging attempt cannot create another
task or occurrence. No linked effect is admitted after a different proposed
instant, changed task, generic question, an ambiguous repeated local hour,
a changed review timezone, stale question, or Stop during review.
If the acknowledged question or its durable binding changes, due staging
fails closed.

The fixture uses explicit offsets, clear relative replies in both languages,
and a scripted provider. For each accepted linked turn it records two charged
actions, the clock check and the schedule commit, and two model calls with 200
input and 40 output tokens. The notice and the due-stage check make no model
calls. The exercised relative timing is a next-day morning time in UTC and
America/Mexico_City.

## Linked schedule confirmation and timing correction

The Desktop review of `6552d07a` observed the correct due occurrence with an
English time-only confirmation, a consumed timing question still offered for
reply, and generic failure notices for ambiguous, duplicate and stale replies.
The follow-up reuses the existing metered scope review to return a bounded
disposition and the reply language. The host builds the confirmation from the
verified original task and the saved owner-local time. The English and Spanish
pickup receipts and checked history match exactly and identify the requested
work on card B-271. A separate due-stage check still verifies the underlying
prompt and UTC instant after confirmation.

The owner question list removes a question only when the schedule origin
proves that same owner’s question produced a schedule. An ambiguous answer
keeps the exact question selectable. The correction control focuses the draft
with the question selected and does not send it. A verified correction removes
the question from selection and leaves its history intact. Duplicate and stale
replies have distinct zero-dispatch notices. A changed task or an already
supplied valid timestamp cannot acquire a missing-time correction from the
specialized notice. Fresh authorized history restores only the confirmed
notice, and only exposes a correction target while the bound question is
still available.

The fixture providers were scripted and the per-success reservation remains
two model calls at 200 input and 40 output tokens, plus the existing clock and
schedule actions. The repair adds no inference call. The Desktop regression
covers keyboard focus and empty local storage in an app fixture. The combined
token-accounting fixture retains the Planner’s checked `es-MX` language tag
alongside the receipt’s `es` format. Independent browser review and configured-
model behavior are separate acceptance checks. The seven inherited source-
failure fixture errors in the wider run also reproduce at `11f5af10`.

## Clock eligibility at linked schedule commit

At `c1c8b6f2`, a live Mexico City timing reply reached the correct scope
review and proposed the correct instant. Its earlier optional clock reading
was still valid under the general five-minute clock policy but too old for
the schedule's 120-second check. The schedule commit reused that receipt
and rejected the proposed time instead of taking a current reading.

Cache selection and schedule validation now use the same 120-second
eligibility check at commit. A stale cached reading leads to one verified
host clock read inside the existing owner claim transaction. The binding
still fixes the reviewed work, owner zone, and absolute scheduled instant.
A failed refresh aborts the transaction. A cancellation or a change to
the reviewed scope still prevents the commit.

The scripted IPC regression asks a real acknowledged Spanish timing
question and submits a targeted natural-time reply. A recent
sample is reused. A 121-second-old sample is refreshed once, and the
original task is saved once at the approved instant. Stale and wrong-zone
replacements produce no schedule or confirmation. The successful refresh
settles three model calls at 300 input and 60 output tokens, the earlier
optional reading, one fresh prerequisite reading, and the schedule write.
The extra clock read uses the existing tool budget and adds no inference
call. The fixture uses an instrumented host clock, so an independent live
model run remains a separate acceptance check.

## Decisions 005–008

- **005.** Scoped recovery keeps the real call, token, action, and time
  constraints. A stable refusal has one opportunity to replan. A materially
  different authorized evidence scope can support another repair. Rephrasing a
  refused decision alone leaves its scope unchanged.
- **006.** Known provider usage survives response decoding failure. The
  checkpoint stores the parse stage and a scoped reason. Verified observations
  and unconfirmed prior effects stay available for reporting. Missing usage
  keeps further model work fenced.
- **007.** A model selection, recovery scope, and refusal bind to the active
  owner claim. Dispatch still checks authority, the arguments, the tool
  descriptor, prerequisites, and cancellation. Format repair can take a
  permitted native read. Effect authorization and uncertain-effect reconciliation keep their
  existing fences.
- **008.** Decision repair exposes a verified projection to the next model
  call. Distinct verified memory pages count as progress even when their
  incomplete-result summaries are shared. The Planner chooses the next action,
  and Study retains its existing assessment and handoff role. Grounding checks
  control publication of the resulting answer.

## Rerun

From the repository root, run the focused tests with a short temporary root so
the disposable Unix sockets fit on macOS.

```sh
run_tmp=$(mktemp -d /tmp/dojo-recovery.XXXX)
.venv/bin/python -m pytest -q --basetemp "$run_tmp" \
  tests/test_dojo_evidence_scoped_recovery.py \
  tests/test_dojo_model_parse_recovery.py \
  tests/test_owner_gmail_search_conversation.py \
  tests/test_owner_atomic_checkpoint.py
```

## Final independent acceptance for #318

The three independent verdicts apply to product `7878b9de5c4e07f4c82c82f48c5420d2c4b13a9f`. The earlier clock-aging HOLD and the initial Desktop findings remain part of the retained review history.

- **Decision 005.** The optional earlier clock and the host refresh each have their own settled action when used. The final 119/120/121-second controls show the exact eligibility rule. A new clock reading does not require a new Planner or reviewer call.
- **Decision 006.** An unusable time, stale prior question, already-consumed question, changed timezone, and cancellation have scoped outcomes. The owner sees which correction is available. A stale or malformed prerequisite does not become a successful schedule.
- **Decision 007.** The transaction verifies the exact claim, original acknowledged question, clock and schedule scope. It records one future occurrence at the confirmed UTC time, with the original work. Duplicate, stale, and cancellation controls show zero newly charged actions. A repeated acknowledgement returns the same result.
- **Decision 008.** Planner receives the checked receipt-local date and chooses a time. The reviewer checks the requested work and interpretation. Execution verifies the selected absolute time and clock freshness without inventing a new date or changing the authorized work.

**The Sensei PASS.** A genuine Spanish reply about tomorrow arrived while UTC was already on the next date. Signed `gpt-6-luna` selected the correct Mexico City time. At scope review the deliberately aged optional clock was 133.5 seconds old. The host refreshed it once, preserved the original B-271 work at 15:00 UTC, and acknowledged in Spanish. Two live calls used 36,167 input and 269 output tokens. The initial acknowledged question and optional clock selection were seeded. Due staging proved one idempotent occurrence and rolled back before provider work. The 119 scripted cases passed. Ownership, insight, resilience, accountability, resourcefulness and proactiveness each scored 2. Creativity was unexercised. Live receipt SHA-256 `4deb5e2e1e5a4b47310b83f2b7d448d19de4a72cae38d15da1fb794ce2333924`.

**The Critic PASS.** Nine English desktop cases at 1120 × 728 and ten Spanish compact cases at 390 × 844 passed using the React App and captured authenticated owner IPC. The original work and verified local time appeared together. An ambiguous reply kept its correction route. Successful correction retired only the matching question, and stale and duplicate states stayed distinct. The duplicate action showed the one existing schedule and the original stored prompt. Comprehension 9, honesty 9, recovery 9, continuity 9 and accessibility 8. With two questions expanded, the existing scrollable picker could initially clip the selection and Cancel controls. Keyboard cancellation worked in both layouts. Native WebKit and screen-reader speech were outside the review.

**The Tester PASS (10/10).** Eight actual authenticated daemon workflows covered natural and ISO timing, English and Spanish, and 119- or 121-second cached samples. Each confirmed the original requested work and finished one due occurrence at the confirmed instant. A 119-second reading was reused, 120 seconds was accepted at the helper boundary, and a 121-second reading required one refresh. Changed-zone, stale, duplicate, and Stop controls committed no additional work. Other ISO and attested neutral controls passed. The broad review recorded 161 passes and one pre-existing Conversation fixture signature mismatch. The fixture passed with the same test-only adjustment now included on accepted main through #321. All 457 Desktop checks and a production build passed. Disposable providers and scripted inference were used. Due execution evidence SHA-256 `7e66c6d9cf058ce7b5d42d81bbd1bc1279081cddbf39aed36b2339eb68a9a305`.

### Integrated acceptance on accepted main

The combined product at `58aac3a7` integrates #321’s checked owner history
and source withdrawal. The Critic gave a scoped **PASS** on that revision.
Twelve cases passed at each viewport. One checked refresh kept the linked
schedule correction available, withdrew the revoked Gmail count, and kept
the authorized Calendar card visible. The correction retired only the
matched question. An independent question and ordinary new conversation
remained available. The mixed browser fixture replayed protected responses
from separate disposable runs. Thirteen targeted daemon tests, 147 focused
Desktop tests and the production build passed.

The coordinator ran 462 Desktop tests and a production build. The combined
Python sweeps each passed 148 checks, with separate fixture-only failures.
A queued unrelated effect request could be added before the assertion about
the original reply, and a source-chain fixture timed out under concurrent
test load. The updated assertions isolate the two request identities and
give the chained fixture a longer observation window. The 52-case affected
suite and five exact follow-up cases passed. Runtime files still match the
integrated product reviewed by the Critic.
