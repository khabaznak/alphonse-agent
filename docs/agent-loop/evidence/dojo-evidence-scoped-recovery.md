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
