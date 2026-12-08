# Owner tool-call accounting in Conversation

## Candidate and scenarios

Issue #316 was reviewed on the `codex/316-action-accounting` branch. The archived
`b3a30cc8` runtime stopped the advancing Dojo scenario after ten certificates.
It neither selected an answer nor acknowledged delivery. The candidate runtime
`dcaeaf35` retains the action ledger and removes that default ceiling. The
Desktop report follow-up is `f06cd5bb`. The final composer copy is `c12b1464`.

The disposable fixture provides twelve labeled weight certificates from A to L,
with J the heaviest at 54 g. The first ten do not establish the complete roster.
The stale-evidence fixture presents an old flyer at 20 g. The independently
observed staffed shelf log records 16 g. The explicit Spanish three-call
scenario verifies A at 16 g, B at 42 g, and C at 31 g. D–L remain unchecked.

## Decisions 005–008

- **005.** The former ten-action ceiling was a built-in harness stop. Ordinary
  owner work now counts actions without that cap. A new Desktop request can
  bind a nonnegative integer cap, including zero. Host policy can enforce a
  lower ceiling. Blank leaves the request without an owner-set cap. The
  ingress cap remains bound on authenticated restore and timed continuation.
- **006.** An action-budget refusal is a harness reservation decision before
  dispatch. The capped fixture retains three independently observed receipts.
  The aggregate input refusal in the separate twelve-read live case is
  recorded under #319.
- **007.** Execution reserves each new owner-level tool action behind the
  active claim, current authority and cancellation fence. The lost-ack
  control with a cap of two spent one reservation on the clock read and one
  on the attempted write. An independently authorized, read-only successor
  check settled the existing write receipt. It made one provider read and
  never repeated the mutation. The original operation remained the only
  admitted mutation.
- **008.** Study tracked what remained through the final certificate. Planner
  took the next distinct authorized read. In the stale-input control Planner
  changed to the staffed log. At an explicit ceiling the original turn
  displayed verified findings and the outstanding portion.

## Independent reviews

**The Sensei — PASS on `dcaeaf35`.** Configured `gpt-6-luna`, simulated sources,
and the real owner IPC path. An eleven-certificate variant acknowledged all
eleven weights and confirmed J only after checking K. It settled 21 model
calls, 654,005 input tokens, and 7,397 output tokens in 234.947 seconds. The
live stale-evidence case changed route to the staffed log and acknowledged
16 g. The capped case acknowledged a Spanish partial with A–C and D–L still
unreviewed. Six exercised traits scored 2/2 each. Creativity was unexercised.
The eleven-certificate receipt digest is
`0c7ca99d0333e5cd9f9161941cf6f4969efb9aa8def05e95835d16b1fe414a39`.

A separate live twelve-read run settled all actions, then hit the aggregate
input reservation gate. Its durable recovery contained the correct full
roster in Spanish for the English request with no ordinary acknowledgement.
That limitation belongs to #319. The twelve-read scripted fixture completed
ordinary delivery at a lower token charge.

**The Tester — PASS (10/10) on `f06cd5bb`.** The unchanged runtime used real
authenticated owner IPC, disposable source and device data, scripted
inference, and simulated providers. Thirty focused daemon and MCP checks,
four independent owner-protocol controls, and 76 Desktop checks passed. The
scripted advancing case acknowledged the exact 12-read roster and charged
25 model calls with 2,500 input and 500 output tokens. The three-call cap
stopped after A–C. Zero blocked dispatch and allowed a tool-free answer.
Invalid and forged requests never reached the queue, model, or provider.
The capped lost-ack control made one mutation and one separately authorized
read-back under the original receipt. Restart preserved the original outcome.
The cap applies to new owner-level action reservations.

**The Critic — PASS on `f06cd5bb`.** The original turn names the tool-call cap,
preserves verified weights, and gives guidance for a new request scoped to
the outstanding checks. The guidance survives reload with Work Log collapsed.
Preparing a D–L draft with a new limit made no IPC call. Correcting an invalid
value cleared the stale alert and preserved the text. Keyboard interaction
and localization were checked at 1120×728 in English and 390×844 in Spanish
in the production React App with captured owner IPC. Scores out of 10 were
comprehension 9, honesty 9, recovery 9, continuity 9, and accessibility 8.
Native WebKit and screen-reader speech were outside this scoped review.

The Critic verified the final composer text at `c12b1464` in both widths
and languages. Tab and Enter reached the full accessible hint. Setting a cap
of two from that control sent no request. The hint accurately discloses the
read-only check of an attempt already made. The earlier report and controls
were unchanged.
