# Owner task elapsed time, initial #313 evidence

The disposable exercise uses an actual owner daemon and its Unix-socket IPC for
trusted ingress, status, claim renewal, draft pickup, and acknowledgement.
Inference is scripted. Web search and fetch use fictional pantry records at
reserved domains. The test advances a controlled task clock and claim clock.
It uses a temporary database and checks Conversation history after delivery.

The same exercise on an archived copy of `cf7b72c6` kept one live claim per
turn and reached 159 and 161 seconds. Both work lanes stopped at 161 seconds
with `budget_elapsed_exhausted` and public `time_limit`. The fixture makes
inference unavailable to the separate recovery-copy call.

## Candidate observations

- **Advancing.** The index identifies batch K-741 and the guide explains why
  the flyer’s transport date cannot establish collection. After the original
  180-second lease expiry, Planner reads the partner board. Study marks the
  criterion satisfied on that evidence. The acknowledged reply names the
  batch and April 19, 2027.
- **Stagnant and pending.** A second search returns the same record. Study
  records stagnation. Planner tries the desk source after 180 seconds and
  receives a pending result. Study records the new waiting condition. The
  acknowledged reply preserves K-741 and says the desk check remains pending
  and the collection date remains unverified.
- Each case reaches 181 seconds within one claim generation, uses three tool
  dispatches and seven model calls, and accounts for 700 input and 140 output
  tokens. Each records one assistant reply on the original Conversation after
  acknowledgement. Elapsed time is still measured in the saved budget.

## Decisions 005–008

- **005.** Default task elapsed time is measured without the old 160-second
  work cutoff, 165-second total cutoff, and five-second reporting window.
  Action and token ceilings and the final model reservation still apply.
  Claim renewal and source-level limits have their own authority. Gmail’s
  inherited window is tracked in #324.
- **006.** The baseline reports a task time limit. The pending source is a
  tool observation. The candidate reports the verified batch and the remaining
  check when the pending source cannot establish the date.
- **007.** The fixture verifies actual search and fetch dispatches, the
  persisted accounting totals, and acknowledgement. The pending operation
  contributes no collection date.
- **008.** Study produces the assessment and references, and the next Planner
  decision selects the source or delivers the answer. The fixture checks the
  observed inputs and decisions at both points and verifies the draft on the
  original turn.

## Independent Tester observations

An independent in-progress check exercised a held Calendar adapter on both
the clean baseline and the candidate during implementation. Real owner IPC
accepted the separate request, and its SQLite row stayed unclaimed through
the 0.45-second hold. Once the Calendar adapter returned and the original
turn parked, the separate request was acknowledged before the saved wake.
A fresh daemon reclaimed the original with a new claim generation at wake
and acknowledged it once. The probe used disposable Calendar data and five
scripted decisions per run. The foreground contention is relevant to #322.

Independent review of a final revision remains open. These runs use Desktop
delivery IPC. Native Desktop rendering and Stop, restart with old data, and
recovery after an inference outage still need independent verification at the
former thresholds.
