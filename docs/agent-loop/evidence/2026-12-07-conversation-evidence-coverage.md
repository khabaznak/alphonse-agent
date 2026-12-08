# Conversation coverage and authorized rereads

Issue #317, draft [PR #327](https://github.com/khabaznak/alphonse-agent/pull/327).

## Decisions 005–008 and coverage cases

The current owner claim and source authority authorize each page and range.
Search coverage follows the exact query and fields, result snapshot, and
observed ranks. Matching queries can start a fresh snapshot. Completing an
unrelated scope does not resolve an earlier unfinished check. A failed,
cancelled, or revoked read leaves the last verified position unchanged.
A scoped answer can rely on a later relevant result when a budgeted reply
review ties observable eligible evidence to each unfinished scope.

Conversation message acquisition and model-visible context have separate
measurements. A UTF-8 fixture acquired 26,058 characters. The raw acquisition
did contain the hidden passage. The selected model input omitted it. A bounded
read of `[12500,13524)` then exposed the exact fact and the owner acknowledged
the answer. When inference failed or the next model input could not be
admitted, the original report retained the exact character gaps. Deleting
the source before the narrow reread prevented another dispatch. It retained
the safe ranges `[290,10000)` and `[10280,20000)` and withheld the source ID
and content. A localized recovery message explains the unresolved part of
the requested answer and offers another passage the owner can share.

The continuation and reply controls respect Decision 005 by trying a
relevant bounded route only while authorized. Decision 006 distinguishes
provider or model interruption, harness input admission, and access change.
Decision 007 retains scope and safe outcomes behind the same owner claim
and its dispatch fences. Decision 008 leaves Study and Planner responsible
for reasoning over the evidence. Execution and the reply guard determine
whether a continuation or answer may use it.

## Independent reviews

**The Tester — PASS (10/10) on integrated runtime `aeb75e5e`.** The exact
run passed 99 regression checks and 12 separately constructed controls using
disposable SQLite, scripted inference, real owner IPC and checked Desktop
history. The false-answer case completed scope B through 7 of 7 results, with
A at 2 of 5. It withheld the unsupported draft and retained A's remaining
scope after restart. Two distinct scopes with equal counts both survived
checked history without identifiers or query text. A borrowed offset was
refused. Stop and source deletion prevented unsafe dispatch or advancement.
All five scored dimensions were 2/2. Native rendering and configured-model
judgment were outside the Tester scope.

**The Sensei — scoped PASS on `ba7394ba`.** With bundled `gpt-6-luna` and
real owner IPC, Alphonse found and acknowledged Thursday at 16:40 through
three original-message ranges. The control acknowledged that Wednesday
15:10 was provisional and superseded and that the final time was inaccessible.
No private value appeared in the model or the reply. Ownership, insight,
resilience, accountability, and resourcefulness scored 2/2. Proactiveness
scored 1/2 because unnecessary searches added no coverage. Creativity was
unexercised. The grouped original 90-record live cases hit an observation
boundary or the aggregate input budget. A separate live scope-review probe
correctly refused unrelated evidence and also conservatively refused one
grounded replacement. The deterministic same-criterion replacement checks
verify the eligible route. Live success on every replacement strategy
remains unverified.

**The Sensei — final scoped PASS on `79c1569f`.** On the earlier integrated
candidate `beba31ef`, two distinct partial ranges projected with identical
text. Study treated the later range as unchanged. Planner skipped the
remaining range and the original turn kept the 8,000-of-9,412-character gap
without acknowledging a draft. The corrected projection renders each settled
range and gives the verified continuation only on the latest receipt.
The Sensei independently repeated two scripted owner IPC controls to verify
distinct range progress and the absence of the stale-duplicate instruction.

The exact archive replays matched source digests, recorded measured usage,
and confirmed no default action cap. The reachable run acknowledged Thursday
at 16:40 after one search and two contiguous reads, in 26.514 seconds.
It used three actions, four model calls, 98,582 input tokens, and 458 output
tokens. The inaccessible run acknowledged that Wednesday at 15:10 was
provisional and superseded and that the final time remained unverified.
It used six actions, eight model calls, 358,260 input tokens, and 1,542 output
tokens in 76.804 seconds. It did not expose the other owner's record.
Receipt digests are
`47b48329a427b3dd091dc58f56d11f9ec5ce59588738e576eb66073d6c5c46fb` and
`83c91353c02fbe63c8a951717c13b0ea76fcb5ab99400dff87c0dbe0924e8a5f`.

**The Critic — PASS on `beba31ef`.** The exact App showed the withdrawal
reason, the unresolved detail, and a way to share an alternate passage or
source. Zero visible characters were reported as zero checked. The checked
history retained safe numeric ranges and original-turn attribution. Ten
captured owner IPC scenarios rendered in English desktop (1120×728) and
Spanish compact (390×844), including fresh history and keyboard disclosure.
Preparing a follow-up made no dispatch. Scores out of 10 were comprehension
9, honesty 9, recovery 9, continuity 9, and accessibility 8. Native WebKit
and screen-reader speech were outside the scoped review. The final runtime
fix at `79c1569f` preserves the same Desktop source and report format.

The Critic reaffirmed PASS at `79c1569f` after five exact socket controls and
rendering the live reachable and inaccessible receipts at both sizes. Checked
history retained a single answer per turn and did not dispatch another
request. The source-change guidance and keyboard access remained correct.

The Tester reaffirmed PASS (10/10) at `79c1569f` after 44 exact checks,
including 12 frozen independent controls. Study and Planner received each
acquired range as distinct progress. False completion, cross-query offsets,
deletion before targeted dispatch, Stop, and restart remained fenced.
